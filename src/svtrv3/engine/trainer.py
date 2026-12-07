"""Training orchestration and epoch execution."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.amp import autocast

from ..config import MODEL_NAMES, NUM_CLASSES, TrainingConfig, validate_bins
from ..data import build_loaders, save_splits
from ..data.records import as_batch
from ..losses.reconstruction import training_lamp_weights
from ..models.network import SVTRv3Config, SVTRv3Net
from ..models.variants import count_parameters, model_config
from ..utils.artifacts import write_json
from ..utils.security import normalize_state, read_checkpoint
from .checkpoints import _save
from .evaluator import evaluate
from .events import Callback, Event, emit
from .memory import preflight_memory
from .metrics import checkpoint_rank
from .objective import RecognitionObjective
from .optimization import ModelEMA, build_optimizer, build_scheduler
from .progress import Progress, format_duration
from .run import RunDirectory
from .runtime import (
    amp_dtype,
    capture_rng_state,
    describe_device,
    gpu_memory_gib,
    resolve_device,
    restore_rng_state,
    seed_all,
)
from .workflows import RESUME_OVERRIDES, resume_recipe


def train_epoch(
    net: SVTRv3Net, loader, optimizer, device, cfg, epoch, ema=None, scaler=None, fwd=None
) -> dict[str, float]:
    net.train()
    warmup_epochs = cfg.get("lamp_head_warmup_epochs", 0)
    if warmup_epochs:
        frozen = epoch <= warmup_epochs
        for name, parameter in net.named_parameters():
            parameter.requires_grad_(not frozen or name.startswith("lampctc."))
        if frozen:
            # Frozen batch-normalization buffers and dropout must also stay fixed.
            net.eval()
            net.lampctc.train()
    use_amp = cfg.get("amp", True) and device.type == "cuda"
    dtype = amp_dtype(cfg, device)
    objective = RecognitionObjective(cfg)
    fwd = fwd or net.forward_train
    sums = dict(total=0.0, ctc=0.0, align=0.0, sgm=0.0, lamp=0.0, ink=0.0)
    steps = skipped = pending = 0
    accum = max(1, int(cfg.get("accum_steps", 1)))
    optimizer.zero_grad(set_to_none=True)
    total_epochs = cfg.get("epochs")
    progress = Progress(
        loader,
        desc=f"train {epoch}/{total_epochs}" if total_epochs else f"train {epoch}",
        unit="batch",
    )
    seen = 0
    updates = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def flush_gradients() -> None:
        nonlocal pending, updates
        if pending < accum:
            for param in net.parameters():
                if param.grad is not None:
                    param.grad.mul_(accum / pending)
        stepped = True
        if scaler is not None and scaler.is_enabled():
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(net.parameters(), cfg.get("grad_clip", 5.0))
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            stepped = scaler.get_scale() >= before
        else:
            nn.utils.clip_grad_norm_(
                net.parameters(), cfg.get("grad_clip", 5.0), error_if_nonfinite=True
            )
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        if stepped:
            updates += 1
            if ema is not None:
                ema.update(net)

    for batch_i, raw_batch in enumerate(progress):
        batch = as_batch(raw_batch).to(device)
        views = batch.views
        with autocast(device.type, dtype=dtype, enabled=use_amp):
            out = fwd(views)
            loss, parts = objective(net, out, batch, epoch)

        # One non-finite CTC loss backpropagates NaN into every weight: drop it.
        if not torch.isfinite(loss):
            skipped += 1
            optimizer.zero_grad(set_to_none=True)
            pending = 0
            if skipped in (1, 10, 100) or skipped % 500 == 0:
                print(f"\n  warning: non-finite loss on batch {batch_i}, skipped ({skipped})")
            continue
        scaled = loss / accum
        if scaler is not None and scaler.is_enabled():
            scaler.scale(scaled).backward()
        else:
            scaled.backward()
        pending += 1
        if pending == accum:
            flush_gradients()
        sums["total"] += float(loss.detach())
        for k, v in parts.items():
            sums[k] += v
        steps += 1
        seen += views.shape[0]
        if steps == 1 or steps % 10 == 0:
            # Running means: a single batch is too noisy to tell learning from luck.
            live = {"loss": sums["total"] / steps}
            live.update({k: sums[k] / steps for k in ("ctc", "lamp", "ink", "sgm") if sums[k]})
            live["lr"] = optimizer.param_groups[0]["lr"]
            live["img/s"] = round(seen / max(progress.elapsed, 1e-9))
            memory = gpu_memory_gib(device)
            if memory is not None:
                live["gpu"] = f"{memory:.1f}G"
            if skipped:
                live["skipped"] = skipped
            progress.set(**live)
    if pending:
        flush_gradients()
    if not steps or not updates:
        raise RuntimeError(
            "No optimizer updates completed from finite training batches; "
            "refusing to save a misleading checkpoint"
        )
    if skipped:
        print(f"  note: {skipped} non-finite batches skipped this epoch")
    return {
        **{k: v / steps for k, v in sums.items()},
        "optimizer_steps": float(updates),
        "skipped_batches": float(skipped),
        "samples": float(seen),
        "seconds": progress.elapsed,
        "images_per_second": seen / max(progress.elapsed, 1e-9),
    }


def _fit(
    data_dir: str,
    cfg: dict[str, Any],
    project: str,
    name: str,
    callbacks: tuple[Callback, ...] = (),
) -> str:
    device = resolve_device(cfg.get("device"))
    seed_all(cfg.get("seed", 42))
    run_dir = Path(project) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    split_dir = run_dir / "splits"

    init = cfg.get("init_ckpt")
    checkpoint_model_config = None
    source = run_dir / "last.pth" if cfg.get("resume") else init
    if source:
        ck = read_checkpoint(source, trusted_legacy=cfg["trusted_legacy"])
        checkpoint_model_config = ck.get("model_config")
        if not cfg.get("resume") and cfg.get("finetune") and cfg.get("preserve_gate"):
            selected_key = "ema_state" if ck.get("best_uses_ema", True) else "model_state"
            source_state = normalize_state(ck.get(selected_key, ck.get("ema_state", {})))
            if "gate.alpha_floor" in source_state:
                cfg["gate_open_target"] = float(source_state["gate.alpha_floor"])
        if checkpoint_model_config:
            adopted = SVTRv3Config.from_dict(checkpoint_model_config)
            inherit_heads = cfg.get("resume") or (adopted.use_lamps and not cfg["use_lamps"])
            if adopted.use_lamps and cfg["use_lamps"]:
                # A trained lamp head keeps its type; lamp_transfer starts the other one.
                cfg["lamp_mode"] = adopted.lamp_mode
            if inherit_heads:
                cfg.update(use_lamps=adopted.use_lamps, lamp_mode=adopted.lamp_mode)
                saved_recipe = ck.get("config") or {}
                for key in (
                    "lamp_weight",
                    "lamp_alignment",
                    "lamp_start_epoch",
                    "lamp_warmup_epochs",
                    "ink_weight",
                    "ink_start_epoch",
                    "ink_warmup_epochs",
                ):
                    if key in saved_recipe:
                        cfg[key] = saved_recipe[key]
            cfg["use_ink"] = (
                adopted.use_ink if cfg.get("resume") else (cfg["use_ink"] or adopted.use_ink)
            )
            if adopted.variant in MODEL_NAMES:
                cfg["model"] = adopted.variant
            cfg.update(
                msr_bins=[dict(b) for b in validate_bins(adopted.msr_bins)],
                views=list(adopted.view_names),
                num_views=adopted.views,
                gate_stride=adopted.gate_stride,
                pad_mode=adopted.pad_mode,
            )
        del ck
    write_json(run_dir / "config.json", {**cfg, "trusted_legacy": False})

    if split_dir.is_dir():
        selected_split_dir = split_dir
    elif cfg.get("split_source_dir"):
        selected_split_dir = Path(cfg["split_source_dir"]).expanduser().resolve()
        if not selected_split_dir.is_dir():
            raise ValueError(f"split_source_dir does not exist: {selected_split_dir}")
    else:
        selected_split_dir = None
    train_loader, val_loader, test_loader, meta = build_loaders(
        data_dir, cfg, None, str(selected_split_dir) if selected_split_dir else None
    )
    if not len(train_loader):
        raise ValueError("Training split has no batches; check the dataset and split settings")
    if val_loader is None:
        raise ValueError("Validation split is empty; provide more groups or adjust split ratios")
    save_splits(meta["splits"], split_dir)
    if cfg.get("lamp_balance"):
        if not cfg.get("resume"):
            cfg["lamp_state_weights"] = training_lamp_weights(
                sample.label for sample in meta["splits"]["train"]
            )
        elif cfg.get("lamp_state_weights") is None:
            raise ValueError("Balanced resume requires saved training lamp state weights")

    mc = model_config(
        cfg["model"],
        views=len(cfg["views"]),
        view_names=list(cfg["views"]),
        num_classes=NUM_CLASSES,
        blank_bias=float(cfg.get("blank_bias", -2.0)),
        gate_stride=int(cfg.get("gate_stride", 4)),
        pad_mode=cfg.get("pad_mode", "edge"),
        msr_bins=list(cfg["msr_bins"]),
    )
    if checkpoint_model_config:
        mc = SVTRv3Config.from_dict(checkpoint_model_config)
    for key in (
        "use_lamps",
        "lamp_mode",
        "use_ink",
        "decode_lamp_weight",
        "decode_repair_margin",
        "decode_pool_radius",
        "decode_dp_min",
        "decode_dp_trust",
        "decode_dot_bias",
    ):
        if cfg.get("resume") and checkpoint_model_config:
            cfg[key] = getattr(mc, key)
        else:
            setattr(mc, key, cfg[key])
    write_json(run_dir / "config.json", {**cfg, "trusted_legacy": False})
    net = SVTRv3Net(mc, train_heads=True).to(device)
    buffers = {key: value.detach().cpu().clone() for key, value in net.named_buffers()}
    before_probe = capture_rng_state()
    try:
        preflight_memory(net, cfg, device)
    finally:
        net.zero_grad(set_to_none=True)
        with torch.no_grad():
            for key, value in net.named_buffers():
                value.copy_(buffers[key].to(value.device))
        restore_rng_state(before_probe, restore_cuda=device.type == "cuda")
    del buffers, before_probe

    if cfg.get("backbone_ckpt") and not cfg.get("resume") and not init:
        info = net.load_backbone(
            cfg["backbone_ckpt"],
            trusted_legacy=cfg["trusted_legacy"],
            transfer_lamps=cfg.get("lamp_transfer", False),
        )
        print(
            f"  backbone: {info['loaded']}/{info['checkpoint_tensors']} tensors from {cfg['backbone_ckpt']}"
        )
    if (
        cfg.get("lamp_transfer")
        and not cfg.get("resume")
        and (init or not cfg.get("backbone_ckpt"))
    ):
        raise ValueError("lamp_transfer requires backbone_ckpt and no init_ckpt; start a new run")
    if init and not cfg.get("resume"):
        ck = read_checkpoint(init, trusted_legacy=cfg["trusted_legacy"])
        selected_key = (
            "ema_state" if ck.get("best_uses_ema", True) and "ema_state" in ck else "model_state"
        )
        state = ck.get(selected_key, ck.get("ema_state", ck))
        missing, unexpected = net.load_state_dict(normalize_state(state), strict=False)
        allowed_missing = ("sgm.", "ink.")
        if not (checkpoint_model_config or {}).get("use_lamps", False):
            allowed_missing += ("lamps.", "lampctc.")
        incompatible = [key for key in missing if not key.startswith(allowed_missing)]
        if incompatible or unexpected:
            raise ValueError(
                f"Incompatible initialization checkpoint: missing={incompatible}, unexpected={unexpected}"
            )
        print(
            f"  initialized from {init}"
            + (
                f" (missing {len(missing)}, unexpected {len(unexpected)})"
                if missing or unexpected
                else ""
            )
        )
        if not cfg.get("finetune"):
            print(
                "  initialization starts a new run with scratch warmups; "
                "use finetune=True when adapting trained recognition weights"
            )

    optimizer = build_optimizer(net, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    ema = ModelEMA(net, cfg.get("ema_decay", 0.999))
    eval_ema = bool(cfg.get("eval_ema", True))
    use_amp = cfg.get("amp", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler(
        "cuda", enabled=use_amp and amp_dtype(cfg, device) == torch.float16
    )

    best, wait, history = -1.0, 0, []
    best_epoch = None
    best_metrics = None
    best_path, last_path = run_dir / "best.pth", run_dir / "last.pth"
    start_epoch = 1
    if cfg.get("resume"):
        if not last_path.exists():
            raise FileNotFoundError(f"resume requested but {last_path} does not exist")
        ck = read_checkpoint(last_path, map_location=device, trusted_legacy=cfg["trusted_legacy"])
        net.load_state_dict(normalize_state(ck["model_state"]))
        ema.ema.load_state_dict(normalize_state(ck["ema_state"]))
        ema.updates = int(ck.get("ema_updates", 0))  # else the EMA restarts at decay 0.1
        optimizer.load_state_dict(ck["optimizer_state"])
        scheduler.load_state_dict(ck["scheduler_state"])
        if "scaler_state" in ck:
            scaler.load_state_dict(ck["scaler_state"])
        start_epoch = int(ck["epoch"]) + 1
        best, wait = float(ck.get("best", -1.0)), int(ck.get("wait", 0))
        best_metrics = ck.get("best_metrics")
        best_epoch = ck.get("best_epoch")
        if best_metrics is None and best_path.exists():
            # Old checkpoints only stored the aggregate score. Recover the
            # selection metrics from the actual best checkpoint when resuming.
            best_metrics = read_checkpoint(best_path, trusted_legacy=cfg["trusted_legacy"]).get(
                "metrics"
            )
        if cfg.get("resume_reset_patience"):
            wait = 0
        if "rng_state" in ck:
            restore_rng_state(ck["rng_state"], restore_cuda=device.type == "cuda")
        else:
            print(
                "  resume: legacy checkpoint has no RNG state; continuation is not bitwise reproducible"
            )
        history = list(ck.get("history", []))
        print(f"  resumed from epoch {start_epoch} (best {best:.4f}, patience {wait})")
        if wait >= cfg.get("patience", 12) and start_epoch - 1 >= int(cfg.get("min_epochs", 0)):
            start_epoch = cfg["epochs"] + 1

    fwd = net.forward_train
    if cfg.get("compile", True) and device.type == "cuda":
        try:
            import logging

            logging.getLogger("torch._inductor.utils").setLevel(logging.ERROR)
            fwd = torch.compile(net.forward_train, dynamic=False)
            print("  compile: on (first batch per MSR bin pays the compile cost)")
        except Exception as exc:
            print(f"  compile: unavailable ({type(exc).__name__}) - eager")

    params = count_parameters(net)
    hardware = describe_device(device)
    head = (
        "plain CTC"
        if not net.config.use_lamps
        else ("Lamp-CTC" if net.config.lamp_mode == "ctc" else "auxiliary lamps")
    )
    use_amp_note = hardware["amp"] if use_amp else "off (fp32)"
    memory_note = (
        f"{hardware['free_gib']} of {hardware['total_gib']} GiB free"
        if device.type == "cuda"
        else f"{hardware['threads']} threads"
    )
    print(
        f"\n  SVTRv3-{net.config.variant}  |  {head}  |  {params['train'] / 1e6:.1f}M params "
        f"({params['inference'] / 1e6:.1f}M at inference)  |  {len(cfg['views'])} views"
    )
    print(
        f"  device: {hardware['device']} ({hardware['name']}, {memory_note})  |  "
        f"mixed precision: {use_amp_note}"
    )
    print(f"  data:   {data_dir}  |  images {meta['counts']}")
    print(
        f"  recipe: epochs {cfg['epochs']}  batch {cfg['batch']}"
        + (f" x{cfg['accum_steps']}" if cfg["accum_steps"] > 1 else "")
        + f"  lr {cfg['lr']:.1e}  workers {cfg['workers']}"
        + ("  fine-tune" if cfg.get("finetune") else "")
    )
    print(f"  output: {run_dir}\n")
    hdr = (
        f"  {'Epoch':>8}  {'Loss':>7}  {'CTC':>7}  {'Align':>7}  {'SGM':>7}  {'Lamp':>7}  {'Ink':>7}"
        f"  {'Exact':>7}  {'Digits':>7}  {'CER':>7}  {'Blank':>6}  {'Gate':>5}  {'LR':>9}"
        f"  {'img/s':>6}  {'Time':>7}  {'P':>3}"
    )
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    run_started = time.time()

    for epoch in range(start_epoch, cfg["epochs"] + 1):
        train_loader.dataset.set_epoch(epoch)
        sampler = getattr(train_loader, "batch_sampler", None)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        floor = SVTRv3Net.gate_floor_at(epoch, cfg)
        net.set_gate_floor(floor)
        ema.ema.set_gate_floor(floor)
        lr = optimizer.param_groups[0]["lr"]
        epoch_started = time.time()
        tr = train_epoch(net, train_loader, optimizer, device, cfg, epoch, ema, scaler, fwd)
        scheduler.step()
        eval_net = ema.ema if eval_ema else net
        val = evaluate(eval_net, val_loader, device, cfg, desc=f"val   {epoch}/{cfg['epochs']}")
        history.append(
            dict(
                epoch=epoch,
                lr=lr,
                next_lr=optimizer.param_groups[0]["lr"],
                gate_mix=net.gate_mix,
                **{f"train_{k}": v for k, v in tr.items()},
                **{k: val[k] for k in ("loss", "exact", "digits", "char_acc", "cer", "blank_rate")},
            )
        )
        score = val["exact"] + 0.01 * val["char_acc"]
        rank = checkpoint_rank(val)
        mark = ""
        improved = (
            best_metrics is None or rank > checkpoint_rank(best_metrics) or not best_path.exists()
        )
        if improved:
            _save(
                best_path,
                eval_net,
                ema,
                cfg,
                epoch,
                val,
                data_dir=str(Path(data_dir).expanduser().resolve()),
            )
            best_metrics = dict(val)
            best_epoch = epoch
        if improved:
            best, wait, mark = score, 0, " *"
        else:
            wait += 1
        _save(
            last_path,
            net,
            ema,
            cfg,
            epoch,
            val,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            best=best,
            best_metrics=best_metrics,
            best_epoch=best_epoch,
            wait=wait,
            history=history,
            data_dir=str(Path(data_dir).expanduser().resolve()),
        )
        print(
            f"  {epoch:>4}/{cfg['epochs']:<3}  {tr['total']:>7.4f}  {tr['ctc']:>7.4f}  "
            f"{tr['align']:>7.4f}  {tr['sgm']:>7.4f}  {tr['lamp']:>7.4f}  {tr['ink']:>7.4f}  {val['exact']:>6.1%}  {val['digits']:>6.1%}  "
            f"{val['cer']:>7.4f}  {val['blank_rate']:>5.0%}  {net.gate_mix:>5.2f}  {lr:>9.2e}  "
            f"{tr['images_per_second']:>6.0f}  {format_duration(time.time() - epoch_started):>7}  "
            f"{wait:>3}{mark}"
        )
        write_json(run_dir / "history.json", history)
        if val["blank_rate"] == 1.0 and epoch % 5 == 0:
            print(
                "  warning: every validation prediction is blank; this model has not "
                "learned recognition. Check the training horizon, alignment warmup, "
                "and labels before using its exports.",
                flush=True,
            )
        emit(callbacks, Event("epoch_end", str(run_dir), epoch, history[-1]))
        if wait >= cfg.get("patience", 12) and epoch >= int(cfg.get("min_epochs", 0)):
            print(f"\n  early stop @ epoch {epoch}")
            break

    if test_loader is not None and best_path.exists():
        net.load_state_dict(read_checkpoint(best_path, map_location=device)["model_state"])
        test = evaluate(net, test_loader, device, cfg, desc="test")
        print(
            f"\n  test  |  exact {test['exact']:.1%}  digits {test['digits']:.1%}  "
            f"char {test['char_acc']:.1%}  cer {test['cer']:.4f}  (n={int(test['n'])})"
        )
        write_json(run_dir / "test.json", test)
    if best_metrics is not None:
        print(
            f"\n  done in {format_duration(time.time() - run_started)}  |  best epoch {best_epoch or '?'}  "
            f"exact {best_metrics['exact']:.1%}  cer {best_metrics['cer']:.4f}\n"
            f"  best: {best_path}\n  last: {last_path}"
        )
    return str(best_path)


class Trainer:
    """Own a validated recipe and run lifecycle; construct runtime state only in fit()."""

    def __init__(
        self, config: TrainingConfig | dict[str, Any], callbacks: tuple[Callback, ...] = ()
    ) -> None:
        values = config.to_dict() if isinstance(config, TrainingConfig) else config
        self._provided_keys = set(values)
        self.config = TrainingConfig.from_dict(values)
        self.callbacks = tuple(callbacks)
        self.run_dir: Path | None = None

    def fit(self, data: str, project: str = "runs", name: str = "exp") -> str:
        data = str(Path(data).expanduser().resolve())
        cfg = self.config.to_dict()
        if cfg["resume"]:
            controls = {key: cfg[key] for key in RESUME_OVERRIDES if key in self._provided_keys}
            _, data, restored = resume_recipe(Path(project) / name, controls, data)
            for key in (
                self._provided_keys - RESUME_OVERRIDES - {"resume", "init_ckpt", "backbone_ckpt"}
            ):
                if cfg[key] != restored[key]:
                    raise ValueError(f"Resume cannot change {key}; start a fine-tuning run instead")
            cfg = restored
        if cfg["finetune"] and not cfg["init_ckpt"] and not cfg["resume"]:
            raise ValueError("Fine-tuning requires init_ckpt; use SVTR(checkpoint).finetune(...)")
        run = RunDirectory.create(project, name, resume=cfg["resume"])
        self.run_dir = run.path
        with run.lease():
            return self._execute(run, cfg, data)

    def _execute(self, run: RunDirectory, cfg: dict[str, Any], data: str) -> str:
        run.snapshot(cfg, data)
        run.record("running")
        try:
            emit(self.callbacks, Event("run_start", str(run.path)))
            best = _fit(data, cfg, str(run.path.parent), run.path.name, self.callbacks)
            emit(self.callbacks, Event("run_end", str(run.path), metrics={"checkpoint": best}))
        except BaseException as error:
            run.record(
                "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                error=str(error),
            )
            # Preserve the original failure even if an error callback also fails.
            try:
                emit(
                    self.callbacks, Event("run_error", str(run.path), metrics={"error": str(error)})
                )
            except Exception:
                logging.getLogger(__name__).exception(
                    "run_error callback failed; preserving the original error"
                )
            raise
        run.record("completed", checkpoint=best)
        return best


def fit(data_dir: str, cfg: dict[str, Any], project: str = "runs", name: str = "exp") -> str:
    """Functional form of ``Trainer(cfg).fit(data_dir, project, name)``."""
    return Trainer(cfg).fit(data_dir, project, name)
