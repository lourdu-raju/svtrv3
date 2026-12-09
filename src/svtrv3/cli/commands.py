"""Command implementations.  Each returns a process exit status."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

from .. import __author__, __version__
from ..utils.artifacts import json_value


def _emit_json(value: Any) -> None:
    print(json.dumps(json_value(value), indent=2, default=str, allow_nan=False))


def _table(rows: list[list[str]], header: list[str]) -> str:
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]

    def line(cells: list[str]) -> str:
        return (
            "  " + "  ".join(str(c).ljust(w) for c, w in zip(cells, widths, strict=True)).rstrip()
        )

    return "\n".join([line(header), "  " + "  ".join("-" * w for w in widths), *map(line, rows)])


def _weights(args: argparse.Namespace) -> str | None:
    """The checkpoint named by ``--ckpt``, or best.pth of the run named by ``--run``."""
    if getattr(args, "run", None):
        from ..engine.runs import find_run

        return str(find_run(args.run, args.project, needs="best.pth") / "best.pth")
    return args.ckpt


def _recipe_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """Recipe values given on the command line; ``--set`` is parsed as YAML scalars."""
    import yaml

    values: dict[str, Any] = {}
    for item in args.overrides:
        key, separator, text = item.partition("=")
        if not separator or not key.strip():
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        values[key.strip().replace("-", "_")] = yaml.safe_load(text)
    if values.get("trusted_legacy"):
        raise ValueError("Use --trusted-legacy; trust cannot be set as a recipe value")
    for key in (
        "model",
        "epochs",
        "batch",
        "accum_steps",
        "lr",
        "workers",
        "seed",
        "patience",
        "min_epochs",
        "balance",
        "amp",
        "compile",
        "device",
        "init_ckpt",
        "backbone_ckpt",
    ):
        value = getattr(args, key, None)
        if value is not None:
            values[key] = value
    if getattr(args, "splits", None):
        values["split_source_dir"] = args.splits
    if getattr(args, "allow_busy_gpu", False):
        values["allow_busy_gpu"] = True
    if args.trusted_legacy:
        values["trusted_legacy"] = True
    return values


def train(args: argparse.Namespace) -> int:
    from ..api import SVTR

    model, overrides = SVTR(), _recipe_overrides(args)
    if args.dry_run:
        from ..engine.runs import training_plan
        from .manage import print_plan

        recipe = model.recipe(args.config, **overrides)
        print_plan("train", training_plan(args.data, recipe, args.project, args.name))
        return 0
    model.train(args.data, args.config, args.project, args.name, **overrides)
    return 0


def finetune(args: argparse.Namespace) -> int:
    from ..api import SVTR

    model = SVTR(_weights(args), trusted_legacy=args.trusted_legacy)
    overrides = _recipe_overrides(args)
    if args.dry_run:
        from ..engine.runs import training_plan
        from .manage import print_plan

        recipe = model.recipe(args.config, finetune=True, **overrides)
        print_plan("finetune", training_plan(args.data, recipe, args.project, args.name))
        return 0
    model.finetune(args.data, args.config, args.project, args.name, **overrides)
    return 0


def resume(args: argparse.Namespace) -> int:
    from ..api import SVTR
    from ..engine.runs import find_run

    overrides: dict[str, Any] = {
        key: getattr(args, key)
        for key in ("epochs", "workers", "device")
        if getattr(args, key, None) is not None
    }
    overrides.update(trusted_legacy=args.trusted_legacy, resume_reset_patience=args.reset_patience)
    if args.allow_busy_gpu:
        overrides["allow_busy_gpu"] = True
    # A checkpoint file goes through unchanged so a best.pth is refused, not resumed.
    run = (
        args.run
        if Path(args.run).expanduser().is_file()
        else find_run(args.run, args.project, needs="last.pth")
    )
    if args.dry_run:
        from .manage import print_resume_plan

        return print_resume_plan(run, overrides, args.data)
    SVTR().resume(run, data=args.data, **overrides)
    return 0


def _confidence_section(report: dict[str, Any]) -> str:
    """Review thresholds measured on this split: confidence itself is uncalibrated."""
    rows = [
        [
            f"{row['target']:.0%}",
            "not reachable" if row["threshold"] is None else f"{row['threshold']:.3f}",
            "-" if row["accepted"] is None else f"{row['accepted']:.1%}",
        ]
        for row in report["thresholds"]
    ]
    lines = [
        f"\n  confidence  (expected calibration error {report['ece']:.3f})\n",
        _table(rows, ["target accuracy", "accept if confidence >=", "readings accepted"]),
    ]
    heads = report.get("heads_agree")
    if heads:

        def exact(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.2%}"

        lines.append(
            f"\n  both heads agree on {heads['rate']:.1%} of readings: exact "
            f"{exact(heads['exact_when_agree'])} when they agree, "
            f"{exact(heads['exact_when_disagree'])} when they differ"
        )
    return "\n".join(lines)


def val(args: argparse.Namespace) -> int:
    from ..api import SVTR
    from ..utils.artifacts import write_json

    ckpt, data = _weights(args), args.data
    if data is None:
        if not args.run:
            raise ValueError("--data is required with --ckpt")
        from ..engine.runs import run_summary

        data = run_summary(Path(ckpt).parent)["data"]
        if data is None:
            raise ValueError("This run does not record its dataset; pass --data")
    metrics = SVTR(ckpt, trusted_legacy=args.trusted_legacy).val(
        data,
        split=args.split,
        batch=args.batch,
        workers=args.workers,
        device=getattr(args, "device", None),
    )
    if args.out:
        write_json(args.out, metrics)
    if args.json:
        _emit_json(metrics)
        return 0
    print(f"\n  {ckpt}\n  {args.split} split of {data}  ({int(metrics['n']):,} images)\n")
    rows = [
        ["exact match", f"{metrics['exact']:.2%}", "whole reading correct, decimal included"],
        ["digits only", f"{metrics['digits']:.2%}", "correct after removing the decimal point"],
        ["character accuracy", f"{metrics['char_acc']:.2%}", "1 - edit distance / characters"],
        ["character error rate", f"{metrics['cer']:.4f}", ""],
        ["blank readings", f"{metrics['blank_rate']:.2%}", "model returned nothing"],
        ["character-head exact", f"{metrics['exact_plain']:.2%}", "plain CTC head, for comparison"],
        ["validation loss", f"{metrics['loss']:.4f}", ""],
    ]
    print(_table(rows, ["metric", "value", "meaning"]))
    print(_confidence_section(metrics["confidence"]))
    if args.out:
        print(f"\n  metrics: {args.out}")
    return 0


def predict(args: argparse.Namespace) -> int:
    from ..api import SVTR
    from ..engine.progress import Progress
    from ..imaging.sources import image_files
    from ..utils.artifacts import atomic_path

    root = Path(args.src).expanduser()
    total = len(image_files(root))
    started, count, blank, confidence = time.perf_counter(), 0, 0, 0.0
    unreadable: list[str] = []
    too_small = 0
    with (
        SVTR(_weights(args), trusted_legacy=args.trusted_legacy) as model,
        atomic_path(args.out) as temporary,
        temporary.open("w", newline="", encoding="utf-8") as handle,
        Progress(desc="predict", total=total, unit="img") as progress,
    ):
        writer = csv.writer(handle)
        if args.format == "csv":
            writer.writerow(["filename", "pred", "conf", "bin", "agreement"])
        for result in model.stream(
            args.src,
            device=getattr(args, "device", None),
            views=args.views,
            amp=not args.fp32,
            batch=args.batch,
            canvases=args.canvases,
            dot_bias=args.dot_bias,
            expected_sha256=args.expected_sha256,
            repair_margin=args.repair_margin,
            on_error="raise" if args.strict else "skip",
        ):
            if args.format == "jsonl":
                handle.write(json.dumps(result, allow_nan=False) + "\n")
            else:
                path = Path(result["path"])
                name = path.name if root.is_file() else str(path.relative_to(root))
                if "error" in result:
                    writer.writerow([name, "", "", "unreadable", ""])
                elif "warning" in result:
                    writer.writerow([name, "", "", "too_small", ""])
                else:
                    writer.writerow(
                        [
                            name,
                            result["text"],
                            f"{result['confidence']:.6f}",
                            result["bin"],
                            f"{result['agreement']:.3f}",
                        ]
                    )
            progress.advance()
            if "error" in result:
                unreadable.append(result["error"])
                continue
            if "warning" in result:
                # Never shown to the model, so it is neither a reading nor a blank.
                too_small += 1
                continue
            count += 1
            blank += not result["text"]
            confidence += float(result["confidence"])
            if count % 32 == 0 or count + len(unreadable) + too_small == total:
                progress.set(
                    conf=confidence / count,
                    blank=blank,
                    unreadable=len(unreadable) or None,
                    too_small=too_small or None,
                    last=result["text"] or "-",
                )
    elapsed = max(time.perf_counter() - started, 1e-9)
    print(
        f"  {count:,} crops in {elapsed:.1f}s ({count / elapsed:.1f}/s)  |  "
        f"mean confidence {confidence / max(count, 1):.3f}  |  blank {blank:,}"
        + (f"  |  unreadable {len(unreadable):,}" if unreadable else "")
        + (f"  |  too small {too_small:,}" if too_small else "")
        + f"\n  -> {args.out}"
    )
    if unreadable:
        print(
            f"  warning: {len(unreadable):,} file(s) could not be read; each has an "
            '"error" entry in the output. First ones:',
            file=sys.stderr,
        )
        for message in unreadable[:5]:
            print(f"    {message}", file=sys.stderr)
    # Nothing readable at all is a failed job, not a quiet success.
    return 0 if count else 1


def export(args: argparse.Namespace) -> int:
    from ..api import SVTR

    options: dict[str, Any] = {}
    if args.format == "onnx":
        options = {
            "opset": args.opset,
            "tol": args.tol,
            "device": getattr(args, "device", "cpu"),
            "parity_dir": args.parity_dir,
            "parity_n": args.parity_n,
        }
    result = SVTR(_weights(args), trusted_legacy=args.trusted_legacy).export(
        args.out, format=args.format, **options
    )
    _emit_json(result)
    return 0


def info(args: argparse.Namespace) -> int:
    import torch

    from ..engine.checkpoints import load_checkpoint
    from ..models.variants import build_model, count_parameters

    args.ckpt = _weights(args)
    if args.ckpt:
        net, saved = load_checkpoint(
            args.ckpt, torch.device("cpu"), train_heads=False, trusted_legacy=args.trusted_legacy
        )
    else:
        net, saved = build_model(args.model or "base", train_heads=False), {}
    config = net.config
    head = (
        "plain CTC"
        if not config.use_lamps
        else ("Lamp-CTC" if config.lamp_mode == "ctc" else "auxiliary lamps")
    )
    details = {
        "version": __version__,
        "checkpoint": args.ckpt,
        "model": config.variant,
        "head": head,
        "inference_params": count_parameters(net)["inference"],
        "epoch": saved.get("epoch"),
        "metrics": saved.get("metrics"),
        "inference_only": bool(saved.get("inference_only", False)) if saved else None,
        "gate_mix": net.gate_mix,
        "model_config": config.to_dict(),
    }
    if args.json:
        _emit_json(details)
        return 0
    metrics = saved.get("metrics") or {}
    rows = [
        ["model", f"SVTRv3-{config.variant}"],
        ["widths / depths", f"{tuple(config.dims)} / {tuple(config.depths)}"],
        ["reading head", head],
        ["inference parameters", f"{details['inference_params']:,}"],
        ["views", ", ".join(config.view_names)],
        ["canvases", ", ".join(f"{b['name']} {b['height']}x{b['width']}" for b in net.msr_bins)],
        ["view-gate mix", f"{net.gate_mix:.3f}"],
    ]
    if args.ckpt:
        rows += [
            ["checkpoint", args.ckpt],
            ["kind", "inference only" if details["inference_only"] else "training (resumable run)"],
            ["epoch", str(saved.get("epoch"))],
            [
                "validation exact",
                f"{metrics['exact']:.2%}" if "exact" in metrics else "not recorded",
            ],
        ]
    print(_table(rows, ["field", "value"]))
    return 0


def models(args: argparse.Namespace) -> int:
    from ..models.variants import VARIANTS

    if args.json:
        _emit_json({name: vars(variant) for name, variant in VARIANTS.items()})
        return 0
    rows = [
        [
            v.name,
            "-".join(map(str, v.dims)),
            "-".join(map(str, v.depths)),
            f"{v.train_params / 1e6:.1f}M",
            f"{v.inference_params / 1e6:.1f}M",
            v.summary,
        ]
        for v in VARIANTS.values()
    ]
    print(_table(rows, ["model", "widths", "depths", "train", "inference", "intended use"]))
    print("\n  Select one with --model NAME, model: NAME in a recipe, or SVTR().train(model=NAME).")
    return 0


def check(args: argparse.Namespace) -> int:
    from ..engine import doctor

    device = getattr(args, "device", None)
    report: dict[str, Any] = {"environment": doctor.check_environment(device)}
    report["self_test"] = doctor.self_test(args.model, device)
    if args.data:
        report["dataset"] = doctor.check_dataset(args.data, deep=args.deep)
    if args.ckpt:
        report["checkpoint"] = doctor.check_checkpoint(
            args.ckpt, device, trusted_legacy=args.trusted_legacy
        )
    ok = all(section.get("ok", True) for section in report.values())
    if args.json:
        _emit_json({**report, "ok": ok})
        return 0 if ok else 1

    def mark(flag: bool) -> str:
        return "ok  " if flag else "FAIL"

    env, test = report["environment"], report["self_test"]
    selected = env["selected"]
    print(f"\n  svtrv3 {__version__}  |  research and development by {__author__}\n")
    print(f"  [ok  ] python {env['python']} on {env['platform']}")
    packages = "  ".join(f"{k} {v or 'MISSING'}" for k, v in env["packages"].items())
    print(f"  [{mark(all(env['packages'].values()))}] {packages}")
    print(
        f"  [{'ok  ' if env['onnx_export'] else 'info'}] ONNX export "
        + ("available" if env["onnx_export"] else 'not installed (pip install "svtrv3[export]")')
    )
    extra = (
        f"{selected['free_gib']} of {selected['total_gib']} GiB free, {selected['amp']}"
        if selected["device"] != "cpu"
        else f"{selected['threads']} threads, fp32"
    )
    print(f"  [ok  ] device {selected['device']}: {selected['name']} ({extra})")
    print(
        f"  [{mark(test['ok'])}] self-test SVTRv3-{test['model']}: one training step and one "
        f"inference pass in {test['seconds']:.1f}s"
    )
    if args.data:
        data = report["dataset"]
        print(
            f"  [{mark(data['ok'])}] dataset {data['path']}: {data['usable']:,} usable of "
            f"{data['label_rows']:,} rows, {data['meters']:,} meters, "
            f"{data['with_decimal']:,} with a decimal point"
        )
        counts = "  ".join(f"{k}:{v:,}" for k, v in data["digit_counts"].items())
        print(f"         digits per reading  {counts}")
        for error in data["errors"]:
            print(f"         error: {error}")
        for warning in data["warnings"]:
            print(f"         warning: {warning}")
    if args.ckpt:
        saved = report["checkpoint"]
        exact = f"{saved['exact']:.2%}" if saved["exact"] is not None else "not recorded"
        print(
            f"  [{mark(saved['ok'])}] checkpoint {saved['path']}: SVTRv3-{saved['model']}, "
            f"{saved['head']}, epoch {saved['epoch']}, validation exact {exact}"
        )
    print(f"\n  {'All checks passed.' if ok else 'Problems found; see FAIL lines above.'}")
    return 0 if ok else 1


def benchmark(args: argparse.Namespace) -> int:
    import torch

    from ..config import MODEL_NAMES
    from ..engine.benchmark import benchmark_model
    from ..engine.checkpoints import load_checkpoint
    from ..models.variants import build_model

    device = getattr(args, "device", None)
    if args.ckpt:
        nets = [
            load_checkpoint(args.ckpt, torch.device("cpu"), trusted_legacy=args.trusted_legacy)[0]
        ]
    else:
        names = MODEL_NAMES if args.model == "all" else (args.model,)
        nets = [build_model(name, train_heads=False) for name in names]
    results = [
        benchmark_model(net, device, batch=args.batch, runs=args.runs, amp=not args.fp32)
        for net in nets
    ]
    if args.json:
        _emit_json(results)
        return 0
    hardware = results[0]["device"]
    print(
        f"\n  device {hardware['device']} ({hardware['name']})  |  batch {args.batch}  |  "
        f"mixed precision {'on' if results[0]['mixed_precision'] else 'off'}  |  "
        "model forward pass only\n"
    )
    names = [c["canvas"] for c in results[0]["canvases"]]
    rows = [
        [
            r["model"],
            f"{r['params']['inference'] / 1e6:.1f}M",
            *[f"{c['ms_per_image']:.2f}" for c in r["canvases"]],
            f"{r['images_per_second']:.0f}",
        ]
        for r in results
    ]
    print(_table(rows, ["model", "params", *[f"{n} ms/img" for n in names], "img/s"]))
    return 0
