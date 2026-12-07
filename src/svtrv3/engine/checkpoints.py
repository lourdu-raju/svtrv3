"""Checkpoint serialization, compatibility checks, and inference stripping."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch

from ..decoding.codec import CTCCodec
from ..models.network import SVTRv3Config, SVTRv3Net
from ..utils.artifacts import atomic_path
from ..utils.security import file_sha256, normalize_state, read_checkpoint
from .optimization import ModelEMA
from .runtime import capture_rng_state


def file_md5(path: str) -> str:
    h = hashlib.md5(usedforsecurity=False)
    with Path(path).expanduser().open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _save(path: Path, net: SVTRv3Net, ema: ModelEMA, cfg, epoch, metrics, **extra) -> None:
    ckpt: dict[str, Any] = dict(
        schema_version=2 if net.config.use_lamps or net.config.use_ink else 1,
        model_name=net.config.model_name,
        variant=net.config.variant,
        model_config=net.config.to_dict(),
        model_state=net.state_dict(),
        ema_state=ema.ema.state_dict(),
        ema_updates=int(ema.updates),
        best_uses_ema=bool(cfg.get("eval_ema", True)),
        charset=CTCCodec.charset,
        epoch=epoch,
        metrics=metrics,
        val_acc=metrics.get("exact"),
        gate_mix=float(ema.ema.gate_mix if cfg.get("eval_ema", True) else net.gate_mix),
        config={**cfg, "trusted_legacy": False, "resume_reset_patience": False},
        rng_state=capture_rng_state(),
        runtime={"torch": str(torch.__version__)},
    )
    for k, v in extra.items():
        ckpt[f"{k}_state" if hasattr(v, "state_dict") else k] = (
            v.state_dict() if hasattr(v, "state_dict") else v
        )
    with atomic_path(path) as temporary:
        torch.save(ckpt, temporary)


def load_checkpoint(
    path: str,
    device: torch.device,
    prefer_ema: bool | None = None,
    train_heads: bool = False,
    *,
    trusted_legacy: bool = False,
    expected_sha256: str | None = None,
) -> tuple[SVTRv3Net, dict[str, Any]]:
    """Load a plain or reconstruction-enabled checkpoint, strictly.

    * geometry comes from the checkpoint and stays on ``net.msr_bins``;
    * optional heads are reconstructed from model_config and matched strictly;
    * refuses a state dict without ``gate.alpha_floor``;
    * ``train_heads=False`` (inference) drops training-only SGM and ink reconstruction weights.
    """
    ckpt = read_checkpoint(path, trusted_legacy=trusted_legacy, expected_sha256=expected_sha256)
    if not isinstance(ckpt, dict):
        raise ValueError(f"{path}: checkpoint must be a mapping")
    if ckpt.get("schema_version", 1) not in {1, 2}:
        raise ValueError(f"{path}: unsupported checkpoint schema version")
    mc = dict(ckpt.get("model_config") or {})
    use_ema = ckpt.get("best_uses_ema", True) if prefer_ema is None else prefer_ema
    key = "ema_state" if use_ema and "ema_state" in ckpt else "model_state"
    if key not in ckpt:
        key = "ema_state"
    if key not in ckpt or not isinstance(ckpt[key], dict):
        raise ValueError(f"{path}: checkpoint has no model_state or ema_state mapping")
    state = normalize_state(ckpt[key])
    if "gate.alpha_floor" not in state:
        raise ValueError(
            f"{path} has no gate.alpha_floor: the gate would run luma-only. Refusing to load."
        )
    if not mc.get("view_names"):
        raise ValueError(f"{path} does not record its view_names")
    mc.setdefault("views", len(mc["view_names"]))
    if not train_heads:
        state = {k: v for k, v in state.items() if not k.startswith(("sgm.", "ink."))}
    net = SVTRv3Net(SVTRv3Config.from_dict(mc), train_heads=train_heads)
    try:
        net.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise ValueError(f"Incompatible checkpoint tensors: {error}") from error
    net.eval().to(device)
    return net, ckpt


def export_inference_checkpoint(
    src: str, dst: str, *, trusted_legacy: bool = False
) -> dict[str, Any]:
    """EMA weights minus training-only SGM and ink heads, with provenance: what serving loads."""
    if Path(src).expanduser().resolve() == Path(dst).expanduser().resolve():
        raise ValueError("Export destination must differ from the source checkpoint")
    net, ck = load_checkpoint(
        src, torch.device("cpu"), prefer_ema=None, train_heads=False, trusted_legacy=trusted_legacy
    )
    out = dict(
        schema_version=2 if net.config.use_lamps or net.config.use_ink else 1,
        model_name=net.config.model_name,
        variant=net.config.variant,
        model_config=net.config.to_dict(),
        ema_state=net.inference_state_dict(),
        charset=CTCCodec.charset,
        epoch=ck.get("epoch"),
        metrics=ck.get("metrics"),
        gate_mix=net.gate_mix,
        source=dict(path=str(src), sha256=file_sha256(src)),
        inference_only=True,
        config={
            key: (ck.get("config") or {}).get(key)
            for key in ("split", "seed", "group_split")
            if key in (ck.get("config") or {})
        },
    )
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(dst, overwrite=False) as temporary:
        torch.save(out, temporary)
    return {
        "dst": dst,
        "md5": file_md5(dst),
        "sha256": file_sha256(dst),
        "params": sum(v.numel() for v in out["ema_state"].values()),
        "gate_mix": out["gate_mix"],
    }
