"""Device selection, reproducibility, and mixed-precision policy."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch


def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


def resolve_device(device: str | None = None) -> torch.device:
    if device and device != "auto":
        d = torch.device(device)
        if d.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable; use device=cpu or device=auto")
        return d
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_dtype(cfg: dict[str, Any], device: torch.device | None = None) -> torch.dtype:
    if device is not None and device.type != "cuda":
        return torch.bfloat16
    if cfg.get("amp_dtype", "bf16") == "bf16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def capture_rng_state() -> dict[str, Any]:
    """Use only tensors and primitive metadata so restricted loading can restore it."""
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "numpy": {
            "algorithm": numpy_state[0],
            "keys": numpy_state[1].tolist(),
            "position": numpy_state[2],
            "has_gauss": numpy_state[3],
            "cached_gaussian": numpy_state[4],
        },
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }


def restore_rng_state(state: dict[str, Any], *, restore_cuda: bool = True) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    numpy_state = state["numpy"]
    np.random.set_state(
        (
            numpy_state["algorithm"],
            np.asarray(numpy_state["keys"], dtype=np.uint32),
            numpy_state["position"],
            numpy_state["has_gauss"],
            numpy_state["cached_gaussian"],
        )
    )
    if restore_cuda and state.get("cuda") and torch.cuda.is_available():
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA device count changed; exact RNG restoration is unavailable")
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])
