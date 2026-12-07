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
    """``auto`` picks CUDA when present, otherwise CPU; explicit requests are verified."""
    if device and device != "auto":
        d = torch.device(device)
        if d.type not in {"cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, cuda, or cuda:N")
        if d.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable; use device=cpu or device=auto")
        if d.type == "cuda" and d.index is not None and d.index >= torch.cuda.device_count():
            raise ValueError(
                f"{device} was requested but only {torch.cuda.device_count()} CUDA device(s) exist"
            )
        return d
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe_device(device: torch.device) -> dict[str, Any]:
    """Name, memory and precision of the device a run will use."""
    if device.type != "cuda":
        import os

        return {
            "device": "cpu",
            "name": "CPU",
            "threads": torch.get_num_threads(),
            "cores": os.cpu_count(),
            "amp": "off (fp32)",
        }
    index = device.index if device.index is not None else torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(index)
    return {
        "device": f"cuda:{index}",
        "name": torch.cuda.get_device_name(index),
        "free_gib": round(free / 2**30, 1),
        "total_gib": round(total / 2**30, 1),
        "amp": "bf16" if torch.cuda.is_bf16_supported() else "fp16",
    }


def gpu_memory_gib(device: torch.device) -> float | None:
    """Peak memory this process has allocated on ``device``; ``None`` on CPU."""
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device) / 2**30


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
