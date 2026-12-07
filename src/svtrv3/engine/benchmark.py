"""Reading-speed measurement on the current machine."""

from __future__ import annotations

import time
from typing import Any

import torch

from ..models.network import SVTRv3Net
from ..models.variants import count_parameters
from .progress import Progress
from .runtime import amp_dtype, describe_device, resolve_device


@torch.no_grad()
def benchmark_model(
    net: SVTRv3Net,
    device: str | None = None,
    *,
    batch: int = 1,
    runs: int = 20,
    amp: bool = True,
) -> dict[str, Any]:
    """Time the inference forward pass on every canvas with random views.

    Speed does not depend on the weights, so an untrained model gives the same
    numbers as a trained one.  Timings exclude image decoding and view building.
    """
    if batch < 1 or runs < 1:
        raise ValueError("batch and runs must be positive")
    dev = resolve_device(device)
    net = net.to(dev).eval()
    use_amp = bool(amp) and dev.type == "cuda"
    canvases = []
    steps = [(b, i) for b in net.msr_bins for i in range(runs + 3)]
    progress = Progress(steps, desc=f"benchmark {net.config.variant}", unit="batch")
    timings: dict[str, list[float]] = {str(b["name"]): [] for b in net.msr_bins}
    views: dict[str, torch.Tensor] = {}
    for info, i in progress:
        name = str(info["name"])
        if name not in views:
            views.clear()
            views[name] = torch.rand(
                batch,
                len(net.config.view_names),
                int(info["height"]),
                int(info["width"]),
                device=dev,
            )
        started = time.perf_counter()
        with torch.autocast(dev.type, dtype=amp_dtype({}, dev), enabled=use_amp):
            net.predict(views[name])
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        if i >= 3:  # the first passes pay for allocation and kernel selection
            timings[name].append(time.perf_counter() - started)
            progress.set(canvas=name, ms=timings[name][-1] * 1000 / batch)
    for info in net.msr_bins:
        values = sorted(timings[str(info["name"])])
        median = values[len(values) // 2]
        canvases.append(
            {
                "canvas": str(info["name"]),
                "size": f"{info['height']}x{info['width']}",
                "ms_per_image": median * 1000 / batch,
                "images_per_second": batch / median,
            }
        )
    return {
        "model": net.config.variant,
        "params": count_parameters(net),
        "device": describe_device(dev),
        "batch": batch,
        "mixed_precision": use_amp,
        "canvases": canvases,
        "images_per_second": sum(c["images_per_second"] for c in canvases) / len(canvases),
        "ms_per_image": sum(c["ms_per_image"] for c in canvases) / len(canvases),
    }
