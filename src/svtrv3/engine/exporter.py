"""Export workflow shared by the Python facade and command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .checkpoints import export_inference_checkpoint


def export_model(
    checkpoint: str,
    output: str | Path,
    format: str = "checkpoint",
    *,
    parity_dir: str | Path | None = None,
    parity_n: int = 64,
    trusted_legacy: bool = False,
    **options: Any,
) -> dict[str, Any]:
    if format == "checkpoint":
        if options or parity_dir is not None:
            raise ValueError("Parity and ONNX options only apply to format=onnx")
        return export_inference_checkpoint(checkpoint, str(output), trusted_legacy=trusted_legacy)
    if format != "onnx":
        raise ValueError("format must be checkpoint or onnx")
    from .onnx_export import export_onnx

    if parity_dir is not None:
        if "parity_views" in options:
            raise ValueError("Choose parity_dir or parity_views")
        if parity_n < 1:
            raise ValueError("parity_n must be positive")
        options["parity_views"] = _parity_views(
            checkpoint, parity_dir, parity_n, trusted_legacy=trusted_legacy
        )
    return export_onnx(checkpoint, str(output), trusted_legacy=trusted_legacy, **options)


def _parity_views(
    checkpoint: str, directory: str | Path, limit: int, *, trusted_legacy: bool = False
) -> dict:
    import numpy as np
    import torch

    from ..config import select_msr_bin
    from ..imaging.sources import image_files, read_rgb
    from ..imaging.transforms import fit_pad
    from ..imaging.views import build_views
    from .checkpoints import load_checkpoint

    net, _ = load_checkpoint(checkpoint, torch.device("cpu"), trusted_legacy=trusted_legacy)
    buckets = {str(b["name"]): [] for b in net.msr_bins}
    for path in image_files(directory):
        image = read_rgb(path)
        info = select_msr_bin(*image.shape[:2], bins=net.msr_bins)
        bucket = buckets[str(info["name"])]
        if len(bucket) < limit:
            canvas = fit_pad(
                image, int(info["height"]), int(info["width"]), pad_mode=net.config.pad_mode
            )
            bucket.append(build_views(canvas, net.config.view_names))
        if all(len(bucket) == limit for bucket in buckets.values()):
            break
    missing = [name for name, images in buckets.items() if not images]
    if missing:
        raise ValueError(
            f"parity_dir must provide at least one image per canvas; missing {missing}"
        )
    return {name: np.stack(images) for name, images in buckets.items()}
