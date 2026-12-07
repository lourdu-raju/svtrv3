"""Image header dimensions and content-to-timestep geometry."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _jpeg_size(path: Path) -> tuple[int, int] | None:
    """(h, w) from the JPEG SOF header, without decoding pixels."""
    try:
        with open(path, "rb") as f:
            if f.read(2) != b"\xff\xd8":
                return None
            while True:
                b = f.read(1)
                if not b:
                    return None
                if b != b"\xff":
                    continue
                op = f.read(1)
                if op in (
                    b"\xc0",
                    b"\xc1",
                    b"\xc2",
                    b"\xc3",
                    b"\xc5",
                    b"\xc6",
                    b"\xc7",
                    b"\xc9",
                    b"\xca",
                    b"\xcb",
                    b"\xcd",
                    b"\xce",
                    b"\xcf",
                ):
                    f.read(3)
                    h = int.from_bytes(f.read(2), "big")
                    w = int.from_bytes(f.read(2), "big")
                    return h, w
                length = f.read(2)
                if len(length) != 2 or int.from_bytes(length, "big") < 2:
                    return None
                f.seek(int.from_bytes(length, "big") - 2, 1)
    except Exception:
        return None


def image_size(path: Path) -> tuple[int, int] | None:
    """(h, w) from the file header -- JPEG SOF, else Pillow's lazy open -- without decoding."""
    if path.stat().st_size > 64 * 1024**2:
        raise ValueError(f"Image exceeds the 64 MiB budget: {path}")
    size = _jpeg_size(path)
    if size is not None:
        return size
    try:
        from PIL import Image

        with Image.open(path) as im:
            w, h = im.size
        return h, w
    except Exception:
        return None


def content_span(src_h: int, src_w: int, bin_info: dict[str, Any]) -> tuple[int, int]:
    """Timestep range ``[lo, hi)`` that ``fit_pad`` fills with real pixels.

    Mirrors ``fit_pad``'s arithmetic exactly; if that changes, this must too.
    """
    bin_h, bin_w = int(bin_info["height"]), int(bin_info["width"])
    timesteps = int(bin_info["timesteps"])
    stride = bin_w / max(timesteps, 1)
    s = min(bin_h / max(src_h, 1), bin_w / max(src_w, 1))
    nw = max(1, round(src_w * s))
    left = (bin_w - nw) // 2
    lo = int(left // stride)
    hi = int(-(-(left + nw) // stride))
    return max(0, min(lo, timesteps - 1)), max(lo + 1, min(hi, timesteps))
