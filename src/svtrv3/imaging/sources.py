"""Shared discovery and RGB decoding for image sources."""

from __future__ import annotations

import os
import stat
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np

MAX_IMAGE_BYTES = 64 * 1024**2
MAX_IMAGE_PIXELS = 16_777_216

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


def image_files(source: str | Path) -> list[Path]:
    """Resolve a single image or recursively enumerate a directory in sorted order."""
    path = Path(source).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Image source not found: {path}")
    if path.is_file():
        return [path]
    found = sorted(
        p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not found:
        extensions = ", ".join(sorted(IMAGE_EXTENSIONS))
        raise ValueError(f"No images ({extensions}) found in {path}")
    return found


def read_rgb(path: str | Path) -> np.ndarray:
    """Decode an image as uint8 RGB, reporting unreadable input explicitly."""
    from PIL import Image

    from .transforms import require_rgb

    source = Path(path).expanduser()
    with source.open("rb") as handle:
        info = os.fstat(handle.fileno())
        if info.st_size == 0:
            raise ValueError(f"Image file is empty: {source}")
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_IMAGE_BYTES:
            raise ValueError(f"Image must be a regular file no larger than 64 MiB: {source}")
        data = handle.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise ValueError(f"Image grew beyond its 64 MiB budget: {source}")
    try:
        with Image.open(BytesIO(data)) as header:
            width, height = header.size
    except (OSError, SyntaxError, ValueError) as error:
        raise ValueError(f"Could not read image (corrupt or not an image): {source}") from error
    if min(width, height) < 1 or width * height > MAX_IMAGE_PIXELS:
        raise ValueError(f"Image exceeds the 16-megapixel crop budget: {source}")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {source}")
    return require_rgb(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), "read_rgb")
