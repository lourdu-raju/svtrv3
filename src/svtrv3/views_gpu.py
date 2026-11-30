"""Batched, accelerated views: seven on the GPU, two on a CPU thread pool.

The CPU reference (``views.py``) costs ~7 ms per crop and capped the reader at
~110 crops/s while the network does ~450/s.  This computes the same nine views
for a whole batch at once:

* **GPU** -- luma, CLAHE, specular-free, LAB a*, LAB b*, saturation, local
  contrast.  A port of the OpenCV/numpy arithmetic, not a re-design:

  - cv2's 8-bit gray, HSV-S and CIELAB a*/b* come from one lookup table indexed
    by ``R<<16 | G<<8 | B``, built *from cv2 itself* (64 MB, once per process).
    No closed formula is exact: the textbook fixed-point gray differs on 43,864
    of the 16.7M colours on cv2 5.0.
  - CLAHE (clip 3.0, 4x8 tiles) reproduces cv2 including the compiler's FMA
    contraction order -- bit-exact on 17.5M test pixels.
  - the local-contrast box blur uses BORDER_REFLECT_101 with fp64 sums, as
    ``cv2.blur`` does for float input; percentiles/medians use numpy's float32
    linear interpolation.

* **CPU thread pool** -- ink (17x17 median) and retinex (Gaussians up to 923
  taps), computed by the reference functions in ``views.py`` themselves, so
  they are exact by construction.  On the GPU these were the slow, inexact
  part (median 228 ms, fp64 Gaussian 200 ms per 128 crops, the Gaussian off by
  up to 4e-4, and CUDA's ``log`` differs from numpy's by ~7e-6); in a thread
  pool they take ~90 ms per 128 crops, overlapped with the GPU work.  OpenCV's
  own threading is switched off (``cv2.setNumThreads(0)``) because it fights
  the pool: 90 ms -> 35 ms for the filters alone.

Measured on 600 golden canvases: all nine views bit-exact against ``views.py``.
``tests/test_views.py`` enforces it.
"""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from . import views as cpu_views
from .views import VIEW_NAMES

_LUT_LOCK = threading.Lock()
_LUT: dict[str, torch.Tensor] = {}
CPU_VIEWS = ("ink", "retinex")


def color_lut_numpy() -> np.ndarray:
    """(2**24, 4) uint8 table: gray, HSV saturation, LAB a*, LAB b* -- from cv2."""
    import cv2

    i = np.arange(1 << 24, dtype=np.uint32)
    rgb = np.stack([(i >> 16) & 255, (i >> 8) & 255, i & 255], -1).astype(np.uint8)
    rgb = rgb.reshape(4096, 4096, 3)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).reshape(-1)
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1].reshape(-1)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3)
    return np.ascontiguousarray(np.stack([gray, sat, lab[:, 1], lab[:, 2]], -1))


def color_lut(device: torch.device) -> torch.Tensor:
    key = str(device)
    with _LUT_LOCK:
        if key not in _LUT:
            _LUT[key] = torch.from_numpy(color_lut_numpy()).to(device)
        return _LUT[key]


# ------------------------------------------------------------------ filters


@lru_cache(maxsize=64)
def _reflect101(n: int, pad: int) -> np.ndarray:
    """Source index for positions -pad .. n-1+pad under cv2.BORDER_REFLECT_101."""
    out = np.empty(n + 2 * pad, dtype=np.int64)
    for j, p in enumerate(range(-pad, n + pad)):
        if n == 1:
            out[j] = 0
            continue
        while not (0 <= p < n):
            p = -p if p < 0 else 2 * (n - 1) - p
        out[j] = p
    return out


def box_blur(x: torch.Tensor, k: int) -> torch.Tensor:
    """cv2.blur(x, (k, k)) for float32 (B, H, W): BORDER_REFLECT_101, fp64 sums."""
    r = k // 2
    _, h, w = x.shape
    ih = torch.as_tensor(_reflect101(h, r), device=x.device)
    iw = torch.as_tensor(_reflect101(w, r), device=x.device)
    xp = x.double().index_select(1, ih).index_select(2, iw)
    kt = torch.full((1, 1, k), 1.0 / k, dtype=torch.float64, device=x.device)
    b, hp, wp = xp.shape
    rows = F.conv1d(xp.reshape(b * hp, 1, wp), kt).reshape(b, hp, w)
    cols = F.conv1d(rows.transpose(1, 2).reshape(b * w, 1, hp), kt).reshape(b, w, h)
    return cols.transpose(1, 2).float()


def _div(x: torch.Tensor, d: float) -> torch.Tensor:
    """x / d with IEEE division.  ``x / python_float`` is computed by PyTorch as
    ``x * (1/d)``, which is not correctly rounded (measured: x/127.5 differs from
    numpy on 111 of 256 values; x/3 on 254 of 766).  A device-tensor divisor
    takes the true-division kernel."""
    return x / torch.tensor(d, dtype=x.dtype, device=x.device)


def _fma(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """float32 fused multiply-add (a*b exact in fp64, one rounding back to fp32)."""
    return (a.double() * b.double() + c.double()).float()


def clahe_u8(
    g: torch.Tensor, clip_limit: float = 3.0, tiles_x: int = 4, tiles_y: int = 8
) -> torch.Tensor:
    """cv2.createCLAHE(clip_limit, (tiles_x, tiles_y)).apply(g) for uint8 (B, H, W)."""
    b, h, w = g.shape
    if h % tiles_y or w % tiles_x:
        raise ValueError(f"canvas {h}x{w} not divisible into {tiles_y}x{tiles_x} CLAHE tiles")
    th, tw = h // tiles_y, w // tiles_x
    total = th * tw
    dev = g.device
    tiles = (
        g.view(b, tiles_y, th, tiles_x, tw)
        .permute(0, 1, 3, 2, 4)
        .reshape(b * tiles_y * tiles_x, total)
    )
    hist = torch.zeros(tiles.shape[0], 256, dtype=torch.int64, device=dev)
    hist.scatter_add_(1, tiles.long(), torch.ones_like(tiles, dtype=torch.int64))
    # clip, redistribute the excess evenly, then the residual at a fixed stride
    clip = max(int(clip_limit * total / 256), 1)
    clipped = (hist - clip).clamp(min=0).sum(1, keepdim=True)
    hist = hist.clamp(max=clip)
    batch = clipped // 256
    residual = clipped - batch * 256
    hist = hist + batch
    i = torch.arange(256, device=dev).view(1, 256)
    step = torch.where(
        residual > 0, torch.clamp(256 // residual.clamp(min=1), min=1), torch.ones_like(residual)
    )
    hist = hist + ((i % step == 0) & (i // step < residual) & (residual > 0)).long()
    scale = torch.tensor(255.0, dtype=torch.float32) / torch.tensor(
        float(total), dtype=torch.float32
    )
    lut = torch.round(hist.cumsum(1).float() * scale.to(dev)).clamp(0, 255)  # half-to-even
    lut = lut.view(b, tiles_y * tiles_x * 256)

    def axis(n: int, t: int, nt: int):
        # txf = x * (1.0f/tw) - 0.5f, contracted to one FMA by cv2's compiler.
        inv = torch.tensor(1.0, dtype=torch.float32) / torch.tensor(float(t), dtype=torch.float32)
        f = _fma(torch.arange(n, dtype=torch.float32), inv.expand(n), torch.full((n,), -0.5))
        i1 = torch.floor(f)
        a = f - i1
        i1 = i1.long()
        return (
            i1.clamp(min=0).to(dev),
            (i1 + 1).clamp(max=nt - 1).to(dev),
            a.to(dev),
            (torch.tensor(1.0) - a).to(dev),
        )

    y1, y2, ya, ya1 = axis(h, th, tiles_y)
    x1, x2, xa, xa1 = axis(w, tw, tiles_x)
    v = g.long().view(b, -1)

    def gather(ty, tx):
        idx = ((ty.view(h, 1) * tiles_x + tx.view(1, w)) * 256).view(1, -1) + v
        return lut.gather(1, idx).view(b, h, w)

    l11, l12, l21, l22 = gather(y1, x1), gather(y1, x2), gather(y2, x1), gather(y2, x2)
    xa_, xa1_, ya_, ya1_ = xa.view(1, 1, w), xa1.view(1, 1, w), ya.view(1, h, 1), ya1.view(1, h, 1)
    # (l11*xa1 + l12*xa)*ya1 + (l21*xa1 + l22*xa)*ya in cv2's FMA contraction order.
    res = _fma(_fma(l11, xa1_, l12 * xa_), ya1_, _fma(l21, xa1_, l22 * xa_) * ya_)
    return torch.round(res).clamp(0, 255).to(torch.uint8)


# ---------------------------------------------------------------- statistics


def quantile(sorted_rows: torch.Tensor, q: float) -> torch.Tensor:
    """np.percentile(row, 100*q) for each row of a row-sorted (B, N) float32 tensor."""
    n = sorted_rows.shape[1]
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    t = torch.tensor(pos - lo, dtype=torch.float32, device=sorted_rows.device)
    a, b = sorted_rows[:, lo], sorted_rows[:, hi]
    d = b - a
    return torch.where(t >= 0.5, b - d * (1 - t), a + d * t)


def median(sorted_rows: torch.Tensor) -> torch.Tensor:
    """np.median for each row of a row-sorted (B, N) float32 tensor."""
    n = sorted_rows.shape[1]
    if n % 2:
        return sorted_rows[:, n // 2]
    return (sorted_rows[:, n // 2 - 1] + sorted_rows[:, n // 2]) / 2


def _sorted(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.shape[0], -1).sort(dim=1).values


def _robust_unit(x: torch.Tensor, floor: float) -> torch.Tensor:
    s = _sorted(x)
    b = x.shape[0]
    lo, hi = quantile(s, 0.01), quantile(s, 0.99)
    spread = torch.clamp(hi - lo, min=floor).view(b, 1, 1)
    return torch.clamp((x - lo.view(b, 1, 1)) / spread, 0.0, 1.0) * 2.0 - 1.0


def _chroma(c: torch.Tensor) -> torch.Tensor:
    """lab_a / lab_b: centre on the median, divide by half the 1-99 spread (floor 2)."""
    s = _sorted(c)
    b = c.shape[0]
    spread = torch.clamp(quantile(s, 0.99) - quantile(s, 0.01), min=2.0)
    return torch.clamp((c - median(s).view(b, 1, 1)) / (spread * 0.5).view(b, 1, 1), -1.0, 1.0)


# ---------------------------------------------------------------- the module


class GPUViews:
    """List of same-size uint8 RGB canvases -> (B, V, H, W) float32 views on ``device``."""

    def __init__(
        self,
        view_names: Sequence[str] = VIEW_NAMES,
        device: torch.device | None = None,
        threads: int | None = None,
    ) -> None:
        unknown = [n for n in view_names if n not in VIEW_NAMES]
        if unknown:
            raise ValueError(f"unknown views {unknown}")
        self.view_names: list[str] = list(view_names)
        self.device = device or torch.device("cuda")
        self._cpu = [n for n in self.view_names if n in CPU_VIEWS]
        self._pool = ThreadPoolExecutor(threads or os.cpu_count() or 4) if self._cpu else None
        if self._cpu:
            import cv2

            cv2.setNumThreads(0)  # the pool is the parallelism; nested cv2 threads fight it
        color_lut(self.device)

    def close(self) -> None:
        """Release CPU workers after the final view-building request."""
        if self._pool is not None:
            self._pool.shutdown(wait=True)

    def _cpu_planes(self, canvas: np.ndarray) -> dict[str, np.ndarray]:
        """ink / retinex by the reference functions themselves (exact by construction)."""
        return {n: cpu_views._BUILDERS[n](canvas) for n in self._cpu}

    @torch.no_grad()
    def __call__(self, canvases: Sequence[np.ndarray]) -> torch.Tensor:
        if not canvases:
            raise ValueError("no canvases")
        futures = [self._pool.submit(self._cpu_planes, c) for c in canvases] if self._pool else []
        rgb = torch.from_numpy(np.stack(canvases)).to(self.device, non_blocking=True)
        if rgb.dtype != torch.uint8 or rgb.dim() != 4 or rgb.shape[-1] != 3:
            raise ValueError(f"expected uint8 RGB canvases, got {tuple(rgb.shape)} {rgb.dtype}")
        b, h, w, _ = rgb.shape
        r, g, bl = rgb[..., 0].int(), rgb[..., 1].int(), rgb[..., 2].int()
        lut = color_lut(self.device)[((r << 16) | (g << 8) | bl).long()]  # (B,H,W,4)
        gray_u8 = lut[..., 0]
        gray_f = gray_u8.float()
        planes: dict[str, torch.Tensor] = {}
        for name in self.view_names:
            if name in CPU_VIEWS:
                continue
            if name == "luma":
                planes[name] = _div(gray_f, 127.5) - 1.0
            elif name == "clahe":
                planes[name] = _div(clahe_u8(gray_u8).float(), 127.5) - 1.0
            elif name == "specular_free":
                f = rgb.float()
                diffuse = f - f.min(dim=3, keepdim=True).values
                gg = _div(diffuse[..., 0] + diffuse[..., 1] + diffuse[..., 2], 3.0)
                hi = torch.clamp(quantile(_sorted(gg), 0.99), min=8.0).view(b, 1, 1)
                planes[name] = torch.clamp(gg / hi, 0.0, 1.0) * 2.0 - 1.0
            elif name == "lab_a":
                planes[name] = _chroma(lut[..., 2].float())
            elif name == "lab_b":
                planes[name] = _chroma(lut[..., 3].float())
            elif name == "saturation":
                planes[name] = _robust_unit(lut[..., 1].float(), 10.0)
            elif name == "local_contrast":
                k = max(3, (min(h, w) // 4) | 1)
                mu = box_blur(gray_f, k)
                var = torch.clamp(box_blur(gray_f * gray_f, k) - mu * mu, min=0.0)
                planes[name] = torch.clamp((gray_f - mu) / (torch.sqrt(var) + 6.0), -1.0, 1.0)
        if futures:
            done = [f.result() for f in futures]
            for n in self._cpu:
                planes[n] = torch.from_numpy(np.stack([d[n] for d in done])).to(self.device)
        return torch.stack([planes[n] for n in self.view_names], 1).contiguous()
