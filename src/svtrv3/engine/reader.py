"""Inference: RGB register crops -> readings.

    reader = NineViewReader("runs/meter/best.pth", device="cuda")
    out = reader.read([rgb_crop, ...])     # [{"text", "confidence", ...}, ...]

* Geometry comes from the checkpoint and stays on this reader -- loading a
  second model in the same process cannot change it.
* ``views="gpu"`` computes the views batched (``views_gpu.py``: seven on the GPU,
  ink and retinex in a CPU thread pool); ``views="cpu"`` is the per-crop numpy
  reference (``views.py``).  Both give the same readings.
* Crops are grouped by MSR canvas and batched.
* ``canvases > 1`` also reads each crop on its next-nearest canvases and fuses
  by agreement.  This costs a forward pass per canvas; its use is the
  ``agreement`` field, a review flag, rather than higher accuracy.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from ..config import select_msr_bin
from ..decoding.prediction import PredictionDecoder
from ..imaging.transforms import fit_pad, require_rgb
from ..imaging.views import build_views
from ..imaging.views_gpu import GPUViews
from .checkpoints import load_checkpoint
from .runtime import resolve_device

# Below this a crop cannot hold a legible digit, yet the resize to the canvas
# still produces a confident reading; such crops are answered without the model.
MIN_CROP_HEIGHT = 8
MIN_CROP_WIDTH = 16


def _too_small(height: int, width: int) -> dict[str, Any]:
    """The empty reading returned in place of a crop the model is never shown."""
    return {
        "text": "",
        "confidence": 0.0,
        "char_confidences": [],
        "bin": "",
        "agreement": 0.0,
        "warning": (
            f"crop too small ({height}x{width}); minimum is {MIN_CROP_HEIGHT}x{MIN_CROP_WIDTH}"
        ),
    }


class CropReader:
    """Shared crop routing, view construction, decoding, and canvas agreement."""

    def __init__(
        self,
        config,
        device: str | None = None,
        views: str = "gpu",
        amp: bool = True,
        batch: int = 32,
        canvases: int = 1,
        dot_bias: float | None = None,
        repair_margin: float | None = None,
    ) -> None:
        self.device = resolve_device(device)
        if views == "gpu" and self.device.type != "cuda":
            views = "cpu"
        if views not in ("gpu", "cpu"):
            raise ValueError("views must be gpu or cpu")
        self.bins = config.msr_bins
        self.view_names = list(config.view_names)
        self.pad_mode = config.pad_mode
        self.views = views
        self.gpu_views = GPUViews(self.view_names, self.device) if views == "gpu" else None
        self.amp = bool(amp) and self.device.type == "cuda"
        self.batch = int(batch)
        if self.batch < 1 or canvases < 1:
            raise ValueError("batch and canvases must be positive")
        self.canvases = int(canvases)
        self.decoder = PredictionDecoder(config, dot_bias=dot_bias, repair_margin=repair_margin)

    def close(self) -> None:
        """Release view-builder workers owned by this reader."""
        if self.gpu_views is not None:
            self.gpu_views.close()

    def __enter__(self) -> CropReader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # ------------------------------------------------------------- plumbing
    def canvas_plan(self, h: int, w: int) -> list[dict[str, Any]]:
        """Own bin first, then the others nearest-first by canvas aspect ratio."""
        own = select_msr_bin(h, w, self.bins)
        ar = w / max(h, 1)
        rest = sorted(
            (b for b in self.bins if b["name"] != own["name"]),
            key=lambda b: abs(float(b["width"]) / float(b["height"]) - ar),
        )
        return ([own] + rest)[: self.canvases]

    @torch.no_grad()
    def _views(self, canvases: list[np.ndarray]) -> torch.Tensor:
        if self.gpu_views is not None:
            return self.gpu_views(canvases)
        v = np.stack([build_views(c, self.view_names) for c in canvases])
        return torch.from_numpy(v).to(self.device, non_blocking=True)

    def log_probs(self, canvases: list[np.ndarray]) -> np.ndarray:
        return self.predict_canvases(canvases)["log_probs"]

    def predict_canvases(self, canvases: list[np.ndarray]) -> dict[str, np.ndarray]:
        raise NotImplementedError

    # ----------------------------------------------------------------- read
    def read(self, crops: Sequence[np.ndarray]) -> list[dict[str, Any]]:
        """RGB uint8 crops (any size) -> one result dict per crop, in order.

        Every crop is validated before any is read, so a bad array fails the
        call instead of surfacing after part of the batch has run.  Crops under
        the minimum size keep their place with an empty reading and a
        ``warning`` and never reach the model.
        """
        sizes = [require_rgb(c, "read").shape[:2] for c in crops]
        plans = [
            self.canvas_plan(h, w) if h >= MIN_CROP_HEIGHT and w >= MIN_CROP_WIDTH else []
            for h, w in sizes
        ]
        jobs: OrderedDict[str, list] = OrderedDict()
        for i, plan in enumerate(plans):
            for k, b in enumerate(plan):
                jobs.setdefault(b["name"], []).append((i, k, b))
        per: list[list[dict[str, Any] | None]] = [[None] * len(p) for p in plans]
        for members in jobs.values():
            b = members[0][2]
            h, w = int(b["height"]), int(b["width"])
            for s in range(0, len(members), self.batch):
                chunk = members[s : s + self.batch]
                canv = [fit_pad(crops[i], h, w, pad_mode=self.pad_mode) for i, _, _ in chunk]
                decoded = self.decoder.decode(self.predict_canvases(canv))
                for d, (i, k, _) in zip(decoded, chunk, strict=True):
                    d["bin"] = b["name"]
                    per[i][k] = d
        return [
            self._fuse([r for r in runs if r is not None]) if runs else _too_small(*size)
            for runs, size in zip(per, sizes, strict=True)
        ]

    @staticmethod
    def _fuse(readings: list[dict[str, Any]]) -> dict[str, Any]:
        if len(readings) == 1:
            r = dict(readings[0])
            r["agreement"] = 1.0
            return r
        votes: OrderedDict[str, float] = OrderedDict()
        counts: dict[str, int] = {}
        for r in readings:
            votes[r["text"]] = votes.get(r["text"], 0.0) + float(r["confidence"])
            counts[r["text"]] = counts.get(r["text"], 0) + 1
        best = max(votes, key=lambda t: votes[t])  # ties -> the crop's own canvas
        out = dict(next(r for r in readings if r["text"] == best))
        out["agreement"] = counts[best] / len(readings)
        out["per_canvas"] = [
            {"text": r["text"], "bin": r["bin"], "confidence": r["confidence"]} for r in readings
        ]
        return out


class NineViewReader(CropReader):
    """PyTorch checkpoint-backed crop reader."""

    def __init__(
        self,
        ckpt: str,
        device: str | None = None,
        views: str = "gpu",
        amp: bool = True,
        batch: int = 32,
        canvases: int = 1,
        dot_bias: float | None = None,
        trusted_legacy: bool = False,
        expected_sha256: str | None = None,
        repair_margin: float | None = None,
    ) -> None:
        resolved = resolve_device(device)
        self.net, self.ckpt = load_checkpoint(
            ckpt,
            resolved,
            prefer_ema=None,
            train_heads=False,
            trusted_legacy=trusted_legacy,
            expected_sha256=expected_sha256,
        )
        super().__init__(
            self.net.config, str(resolved), views, amp, batch, canvases, dot_bias, repair_margin
        )

    @torch.no_grad()
    def predict_canvases(self, canvases: list[np.ndarray]) -> dict[str, np.ndarray]:
        from .runtime import amp_dtype

        x = self._views(canvases)
        with torch.autocast(
            self.device.type, dtype=amp_dtype({"amp_dtype": "bf16"}, self.device), enabled=self.amp
        ):
            outputs = self.net.predict(x)
        return {name: value.float().cpu().numpy() for name, value in outputs.items()}
