"""Meter image decoding, augmentation, and multi-view samples."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import torch
from torch.utils.data import Dataset

from ..config import select_msr_bin
from ..decoding.codec import CTCCodec
from ..decoding.segments import cells_to_text, text_to_cells
from ..imaging.sources import MAX_IMAGE_PIXELS, read_rgb
from ..imaging.transforms import PairedAugmenter, build_augmenter, fit_pad
from ..imaging.views import build_views, ink
from .geometry import content_span, image_size
from .manifest import MeterSample
from .randomness import augmentation_seed, sample_seed

cv2.setNumThreads(0)


class MultiViewMeterDataset(Dataset):
    """One sample -> (views, target, length, label, bin name, content span)."""

    def __init__(
        self,
        images_dir,
        samples: Sequence[MeterSample],
        cfg: dict[str, Any],
        training: bool,
        codec: CTCCodec | None = None,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.samples = list(samples)
        self.cfg = dict(cfg)
        self.training = training
        self.epoch = 0
        self.codec = codec or CTCCodec()
        self.view_names = list(cfg["views"])
        self.pad_mode = cfg.get("pad_mode", "edge")
        self.bins = tuple(cfg["msr_bins"])
        self.sample_bins: list[dict[str, Any]] = []
        for s in self.samples:
            size = image_size(self.images_dir / s.fname)
            if size is None:
                decoded = read_rgb(self.images_dir / s.fname)
                size = decoded.shape[:2]
            if min(size) < 1 or size[0] * size[1] > MAX_IMAGE_PIXELS:
                raise ValueError(f"Image exceeds the supported crop size: {s.fname}")
            self.sample_bins.append(select_msr_bin(size[0], size[1], self.bins))
        self.bin_to_indices: dict[str, list[int]] = {str(b["name"]): [] for b in self.bins}
        for i, info in enumerate(self.sample_bins):
            self.bin_to_indices[str(info["name"])].append(i)
        self._paired = (
            {
                str(b["name"]): PairedAugmenter(
                    b,
                    cfg.get("aug_level", "digital"),
                    self.pad_mode,
                    float(cfg.get("crop_jitter", 0.0)),
                )
                for b in self.bins
            }
            if training and (cfg.get("use_lamps") or cfg.get("use_ink"))
            else {}
        )
        self._aug = (
            {
                str(b["name"]): build_augmenter(
                    b,
                    cfg.get("aug_level", "digital"),
                    self.pad_mode,
                    float(cfg.get("crop_jitter", 0.0)),
                )
                for b in self.bins
            }
            if training
            else {}
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _read(self, idx: int):
        return read_rgb(self.images_dir / self.samples[idx].fname)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __getitem__(self, idx: int):
        if not self.training:
            return self._get_item(idx)
        seed = sample_seed(int(self.cfg.get("seed", 42)), self.epoch, idx)
        info = self.sample_bins[idx]
        pipeline = self._paired.get(str(info["name"])) or self._aug.get(str(info["name"]))
        if hasattr(pipeline, "set_random_seed"):
            pipeline.set_random_seed(seed)
        with augmentation_seed(seed):
            return self._get_item(idx)

    def _get_item(self, idx: int):
        img = self._read(idx)
        if img is None:
            raise RuntimeError(f"Unreadable image: {self.images_dir / self.samples[idx].fname}")
        s, info = self.samples[idx], self.sample_bins[idx]
        h, w = int(info["height"]), int(info["width"])
        clean = None
        source_shape = img.shape[:2]
        if self._paired:
            shown, clean, source_shape = self._paired[str(info["name"])](img)
        elif self.training:
            shown = self._aug[str(info["name"])](image=img)["image"]
            if shown.shape[:2] != (h, w):
                shown = fit_pad(shown, h, w, pad_mode=self.pad_mode)
        else:
            shown = fit_pad(img, h, w, pad_mode=self.pad_mode)
        views = torch.from_numpy(build_views(shown, self.view_names))
        if self.cfg.get("use_lamps") and cells_to_text(text_to_cells(s.label)) != s.label:
            raise ValueError(
                f"Lamp supervision requires digit cells with at most one trailing decimal bit: {s.label!r}"
            )
        encoded = self.codec.encode(s.label)
        required = len(encoded) + sum(a == b for a, b in zip(encoded, encoded[1:], strict=False))
        if required > int(info["timesteps"]):
            raise ValueError(
                f"Label {s.label!r} cannot align to canvas {info['name']}: needs {required} CTC timesteps"
            )
        target = torch.tensor(encoded, dtype=torch.long)
        span = content_span(*source_shape, info)
        sample = (views, target, len(s.label), s.label, str(info["name"]), span)
        auxiliary = {}
        if clean is not None and self.cfg.get("use_ink"):
            auxiliary["ink_target"] = torch.from_numpy((ink(clean) + 1.0) * 0.5)
        if self.cfg.get("use_lamps") or auxiliary:
            return (*sample, auxiliary)
        return sample
