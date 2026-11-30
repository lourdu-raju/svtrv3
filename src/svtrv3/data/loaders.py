"""DataLoader assembly for training and evaluation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from ..text import CTCCodec
from .batching import MSRBatchSampler, collate_fn
from .dataset import MultiViewMeterDataset
from .manifest import parse_manifest
from .splits import _load_or_make_splits


def build_loaders(
    data_dir: str,
    cfg: dict[str, Any],
    codec: CTCCodec | None = None,
    split_dir: str | None = None,
) -> tuple[DataLoader, DataLoader | None, DataLoader | None, dict[str, Any]]:
    """Train/val/test loaders, reusing persisted splits when present."""
    codec = codec or CTCCodec()
    samples = parse_manifest(data_dir)
    if not samples:
        raise FileNotFoundError(f"no usable samples in {data_dir}")
    splits = _load_or_make_splits(samples, cfg, split_dir)
    images_dir = Path(data_dir) / "images"
    workers = min(int(cfg.get("workers", 4)), os.cpu_count() or 1)
    kw: dict[str, Any] = dict(
        num_workers=workers, collate_fn=collate_fn, pin_memory=torch.cuda.is_available()
    )
    # Recreate workers each epoch so set_epoch reaches every worker copy.
    train_ds = MultiViewMeterDataset(images_dir, splits["train"], cfg, True, codec)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=MSRBatchSampler(
            train_ds, cfg["batch"], shuffle=True, drop_last=False, seed=cfg.get("seed", 42)
        ),
        **kw,
    )

    def eval_loader(name: str) -> DataLoader | None:
        if not splits[name]:
            return None
        ds = MultiViewMeterDataset(images_dir, splits[name], cfg, False, codec)
        return DataLoader(
            ds,
            batch_sampler=MSRBatchSampler(ds, cfg["batch"], shuffle=False, drop_last=False),
            **kw,
        )

    meta = dict(counts={k: len(v) for k, v in splits.items()}, splits=splits)
    return train_loader, eval_loader("val"), eval_loader("test"), meta
