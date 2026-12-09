"""DataLoader assembly for training and evaluation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from ..decoding.codec import CTCCodec
from ..decoding.segments import cells_to_text, text_to_cells
from .batching import MSRBatchSampler, collate_fn, label_balance_weights
from .dataset import MultiViewMeterDataset
from .manifest import parse_manifest
from .splits import _load_or_make_splits


def _init_worker(_worker_id: int) -> None:
    # Each worker processes separate images. OpenCV's default of one thread per
    # host core would multiply into hundreds of competing threads here.
    import cv2

    cv2.setNumThreads(1)
    # Same reasoning for tensor work inside a worker, which matters most when
    # the model itself trains on the CPU and needs the cores.
    torch.set_num_threads(1)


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
    if cfg.get("use_lamps"):
        invalid = [
            f"{sample.fname}: {sample.label!r}"
            for sample in samples
            if cells_to_text(text_to_cells(sample.label)) != sample.label
        ]
        if invalid:
            raise ValueError(
                f"{len(invalid)} labels cannot be represented as lamp cells "
                f"(examples: {invalid[:5]})"
            )
    splits = _load_or_make_splits(samples, cfg, split_dir)
    images_dir = Path(data_dir) / "images"
    workers = min(int(cfg.get("workers", 4)), os.cpu_count() or 1)
    kw: dict[str, Any] = dict(
        num_workers=workers,
        collate_fn=collate_fn,
        pin_memory=bool(cfg.get("pin_memory", True)) and torch.cuda.is_available(),
        worker_init_fn=_init_worker if workers else None,
    )
    if workers:
        kw["prefetch_factor"] = int(cfg.get("prefetch_factor", 2))
    # Recreate workers each epoch so set_epoch reaches every worker copy.
    train_ds = MultiViewMeterDataset(images_dir, splits["train"], cfg, True, codec)
    weights = None
    if cfg.get("balance"):
        weights = label_balance_weights(
            [sample.label for sample in train_ds.samples], float(cfg.get("balance_power", 0.5))
        )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=MSRBatchSampler(
            train_ds,
            cfg["batch"],
            shuffle=True,
            drop_last=False,
            seed=cfg.get("seed", 42),
            weights=weights,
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
