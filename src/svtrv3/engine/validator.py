"""Checkpoint-backed validation workflow shared by the public API and CLI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

from ..data import MSRBatchSampler, MultiViewMeterDataset, collate_fn, parse_manifest
from ..data.splits import _load_or_make_splits
from .checkpoints import load_checkpoint
from .evaluator import evaluate
from .runtime import resolve_device


def validate(
    checkpoint: str,
    data: str | Path,
    split: str = "test",
    batch: int = 32,
    workers: int = 4,
    device: str | None = None,
    trusted_legacy: bool = False,
) -> dict[str, Any]:
    """Evaluate a checkpoint against saved or reproducibly reconstructed splits."""
    if split not in {"train", "val", "test", "all"}:
        raise ValueError("split must be 'train', 'val', 'test', or 'all'")
    if batch < 1 or workers < 0:
        raise ValueError("batch must be positive and workers must be non-negative")
    data = Path(data).expanduser().resolve()
    dev = resolve_device(device)
    net, ckpt = load_checkpoint(checkpoint, dev, trusted_legacy=trusted_legacy)
    saved = ckpt.get("config") or {}
    cfg = {
        "views": list(net.config.view_names),
        "msr_bins": list(net.msr_bins),
        "pad_mode": net.config.pad_mode,
        "amp": True,
        "amp_dtype": "bf16",
        "batch": batch,
        "use_lamps": net.config.use_lamps,
        "split": saved.get("split", (0.92, 0.04, 0.04)),
        "seed": saved.get("seed", 42),
        "group_split": saved.get("group_split", True),
    }
    samples = parse_manifest(str(data))
    if split != "all":
        split_dir = Path(checkpoint).parent / "splits"
        samples = _load_or_make_splits(
            samples, cfg, str(split_dir) if split_dir.is_dir() else None
        )[split]
    if not samples:
        raise ValueError(f"No usable samples in {split!r} split of {data}")
    dataset = MultiViewMeterDataset(Path(data) / "images", samples, cfg, training=False)
    loader = DataLoader(
        dataset,
        batch_sampler=MSRBatchSampler(dataset, batch, shuffle=False, drop_last=False),
        collate_fn=collate_fn,
        num_workers=workers,
    )
    return evaluate(net, loader, dev, cfg, desc=f"val {split}", confidence=True)
