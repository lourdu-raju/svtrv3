"""Single-canvas batch sampling and CTC collation."""

from __future__ import annotations

import random
from collections.abc import Iterator

import torch
from torch.utils.data import Sampler

from ..decoding.segments import char_to_cell, text_to_lamps
from .dataset import MultiViewMeterDataset
from .records import RecognitionBatch


class MSRBatchSampler(Sampler):
    """Batches drawn from a single MSR bin (static shapes for torch.compile too)."""

    def __init__(
        self,
        dataset: MultiViewMeterDataset,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = True,
        seed: int = 42,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0
        self._cache: list[list[int]] | None = None

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self._cache = None

    def _batches(self) -> list[list[int]]:
        if self._cache is not None:
            return self._cache
        rng = random.Random(self.seed + self.epoch)
        batches: list[list[int]] = []
        for indices in self.dataset.bin_to_indices.values():
            idx = list(indices)
            if not idx:
                continue
            if self.shuffle:
                rng.shuffle(idx)
            for start in range(0, len(idx), self.batch_size):
                chunk = idx[start : start + self.batch_size]
                if len(chunk) < self.batch_size and self.drop_last:
                    continue
                batches.append(chunk)
        if self.shuffle:
            rng.shuffle(batches)
        self._cache = batches
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._batches())

    def __len__(self) -> int:
        return len(self._batches())


def collate_fn(batch):
    """-> (views, flat_targets, lengths, labels, padded_targets, bin_name, content)."""
    base = [sample[:6] for sample in batch]
    auxiliary = [sample[6] if len(sample) == 7 else None for sample in batch]
    views, targets, lengths, labels, bins, spans = zip(*base, strict=True)
    if len(set(bins)) != 1:
        raise ValueError("A recognition batch must contain a single canvas bin")
    flat = torch.cat(targets, 0) if targets else torch.zeros(0, dtype=torch.long)
    max_len = max((len(t) for t in targets), default=0)
    padded = torch.zeros(len(targets), max_len, dtype=torch.long)
    for i, t in enumerate(targets):
        padded[i, : len(t)] = t
    values = (
        torch.stack(views, 0),
        flat,
        torch.tensor(lengths, dtype=torch.long),
        list(labels),
        padded,
        bins[0],
        torch.tensor(spans, dtype=torch.long),
    )

    if not any(item is not None for item in auxiliary):
        return values
    cells = [text_to_lamps(label) for label in labels]
    cell_lengths = torch.tensor([len(rows) for rows in cells], dtype=torch.long)
    cell_lamps = torch.zeros(len(cells), max(1, int(cell_lengths.max())), 8)
    cell_of = torch.zeros(len(cells), max_len, dtype=torch.long)
    for index, (rows, label) in enumerate(zip(cells, labels, strict=True)):
        if rows:
            cell_lamps[index, : len(rows)] = torch.tensor(rows, dtype=torch.float32)
        mapping = char_to_cell(label)
        cell_of[index, : len(mapping)] = torch.tensor(mapping, dtype=torch.long)
    extra = {"cell_lamps": cell_lamps, "cell_lengths": cell_lengths, "cell_of": cell_of}
    if any(item is not None and "ink_target" in item for item in auxiliary):
        if not all(item is not None and "ink_target" in item for item in auxiliary):
            raise ValueError("Ink targets must be available for every image in a batch")
        extra["ink_target"] = torch.stack([item["ink_target"] for item in auxiliary])
    return RecognitionBatch(*values, auxiliary=extra)
