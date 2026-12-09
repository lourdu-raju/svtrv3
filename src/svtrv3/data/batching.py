"""Single-canvas batch sampling and CTC collation."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterator, Sequence

import torch
from torch.utils.data import Sampler

from ..decoding.segments import char_to_cell, text_to_lamps
from .dataset import MultiViewMeterDataset
from .records import RecognitionBatch

REPEAT_CAP = 50  # one exact reading contributes at most this many draws' worth of weight


def label_balance_weights(labels: Sequence[str], power: float = 0.5) -> list[float]:
    """Sampling weight per label, so rare kinds of reading are drawn more often.

    Readings are grouped by digit count, whether they have a decimal point and
    whether they start with zero.  A group seen ``n`` times gets weight
    ``n ** -power``: 0 leaves the data as it is, 1 draws every group equally.
    A reading repeated more than ``REPEAT_CAP`` times (``000000``) is scaled
    down so its copies together count as ``REPEAT_CAP``.  The mean weight is 1.
    """
    if not 0.0 <= power <= 1.0:
        raise ValueError("power must be between 0 and 1")
    if not labels:
        return []

    def group(label: str) -> tuple[int, bool, bool]:
        return (len(label.replace(".", "")), "." in label, label.startswith("0"))

    groups = Counter(group(label) for label in labels)
    repeats = Counter(labels)
    weights = [
        groups[group(label)] ** -power * min(1.0, REPEAT_CAP / repeats[label]) for label in labels
    ]
    mean = sum(weights) / len(weights)
    return [weight / mean for weight in weights]


class MSRBatchSampler(Sampler):
    """Batches drawn from a single MSR bin (static shapes for torch.compile too)."""

    def __init__(
        self,
        dataset: MultiViewMeterDataset,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = True,
        seed: int = 42,
        weights: Sequence[float] | None = None,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        if weights is not None and len(weights) != len(dataset):
            raise ValueError("weights must have one entry per sample")
        self.weights = list(weights) if weights is not None else None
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
            if self.weights is not None:
                # Same epoch length, drawn with replacement by weight.
                idx = rng.choices(idx, weights=[self.weights[i] for i in idx], k=len(idx))
            elif self.shuffle:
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
