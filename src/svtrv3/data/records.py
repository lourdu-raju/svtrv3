"""Batch records with optional supervision and legacy seven-value iteration."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class RecognitionBatch:
    views: torch.Tensor
    targets: torch.Tensor
    lengths: torch.Tensor
    labels: list[str]
    padded: torch.Tensor
    bin_name: str
    span: torch.Tensor
    auxiliary: dict[str, torch.Tensor] = field(default_factory=dict)

    def __iter__(self) -> Iterator[Any]:
        return iter(
            (
                self.views,
                self.targets,
                self.lengths,
                self.labels,
                self.padded,
                self.bin_name,
                self.span,
            )
        )

    def to(self, device: torch.device) -> RecognitionBatch:
        return RecognitionBatch(
            self.views.to(device, non_blocking=True),
            self.targets.to(device, non_blocking=True),
            self.lengths.to(device, non_blocking=True),
            self.labels,
            self.padded.to(device, non_blocking=True),
            self.bin_name,
            self.span.to(device, non_blocking=True),
            {k: v.to(device, non_blocking=True) for k, v in self.auxiliary.items()},
        )

    def pin_memory(self) -> RecognitionBatch:
        return RecognitionBatch(
            self.views.pin_memory(),
            self.targets.pin_memory(),
            self.lengths.pin_memory(),
            self.labels,
            self.padded.pin_memory(),
            self.bin_name,
            self.span.pin_memory(),
            {k: v.pin_memory() for k, v in self.auxiliary.items()},
        )


def as_batch(batch: RecognitionBatch | tuple) -> RecognitionBatch:
    return batch if isinstance(batch, RecognitionBatch) else RecognitionBatch(*batch)
