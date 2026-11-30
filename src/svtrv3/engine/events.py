"""Synchronous lifecycle callbacks for integrations without trainer inheritance."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

EventName = Literal["run_start", "epoch_end", "run_end", "run_error"]


@dataclass(frozen=True)
class Event:
    name: EventName
    run_dir: str
    epoch: int | None = None
    metrics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))


Callback = Callable[[Event], None]


def emit(callbacks: Sequence[Callback], event: Event) -> None:
    """Deliver events in registration order; integration failures propagate."""
    for callback in callbacks:
        callback(event)
