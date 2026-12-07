"""Live progress for long loops: a bar on a terminal, timed log lines elsewhere.

One reporter serves training, validation, prediction and export so every
command shows the same thing: how far along it is, how fast it is going, and
the numbers that say whether it is working.  When output is redirected to a
file or a job log there is no bar to redraw, so the same values are printed as
one line every ``interval`` seconds instead.

``SVTRV3_PROGRESS`` (or :func:`set_mode`) selects ``auto``, ``bar``, ``plain``
or ``off``.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Iterable, Iterator
from typing import Any, Generic, TypeVar

T = TypeVar("T")
MODES = ("auto", "bar", "plain", "off")
_mode: str | None = None


def set_mode(mode: str | None) -> None:
    """Override the display for this process; ``None`` returns to the environment."""
    if mode is not None and mode not in MODES:
        raise ValueError(f"progress must be one of {', '.join(MODES)}")
    global _mode
    _mode = mode


def current_mode() -> str:
    """The display in force: ``bar``, ``plain`` or ``off``."""
    mode = _mode or os.environ.get("SVTRV3_PROGRESS", "auto").strip().lower()
    if mode not in MODES:
        mode = "auto"
    if mode == "auto":
        mode = "bar" if sys.stderr.isatty() else "plain"
    if mode == "bar":
        try:
            import tqdm  # noqa: F401
        except ImportError:
            mode = "plain"
    return mode


def format_value(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if value != value:  # NaN
        return "nan"
    magnitude = abs(value)
    if magnitude and (magnitude < 1e-3 or magnitude >= 1e5):
        return f"{value:.2e}"
    return f"{value:.4f}" if magnitude < 10 else f"{value:.1f}"


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


class Progress(Generic[T]):
    """Iterate ``iterable`` while reporting position, rate and live metrics.

    ``advance`` counts work in units other than loop iterations (images rather
    than batches); when it is never called each iteration counts as one.
    """

    def __init__(
        self,
        iterable: Iterable[T] | None = None,
        *,
        desc: str,
        total: int | None = None,
        unit: str = "it",
        interval: float = 30.0,
        leave: bool = False,
    ) -> None:
        self.iterable = iterable
        self.desc = desc
        self.unit = unit
        self.interval = float(interval)
        self.mode = current_mode()
        if total is None and iterable is not None and hasattr(iterable, "__len__"):
            total = len(iterable)  # type: ignore[arg-type]
        self.total = total
        self.count = 0
        self.metrics: dict[str, Any] = {}
        self.started = self._last = time.perf_counter()
        self._manual = False
        self._bar = None
        if self.mode == "bar":
            from tqdm import tqdm

            self._bar = tqdm(
                total=total,
                desc=f"  {desc}",
                unit=unit,
                leave=leave,
                dynamic_ncols=True,
                smoothing=0.1,
                file=sys.stderr,
                bar_format="{l_bar}{bar:18}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, "
                "{rate_fmt}]{postfix}"
                if total
                else None,
            )

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    @property
    def rate(self) -> float:
        return self.count / max(self.elapsed, 1e-9)

    def set(self, **metrics: Any) -> None:
        """Replace the live values shown beside the bar; ``None`` removes one."""
        for key, value in metrics.items():
            if value is None:
                self.metrics.pop(key, None)
            else:
                self.metrics[key] = value
        if self._bar is not None:
            self._bar.set_postfix_str(self._metrics_text(), refresh=False)

    def advance(self, n: int = 1) -> None:
        self._manual = True
        self._step(n)

    def _step(self, n: int) -> None:
        self.count += n
        if self._bar is not None:
            self._bar.update(n)
        elif self.mode == "plain":
            now = time.perf_counter()
            if now - self._last >= self.interval:
                self._last = now
                self._line()

    def _metrics_text(self) -> str:
        return "  ".join(f"{key} {format_value(value)}" for key, value in self.metrics.items())

    def _line(self, final: bool = False) -> None:
        position = f"{self.count:,}/{self.total:,}" if self.total else f"{self.count:,}"
        parts = [f"    {self.desc}  {position} {self.unit}"]
        if self.total:
            parts.append(f"{self.count / self.total:4.0%}")
        parts.append(f"{self.rate:.1f} {self.unit}/s")
        if final:
            parts.append(f"took {format_duration(self.elapsed)}")
        elif self.total and self.count:
            parts.append(f"eta {format_duration((self.total - self.count) / self.rate)}")
        if self.metrics:
            parts.append(self._metrics_text())
        print("  ".join(parts), file=sys.stderr, flush=True)

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()
            self._bar = None
        elif self.mode == "plain" and self.elapsed >= self.interval:
            # Short loops stay silent; the caller prints their result anyway.
            self._line(final=True)
        self.mode = "off"

    def __iter__(self) -> Iterator[T]:
        if self.iterable is None:
            raise TypeError("Progress was created without an iterable")
        try:
            for item in self.iterable:
                yield item
                if not self._manual:
                    self._step(1)
        finally:
            self.close()

    def __enter__(self) -> Progress[T]:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
