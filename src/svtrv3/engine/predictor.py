"""Reusable, bounded-memory prediction over paths and RGB array iterables."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from typing import Literal, cast

import numpy as np

from ..imaging.sources import image_files, read_rgb
from ..utils.results import Prediction
from .reader import NineViewReader

Source = str | Path | np.ndarray | Iterable[np.ndarray]


@dataclass(frozen=True)
class PredictOptions:
    device: str | None = None
    views: Literal["gpu", "cpu"] = "gpu"
    amp: bool = True
    batch: int = 32
    canvases: int = 1
    dot_bias: float | None = None
    repair_margin: float | None = None
    trusted_legacy: bool = False
    expected_sha256: str | None = None
    on_error: Literal["raise", "skip"] = "raise"

    def __post_init__(self) -> None:
        if not isinstance(self.trusted_legacy, bool):
            raise ValueError("trusted_legacy must be a boolean")
        if self.expected_sha256 is not None and (
            not isinstance(self.expected_sha256, str)
            or not re.fullmatch(r"[0-9a-fA-F]{64}", self.expected_sha256)
        ):
            raise ValueError("expected_sha256 must contain 64 hexadecimal characters")
        if self.on_error not in {"raise", "skip"}:
            raise ValueError("on_error must be raise or skip")
        if self.views not in {"gpu", "cpu"}:
            raise ValueError("views must be gpu or cpu")
        for key in ("batch", "canvases"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if not isinstance(self.amp, bool):
            raise ValueError("amp must be a boolean")
        if self.dot_bias is not None and not math.isfinite(self.dot_bias):
            raise ValueError("dot_bias must be finite")
        if self.repair_margin is not None and (
            isinstance(self.repair_margin, bool)
            or not isinstance(self.repair_margin, (int, float))
            or not math.isfinite(self.repair_margin)
            or self.repair_margin < 0
        ):
            raise ValueError("repair_margin must be finite and nonnegative")


class Predictor:
    """Load weights once and reuse the reader across prediction calls.

    A predictor is intended for sequential use. Create one per concurrent worker.
    Close it, or use it as a context manager, to release view-builder threads.
    """

    def __init__(self, checkpoint: str, options: PredictOptions | None = None) -> None:
        self.options = options or PredictOptions()
        reader_options = asdict(self.options)
        reader_options.pop("on_error")
        if Path(checkpoint).expanduser().is_dir():
            from .onnx_reader import OnnxReader

            self.reader = OnnxReader(checkpoint, **reader_options)
        else:
            self.reader = NineViewReader(checkpoint, **reader_options)
        self._closed = False

    def stream(self, source: Source) -> Iterator[Prediction]:
        if self._closed:
            raise RuntimeError("Predictor is closed")
        if isinstance(source, (str, Path)):
            items = iter(image_files(source))
            paths = True
        else:
            items = iter([source] if isinstance(source, np.ndarray) else source)
            paths = False
        while chunk := list(islice(items, self.options.batch)):
            if self._closed:
                raise RuntimeError("Predictor is closed")
            failures: dict[int, str] = {}
            if paths:
                images = []
                for index, path in enumerate(chunk):
                    try:
                        images.append(read_rgb(path))
                    except (OSError, ValueError) as error:
                        if self.options.on_error == "raise":
                            raise
                        failures[index] = str(error)
            else:
                images = chunk
            predictions = iter(self.reader.read(images) if images else [])
            for index, item in enumerate(chunk):
                if index in failures:
                    # An unreadable file keeps its place in the output so rows still
                    # line up with the input, and says why it has no reading.
                    yield cast(
                        Prediction,
                        {
                            "path": str(item),
                            "text": "",
                            "confidence": 0.0,
                            "char_confidences": [],
                            "bin": "",
                            "agreement": 0.0,
                            "error": failures[index],
                        },
                    )
                    continue
                prediction = next(predictions)
                if paths:
                    prediction["path"] = str(item)
                yield cast(Prediction, prediction)

    def close(self) -> None:
        if not self._closed:
            self.reader.close()
            self._closed = True

    def __enter__(self) -> Predictor:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
