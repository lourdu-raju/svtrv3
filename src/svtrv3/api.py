"""The Python entry point: train, fine-tune, resume, evaluate, read and export."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .config import load_config
from .engine.events import Callback
from .engine.exporter import export_model
from .engine.predictor import PredictOptions, Predictor, Source
from .engine.trainer import Trainer
from .engine.validator import validate
from .engine.workflows import resume_recipe
from .utils.results import Prediction


class SVTR:
    """Train SVTRv3 and read meter crops.

    Pass a checkpoint to evaluate, predict, export, or fine-tune. An instance
    without a checkpoint trains a new model; ``train(..., model="small")``
    selects one of the six sizes.
    """

    def __init__(
        self, checkpoint: str | Path | None = None, *, trusted_legacy: bool = False
    ) -> None:
        if not isinstance(trusted_legacy, bool):
            raise TypeError("trusted_legacy must be a boolean")
        self.trusted_legacy = trusted_legacy
        self.checkpoint = str(checkpoint) if checkpoint is not None else None
        self._predictor: Predictor | None = None
        self._predictor_key: tuple[str, PredictOptions] | None = None
        self.trainer: Trainer | None = None

    def _checkpoint(self) -> str:
        if self.checkpoint is None:
            raise ValueError(
                "A checkpoint is required; train a model or pass a checkpoint to SVTR()."
            )
        return self.checkpoint

    def recipe(self, config: str | Path | None = None, **overrides: Any) -> dict[str, Any]:
        """The validated recipe ``train`` would use: defaults, then YAML, then overrides."""
        overrides.setdefault("trusted_legacy", self.trusted_legacy)
        if self.checkpoint and Path(self.checkpoint).expanduser().is_dir():
            raise ValueError(
                "ONNX bundles are inference-only; fine-tuning requires a PyTorch checkpoint"
            )
        if self.checkpoint and "init_ckpt" not in overrides:
            overrides["init_ckpt"] = self.checkpoint
            overrides.setdefault("finetune", True)
        if overrides.get("finetune") and config is None:
            for key, value in {
                "lr": 5e-5,
                "epochs": 20,
                "min_epochs": 0,
                "patience": 6,
                "warmup_epochs": 1,
            }.items():
                overrides.setdefault(key, value)
        return load_config(str(config) if config else None, **overrides)

    def train(
        self,
        data: str | Path,
        config: str | Path | None = None,
        project: str | Path = "runs",
        name: str = "exp",
        callbacks: tuple[Callback, ...] = (),
        **overrides: Any,
    ) -> str:
        """Train on a directory containing images/ and labels.txt; return best checkpoint path."""
        overrides.setdefault("trusted_legacy", self.trusted_legacy)
        if overrides.pop("resume", False):
            if config is not None:
                raise ValueError(
                    "Resume restores its saved recipe; omit config and use resume(run=...) for explicit run controls"
                )
            return self.resume(Path(project) / name, data=data, callbacks=callbacks, **overrides)
        cfg = self.recipe(config, **overrides)
        self.close()
        self.trainer = Trainer(cfg, callbacks=callbacks)
        best = self.trainer.fit(str(data), str(project), name)
        self.checkpoint = best
        return best

    def finetune(
        self,
        data: str | Path,
        config: str | Path | None = None,
        project: str | Path = "runs",
        name: str = "finetune",
        callbacks: tuple[Callback, ...] = (),
        **overrides: Any,
    ) -> str:
        """Start a new run from existing recognition weights, with fresh optimizer state."""
        if self.checkpoint is None and not overrides.get("init_ckpt"):
            raise ValueError("Fine-tuning requires SVTR(checkpoint) or init_ckpt=...")
        overrides["finetune"] = True
        return self.train(
            data, config=config, project=project, name=name, callbacks=callbacks, **overrides
        )

    def resume(
        self,
        run: str | Path,
        *,
        data: str | Path | None = None,
        callbacks: tuple[Callback, ...] = (),
        **overrides: Any,
    ) -> str:
        """Continue last.pth with its saved recipe and optimizer/EMA/scheduler state."""
        overrides.setdefault("trusted_legacy", self.trusted_legacy)
        directory, dataset, cfg = resume_recipe(run, overrides, data)
        self.close()
        self.trainer = Trainer(cfg, callbacks=callbacks)
        best = self.trainer.fit(dataset, str(directory.parent), directory.name)
        self.checkpoint = best
        return best

    def val(
        self,
        data: str | Path,
        split: str = "test",
        batch: int = 32,
        workers: int = 4,
        device: str | None = None,
        trusted_legacy: bool | None = None,
    ) -> dict[str, Any]:
        """Evaluate a saved split or all manifest samples and return recognition metrics."""
        if Path(self._checkpoint()).expanduser().is_dir():
            raise ValueError(
                "Validation requires a PyTorch checkpoint; ONNX bundles support predict/stream"
            )
        return validate(
            self._checkpoint(),
            data,
            split=split,
            batch=batch,
            workers=workers,
            device=device,
            trusted_legacy=self.trusted_legacy if trusted_legacy is None else trusted_legacy,
        )

    def _get_predictor(self, options: PredictOptions) -> Predictor:
        key = (self._checkpoint(), options)
        if self._predictor_key != key or self._predictor is None:
            self.close()
            self._predictor = Predictor(key[0], options)
            self._predictor_key = key
        return self._predictor

    def stream(self, source: Source, **kwargs: Any) -> Iterator[Prediction]:
        """Yield predictions incrementally, reusing loaded weights between calls."""
        kwargs.setdefault("trusted_legacy", self.trusted_legacy)
        return self._get_predictor(PredictOptions(**kwargs)).stream(source)

    def predict(self, source: Source, **kwargs: Any) -> list[Prediction]:
        """Return one result per crop. Arrays must be uint8 RGB."""
        return list(self.stream(source, **kwargs))

    __call__ = predict

    def close(self) -> None:
        """Release the cached reader and its worker threads."""
        if self._predictor is not None:
            self._predictor.close()
        self._predictor = None
        self._predictor_key = None

    def __enter__(self) -> SVTR:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def export(
        self, output: str | Path, format: str = "checkpoint", **kwargs: Any
    ) -> dict[str, Any]:
        """Export an inference checkpoint or ONNX graphs (one per canvas)."""
        if Path(self._checkpoint()).expanduser().is_dir():
            raise ValueError("Re-export requires the source PyTorch checkpoint")
        kwargs.setdefault("trusted_legacy", self.trusted_legacy)
        return export_model(self._checkpoint(), output, format=format, **kwargs)
