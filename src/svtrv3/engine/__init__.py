"""Public exports loaded on demand to avoid constructing the training stack at import time."""

from importlib import import_module
from typing import Any

_EXPORTS = {
    "export_inference_checkpoint": "checkpoints:export_inference_checkpoint",
    "file_md5": "checkpoints:file_md5",
    "load_checkpoint": "checkpoints:load_checkpoint",
    "evaluate": "evaluator:evaluate",
    "preflight_memory": "memory:preflight_memory",
    "compute_metrics": "metrics:compute_metrics",
    "digits_norm": "metrics:digits_norm",
    "ModelEMA": "optimization:ModelEMA",
    "build_optimizer": "optimization:build_optimizer",
    "build_scheduler": "optimization:build_scheduler",
    "amp_dtype": "runtime:amp_dtype",
    "resolve_device": "runtime:resolve_device",
    "seed_all": "runtime:seed_all",
    "fit": "trainer:fit",
    "train_epoch": "trainer:train_epoch",
    "Trainer": "trainer:Trainer",
    "Event": "events:Event",
    "Predictor": "predictor:Predictor",
    "PredictOptions": "predictor:PredictOptions",
    "validate": "validator:validate",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = _EXPORTS[name].split(":")
    value = getattr(import_module(f".{module}", __name__), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
