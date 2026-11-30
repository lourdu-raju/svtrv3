"""Public exports loaded on demand to avoid constructing the training stack at import time."""

from importlib import import_module
from typing import Any

__version__ = "1.0.0"

_EXPORTS = {
    "LampHead": "heads:LampHead",
    "InkDecoder": "heads:InkDecoder",
    "LampLoss": "reconstruction_losses:LampLoss",
    "InkLoss": "reconstruction_losses:InkLoss",
    "SEGMENT_NAMES": "segments:SEGMENT_NAMES",
    "text_to_lamps": "segments:text_to_lamps",
    "PredictionDecoder": "decoding:PredictionDecoder",
    "LampCTCDecoder": "lampctc:LampCTCDecoder",
    "RepairDecoder": "repair:RepairDecoder",
    "SVTR": "api:SVTR",
    "TrainingConfig": "config:TrainingConfig",
    "DEFAULTS": "config:DEFAULTS",
    "DEFAULT_MSR_BINS": "config:DEFAULT_MSR_BINS",
    "load_config": "config:load_config",
    "CTCDecoder": "decode:CTCDecoder",
    "SVTRv3Config": "model:SVTRv3Config",
    "SVTRv3Net": "model:SVTRv3Net",
    "OnnxReader": "onnx_reader:OnnxReader",
    "NineViewReader": "reader:NineViewReader",
    "Trainer": "engine.trainer:Trainer",
    "PredictOptions": "engine.predictor:PredictOptions",
    "Prediction": "results:Prediction",
    "Event": "engine.events:Event",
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
