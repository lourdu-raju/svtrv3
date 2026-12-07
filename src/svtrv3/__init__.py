"""SVTRv3 meter-reading engine.  Research and development by Lourdu Raju.

Public names are loaded on first use, so ``import svtrv3`` stays cheap.
"""

from importlib import import_module
from typing import Any

__version__ = "2.0.0"
__author__ = "Lourdu Raju"

_EXPORTS = {
    "LampHead": "models.heads:LampHead",
    "InkDecoder": "models.heads:InkDecoder",
    "LampLoss": "losses.reconstruction:LampLoss",
    "InkLoss": "losses.reconstruction:InkLoss",
    "SEGMENT_NAMES": "decoding.segments:SEGMENT_NAMES",
    "text_to_lamps": "decoding.segments:text_to_lamps",
    "PredictionDecoder": "decoding.prediction:PredictionDecoder",
    "LampCTCDecoder": "decoding.lampctc:LampCTCDecoder",
    "RepairDecoder": "decoding.repair:RepairDecoder",
    "SVTR": "api:SVTR",
    "VARIANTS": "models.variants:VARIANTS",
    "build_model": "models.variants:build_model",
    "TrainingConfig": "config:TrainingConfig",
    "DEFAULTS": "config:DEFAULTS",
    "DEFAULT_MSR_BINS": "config:DEFAULT_MSR_BINS",
    "load_config": "config:load_config",
    "CTCDecoder": "decoding.ctc:CTCDecoder",
    "SVTRv3Config": "models.network:SVTRv3Config",
    "SVTRv3Net": "models.network:SVTRv3Net",
    "OnnxReader": "engine.onnx_reader:OnnxReader",
    "NineViewReader": "engine.reader:NineViewReader",
    "Trainer": "engine.trainer:Trainer",
    "PredictOptions": "engine.predictor:PredictOptions",
    "Prediction": "utils.results:Prediction",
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
