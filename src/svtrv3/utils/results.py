"""Public, dictionary-compatible result contracts."""

from typing import TypedDict


class CanvasReading(TypedDict):
    text: str
    confidence: float
    bin: str


class Reading(CanvasReading):
    char_confidences: list[float]
    agreement: float


class Prediction(Reading, total=False):
    path: str
    per_canvas: list[CanvasReading]
    cell_lamps: list[list[float]]
    legal_mass: list[float]
    min_legal_mass: float | None
    legal_mass_median: float | None
    repairs: list[dict]
    legal_share: list[float]
    error: str
    warning: str
