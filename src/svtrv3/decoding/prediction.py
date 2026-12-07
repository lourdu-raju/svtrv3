"""One decoder contract for validation, inference, and exported model outputs."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..models.network import SVTRv3Config
from .ctc import CTCDecoder
from .lampctc import LampCTCDecoder
from .repair import RepairDecoder


class PredictionDecoder:
    def __init__(
        self,
        config: SVTRv3Config,
        dot_bias: float | None = None,
        repair_margin: float | None = None,
    ) -> None:
        self.mode = config.lamp_mode if config.use_lamps else "plain"
        self.dot_bias = config.decode_dot_bias if dot_bias is None else float(dot_bias)
        if self.mode == "ctc":
            self.decoder = LampCTCDecoder(dot_bias=self.dot_bias)
            self.char_decoder = CTCDecoder(dot_bias=self.dot_bias)
        elif self.mode == "aux":
            self.decoder = RepairDecoder(
                lamp_weight=config.decode_lamp_weight,
                repair_margin=config.decode_repair_margin
                if repair_margin is None
                else repair_margin,
                pool_radius=config.decode_pool_radius,
                dp_min=config.decode_dp_min,
                dp_trust=config.decode_dp_trust,
            )
        else:
            self.decoder = CTCDecoder(dot_bias=self.dot_bias)

    def decode(self, outputs: dict[str, np.ndarray]) -> list[dict[str, Any]]:
        if self.mode == "ctc":
            results = []
            for lamps, chars in zip(outputs["lampctc_logits"], outputs["log_probs"], strict=True):
                result = self.decoder.decode(lamps)
                result["char_ctc"] = self.char_decoder.decode(chars)
                results.append(result)
            return results
        if self.mode == "aux":
            return [
                self.decoder.decode(row, lamps, dot_bias=self.dot_bias)
                for row, lamps in zip(outputs["log_probs"], outputs["lamp_probs"], strict=True)
            ]
        return self.decoder.decode_batch(outputs["log_probs"])
