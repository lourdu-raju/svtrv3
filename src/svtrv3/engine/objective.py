"""Single loss composition used by training and memory preflight."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from ..data.records import RecognitionBatch
from ..decoding.lampctc import LampCTCLoss, lamp_ctc_log_probs
from ..losses.recognition import SGMLoss, UniformAlignmentLoss, loss_weights
from ..losses.reconstruction import InkLoss, LampLoss


class RecognitionObjective(nn.Module):
    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        if cfg.get("lamp_balance") and cfg.get("lamp_state_weights") is None:
            raise ValueError(
                "Fit lamp_state_weights on the training split before creating the objective"
            )
        self.cfg = cfg
        self.ctc = nn.CTCLoss(blank=0, zero_infinity=True)
        self.align = UniformAlignmentLoss()
        self.sgm = SGMLoss()
        self.lamp = LampLoss(
            mode=cfg.get("lamp_alignment", "posterior"),
            state_weights=cfg.get("lamp_state_weights") if cfg.get("lamp_balance") else None,
        )
        self.lamp_ctc = LampCTCLoss()
        self.ink = InkLoss()

    def forward(
        self, net, outputs: dict[str, torch.Tensor], batch: RecognitionBatch, epoch: int
    ) -> tuple[torch.Tensor, dict[str, float]]:
        with torch.autocast(device_type=batch.views.device.type, enabled=False):
            return self._compute(net, outputs, batch, epoch)

    def _compute(
        self, net, outputs: dict[str, torch.Tensor], batch: RecognitionBatch, epoch: int
    ) -> tuple[torch.Tensor, dict[str, float]]:
        weights = loss_weights(epoch, self.cfg)
        lp = outputs["log_probs"]
        lengths = torch.full((lp.shape[0],), lp.shape[1], device=lp.device, dtype=torch.long)
        terms = {"ctc": self.ctc(lp.permute(1, 0, 2), batch.targets, lengths, batch.lengths)}
        if weights["align"] > 0:
            span = batch.span if self.cfg.get("align_content_only", True) else None
            terms["align"] = self.align(lp, batch.padded, batch.lengths, lengths, span)
        if weights["sgm"] > 0:
            terms["sgm"] = self.sgm(
                net.forward_sgm(outputs["features"].float(), batch.padded), batch.padded
            )
        if weights["lamp"] > 0:
            aux = batch.auxiliary
            if "cell_lamps" not in aux:
                raise ValueError("Lamp supervision is missing from the batch")
            if "lampctc_logits" in outputs:
                terms["lamp"] = self.lamp_ctc(
                    outputs["lampctc_logits"], aux["cell_lamps"], aux["cell_lengths"]
                )
                if self.cfg.get("lamp_balance"):
                    # Align against this head's OWN pattern sequence, not the
                    # character head whose missing cells motivated this mode.
                    lamps = aux["cell_lamps"]
                    codes = 1 + ((lamps > 0.5).long() << torch.arange(8, device=lp.device)).sum(-1)
                    cells = torch.arange(lamps.shape[1], device=lp.device).expand(
                        lamps.shape[0], -1
                    )
                    terms["lamp"] = terms["lamp"] + self.cfg.get(
                        "lamp_balance_weight", 0.1
                    ) * self.lamp(
                        outputs["lampctc_logits"][..., 1:],
                        lamps,
                        aux["cell_lengths"],
                        log_probs=lamp_ctc_log_probs(outputs["lampctc_logits"]),
                        targets=codes,
                        target_lengths=aux["cell_lengths"],
                        cell_of=cells,
                    )
            elif "lamp_logits" in outputs:
                terms["lamp"] = self.lamp(
                    outputs["lamp_logits"],
                    aux["cell_lamps"],
                    aux["cell_lengths"],
                    batch.span,
                    log_probs=lp,
                    targets=batch.padded,
                    target_lengths=batch.lengths,
                    cell_of=aux["cell_of"],
                    input_lengths=lengths,
                )
            else:
                raise ValueError("lamp_weight requires an active lamp head")
        if weights["ink"] > 0:
            if "ink_logits" not in outputs or "ink_target" not in batch.auxiliary:
                raise ValueError(
                    "ink_weight requires a reconstruction head and paired clean target"
                )
            terms["ink"] = self.ink(outputs["ink_logits"], batch.auxiliary["ink_target"])
        total = sum(weights[name] * term for name, term in terms.items())
        return total, {name: float(term.detach()) for name, term in terms.items()}
