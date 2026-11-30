"""Training losses: CTC + alignment warmup + semantic guidance.

``UniformAlignmentLoss`` and ``SGMLoss`` are vendored verbatim from
``svtrv2/losses.py`` -- they are the two auxiliary terms the shipped 9-view
checkpoint was trained with.  Neither runs at inference.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SGMLoss(nn.Module):
    """Cross-entropy for the two SVTRv2 semantic guidance streams."""

    def __init__(self, ignore_index: int = 0) -> None:
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """logits (B, 2, L, C) from SemanticGuidanceModule; targets (B, L) padded with 0."""
        if targets.numel() == 0:
            return logits.sum() * 0.0
        expanded = targets.unsqueeze(1).expand(-1, logits.size(1), -1)
        mask = expanded.ne(self.ignore_index)
        if not bool(mask.any()):
            return logits.sum() * 0.0
        num_classes = logits.size(-1)
        return F.cross_entropy(
            logits.reshape(-1, num_classes)[mask.reshape(-1)],
            expanded.reshape(-1)[mask.reshape(-1)],
        )


class UniformAlignmentLoss(nn.Module):
    """Early CTC anti-collapse loss: the label spread left-to-right over the content.

    ``content`` is an optional (B, 2) tensor of ``[lo, hi)`` timesteps holding
    real pixels; without it the label would also be spread over ``fit_pad``'s
    padding, training the model to emit digits on padding -- worst on
    low-aspect crops, which carry the most.
    """

    def __init__(self, ignore_index: int = -100) -> None:
        super().__init__()
        self.ignore_index = ignore_index

    def forward(
        self,
        log_probs: torch.Tensor,
        padded_targets: torch.Tensor,
        target_lengths: torch.Tensor,
        input_lengths: torch.Tensor,
        content: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, c = log_probs.shape
        device = log_probs.device
        lengths = target_lengths.to(device).view(b, 1)
        ar = torch.arange(t, device=device).view(1, t)
        if content is None:
            lo = torch.zeros(b, 1, dtype=torch.long, device=device)
            hi = input_lengths.to(device).view(b, 1).clamp(min=0, max=t)
        else:
            content = content.to(device)
            lo = content[:, 0].view(b, 1).clamp(0, t - 1)
            hi = content[:, 1].view(b, 1).clamp(min=1, max=t)
        span = (hi - lo).clamp(min=1)
        pos = ((ar - lo).clamp(min=0) * lengths) // span
        pos = torch.minimum(pos, (lengths - 1).clamp(min=0))
        pos = pos.clamp(0, padded_targets.size(1) - 1)
        valid = (ar >= lo) & (ar < hi) & (lengths > 0)
        aligned = torch.where(
            valid, padded_targets.to(device).gather(1, pos), torch.full_like(pos, self.ignore_index)
        )
        return F.nll_loss(
            log_probs.reshape(-1, c), aligned.reshape(-1), ignore_index=self.ignore_index
        )


def loss_weights(epoch: int, cfg: dict) -> dict[str, float]:
    """Weights for each term at a 1-based epoch.

    The alignment warmup decays linearly to zero (it only exists to stop the
    early all-blank collapse); SGM ramps in once the visual path emits digits.
    ``finetune`` holds both at the state a converged run ends in -- re-applying
    the warmup to an aligned model cost 14 points in svtrv2.
    """
    ft = bool(cfg.get("finetune"))
    w = {"ctc": float(cfg.get("ctc_weight", 1.0))}
    warm = int(cfg.get("align_warmup_epochs", 30))
    aw = float(cfg.get("align_weight", 0.5))
    w["align"] = 0.0 if ft or warm <= 0 else aw * max(0.0, 1.0 - (epoch - 1) / warm)
    start = int(cfg.get("sgm_start_epoch", 4))
    ramp = int(cfg.get("sgm_warmup_epochs", 8))
    sw = float(cfg.get("sgm_weight", 1.0))
    if ft:
        w["sgm"] = sw
    elif epoch < start:
        w["sgm"] = 0.0
    else:
        w["sgm"] = sw * (min(1.0, (epoch - start + 1) / ramp) if ramp > 0 else 1.0)
    for name in ("lamp", "ink"):
        start = int(cfg.get(f"{name}_start_epoch", 1))
        ramp = int(cfg.get(f"{name}_warmup_epochs", 0))
        value = float(cfg.get(f"{name}_weight", 0.0))
        w[name] = (
            value
            if ft
            else (
                0.0
                if epoch < start
                else value * (min(1.0, (epoch - start + 1) / ramp) if ramp > 0 else 1.0)
            )
        )
    return w
