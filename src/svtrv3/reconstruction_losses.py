"""Core lamp-state and clean-ink reconstruction objectives."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .align import cell_posteriors
from .segments import NUM_LAMPS, text_to_lamps


def training_lamp_weights(labels) -> list[list[float]]:
    """OFF/ON inverse frequencies, training labels only, capped at 5x before normalization.

    Missing states receive weight one: their frequency cannot be estimated.
    Normalize each lamp to unit expected weight to preserve the loss scale.
    """
    counts = torch.zeros(NUM_LAMPS, 2, dtype=torch.float64)
    for label in labels:
        lamps = torch.as_tensor(text_to_lamps(label), dtype=torch.float64)
        if lamps.numel():
            counts[:, 1] += lamps.sum(0)
            counts[:, 0] += (1 - lamps).sum(0)
    if not counts.sum():
        raise ValueError("Lamp balancing requires nonempty training cell labels")
    total = counts.sum(1, keepdim=True)
    weights = (total / (2 * counts.clamp(min=1))).clamp(max=5)
    weights = torch.where((counts == 0).any(1, keepdim=True), 1.0, weights)
    weights /= (weights * counts).sum(1, keepdim=True) / total
    return weights.tolist()


class LampLoss(nn.Module):
    """Bernoulli loss over the eight lamps of a digit cell, CTC-aligned.

    The supervision is free: the label already determines every lamp, so '3'
    is `abgcd` and a following '.' sets that cell's decimal-point bit.  What is
    *not* free is knowing which timestep belongs to which cell -- CTC never
    commits to an alignment.

    Two ways to answer that, and the default is the exact one:

    ``posterior`` runs the CTC forward-backward over the ground-truth label and
    uses the occupancy posterior gamma_t(cell) from `align.py`.  The target at
    time t is then the *expected* lamp vector, ``sum_i gamma_i * lamp_i``
    renormalised by the frame's cell occupancy, and that frame's weight is the
    occupancy itself -- so a frame CTC believes is blank contributes almost
    nothing and a frame it places firmly on one cell contributes that cell's
    lamps, sharply.  No content span is needed: the posterior already knows
    where the digits are, and knows it better than a geometric estimate does.

    ``viterbi`` uses the single most probable path instead of the full
    posterior -- the maximum a posteriori alignment a frame-wise CTC regulariser
    such as DCTC uses.  It is a baseline: the soft target is only better if it
    beats this.

    ``uniform`` spreads the cells evenly across the content span.  It is kept
    because it is what the first version measured, it needs no second forward
    pass worth of bookkeeping, and it is the only option when the caller has no
    label tensor to align against.

    Both are label-constrained, which is the property that matters: the
    alignment is inferred, the *content* never is, so a wrong alignment cannot
    teach the model its own mistakes.

    Cost of the exact path, measured on a GB10: 22 ms per call, essentially
    flat in batch size because the recursion is kernel-launch bound rather than
    compute bound.  Against a step time of roughly a second that is under two
    per cent, which is why no effort went into fusing it.
    """

    def __init__(
        self,
        label_smoothing: float = 0.02,
        mode: str = "posterior",
        sharpen: float = 1.0,
        state_weights: list[list[float]] | None = None,
    ) -> None:
        super().__init__()
        if mode not in ("posterior", "uniform", "viterbi"):
            raise ValueError(f"unknown lamp alignment mode {mode!r}")
        states = torch.ones(NUM_LAMPS, 2) if state_weights is None else torch.tensor(state_weights)
        if (
            states.shape != (NUM_LAMPS, 2)
            or not torch.isfinite(states).all()
            or (states <= 0).any()
        ):
            raise ValueError("state_weights must be eight positive finite [OFF, ON] pairs")
        self.register_buffer("state_weights", states.float())
        self.smoothing = float(label_smoothing)
        self.mode = mode
        self.sharpen = float(sharpen)
        if not math.isfinite(self.smoothing) or not 0 <= self.smoothing <= 1:
            raise ValueError("label_smoothing must be finite and in [0, 1]")
        if not math.isfinite(self.sharpen) or self.sharpen <= 0:
            raise ValueError("sharpen must be finite and positive")

    # ------------------------------------------------------------- alignment
    def _uniform_weights(
        self,
        b: int,
        t: int,
        cells: int,
        cell_lengths: torch.Tensor,
        content: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor:
        """(B, T, cells) one-hot-per-frame spread of cells over the span."""
        lengths = cell_lengths.to(device).view(b, 1)
        ar = torch.arange(t, device=device).view(1, t)
        if content is None:
            lo = torch.zeros(b, 1, dtype=torch.long, device=device)
            hi = torch.full((b, 1), t, dtype=torch.long, device=device)
        else:
            content = content.to(device)
            lo = content[:, 0].view(b, 1).clamp(0, max(t - 1, 0))
            hi = content[:, 1].view(b, 1).clamp(min=1, max=t)
        span = (hi - lo).clamp(min=1)
        pos = ((ar - lo).clamp(min=0) * lengths) // span
        pos = torch.minimum(pos, (lengths - 1).clamp(min=0)).clamp(0, cells - 1)
        inside = ((ar >= lo) & (ar < hi) & (lengths > 0)).float()
        gamma = torch.zeros(b, t, cells, device=device)
        gamma.scatter_(2, pos.unsqueeze(-1), inside.unsqueeze(-1))
        return gamma

    def forward(
        self,
        lamp_logits: torch.Tensor,
        cell_lamps: torch.Tensor,
        cell_lengths: torch.Tensor,
        content: torch.Tensor | None = None,
        *,
        log_probs: torch.Tensor | None = None,
        targets: torch.Tensor | None = None,
        target_lengths: torch.Tensor | None = None,
        cell_of: torch.Tensor | None = None,
        input_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Args:
        lamp_logits: (B, T, 8)
        cell_lamps:  (B, C, 8) padded per-cell lamp vectors
        cell_lengths:(B,) number of real cells per sample
        content:     (B, 2) [lo, hi) timesteps holding real pixels
        log_probs .. cell_of: the label alignment inputs for `posterior`
                     mode; absent, the loss falls back to `uniform`.
        """
        if lamp_logits.ndim != 3 or cell_lamps.ndim != 3:
            raise ValueError("Lamp logits and targets must have shape (batch, time/cells, 8)")
        b, t, k = lamp_logits.shape
        if k != NUM_LAMPS:
            raise ValueError(f"expected {NUM_LAMPS} lamps, got {k}")
        if cell_lamps.shape[0] != b or cell_lamps.shape[2] != NUM_LAMPS:
            raise ValueError("Lamp target batch and lamp dimensions must match the logits")
        if cell_lengths.shape != (b,):
            raise ValueError("cell_lengths must contain one length per sample")
        cells = int(cell_lamps.shape[1])
        if bool(((cell_lengths < 0) | (cell_lengths > cells)).any()):
            raise ValueError("cell_lengths must be between zero and the target cell count")
        if cells == 0:
            return lamp_logits.float().sum() * 0.0
        device = lamp_logits.device
        lamps = cell_lamps.to(device).float()

        posterior = (
            self.mode in ("posterior", "viterbi")
            and log_probs is not None
            and targets is not None
            and target_lengths is not None
            and cell_of is not None
            and targets.numel() > 0
        )
        if posterior:
            gamma, _blank = cell_posteriors(
                log_probs,
                targets,
                target_lengths,
                cell_of,
                cells,
                input_lengths=input_lengths,
                hard=self.mode == "viterbi",
            )
            if self.sharpen != 1.0:
                gamma = gamma.clamp(min=0) ** self.sharpen
        else:
            gamma = self._uniform_weights(b, t, cells, cell_lengths, content, device)

        # Zero the padded cell slots, so a short label cannot be supervised by
        # whatever zeros happen to sit in the padding.
        real = (
            torch.arange(cells, device=device).view(1, cells) < cell_lengths.to(device).view(b, 1)
        ).float()
        gamma = gamma * real.unsqueeze(1)

        occupancy = gamma.sum(-1)  # (B, T)
        target = torch.bmm(gamma, lamps) / occupancy.clamp(min=1e-6).unsqueeze(-1)

        weight = occupancy
        if not posterior:
            # `uniform` carries no notion of blank, so the span mask is the
            # only thing keeping padding out of the loss.
            weight = occupancy * (cell_lengths.to(device) > 0).float().unsqueeze(1)

        # Weight the true state BEFORE smoothing. This is the expectation of
        # state-weighted BCE over cells, including fractional posterior targets.
        states = self.state_weights.to(device)
        on = target * states[:, 1]
        off = (1 - target) * states[:, 0]
        eps = self.smoothing / 2
        z = lamp_logits.float()
        loss = -(
            (on * (1 - eps) + off * eps) * F.logsigmoid(z)
            + (off * (1 - eps) + on * eps) * F.logsigmoid(-z)
        )
        # Normalised per *frame*, not per frame-and-lamp, so the term keeps the
        # scale the first version was tuned at and `lamp_weight` still means
        # what it meant.
        return (loss * weight.unsqueeze(-1)).sum() / weight.sum().clamp(min=1e-6)


class InkLoss(nn.Module):
    """Reconstruct the clean ink map from whatever the input actually was.

    The target is the ink view of the spatially aligned crop before appearance corruption, so when the input
    carries synthetic glare the network is asked for the stroke that the glare
    covered.  Pairs come free from the augmentation pipeline, which already
    produces (clean, corrupted) for every sample.
    """

    def forward(self, ink_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.dim() == 3:
            target = target.unsqueeze(1)
        if target.shape[-2:] != ink_logits.shape[-2:]:
            target = F.interpolate(
                target, size=ink_logits.shape[-2:], mode="bilinear", align_corners=False
            )
        return F.binary_cross_entropy_with_logits(ink_logits, target.clamp(0, 1))
