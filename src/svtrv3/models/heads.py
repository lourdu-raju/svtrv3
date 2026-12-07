"""Segment-state and training-only ink reconstruction heads."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..decoding.segments import NUM_LAMPS


class LampHead(nn.Module):
    """Eight Bernoulli lamps per timestep: segments a..g and the decimal point.

    A depthwise temporal convolution comes first, and it is not decoration.
    Segments `f`/`b` are the upper-left and upper-right bars of a cell and
    `e`/`c` the lower pair: they sit at *opposite horizontal edges* of the
    digit, which on this geometry are four or five timesteps apart (304px of
    canvas becomes 38 timesteps, so a digit of a seven-figure register spans
    roughly five).  A per-timestep MLP is therefore asked whether the left bar
    is lit using features from a column that may only contain the right bar.
    A kernel of five covers one cell, which is exactly the receptive field the
    question needs.

    The convolution is zero-initialised and residual, so the head begins life
    as the plain per-timestep MLP it replaces and earns the context it uses --
    the same discipline the view gate's identity bypass follows, for the same
    reason.
    """

    def __init__(
        self, dim: int, hidden: int = 0, kernel: int = 5, out_dim: int = NUM_LAMPS
    ) -> None:
        super().__init__()
        if not isinstance(dim, int) or isinstance(dim, bool) or dim < 1:
            raise ValueError("dim must be a positive integer")
        if not isinstance(kernel, int) or isinstance(kernel, bool) or kernel < 1 or kernel % 2 == 0:
            raise ValueError("Lamp temporal kernel must be a positive odd integer")
        if not isinstance(hidden, int) or isinstance(hidden, bool) or hidden < 0:
            raise ValueError("hidden must be a nonnegative integer")
        if not isinstance(out_dim, int) or isinstance(out_dim, bool) or out_dim < 1:
            raise ValueError("out_dim must be a positive integer")
        hidden = hidden or max(1, dim // 2)
        self.kernel = int(kernel)
        self.temporal = nn.Conv1d(dim, dim, self.kernel, padding=self.kernel // 2, groups=dim)
        nn.init.zeros_(self.temporal.weight)
        nn.init.zeros_(self.temporal.bias)
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, out_dim))

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """(B, T, D) -> (B, T, 8) logits."""
        ctx = self.temporal(seq.transpose(1, 2)).transpose(1, 2)
        return self.net(self.norm(seq + ctx))


class InkDecoder(nn.Module):
    """Reconstruct the clean ink map at quarter resolution.

    Deliberately small.  Its job is to force the shared features to retain
    where the stroke was, not to be a good image model; a heavy decoder would
    let the backbone off that hook by reconstructing from context instead.
    """

    def __init__(self, dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, hidden, 3, 1, 1),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.ConvTranspose2d(hidden, hidden // 2, 4, 2, 1),
            nn.GELU(),
            nn.Conv2d(hidden // 2, 1, 3, 1, 1),
        )

    def forward(self, fmap: torch.Tensor) -> torch.Tensor:
        """(B, D, h, w) -> (B, 1, 2h, 2w) logits (apply sigmoid for a map)."""
        return self.net(fmap)
