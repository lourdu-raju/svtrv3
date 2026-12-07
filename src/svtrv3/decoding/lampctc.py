"""Factorized lamp-pattern CTC: blank plus all 256 eight-lamp codes. This is a project-specific extension of standard CTC, not a published accuracy claim."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .segments import (
    ALL_SEGMENTS,
    DIGIT_SEGMENTS,
    NUM_LAMPS,
    symbol_code,
)
from .segments import SYMBOL_SEGMENTS as SYMBOL_SEGMENTS

NUM_CODES: int = 1 << NUM_LAMPS  # 256
NUM_CLASSES: int = 1 + NUM_CODES  # blank + every pattern


def code_of(symbol: str, dp: bool = False) -> tuple[int, ...]:
    return symbol_code(symbol, dp)


def symbol_cells(text: str) -> list[tuple[str, bool]]:
    """Like `segments.text_to_cells`, but for every symbol the lamps can draw.

    `text_to_cells` keeps digits only and silently drops anything else, which is
    right for a digit corpus and wrong here: '04-1' must stay four cells, not
    become '041'.  A '.' is folded into the cell before it; a character no
    seven-segment display can draw raises instead of vanishing.
    """
    cells: list[tuple[str, bool]] = []
    for ch in text:
        if ch == ".":
            if cells:
                cells[-1] = (cells[-1][0], True)
            continue
        if ch not in ALL_SEGMENTS:
            raise ValueError(f"{ch!r} has no seven-segment pattern")
        cells.append((ch, False))
    return cells


def code_index(code: Sequence[int]) -> int:
    """Lamp k is bit k; the index is the pattern read as a binary number."""
    return sum(int(c) << k for k, c in enumerate(code))


def codebook(device=None, dtype=torch.float32) -> torch.Tensor:
    """(256, 8): row i holds the lamp pattern whose index is i."""
    i = torch.arange(NUM_CODES, device=device)
    return ((i.view(-1, 1) >> torch.arange(NUM_LAMPS, device=device)) & 1).to(dtype)


def lamp_ctc_log_probs(logits: torch.Tensor) -> torch.Tensor:
    """(..., 9) logits -> (..., 257) normalised log-probabilities, in fp32.

    Computed with log-sigmoids rather than by taking logs of products, so
    nothing underflows when a lamp is very sure.
    """
    if logits.ndim < 2 or logits.shape[-1] != 9:
        raise ValueError("Lamp CTC logits must end in nine channels: blank + eight lamps")
    with torch.autocast(device_type=logits.device.type, enabled=False):
        logits = logits.float()
        b, z = logits[..., :1], logits[..., 1:]
        cb = codebook(logits.device)
        on, off = F.logsigmoid(z), F.logsigmoid(-z)  # (..., 8)
        cells = on @ cb.t() + off @ (1.0 - cb).t()  # (..., 256)
        return torch.cat([F.logsigmoid(b), F.logsigmoid(-b) + cells], dim=-1)


def cell_class_targets(cell_lamps: torch.Tensor, cell_lengths: torch.Tensor) -> torch.Tensor:
    """(B, C, 8) lamp vectors + lengths -> concatenated CTC class targets."""
    bits = (cell_lamps > 0.5).long()
    idx = 1 + (bits << torch.arange(NUM_LAMPS, device=bits.device)).sum(-1)  # (B, C)
    keep = torch.arange(idx.shape[1], device=idx.device).view(1, -1) < cell_lengths.to(
        idx.device
    ).view(-1, 1)
    return idx[keep]


class LampCTCLoss(nn.Module):
    """Standard CTC over the 257-class factorised distribution."""

    def forward(
        self, logits: torch.Tensor, cell_lamps: torch.Tensor, cell_lengths: torch.Tensor
    ) -> torch.Tensor:
        if logits.ndim != 3 or cell_lamps.ndim != 3 or cell_lamps.shape[2] != NUM_LAMPS:
            raise ValueError("Expected logits (B, T, 9) and lamp targets (B, cells, 8)")
        if cell_lamps.shape[0] != logits.shape[0] or cell_lengths.shape != (logits.shape[0],):
            raise ValueError("Lamp CTC target batch dimensions must match logits")
        if (cell_lengths != cell_lengths.long()).any() or (
            (cell_lengths < 0) | (cell_lengths > cell_lamps.shape[1])
        ).any():
            raise ValueError("Lamp CTC cell lengths must be valid integer counts")
        bits = cell_lamps.to(logits.device)
        lengths = cell_lengths.to(logits.device).long()
        real = torch.arange(bits.shape[1], device=bits.device)[None] < lengths[:, None]
        if not ((bits[real] == 0) | (bits[real] == 1)).all():
            raise ValueError("Lamp CTC targets must be binary lamp states")
        same = (bits[:, 1:] == bits[:, :-1]).all(-1)
        repeats = (same & real[:, 1:]).sum(-1)
        if logits.shape[1] == 0 or (lengths + repeats > logits.shape[1]).any():
            raise ValueError("Lamp CTC has insufficient timesteps for cells and repeated patterns")
        lp = lamp_ctc_log_probs(logits)  # (B, T, 257)
        b, t, _ = lp.shape
        device = lp.device
        lengths = cell_lengths.to(device).long()
        targets = cell_class_targets(cell_lamps.to(device), lengths)
        input_lengths = torch.full((b,), t, dtype=torch.long, device=device)
        return F.ctc_loss(
            lp.permute(1, 0, 2),
            targets,
            input_lengths,
            lengths,
            blank=0,
            reduction="mean",
            zero_infinity=True,
        )


def _logsumexp(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=axis, keepdims=True))).squeeze(axis)


class LampCTCDecoder:
    """Greedy CTC decoding restricted to a chosen legal set of patterns.

    ``symbols`` is the vocabulary to read; each symbol is allowed with and
    without the point lamp.  Returns, per reading, the text, a per-cell
    confidence (the peak probability of the cell's class along its run, after
    renormalising over the legal set) and the per-cell *legal share*: of the
    probability the frame gave to "some cell", the fraction on legal patterns.
    A low legal share means the lamps formed a pattern the vocabulary does not
    contain -- the unseen-symbol and damaged-segment signal.
    """

    def __init__(
        self,
        symbols: Iterable[str] = DIGIT_SEGMENTS,
        allow_point: bool = True,
        dot_bias: float = 0.0,
    ) -> None:
        self.entries: list[tuple[int, str, bool]] = []
        self.dot_bias = float(dot_bias)
        for s in symbols:
            for dp in (False, True) if allow_point else (False,):
                self.entries.append((1 + code_index(code_of(s, dp)), s, dp))
        self.cols = np.asarray([0] + [c for c, _, _ in self.entries], dtype=np.int64)
        self.point_cols = np.asarray(
            [i + 1 for i, (_cls, _sym, dp) in enumerate(self.entries) if dp], dtype=np.int64
        )

    def decode(self, logits: np.ndarray) -> dict[str, object]:
        lp = lamp_ctc_log_probs(torch.from_numpy(np.asarray(logits, np.float32))).numpy()
        sub = lp[:, self.cols]
        sub = sub - _logsumexp(sub, axis=1)[:, None]  # renormalise
        scores = sub
        if self.dot_bias:
            scores = sub.copy()
            scores[:, self.point_cols] += self.dot_bias
        idx = scores.argmax(1)
        nonblank = _logsumexp(lp[:, 1:], axis=1)  # log P(some cell)
        legal = _logsumexp(lp[:, self.cols[1:]], axis=1)
        text, conf, share = [], [], []
        t, n = 0, len(idx)
        while t < n:
            k = int(idx[t])
            stop = t + 1
            while stop < n and int(idx[stop]) == k:
                stop += 1
            if k != 0:
                _cls, sym, dp = self.entries[k - 1]
                best = t + int(sub[t:stop, k].argmax())
                text.append(sym + ("." if dp else ""))
                conf.append(float(np.exp(sub[best, k])))
                share.append(float(np.exp(legal[best] - nonblank[best])))
            t = stop
        return {
            "text": "".join(text),
            "char_confidences": conf,
            "confidence": min(conf) if conf else 0.0,
            "legal_share": share,
        }
