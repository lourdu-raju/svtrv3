"""Greedy CTC decoding for the 9-view reader.

This is exactly the plain path of the old ``RepairDecoder`` (``lamp_probs=None``)
-- the decoding every 9-view number so far was measured with -- minus the lamp
fusion the 9-view never had a head for.

* Decoding works on **runs**: maximal stretches of frames sharing an argmax.
  Blank runs are dropped; two runs of the same class separated by a blank stay
  separate, so ``1 _ 1`` is two digits.
* A digit's confidence is the renormalised geometric mean of the character
  distribution over its run, read at the run's class -- steadier than the
  single-frame max.
* The decimal point is structural: a '.' run is folded onto the digit cell it
  follows (the cell's confidence becomes the lower of the two), and a '.'
  before any digit is dropped.

``confidence`` is the minimum over cells: one shaky digit makes the whole
reading uncertain.  It catches hesitant errors, not confidently wrong ones.
"""

from __future__ import annotations

import numpy as np

from .config import BLANK_IDX, CHARSET
from .repair import RepairDecoder as RepairDecoder


def _runs(idx: np.ndarray, blank: int) -> list[tuple[int, int, int]]:
    """Maximal stretches of equal argmax, as ``(class, start, stop)``; blanks dropped."""
    out: list[tuple[int, int, int]] = []
    t, n = 0, len(idx)
    while t < n:
        c = int(idx[t])
        stop = t + 1
        while stop < n and int(idx[stop]) == c:
            stop += 1
        if c != blank:
            out.append((c, t, stop))
        t = stop
    return out


def _logsumexp(x: np.ndarray) -> float:
    m = float(x.max())
    return m + float(np.log(np.exp(x - m).sum()))


class CTCDecoder:
    """(T, C) log-probabilities -> reading, per-digit confidences."""

    def __init__(
        self, charset: str = CHARSET, blank: int = BLANK_IDX, dot_bias: float = 0.0
    ) -> None:
        self.charset = charset
        self.blank = blank
        self.i2c = {i + 1: c for i, c in enumerate(charset)}
        # The '.' class, and a confidence correction added to its logit before
        # the argmax. The model predicts the decimal point but is slightly
        # under-confident (typically 2nd place at ~0.36), so plain argmax drops
        # it; a small positive bias recovers it without affecting non-decimal
        # reads, where the '.' probability is ~0 and the bias cannot flip it.
        self.dot_idx = charset.index(".") + 1 if "." in charset else None
        self.dot_bias = float(dot_bias)

    def decode(self, log_probs: np.ndarray, dot_bias: float | None = None) -> dict[str, object]:
        log_probs = np.asarray(log_probs, dtype=np.float32)
        bias = self.dot_bias if dot_bias is None else float(dot_bias)
        if bias and self.dot_idx is not None:
            scores = log_probs.copy()
            scores[:, self.dot_idx] += bias  # steer the argmax only;
            idx = scores.argmax(-1)  # confidence stays on the
        else:  # true (unbiased) logits
            idx = log_probs.argmax(-1)
        cells: list[list[object]] = []  # [digit, has_point, confidence]
        for cls, lo, hi in _runs(idx, self.blank):
            ch = self.i2c.get(cls, "")
            if not ch:
                continue
            m = log_probs[lo:hi].mean(0)
            lp = m - _logsumexp(m)
            conf = float(np.exp(lp[cls]))
            if ch == ".":
                if cells:
                    cells[-1][1] = True
                    cells[-1][2] = min(float(cells[-1][2]), conf)
                continue
            cells.append([ch, False, conf])
        text = "".join(str(d) + ("." if dp else "") for d, dp, _ in cells)
        confs = [float(c) for _, _, c in cells]
        return {"text": text, "confidence": min(confs) if confs else 0.0, "char_confidences": confs}

    def decode_batch(self, log_probs: np.ndarray) -> list[dict[str, object]]:
        return [self.decode(log_probs[b]) for b in range(log_probs.shape[0])]
