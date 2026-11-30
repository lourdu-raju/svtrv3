"""Character decoding fused with per-cell segment evidence."""

from __future__ import annotations

import numpy as np

from .segments import DIGIT_ORDER, digit_logliks, legal_mass, repair


def _runs(idx: np.ndarray, blank: int) -> list[tuple[int, int, int]]:
    """Maximal stretches of equal argmax, as ``(class, start, stop)``.

    This is the CTC collapse written so the span survives it.  Blank runs are
    dropped, and two runs of the same class separated by a blank stay separate
    -- which is what makes `1 1` two digits and not one.
    """
    out: list[tuple[int, int, int]] = []
    t = 0
    n = len(idx)
    while t < n:
        c = int(idx[t])
        stop = t + 1
        while stop < n and int(idx[stop]) == c:
            stop += 1
        if c != blank:
            out.append((c, t, stop))
        t = stop
    return out


class RepairDecoder:
    """Greedy CTC contraction with per-cell lamp evidence fused in."""

    def __init__(
        self,
        charset: str = "0123456789.",
        blank: int = 0,
        mode: str = "fuse",
        lamp_weight: float = 0.30,
        margin: float = 1.5,
        ctc_trust: float = 0.90,
        pool_radius: int = 1,
        dp_min: float = 0.5,
        dp_trust: float = 0.35,
        trust_legality: bool = True,
        enable: bool = True,
        repair_margin: float = 0.5,
    ) -> None:
        if mode not in ("fuse", "threshold"):
            raise ValueError(f"unknown decode mode {mode!r}")
        self.charset = charset
        self.blank = blank
        self.mode = mode
        self.lamp_weight = float(lamp_weight)
        self.margin = float(margin)
        self.ctc_trust = float(ctc_trust)
        self.pool_radius = int(pool_radius)
        self.dp_min = float(dp_min)
        self.dp_trust = float(dp_trust)
        self.trust_legality = bool(trust_legality)
        self.enable = bool(enable)
        self.repair_margin = float(repair_margin)
        if not np.isfinite(self.repair_margin) or self.repair_margin < 0:
            raise ValueError("repair_margin must be finite and nonnegative")
        self.i2c = {i + 1: c for i, c in enumerate(charset)}
        self.c2i = {c: i + 1 for i, c in enumerate(charset)}
        # Column of each digit in the character distribution, so the two scores
        # can be added without a dict lookup per candidate.
        self._digit_cols = np.asarray([self.c2i.get(d, 0) for d in DIGIT_ORDER], dtype=np.int64)

    # ----------------------------------------------------------------- pools
    def _pool_chars(self, log_probs: np.ndarray, lo: int, hi: int) -> np.ndarray:
        """Renormalised geometric mean of the character distribution on a run."""
        m = log_probs[lo:hi].mean(0)
        return m - _logsumexp(m)

    def _pool_lamps(self, lamp_probs: np.ndarray, lo: int, hi: int) -> np.ndarray:
        """Mean lamp *logit* over the run, widened by `pool_radius`.

        Pooling in logit space is a product of Bernoullis, so frames agree
        multiplicatively and a single glare-wrecked frame cannot carry the cell.
        The run is widened because the lamp signal is spatially smooth while the
        CTC spike is not: the frames just outside the spike still show the digit.
        """
        r = self.pool_radius
        a = max(0, lo - r)
        b = min(lamp_probs.shape[0], hi + r)
        p = np.clip(lamp_probs[a:b], 1e-6, 1 - 1e-6)
        logit = np.log(p) - np.log1p(-p)
        return 1.0 / (1.0 + np.exp(-logit.mean(0)))

    # ---------------------------------------------------------------- decode
    def decode(
        self, log_probs: np.ndarray, lamp_probs: np.ndarray | None = None, *, dot_bias: float = 0.0
    ) -> dict[str, object]:
        """Decode one sample.

        Args:
            log_probs:  (T, C) log-softmax over the charset, blank at index 0
            lamp_probs: (T, 8) per-lamp probabilities, or None to decode plainly

        Returns the text, a per-cell confidence, the overall minimum, and -- when
        lamps are present -- what the fusion changed and why.
        """
        log_probs = np.asarray(log_probs, dtype=np.float32)
        scores = log_probs.copy()
        if "." in self.c2i:
            scores[:, self.c2i["."]] += dot_bias
        idx = scores.argmax(-1)
        use_lamps = (
            self.enable and lamp_probs is not None and (self.mode != "fuse" or self.lamp_weight > 0)
        )
        if use_lamps:
            lamp_probs = np.asarray(lamp_probs, dtype=np.float32)

        cells: list[list[object]] = []  # [digit, dp, confidence]
        repairs: list[dict[str, object]] = []
        lamp_rows: list[np.ndarray] = []
        masses: list[float] = []

        for cls, lo, hi in _runs(idx, self.blank):
            ch = self.i2c.get(cls, "")
            if not ch:
                continue
            lp = self._pool_chars(log_probs, lo, hi)

            if ch == ".":
                # A point CTC actually emitted belongs to the cell before it,
                # which is where it sits on the glass.  Treated as settled.
                if cells:
                    cells[-1][1] = True
                    cells[-1][2] = min(float(cells[-1][2]), float(np.exp(lp[cls])))
                continue

            conf = float(np.exp(lp[cls]))
            dp = False
            if not use_lamps:
                cells.append([ch, dp, conf])
                continue

            lamps = self._pool_lamps(lamp_probs, lo, hi)
            lamp_rows.append(lamps)
            masses.append(float(legal_mass(lamps)))
            if self.mode == "fuse":
                ch, dp, conf, info = self._fuse(ch, conf, lp, lamps)
            else:
                ch, dp, conf, info = self._threshold(ch, conf, lamps)
            if info is not None:
                info["timesteps"] = [int(lo), int(hi)]
                repairs.append(info)
            cells.append([ch, dp, conf])

        text = "".join(str(d) + ("." if dp else "") for d, dp, _c in cells)
        confs = [float(c) for _d, _dp, c in cells]
        return {
            "text": text,
            "confidence": min(confs) if confs else 0.0,
            "char_confidences": confs,
            "cell_lamps": [row.tolist() for row in lamp_rows],
            "legal_mass": masses,
            # Both summaries, because they answer different questions and
            # the gate wants the second.  `min` is one cell the lamp head
            # could not read; `median` is whether it understood the display
            # at all.  A single glare-hit cell should not condemn a reading
            # -- that is what per-cell confidence is for -- but a register
            # the head cannot parse anywhere means the fused answer had no
            # second opinion behind it.
            #
            # None, not 0.0, when the lamps were never consulted: zero is a
            # claim ("I did not recognise this"), and a plain CTC decode
            # has not made it.  Conflating the two rejected every plain
            # reading outright.
            "min_legal_mass": (min(masses) if masses else None),
            "legal_mass_median": (float(np.median(masses)) if masses else None),
            "repairs": repairs,
        }

    # ------------------------------------------------------------ strategies
    def _fuse(
        self, ch: str, conf: float, lp: np.ndarray, lamps: np.ndarray
    ) -> tuple[str, bool, float, dict[str, object] | None]:
        """Additive evidence over the ten digits, with the point on its own.

        The point is held to a threshold rather than fused, because its lamp
        is the one with almost no positive examples in a register of integers:
        letting a weakly trained lamp insert a decimal is a much worse failure
        than missing one, and the hardest to notice downstream.

        It is also gated on `dp_trust`, and that is not belt-and-braces -- it
        is a measured bug.  An untrained lamp head sits near 0.5 on every lamp,
        so a bare `p >= 0.5` test is a coin flip, and a smoke run decoded 0.0%
        exact against 58.8% for plain CTC: a spurious decimal landed in roughly
        half the cells.  The digits were unharmed, because their vote is
        already scaled by legal mass.  The point now shares that gate, so a
        lamp head that does not recognise the display cannot punctuate it
        either.
        """
        ll = digit_logliks(lamps)  # (10,)
        # Scale the lamp vote by how much probability the head put on the legal
        # set at all.  On a cell it recognises as seven-segment this is near 1
        # and nothing changes; on a display it does not understand it collapses
        # and the lamp term vanishes, leaving plain CTC.  A likelihood ratio
        # between digits cannot do this, because it only ever compares legal
        # states to each other and is therefore blind to "none of these".
        mass = float(legal_mass(lamps)) if self.trust_legality else 1.0
        weight = self.lamp_weight * mass
        score = lp[self._digit_cols] + weight * ll
        post = _softmax(score)
        best = int(score.argmax())
        digit = DIGIT_ORDER[best]
        dp = bool(lamps.shape[0] > 7 and mass >= self.dp_trust and lamps[7] >= self.dp_min)
        fused_conf = float(post[best])
        info = None
        if digit != ch and self.repair_margin > 0:
            lamp_best = int(ll.argmax())
            lamp_gap = float(ll[lamp_best] - np.partition(ll, -2)[-2])
            # A fused winner alone is insufficient: the independent lamp
            # evidence must agree decisively, and strong CTC stays protected.
            if (
                DIGIT_ORDER[lamp_best] != digit
                or lamp_gap < self.repair_margin
                or conf >= self.ctc_trust
            ):
                return ch, dp, conf, None
        if digit != ch:
            info = dict(
                ctc=ch,
                lamps=digit,
                ctc_conf=round(conf, 4),
                fused_conf=round(fused_conf, 4),
                legal_mass=round(mass, 4),
                lamp_margin=round(float(ll.max() - np.partition(ll, -2)[-2]), 3),
            )
        return digit, dp, fused_conf, info

    def _threshold(
        self, ch: str, conf: float, lamps: np.ndarray
    ) -> tuple[str, bool, float, dict[str, object] | None]:
        """The first version's behaviour, kept so the change is measurable."""
        digit, lamp_dp, margin, _flipped = repair(lamps)
        trusted = margin >= self.margin and float(legal_mass(lamps)) >= self.dp_trust
        info = None
        dp = bool(lamp_dp) and bool(lamps[7] >= self.dp_min) if trusted else False
        if trusted and conf < self.ctc_trust and digit != ch:
            info = dict(
                ctc=ch, lamps=digit, ctc_conf=round(conf, 4), margin=round(float(margin), 3)
            )
            ch = digit
            conf = max(conf, min(0.99, conf + 0.1))
        return ch, dp, conf, info

    def decode_batch(
        self, log_probs: np.ndarray, lamp_probs: np.ndarray | None = None
    ) -> list[dict[str, object]]:
        out = []
        for b in range(log_probs.shape[0]):
            lp = None if lamp_probs is None else lamp_probs[b]
            out.append(self.decode(log_probs[b], lp))
        return out


def _logsumexp(x: np.ndarray) -> float:
    m = float(x.max())
    return m + float(np.log(np.exp(x - m).sum()))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()
