"""Seven-segment codes and Bernoulli likelihoods. Recovered from the project pre-cleanup snapshot; legal pattern scoring is a structural prior, not a guarantee of recovery."""

from __future__ import annotations

from collections.abc import Sequence

SEGMENT_NAMES: tuple[str, ...] = ("a", "b", "c", "d", "e", "f", "g", "dp")
NUM_LAMPS: int = len(SEGMENT_NAMES)

# Which segments each digit lights.  Matches the renderer the test suites use.
DIGIT_SEGMENTS: dict[str, str] = {
    "0": "abcdef",
    "1": "bc",
    "2": "abged",
    "3": "abgcd",
    "4": "fgbc",
    "5": "afgcd",
    "6": "afgcde",
    "7": "abc",
    "8": "abcdefg",
    "9": "abcfgd",
}


# Seven-segment renderings of non-digit symbols, as drawn on meters, multimeters
# and appliance displays.  Letters whose pattern equals a digit's (O=0, I=1,
# S=5, Z=2, g=9) are deliberately absent: they are unreadable by construction.
SYMBOL_SEGMENTS: dict[str, str] = {
    "-": "g",
    "E": "adefg",
    "r": "eg",
    "H": "bcefg",
    "L": "def",
    "P": "abefg",
    "A": "abcefg",
    "b": "cdefg",
    "C": "adef",
    "d": "bcdeg",
    "F": "aefg",
    "o": "cdeg",
    "n": "ceg",
    "U": "bcdef",
    "h": "cefg",
}
ALL_SEGMENTS: dict[str, str] = {**DIGIT_SEGMENTS, **SYMBOL_SEGMENTS}


def symbol_code(ch: str, dp: bool = False) -> tuple[int, ...]:
    """Lamp vector for any drawable symbol (digits included)."""
    lit = ALL_SEGMENTS[ch]
    return tuple(1 if s in lit else 0 for s in SEGMENT_NAMES[:7]) + (int(dp),)


def lamp_code(ch: str, dp: bool = False) -> tuple[int, ...]:
    """Lamp vector for one digit cell: 7 segments plus the decimal point."""
    lit = DIGIT_SEGMENTS.get(ch, "")
    return tuple(1 if s in lit else 0 for s in SEGMENT_NAMES[:7]) + (int(dp),)


# Every legal cell state: ten digits, each with the point off and on.
LEGAL: dict[tuple[int, ...], tuple[str, bool]] = {}
for _d in DIGIT_SEGMENTS:
    for _dp in (False, True):
        LEGAL[lamp_code(_d, _dp)] = (_d, _dp)


# Dense form of the legal set, for scoring without a Python loop.  The decoder
# evaluates every legal state at every emitted cell, so this runs hundreds of
# thousands of times on a full benchmark and the loop version dominated it.
LEGAL_STATES: tuple[tuple[str, bool], ...] = tuple(LEGAL.values())
_LEGAL_CODES_LIST: tuple[tuple[int, ...], ...] = tuple(LEGAL.keys())


# The ten digits over segments a..g only.  Under the per-lamp Bernoulli model
# the decimal point contributes an additive term that is identical for every
# digit, so the joint argmax over all twenty legal states factors exactly into
# "which digit do the segments say" and "is the point lamp lit".  Scoring the
# two separately is not an approximation -- it is the same answer, with the
# point left on its own threshold where its much weaker training signal can be
# held to a stricter standard.
DIGIT_ORDER: tuple[str, ...] = tuple(DIGIT_SEGMENTS)


def _legal_matrix():
    import numpy as np

    return np.asarray(_LEGAL_CODES_LIST, dtype=np.float32)


def _digit_matrix():
    import numpy as np

    return np.asarray([lamp_code(d)[:7] for d in DIGIT_ORDER], dtype=np.float32)


def digit_logliks(lamp_prob, eps: float = 1e-6):
    """Log-likelihood of each of the ten digits, from segments a..g alone.

    Accepts a single (8,) or (7,) vector or a batch, and returns ``(..., 10)``
    aligned with `DIGIT_ORDER`.  The decimal-point lamp is ignored: it says
    nothing about which digit this is.
    """
    import numpy as np

    p = np.clip(np.asarray(lamp_prob, dtype=np.float32)[..., :7], eps, 1.0 - eps)
    codes = _digit_matrix()  # (10, 7)
    return np.log(p) @ codes.T + np.log1p(-p) @ (1.0 - codes).T


def is_legal(code: Sequence[int]) -> bool:
    return tuple(int(c) for c in code) in LEGAL


def decode_cell(code: Sequence[int]) -> tuple[str, bool] | None:
    """Exact lamp pattern -> (digit, decimal_point), or None if illegal."""
    return LEGAL.get(tuple(int(c) for c in code))


def hamming(a: Sequence[int], b: Sequence[int]) -> int:
    return sum(int(x) != int(y) for x, y in zip(a, b, strict=True))


def state_logliks(lamp_prob, eps: float = 1e-6):
    """Log-likelihood of every legal cell state under per-lamp Bernoullis.

    Weighting a disagreement by *how sure* that lamp was is the whole point: a
    lamp sitting at 0.5 -- the glare case -- costs almost nothing to flip, while
    a confident lamp resists.  A character softmax throws that asymmetry away,
    because all twelve of its outputs are legal by construction.

    Accepts a single (8,) vector or a batch of them, and returns an array
    shaped ``(..., 20)`` aligned with `LEGAL_STATES`.
    """
    import numpy as np

    p = np.clip(np.asarray(lamp_prob, dtype=np.float32), eps, 1.0 - eps)
    codes = _legal_matrix()  # (20, 8)
    on, off = np.log(p), np.log1p(-p)
    return on @ codes.T + off @ (1.0 - codes).T  # (..., 20)


def legal_mass(lamp_prob, eps: float = 1e-6):
    """How much probability the lamp head puts on the legal set at all.

    Under the per-lamp Bernoulli model the 128 segment patterns partition the
    probability exactly, so summing the ten legal ones gives a number in [0, 1]
    that answers a question the digit likelihoods cannot: **is this cell even a
    seven-segment digit?**

    That matters because a register is not always a clean seven-segment render.
    It may be dot-matrix, a printed wheel, or a glyph style the lamp head has
    never been shown, and on those the head can be confidently wrong rather than
    merely uncertain -- which is the one failure a likelihood ratio between
    digits cannot detect, since it only ever compares legal states to each
    other.  When the observed pattern sits far from every legal state this mass
    collapses, and the decoder scales the lamp evidence down with it.

    So the lamp head is evidence, never a constraint: it earns its influence per
    cell, and on a display it does not understand it quietly stops voting.

    Accepts a single (8,) or (7,) vector or a batch; returns shape ``(...)``.
    """
    import numpy as np

    return np.exp(digit_logliks(lamp_prob, eps)).sum(axis=-1)


def repair(lamp_prob: Sequence[float], *, min_margin: float = 0.0) -> tuple[str, bool, float, int]:
    """Nearest legal cell state under per-lamp Bernoulli probabilities.

    Returns ``(digit, decimal_point, margin, flipped)`` where ``margin`` is the
    log-likelihood gap to the runner-up and ``flipped`` is the number of lamps
    that disagree with the observed rounding. Raises ``ValueError`` when the
    evidence does not meet ``min_margin`` rather than accepting a weak repair.
    """
    import numpy as np

    if not np.isfinite(min_margin) or min_margin < 0:
        raise ValueError("min_margin must be finite and nonnegative")
    probabilities = np.asarray(lamp_prob, dtype=np.float32)
    if probabilities.shape != (NUM_LAMPS,) or not np.isfinite(probabilities).all():
        raise ValueError("repair requires eight finite lamp probabilities")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("lamp probabilities must be in [0, 1]")
    ll = state_logliks(probabilities)
    order = np.argsort(-ll)
    best, runner = int(order[0]), int(order[1]) if ll.shape[-1] > 1 else int(order[0])
    digit, dp = LEGAL_STATES[best]
    observed = [1 if float(x) >= 0.5 else 0 for x in lamp_prob]
    margin = float(ll[best] - ll[runner]) if runner != best else 1.0
    if margin < min_margin:
        raise ValueError(f"Lamp repair margin {margin:.6g} is below min_margin {min_margin:.6g}")
    return digit, dp, margin, hamming(observed, _LEGAL_CODES_LIST[best])


def text_to_cells(text: str) -> list[tuple[str, bool]]:
    """'004549.4' -> [('0',F),('0',F),('4',F),('5',F),('4',T),('9',F)...].

    A '.' is folded into the preceding digit as its decimal-point lamp, which
    is where it lives on the display.  A leading '.' has no cell to attach to
    and is dropped rather than inventing one.
    """
    cells: list[tuple[str, bool]] = []
    for ch in text:
        if ch == ".":
            if cells:
                d, _ = cells[-1]
                cells[-1] = (d, True)
            continue
        if ch in DIGIT_SEGMENTS:
            cells.append((ch, False))
    return cells


def cells_to_text(cells: Sequence[tuple[str, bool]]) -> str:
    """Inverse of `text_to_cells`."""
    return "".join(d + ("." if dp else "") for d, dp in cells)


def text_to_lamps(text: str) -> list[tuple[int, ...]]:
    """Per-cell lamp vectors for a label string -- the free supervision.

    The label already determines every lamp, so the lamp head needs no new
    annotation: '3' is `abgcd`, and a following '.' sets that cell's dp bit.
    """
    return [lamp_code(d, dp) for d, dp in text_to_cells(text)]


def char_to_cell(text: str) -> list[int]:
    """Map each character of a CTC label onto the digit cell it describes.

    The two sequences are not the same length and never were: CTC sees '.' as
    its own character, while a lamp target sees it as the decimal-point *bit* of
    the digit beside it.  So '004549.4' is eight CTC characters over seven
    cells, and the '.' at position 6 belongs to cell 5::

        chars  0  0  4  5  4  9  .  4
        cells  0  1  2  3  4  5  5  6

    This is what lets CTC's alignment posterior be regrouped onto cells without
    the decimal point stealing occupancy from the digit it sits on.  A leading
    '.' has no cell to attach to; it maps to cell 0, which is where
    `text_to_cells` drops it, so the two stay consistent.
    """
    out: list[int] = []
    cells = 0
    for ch in text:
        if ch == ".":
            out.append(max(cells - 1, 0))
            continue
        if ch in DIGIT_SEGMENTS:
            out.append(cells)
            cells += 1
        else:
            out.append(max(cells - 1, 0))
    return out


def num_cells(text: str) -> int:
    """Number of digit cells in a label -- its characters minus its points."""
    return sum(1 for ch in text if ch in DIGIT_SEGMENTS)
