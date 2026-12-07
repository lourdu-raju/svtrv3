"""Recognition metrics independent of the training loop."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


def checkpoint_rank(metrics: dict[str, float]) -> tuple[float, float, float]:
    """Prefer exact match, then lower CER, then lower validation CTC loss."""
    values = (metrics["exact"], -metrics["cer"], -metrics["loss"])
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Checkpoint selection requires finite validation metrics")
    return values


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a or not b:
        return len(a) or len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def compute_metrics(preds: list[str], gts: list[str]) -> dict[str, float]:
    """Exact match, edit-distance character accuracy, CER."""
    n = max(len(gts), 1)
    exact = sum(p == g for p, g in zip(preds, gts, strict=True)) / n
    edits = sum(_levenshtein(p, g) for p, g in zip(preds, gts, strict=True))
    chars = max(sum(len(g) for g in gts), 1)
    pred_digits = ["".join(c for c in text if c.isdigit()) for text in preds]
    true_digits = ["".join(c for c in text if c.isdigit()) for text in gts]
    repeated = [
        i
        for i, text in enumerate(true_digits)
        if any(a == b for a, b in zip(text, text[1:], strict=False))
    ]

    def points(text):
        position, result = -1, set()
        for character in text:
            if character.isdigit():
                position += 1
            elif character == ".":
                result.add(position)
        return result

    predicted_points, true_points = [points(p) for p in preds], [points(g) for g in gts]
    tp = sum(len(p & g) for p, g in zip(predicted_points, true_points, strict=True))
    return {
        "digit_count_error_rate": sum(
            len(p) != len(g) for p, g in zip(pred_digits, true_digits, strict=True)
        )
        / n,
        "repeated_digit_exact": sum(preds[i] == gts[i] for i in repeated) / max(len(repeated), 1),
        "repeated_digit_n": float(len(repeated)),
        # Positions are indexed by preceding digit; count errors can move a point.
        "decimal_position_precision": tp / max(sum(map(len, predicted_points)), 1),
        "decimal_position_recall": tp / max(sum(map(len, true_points)), 1),
        "decimal_position_n": float(sum(map(len, true_points))),
        "exact": exact,
        "char_acc": 1 - edits / chars,
        "cer": edits / chars,
        "n": float(len(gts)),
        "blank_rate": sum(not prediction for prediction in preds) / n,
    }


def digits_norm(s: str) -> str:
    """Benchmark metric: digits only, '.' dropped, leading zeros stripped."""
    digits = "".join(c for c in s if c.isdigit())
    if not digits:
        return ""
    return digits.lstrip("0") or "0"


def _share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def _accept_threshold(ranked: list[tuple[float, bool]], target: float) -> dict[str, Any]:
    """Lowest cut-off whose accepted readings are at least ``target`` accurate.

    ``ranked`` is sorted by descending confidence.  A cut-off accepts every
    reading at or above it, so tied confidences are accepted or rejected
    together; the lowest qualifying cut-off is the one that sends the fewest
    readings to review.
    """
    found: dict[str, Any] = {
        "target": target,
        "threshold": None,
        "accepted": None,
        "accuracy": None,
    }
    right = 0
    for index, (confidence, correct) in enumerate(ranked, 1):
        right += correct
        tie_continues = index < len(ranked) and ranked[index][0] == confidence
        if not tie_continues and right >= target * index - 1e-12:
            found.update(threshold=confidence, accepted=index / len(ranked), accuracy=right / index)
    return found


def confidence_report(
    confidences: Sequence[float],
    correct: Sequence[bool],
    targets: Sequence[float] = (0.90, 0.95, 0.98, 0.99),
    bins: int = 10,
) -> dict[str, Any]:
    """How far confidence can be trusted, and where to set a review threshold.

    Confidence is an uncalibrated minimum over characters, so "0.9" does not
    mean "90% right".  This measures what it does mean on labelled data: a
    reliability table over equal-width bins, the expected calibration error
    (count-weighted gap between mean confidence and accuracy), and for each
    target accuracy the lowest "accept if confidence >=" cut-off that reaches
    it with the share of readings it accepts (``None`` when no cut-off does).
    Non-finite confidences count as 0 so they always fall to review.
    """
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct must have the same length")
    pairs = [
        (min(max(float(c), 0.0), 1.0) if math.isfinite(c) else 0.0, bool(ok))
        for c, ok in zip(confidences, correct, strict=True)
    ]
    total = len(pairs)
    grouped: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    for pair in pairs:
        grouped[min(int(pair[0] * bins), bins - 1)].append(pair)
    table = []
    ece = 0.0
    for index, members in enumerate(grouped):
        count = len(members)
        mean = sum(c for c, _ in members) / count if count else None
        accuracy = _share(sum(ok for _, ok in members), count)
        if mean is not None and accuracy is not None:
            ece += count / total * abs(accuracy - mean)
        table.append(
            {
                "low": index / bins,
                "high": (index + 1) / bins,
                "count": count,
                "mean_confidence": mean,
                "accuracy": accuracy,
            }
        )
    ranked = sorted(pairs, key=lambda pair: -pair[0])
    return {
        "n": total,
        "ece": ece,
        "reliability": table,
        "thresholds": [_accept_threshold(ranked, float(target)) for target in targets],
    }


def head_agreement(agree: Sequence[bool], correct: Sequence[bool]) -> dict[str, Any]:
    """Exact-match accuracy split by whether the two reading heads gave the same text.

    Disagreement between independently decoded heads is a review signal that
    does not depend on confidence calibration.
    """
    pairs = list(zip(agree, correct, strict=True))
    agreed = [ok for same, ok in pairs if same]
    differed = [ok for same, ok in pairs if not same]
    return {
        "rate": _share(len(agreed), len(pairs)),
        "exact_when_agree": _share(sum(agreed), len(agreed)),
        "exact_when_disagree": _share(sum(differed), len(differed)),
        "n_agree": len(agreed),
        "n_disagree": len(differed),
    }
