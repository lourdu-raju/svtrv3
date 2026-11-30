"""Recognition metrics independent of the training loop."""

from __future__ import annotations

import math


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
    return {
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
