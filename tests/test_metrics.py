"""Regression coverage for empty readings receiving zero-digit credit."""

import pytest

from svtrv3.engine.metrics import checkpoint_rank, compute_metrics, digits_norm


@pytest.mark.parametrize("reading", ["", ".", "..."])
def test_missing_digits_do_not_normalize_to_zero(reading):
    assert digits_norm(reading) == ""
    assert digits_norm(reading) != digits_norm("000.0")


@pytest.mark.parametrize("reading,expected", [("000", "0"), ("000.00", "0"), ("0012.30", "1230")])
def test_digits_normalization_preserves_existing_numeric_behavior(reading, expected):
    assert digits_norm(reading) == expected


def test_checkpoint_ties_track_learning_before_first_exact_match():
    first = {"exact": 0.0, "cer": 1.0, "loss": 3.0}
    learning = {"exact": 0.0, "cer": 1.0, "loss": 2.0}
    assert checkpoint_rank(learning) > checkpoint_rank(first)
    assert checkpoint_rank({**learning, "cer": 0.9, "loss": 4.0}) > checkpoint_rank(learning)
    assert checkpoint_rank({"exact": 0.01, "cer": 1.2, "loss": 5.0}) > checkpoint_rank(learning)


@pytest.mark.parametrize("key", ["exact", "cer", "loss"])
def test_checkpoint_ranking_rejects_nonfinite_metrics(key):
    with pytest.raises(ValueError, match="finite"):
        checkpoint_rank({"exact": 0.0, "cer": 1.0, "loss": 2.0, key: float("nan")})


def test_blank_rate_exposes_degenerate_recognition():
    assert compute_metrics(["", "12", ""], ["0", "12", "3"])["blank_rate"] == 2 / 3


def test_cell_count_repeats_and_decimal_positions():
    metrics = compute_metrics(["11.2", "01", "1.2"], ["11.2", "001", "12."])
    assert metrics["digit_count_error_rate"] == 1 / 3
    assert metrics["repeated_digit_exact"] == 0.5
    assert metrics["repeated_digit_n"] == 2
    assert metrics["decimal_position_precision"] == 0.5
    assert metrics["decimal_position_recall"] == 0.5
    assert metrics["decimal_position_n"] == 2
