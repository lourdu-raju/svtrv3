"""Inference edge cases: undersized crops, malformed arrays, and the confidence report."""

import json
from pathlib import Path

import numpy as np
import pytest

from svtrv3 import SVTR
from svtrv3.cli import main
from svtrv3.config import TrainingConfig
from svtrv3.engine.checkpoints import _save
from svtrv3.engine.metrics import confidence_report, head_agreement
from svtrv3.engine.optimization import ModelEMA
from svtrv3.engine.reader import MIN_CROP_HEIGHT, MIN_CROP_WIDTH, NineViewReader
from svtrv3.models import build_model


def _dataset(root: Path, n: int = 24) -> Path:
    import cv2

    (root / "images").mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        label = "".join(str(d) for d in rng.integers(0, 10, 6))
        image = np.full((40, 120 + 30 * (i % 3), 3), 200, np.uint8)
        cv2.putText(image, label, (4, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
        name = f"{1000000 + i}_crop.jpg"
        cv2.imwrite(str(root / "images" / name), image)
        rows.append(f"{name}\t{label}")
    (root / "labels.txt").write_text("\n".join(rows))
    return root


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> Path:
    net = build_model("nano")
    path = tmp_path_factory.mktemp("guards") / "model.pth"
    _save(path, net, ModelEMA(net), TrainingConfig(model="nano").to_dict(), 1, {"exact": 0.0})
    return path


@pytest.fixture(scope="module")
def reader(checkpoint):
    with NineViewReader(str(checkpoint), device="cpu", batch=2) as loaded:
        yield loaded


def _crop(height: int, width: int) -> np.ndarray:
    return np.full((height, width, 3), 128, np.uint8)


# ------------------------------------------------------------ undersized crops


def test_tiny_crop_is_answered_without_running_the_model(reader, monkeypatch):
    def refuse(_canvases):
        raise AssertionError("the model must not see an undersized crop")

    monkeypatch.setattr(reader, "predict_canvases", refuse)
    assert reader.read([_crop(3, 6)]) == [
        {
            "text": "",
            "confidence": 0.0,
            "char_confidences": [],
            "bin": "",
            "agreement": 0.0,
            "warning": "crop too small (3x6); minimum is 8x16",
        }
    ]
    # All-tiny and empty batches take the same no-model path.
    assert [r["warning"][:21] for r in reader.read([_crop(7, 200), _crop(40, 15)])] == [
        "crop too small (7x200",
        "crop too small (40x15",
    ]
    assert reader.read([]) == []


def test_mixed_batch_keeps_order_and_only_reads_adequate_crops(reader, monkeypatch):
    crops = [_crop(3, 6), _crop(40, 150), _crop(5, 300), _crop(32, 400), _crop(40, 120)]
    seen = []
    forward = reader.predict_canvases
    monkeypatch.setattr(reader, "predict_canvases", lambda c: seen.append(len(c)) or forward(c))
    results = reader.read(crops)
    assert ["warning" in r for r in results] == [True, False, True, False, False]
    assert sum(seen) == 3
    alone = reader.read([crops[1], crops[3], crops[4]])
    assert [r["text"] for r in results if "warning" not in r] == [r["text"] for r in alone]
    assert all(r["bin"] and r["agreement"] == 1.0 for r in alone)


def test_smallest_accepted_crop_is_read(reader):
    (result,) = reader.read([_crop(MIN_CROP_HEIGHT, MIN_CROP_WIDTH)])
    assert "warning" not in result and result["bin"]


def test_tiny_crops_are_not_voted_on_extra_canvases(checkpoint):
    with NineViewReader(str(checkpoint), device="cpu", canvases=2) as voting:
        tiny, fine = voting.read([_crop(4, 4), _crop(40, 150)])
    assert "warning" in tiny and "per_canvas" not in tiny
    assert len(fine["per_canvas"]) == 2


# ------------------------------------------------------------- malformed arrays


@pytest.mark.parametrize(
    "array,message",
    [
        (np.zeros((40, 150), np.uint8), "Greyscale"),
        (np.zeros((40, 150, 4), np.uint8), "drop alpha"),
        (np.zeros((2, 40, 150, 3), np.uint8), "list of crops"),
        (np.zeros((40, 150, 1), np.uint8), r"\(H, W, 3\)"),
        (np.zeros((40, 150, 3), np.float32), "dtype float32"),
        (np.zeros((0, 150, 3), np.uint8), "non-empty"),
    ],
)
def test_public_api_rejects_malformed_arrays_with_a_fix(checkpoint, array, message):
    with SVTR(str(checkpoint)) as model:
        with pytest.raises(ValueError, match=message):
            model.predict(array, device="cpu")
        # A bad array anywhere in a batch fails the call before anything is read.
        with pytest.raises(ValueError, match=message):
            model.predict([_crop(40, 150), array], device="cpu")


def test_public_api_reads_arrays_and_flags_tiny_ones(checkpoint):
    with SVTR(str(checkpoint)) as model:
        results = model.predict([_crop(40, 150), _crop(2, 2)], device="cpu")
        (single,) = model.predict(_crop(40, 150), device="cpu")
    assert "warning" not in results[0] and "too small (2x2)" in results[1]["warning"]
    assert single["text"] == results[0]["text"]


def test_predict_cli_counts_and_marks_too_small_crops(checkpoint, tmp_path, capsys):
    import cv2

    data = _dataset(tmp_path / "data", n=2)
    cv2.imwrite(str(data / "images" / "0_tiny.png"), _crop(3, 6))
    common = ["predict", "--ckpt", str(checkpoint), "--src", str(data / "images")]

    out = tmp_path / "readings.jsonl"
    assert main([*common, "--out", str(out), "--device", "cpu"]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [("warning" in row) for row in rows] == [True, False, False]
    assert Path(rows[0]["path"]).name == "0_tiny.png"
    summary = capsys.readouterr().out
    assert "too small 1" in summary and "2 crops" in summary

    table = tmp_path / "readings.csv"
    assert main([*common, "--out", str(table), "--format", "csv", "--device", "cpu"]) == 0
    assert "0_tiny.png,,,too_small," in table.read_text()


# ------------------------------------------------------------ confidence report


def test_report_for_perfectly_calibrated_scores():
    # Ten readings at 0.8 with eight right, ten at 0.6 with six right.
    confidences = [0.8] * 10 + [0.6] * 10
    correct = [True] * 8 + [False] * 2 + [True] * 6 + [False] * 4
    report = confidence_report(confidences, correct, targets=(0.7, 0.8, 0.9))
    assert report["n"] == 20 and report["ece"] == pytest.approx(0.0)
    assert len(report["reliability"]) == 10
    filled = {row["low"]: row for row in report["reliability"] if row["count"]}
    assert sorted(filled) == [0.6, 0.8]
    assert filled[0.8]["accuracy"] == pytest.approx(0.8)
    assert filled[0.6]["mean_confidence"] == pytest.approx(0.6)
    assert report["reliability"][0] == {
        "low": 0.0,
        "high": 0.1,
        "count": 0,
        "mean_confidence": None,
        "accuracy": None,
    }
    at70, at80, at90 = report["thresholds"]
    # 14 of 20 right overall: accepting everything already meets 70%.
    assert (at70["threshold"], at70["accepted"], at70["accuracy"]) == (0.6, 1.0, 0.7)
    assert (at80["threshold"], at80["accepted"], at80["accuracy"]) == (0.8, 0.5, 0.8)
    assert at90 == {"target": 0.9, "threshold": None, "accepted": None, "accuracy": None}


def test_report_when_every_reading_is_wrong():
    report = confidence_report([0.95, 0.95, 0.35], [False, False, False])
    assert report["ece"] == pytest.approx((2 * 0.95 + 0.35) / 3)
    assert all(row["threshold"] is None for row in report["thresholds"])
    assert [row["target"] for row in report["thresholds"]] == [0.90, 0.95, 0.98, 0.99]


def test_threshold_picks_the_lowest_cut_and_keeps_ties_together():
    # The two 0.5 readings are accepted or rejected as one: 3/4 right with them.
    confidences = [0.9, 0.7, 0.5, 0.5, 0.2]
    correct = [True, True, True, False, True]
    low, high = confidence_report(confidences, correct, targets=(0.75, 0.9))["thresholds"]
    assert (low["threshold"], low["accepted"]) == (0.2, 1.0)  # 4/5 with everything accepted
    assert (high["threshold"], high["accepted"]) == (0.7, 0.4)
    shuffled = confidence_report(confidences[::-1], correct[::-1], targets=(0.75, 0.9))
    assert shuffled["thresholds"] == [low, high]


def test_report_handles_empty_and_out_of_range_input():
    empty = confidence_report([], [])
    assert empty["n"] == 0 and empty["ece"] == 0.0
    assert all(row["count"] == 0 for row in empty["reliability"])
    assert all(row["threshold"] is None for row in empty["thresholds"])
    edge = confidence_report([1.0, float("nan"), 1.5], [True, False, True])
    assert [row["count"] for row in edge["reliability"]] == [1, 0, 0, 0, 0, 0, 0, 0, 0, 2]
    json.dumps(edge, allow_nan=False)
    with pytest.raises(ValueError, match="same length"):
        confidence_report([0.5], [])


def test_head_agreement_splits_accuracy_by_agreement():
    report = head_agreement([True, True, True, False], [True, True, False, False])
    assert report == {
        "rate": 0.75,
        "exact_when_agree": pytest.approx(2 / 3),
        "exact_when_disagree": 0.0,
        "n_agree": 3,
        "n_disagree": 1,
    }
    assert head_agreement([True], [True])["exact_when_disagree"] is None


# ---------------------------------------------------------------------- val CLI


def test_val_reports_confidence_in_table_and_json(checkpoint, tmp_path, capsys):
    data = _dataset(tmp_path / "data")
    common = ["val", "--ckpt", str(checkpoint), "--data", str(data)]
    common += ["--device", "cpu", "--workers", "0", "--split", "all"]

    saved = tmp_path / "metrics.json"
    assert main([*common, "--out", str(saved)]) == 0
    printed = capsys.readouterr().out
    assert "expected calibration error" in printed
    assert "target accuracy" in printed and "accept if confidence >=" in printed
    assert "readings accepted" in printed and "both heads agree" in printed

    assert main([*common, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)["confidence"]
    assert report == json.loads(saved.read_text())["confidence"]
    assert report["n"] == 24 and len(report["reliability"]) == 10
    assert sum(row["count"] for row in report["reliability"]) == 24
    assert [row["target"] for row in report["thresholds"]] == [0.90, 0.95, 0.98, 0.99]
    heads = report["heads_agree"]
    assert heads["n_agree"] + heads["n_disagree"] == 24


def test_training_metrics_stay_scalar():
    """Checkpoints store and rank the evaluator's dict; the report is opt-in."""
    import torch

    from svtrv3.engine.evaluator import evaluate
    from svtrv3.models.network import SVTRv3Config

    class Identity(torch.nn.Module):
        config = SVTRv3Config(use_lamps=False, use_ink=False)

        def predict(self, views):
            return {"log_probs": views}

    lp = torch.zeros(2, 4, 12).log_softmax(-1)
    batch = (
        lp,
        torch.full((2,), 2, dtype=torch.long),
        torch.ones(2, dtype=torch.long),
        ["1", "1"],
        torch.full((2, 1), 2, dtype=torch.long),
        "short",
        torch.tensor([[0, 4]] * 2),
    )
    plain = evaluate(Identity(), [batch], torch.device("cpu"), {"amp": False})
    assert all(isinstance(value, float) for value in plain.values())
    full = evaluate(Identity(), [batch], torch.device("cpu"), {"amp": False}, confidence=True)
    assert full["confidence"]["n"] == 2 and "heads_agree" not in full["confidence"]
