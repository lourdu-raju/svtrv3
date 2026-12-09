"""Variants, command line, progress reporting, device portability and the frozen architecture."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from svtrv3.cli import build_parser, main
from svtrv3.config import MODEL_NAMES, TrainingConfig, load_config
from svtrv3.engine import progress
from svtrv3.engine.benchmark import benchmark_model
from svtrv3.engine.checkpoints import load_checkpoint
from svtrv3.engine.doctor import check_dataset, self_test
from svtrv3.engine.runtime import resolve_device
from svtrv3.models import VARIANTS, SVTRv3Config, build_model, count_parameters, variant_name

FROZEN = Path(__file__).parent / "fixtures" / "architecture.json"


def _signature(name: str) -> str:
    """Digest of every tensor name and shape: what a checkpoint must match to load."""
    digest = hashlib.sha256()
    for key, value in sorted(build_model(name).state_dict().items()):
        digest.update(f"{key}:{tuple(value.shape)}\n".encode())
    return digest.hexdigest()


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


# ------------------------------------------------------------------ variants


def test_registry_holds_the_six_sizes_in_order():
    assert tuple(VARIANTS) == MODEL_NAMES == ("nano", "small", "base", "medium", "large", "xlarge")
    sizes = [v.inference_params for v in VARIANTS.values()]
    assert sizes == sorted(sizes)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_variant_matches_its_registered_size_and_frozen_layout(name):
    net = build_model(name)
    variant = VARIANTS[name]
    assert count_parameters(net) == {
        "train": variant.train_params,
        "inference": variant.inference_params,
    }
    assert net.config.variant == name
    # The architecture is frozen.  A change here breaks every saved checkpoint
    # of this size: do not update the fixture to make this pass.
    assert _signature(name) == json.loads(FROZEN.read_text())[name]


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_variant_reads_every_canvas(name):
    net = build_model(name, train_heads=False).eval()
    for info in net.msr_bins:
        with torch.no_grad():
            out = net.predict(torch.rand(1, 9, info["height"], info["width"]))
        assert out["log_probs"].shape == (1, info["timesteps"], 12)
        assert out["lampctc_logits"].shape == (1, info["timesteps"], 9)


def test_base_is_the_default_and_the_pre_registry_architecture():
    assert SVTRv3Config().variant == TrainingConfig().model == "base"
    assert (tuple(SVTRv3Config().dims), tuple(SVTRv3Config().depths)) == ((96, 192, 384), (3, 6, 3))
    assert variant_name((32, 64, 96), (1, 1, 1)) == "custom"


def test_unknown_model_is_rejected_with_the_valid_names():
    with pytest.raises(ValueError, match="nano, small, base"):
        load_config(model="huge")
    with pytest.raises(ValueError, match="nano, small, base"):
        build_model("huge")


def test_saved_config_without_lamp_mode_keeps_the_auxiliary_head():
    saved = SVTRv3Config(lamp_mode="aux").to_dict()
    del saved["lamp_mode"]
    assert SVTRv3Config.from_dict(saved).lamp_mode == "aux"
    assert SVTRv3Config().lamp_mode == TrainingConfig().lamp_mode == "ctc"


# -------------------------------------------------------------------- devices


def test_device_requests_are_verified():
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in {"cpu", "cuda"}
    with pytest.raises(ValueError):
        resolve_device("mps")
    if torch.cuda.is_available():
        with pytest.raises(ValueError, match="only"):
            resolve_device(f"cuda:{torch.cuda.device_count()}")
    else:
        with pytest.raises(ValueError, match="unavailable"):
            resolve_device("cuda")


def test_trains_validates_and_predicts_on_cpu(tmp_path, capsys):
    data = _dataset(tmp_path / "data")
    run = [
        "--data",
        str(data),
        "--project",
        str(tmp_path / "runs"),
        "--device",
        "cpu",
        "--batch",
        "4",
        "--workers",
        "0",
        "--set",
        "split=[0.5, 0.25, 0.25]",
        "--set",
        "min_epochs=0",
    ]
    assert main(["train", *run, "--name", "cpu", "--model", "nano", "--epochs", "1"]) == 0
    best = tmp_path / "runs" / "cpu" / "best.pth"
    net, saved = load_checkpoint(str(best), torch.device("cpu"))
    assert saved["variant"] == net.config.variant == "nano" and saved["config"]["model"] == "nano"
    assert main(["resume", "--run", str(best.parent), "--epochs", "2", "--device", "cpu"]) == 0
    assert main(["finetune", "--ckpt", str(best), *run, "--name", "ft", "--epochs", "1"]) == 0
    tuned, _ = load_checkpoint(str(tmp_path / "runs" / "ft" / "best.pth"), torch.device("cpu"))
    assert tuned.config.variant == "nano"
    metrics = tmp_path / "metrics.json"
    assert (
        main(
            [
                "val",
                "--ckpt",
                str(best),
                "--data",
                str(data),
                "--split",
                "val",
                "--device",
                "cpu",
                "--workers",
                "0",
                "--out",
                str(metrics),
            ]
        )
        == 0
    )
    assert json.loads(metrics.read_text())["n"] == 6
    out = tmp_path / "readings.jsonl"
    assert (
        main(
            [
                "predict",
                "--ckpt",
                str(best),
                "--src",
                str(data / "images"),
                "--out",
                str(out),
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    assert len(out.read_text().splitlines()) == 24
    inference = tmp_path / "inference.pth"
    assert main(["export", "--ckpt", str(best), "--out", str(inference)]) == 0
    assert main(["check", "--ckpt", str(inference), "--device", "cpu", "--model", "nano"]) == 0
    assert "All checks passed" in capsys.readouterr().out


# --------------------------------------------------------------- command line


def test_every_command_documents_itself():
    parser = build_parser()
    commands = parser._subparsers._group_actions[0].choices
    assert set(commands) == {
        "train",
        "finetune",
        "resume",
        "val",
        "test",
        "predict",
        "export",
        "info",
        "runs",
        "status",
        "config",
        "models",
        "check",
        "benchmark",
    }
    for name, command in commands.items():
        for action in command._actions:
            assert action.help, f"{name} {action.option_strings} has no help text"


def test_set_overrides_reach_the_recipe(monkeypatch):
    from svtrv3 import api

    captured = {}

    class Capture:
        def __init__(self, config, callbacks=()):
            captured.update(config)

        def fit(self, data, project, name):
            return "best.pth"

    monkeypatch.setattr(api, "Trainer", Capture)
    assert (
        main(
            [
                "train",
                "--data",
                "d",
                "--model",
                "small",
                "--lr",
                "3e-4",
                "--no-amp",
                "--set",
                "lamp-weight=0.2",
                "--set",
                "patience=7",
            ]
        )
        == 0
    )
    assert (captured["model"], captured["lr"], captured["amp"]) == ("small", 3e-4, False)
    assert (captured["lamp_weight"], captured["patience"]) == (0.2, 7)


@pytest.mark.parametrize(
    "argv",
    [
        ["train", "--data", "d", "--set", "nonsense=1"],
        ["train", "--data", "d", "--set", "missing-equals"],
        ["train", "--data", "d", "--set", "trusted_legacy=true"],
        ["train", "--data", "d", "--batch", "0"],
        ["train", "--data", "d", "--model", "huge"],
        ["val", "--ckpt", "absent.pth", "--data", "absent"],
    ],
)
def test_bad_input_exits_with_a_message_not_a_traceback(argv, capsys):
    with pytest.raises(SystemExit) as stopped:
        main(argv)
    assert stopped.value.code == 2
    assert "svtrv3" in capsys.readouterr().err


def test_models_and_info_report_the_registry(capsys):
    assert main(["models", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["base"]["dims"] == [96, 192, 384]
    assert main(["info", "--model", "xlarge", "--json"]) == 0
    described = json.loads(capsys.readouterr().out)
    assert described["model"] == "xlarge"
    assert described["inference_params"] == VARIANTS["xlarge"].inference_params


def test_benchmark_and_self_test_run_on_cpu():
    result = benchmark_model(build_model("nano", train_heads=False), "cpu", runs=1)
    assert [c["canvas"] for c in result["canvases"]] == ["short", "medium", "long"]
    assert result["images_per_second"] > 0 and not result["mixed_precision"]
    assert self_test("nano", "cpu")["ok"]


def test_dataset_check_reports_what_will_hurt_training(tmp_path):
    report = check_dataset(_dataset(tmp_path / "data"))
    assert report["usable"] == 24 and report["digit_counts"] == {"6": 24} and report["ok"]
    assert any("decimal" in warning for warning in report["warnings"])


# ------------------------------------------------------------------- progress


def test_progress_off_is_silent_and_still_iterates(monkeypatch, capsys):
    progress.set_mode("off")
    try:
        assert list(progress.Progress(range(5), desc="quiet")) == [0, 1, 2, 3, 4]
    finally:
        progress.set_mode(None)
    assert capsys.readouterr().err == ""


def test_plain_progress_prints_timed_lines_with_metrics(monkeypatch):
    stream = io.StringIO()
    monkeypatch.setattr(progress.sys, "stderr", stream)
    progress.set_mode("plain")
    try:
        reporter = progress.Progress(range(4), desc="train 1/2", unit="batch", interval=0.0)
        for step in reporter:
            reporter.set(loss=1.0 / (step + 1), lr=1e-4)
    finally:
        progress.set_mode(None)
    lines = stream.getvalue().splitlines()
    assert len(lines) == 5 and "train 1/2" in lines[0] and "4/4 batch" in lines[-1]
    assert "loss 0.2500" in lines[-1] and "lr 1.00e-04" in lines[-1] and "took" in lines[-1]


def test_progress_falls_back_to_plain_when_output_is_not_a_terminal(monkeypatch):
    monkeypatch.delenv("SVTRV3_PROGRESS", raising=False)
    monkeypatch.setattr(progress.sys, "stderr", io.StringIO())
    assert progress.current_mode() == "plain"
    with pytest.raises(ValueError):
        progress.set_mode("loud")


# ----------------------------------------------------------------- bad inputs


@pytest.mark.parametrize(
    ("label", "valid"),
    [
        ("0123", True),
        ("004208.1", True),
        ("5.", True),
        ("12.3.4", False),
        (".5", True),  # refused later, with an error, by lamp training
        ("", False),
        ("12a", False),
        (" 12", False),
        ("1" * 24, True),
        ("1" * 25, False),
    ],
)
def test_labels_allow_one_decimal_point_and_a_bounded_length(label, valid):
    from svtrv3.decoding.codec import is_valid_label

    assert is_valid_label(label) is valid


def test_unreadable_images_are_named_and_reported(tmp_path):
    from svtrv3.imaging.sources import image_files, read_rgb

    (tmp_path / "broken.jpg").write_bytes(b"\xff\xd8\xff not a jpeg")
    (tmp_path / "empty.png").write_bytes(b"")
    with pytest.raises(ValueError, match=r"corrupt or not an image.*broken\.jpg"):
        read_rgb(tmp_path / "broken.jpg")
    with pytest.raises(ValueError, match=r"empty.*empty\.png"):
        read_rgb(tmp_path / "empty.png")
    with pytest.raises(FileNotFoundError, match="Image source not found"):
        image_files(tmp_path / "absent")
    (tmp_path / "none").mkdir()
    with pytest.raises(ValueError, match="No images"):
        image_files(tmp_path / "none")


def test_predict_continues_past_unreadable_images(tmp_path, capsys):
    from svtrv3.engine.checkpoints import _save
    from svtrv3.engine.optimization import ModelEMA

    data = _dataset(tmp_path / "data", n=3)
    (data / "images" / "0_broken.jpg").write_bytes(b"\xff\xd8\xff not a jpeg")
    net = build_model("nano")
    checkpoint = tmp_path / "model.pth"
    _save(checkpoint, net, ModelEMA(net), TrainingConfig(model="nano").to_dict(), 1, {"exact": 0.0})
    common = [
        "predict",
        "--ckpt",
        str(checkpoint),
        "--src",
        str(data / "images"),
        "--device",
        "cpu",
    ]

    out = tmp_path / "readings.jsonl"
    assert main([*common, "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [Path(row["path"]).name for row in rows][0] == "0_broken.jpg"
    assert "error" in rows[0] and "0_broken.jpg" in rows[0]["error"]
    assert all("error" not in row for row in rows[1:]) and len(rows) == 4
    assert "could not be read" in capsys.readouterr().err

    table = tmp_path / "readings.csv"
    assert main([*common, "--out", str(table), "--format", "csv"]) == 0
    assert "0_broken.jpg,,,unreadable," in table.read_text()

    with pytest.raises(SystemExit) as stopped:
        main([*common, "--out", str(tmp_path / "strict.jsonl"), "--strict"])
    assert stopped.value.code == 2 and not (tmp_path / "strict.jsonl").exists()
    assert "0_broken.jpg" in capsys.readouterr().err

    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "only.jpg").write_bytes(b"junk")
    only_bad = ["predict", "--ckpt", str(checkpoint), "--src", str(tmp_path / "bad")]
    assert main([*only_bad, "--out", str(tmp_path / "bad.jsonl"), "--device", "cpu"]) == 1


def test_check_fails_a_dataset_that_cannot_be_split(tmp_path):
    import cv2

    root = tmp_path / "data"
    (root / "images").mkdir(parents=True)
    cv2.imwrite(str(root / "images" / "a.jpg"), np.full((40, 120, 3), 200, np.uint8))
    (root / "labels.txt").write_text("a.jpg\t12.3.4\nmissing.jpg\t123\na.jpg\n")
    report = check_dataset(root)
    assert report["usable"] == 0 and not report["ok"]
    (root / "labels.txt").write_text("a.jpg\t1234\n")
    report = check_dataset(root)
    assert report["usable"] == 1 and not report["ok"]
    assert any("fewer than three distinct meters" in error for error in report["errors"])
    assert main(["check", "--data", str(root), "--device", "cpu", "--model", "nano"]) == 1
