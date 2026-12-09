"""Run management and planning commands: runs, status, config, --dry-run, --run."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from svtrv3.cli import build_parser, main
from svtrv3.cli.commands import _recipe_overrides
from svtrv3.config import load_config
from svtrv3.engine.run import RunDirectory
from svtrv3.engine.runs import find_run, is_live, list_runs, run_summary
from svtrv3.utils.artifacts import json_value


def _run(
    project: Path,
    name: str,
    *,
    status: str = "completed",
    exact: tuple[float, ...] = (0.5, 0.8, 0.7),
    epochs: int = 10,
    files: tuple[str, ...] = ("best.pth", "last.pth"),
) -> Path:
    path = project / name
    path.mkdir(parents=True)
    (path / "status.json").write_text(json.dumps({"status": status}))
    (path / "config.json").write_text(
        json.dumps({"model": "nano", "epochs": epochs, "batch": 8, "patience": 5})
    )
    (path / "environment.json").write_text(json.dumps({"data": str(project / "data")}))
    history = [
        {"epoch": i + 1, "exact": value, "digits": value, "cer": 0.1, "train_seconds": 60.0}
        for i, value in enumerate(exact)
    ]
    (path / "history.json").write_text(json.dumps(history))
    for file in files:
        (path / file).write_bytes(b"")
    return path


def _dataset(root: Path, n: int = 40) -> Path:
    (root / "images").mkdir(parents=True)
    rows = []
    for i in range(n):
        name = f"{1000000 + i}_crop.jpg"
        assert cv2.imwrite(str(root / "images" / name), np.full((40, 120, 3), 200, np.uint8))
        rows.append(f"{name}\t0123.4")
    (root / "labels.txt").write_text("\n".join(rows) + "\n")
    return root


def test_summary_reports_progress_best_epoch_and_time_left(tmp_path):
    run = run_summary(_run(tmp_path, "a", status="interrupted"))
    assert (run["epoch"], run["epochs"], run["best_epoch"], run["best_exact"]) == (3, 10, 2, 0.8)
    assert run["epochs_since_best"] == 1
    assert run["train_seconds_remaining"] == pytest.approx(7 * 60.0)
    assert run["resumable"] and run["best_checkpoint"].endswith("best.pth")


def test_a_run_that_died_without_saying_so_is_stopped_not_running(tmp_path):
    path = _run(tmp_path, "a", status="running")
    assert run_summary(path)["state"] == "stopped"
    with RunDirectory(path).lease():
        assert is_live(path)
        live = run_summary(path)
        assert live["state"] == "running" and not live["resumable"]
    assert not is_live(path)


def test_finished_runs_are_not_offered_for_resume(tmp_path):
    done = run_summary(_run(tmp_path, "a", status="completed"))
    assert not done["resumable"] and done["train_seconds_remaining"] is None


def test_find_run_accepts_a_path_a_name_and_latest(tmp_path):
    import os

    old = _run(tmp_path, "old")
    new = _run(tmp_path, "new", files=("best.pth",))
    for file in old.iterdir():
        os.utime(file, (1, 1))
    assert find_run(old) == old.resolve()
    assert find_run("old", tmp_path) == old.resolve()
    assert find_run(old / "best.pth") == old.resolve()
    assert find_run("latest", tmp_path) == new.resolve()
    # The newest run has no last.pth, so the newest resumable one is the older run.
    assert find_run("latest", tmp_path, needs="last.pth") == old.resolve()
    with pytest.raises(ValueError, match="has no last.pth"):
        find_run("new", tmp_path, needs="last.pth")
    with pytest.raises(ValueError, match="runs in .*: new, old"):
        find_run("missing", tmp_path)
    with pytest.raises(ValueError, match="No run"):
        find_run("latest", tmp_path / "empty")


def test_runs_lists_every_run_and_ignores_other_folders(tmp_path, capsys):
    _run(tmp_path, "a")
    _run(tmp_path, "b", status="failed", exact=())
    (tmp_path / "not-a-run").mkdir()
    assert [run["name"] for run in list_runs(tmp_path)] in (["a", "b"], ["b", "a"])
    assert main(["runs", "--project", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "80.00%" in out and "failed" in out and "not-a-run" not in out
    assert main(["runs", "--project", str(tmp_path), "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert {run["name"] for run in listed} == {"a", "b"} and "history" not in listed[0]
    assert main(["runs", "--project", str(tmp_path / "none")]) == 0
    assert "no runs" in capsys.readouterr().out


def test_status_shows_the_run_and_how_to_continue_it(tmp_path, capsys):
    path = _run(tmp_path, "a", status="interrupted")
    assert main(["status", "--run", "a", "--project", str(tmp_path), "--watch", "1"]) == 0
    out = capsys.readouterr().out
    assert "interrupted (epoch 3/10)" in out and "80.00% exact at epoch 2" in out
    assert f"svtrv3 resume --run {path.resolve()}" in out
    assert "nothing to watch" in out
    assert main(["status", "--project", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["name"] == "a"


def test_config_prints_a_recipe_that_loads_back_unchanged(tmp_path, capsys):
    out = tmp_path / "recipe.yaml"
    arguments = ["config", "--model", "small", "--epochs", "7", "--balance", "--patience", "3"]
    assert main([*arguments, "--set", "min_epochs=2", "--out", str(out)]) == 0
    saved = yaml.safe_load(out.read_text())
    assert (saved["model"], saved["epochs"], saved["balance"], saved["patience"]) == (
        "small",
        7,
        True,
        3,
    )
    assert "trusted_legacy" not in saved and "resume" not in saved
    expected = load_config(None, model="small", epochs=7, balance=True, patience=3, min_epochs=2)
    assert json_value(load_config(str(out))) == json_value(expected)
    capsys.readouterr()
    assert main(["config", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["model"] == "base"


def test_recipe_flags_map_to_recipe_keys():
    args = build_parser().parse_args(
        ["train", "--data", "d", "--splits", "s", "--no-balance", "--min-epochs", "0"]
    )
    values = _recipe_overrides(args)
    assert values["split_source_dir"] == "s" and values["balance"] is False
    assert values["min_epochs"] == 0 and "patience" not in values


def test_train_dry_run_checks_the_dataset_and_writes_nothing(tmp_path, capsys):
    data, project = _dataset(tmp_path / "data"), tmp_path / "runs"
    arguments = ["train", "--data", str(data), "--project", str(project), "--device", "cpu"]
    assert main([*arguments, "--model", "nano", "--batch", "4", "--epochs", "2", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "dry run" in out and str(project / "exp") in out and "Nothing was written" in out
    assert "train 36" in out and "nano" in out
    assert not project.exists()


def test_dry_run_reports_a_bad_split_folder_before_any_training(tmp_path, capsys):
    data = _dataset(tmp_path / "data")
    arguments = ["train", "--data", str(data), "--project", str(tmp_path / "runs")]
    with pytest.raises(SystemExit) as stop:
        main([*arguments, "--splits", str(tmp_path / "nowhere"), "--device", "cpu", "--dry-run"])
    assert stop.value.code == 2
    assert "split_source_dir does not exist" in capsys.readouterr().err


def test_dry_run_names_the_next_free_run_folder(tmp_path, capsys):
    data, project = _dataset(tmp_path / "data"), tmp_path / "runs"
    _run(project, "exp")
    assert (
        main(
            [
                "train",
                "--data",
                str(data),
                "--project",
                str(project),
                "--device",
                "cpu",
                "--dry-run",
            ]
        )
        == 0
    )
    assert str(project / "exp2") in capsys.readouterr().out


def test_resume_dry_run_prints_the_saved_plan(tmp_path, capsys, monkeypatch):
    path = _run(tmp_path, "a", status="interrupted")
    (tmp_path / "data").mkdir()
    seen = {}

    def fake(run, overrides, data=None):
        seen.update(run=Path(run), overrides=overrides)
        recipe = load_config(None, model="nano", epochs=overrides.get("epochs", 10))
        return path.resolve(), str(tmp_path / "data"), recipe

    monkeypatch.setattr("svtrv3.engine.workflows.resume_recipe", fake)
    arguments = ["resume", "--run", "latest", "--project", str(tmp_path), "--device", "cpu"]
    assert main([*arguments, "--epochs", "20", "--dry-run"]) == 0
    assert seen["run"] == path.resolve() and seen["overrides"]["epochs"] == 20
    out = capsys.readouterr().out
    assert "from epoch 3 to epoch 20" in out and "80.00% exact at epoch 2" in out


def test_resume_still_refuses_a_best_checkpoint_file(tmp_path, capsys):
    path = _run(tmp_path, "a")
    with pytest.raises(SystemExit) as stop:
        main(["resume", "--run", str(path / "best.pth"), "--dry-run"])
    assert stop.value.code == 2
    assert "not a best/inference checkpoint" in capsys.readouterr().err


def test_test_is_val_and_a_run_supplies_checkpoint_and_dataset(tmp_path, capsys, monkeypatch):
    path = _run(tmp_path, "a")
    called = {}

    class Fake:
        def __init__(self, checkpoint, trusted_legacy=False):
            called["checkpoint"] = checkpoint

        def val(self, data, **options):
            called.update(data=data, **options)
            return {"n": 1}

    monkeypatch.setattr("svtrv3.api.SVTR", Fake)
    assert main(["test", "--run", "a", "--project", str(tmp_path), "--json"]) == 0
    assert called["checkpoint"] == str(path.resolve() / "best.pth")
    assert called["data"] == str(tmp_path / "data") and called["split"] == "test"
    capsys.readouterr()

    with pytest.raises(SystemExit) as stop:
        main(["val", "--ckpt", "best.pth"])
    assert stop.value.code == 2 and "--data is required with --ckpt" in capsys.readouterr().err
    for arguments in (["val", "--data", "d"], ["val", "--ckpt", "c", "--run", "r", "--data", "d"]):
        with pytest.raises(SystemExit):
            main(arguments)
