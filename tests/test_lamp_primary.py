"""New workflows must enable reconstruction while old saved architectures stay intact."""

from pathlib import Path

import torch

from svtrv3 import SVTR, api
from svtrv3.cli import build_parser
from svtrv3.config import load_config
from svtrv3.engine.checkpoints import load_checkpoint
from svtrv3.engine.workflows import resume_recipe
from svtrv3.models.network import SVTRv3Config, SVTRv3Net


def assert_reconstruction(cfg):
    assert cfg["use_lamps"] and cfg["use_ink"]
    assert cfg["lamp_weight"] > 0 and cfg["ink_weight"] > 0


def test_default_training_and_every_recipe_enable_reconstruction():
    defaults = load_config()
    assert_reconstruction(defaults)
    assert defaults["lamp_start_epoch"] == defaults["ink_start_epoch"] == 1
    for recipe in (Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"):
        assert_reconstruction(load_config(str(recipe)))


def test_new_model_defaults_and_roundtrip_retain_both_heads():
    cfg = SVTRv3Config()
    assert cfg.use_lamps and cfg.use_ink
    restored = SVTRv3Config.from_dict(cfg.to_dict())
    assert restored.use_lamps and restored.use_ink


def test_python_train_without_yaml_enables_both_objectives(monkeypatch):
    class CaptureTrainer:
        def __init__(self, cfg, callbacks=()):
            assert_reconstruction(cfg)

        def fit(self, data, project, name):
            return "runs/lamp/best.pth"

    monkeypatch.setattr(api, "Trainer", CaptureTrainer)
    assert SVTR().train("data") == "runs/lamp/best.pth"


def test_cli_default_prediction_preserves_lamp_diagnostics():
    args = build_parser().parse_args(
        ["predict", "--ckpt", "model.pth", "--src", "crops", "--out", "readings.jsonl"]
    )
    assert args.format == "jsonl"
    guarded = build_parser().parse_args(
        [
            "predict",
            "--ckpt",
            "model.pth",
            "--src",
            "crops",
            "--out",
            "out.jsonl",
            "--repair-margin",
            "0.5",
        ]
    )
    assert guarded.repair_margin == 0.5


def test_old_checkpoint_without_head_flags_loads_without_new_heads(tmp_path):
    cfg = SVTRv3Config(
        dims=(32, 64, 96),
        depths=(1, 1, 1),
        use_lamps=False,
        use_ink=False,
        model_name="svtrv3-9view",
    )
    net = SVTRv3Net(cfg, train_heads=False)
    saved = cfg.to_dict()
    saved.pop("use_lamps")
    saved.pop("use_ink")
    saved.pop("decode_repair_margin")
    checkpoint = tmp_path / "old.pth"
    torch.save({"model_config": saved, "ema_state": net.state_dict()}, checkpoint)
    loaded, _ = load_checkpoint(checkpoint, torch.device("cpu"))
    assert loaded.lamps is None and loaded.ink is None
    assert not loaded.config.use_lamps and not loaded.config.use_ink
    assert loaded.config.decode_repair_margin == 0.0


def test_old_resume_recipe_cannot_adopt_new_reconstruction_defaults(tmp_path):
    recipe = load_config(
        epochs=5, min_epochs=0, use_lamps=False, use_ink=False, lamp_weight=0.0, ink_weight=0.0
    )
    for key in ["use_lamps", "use_ink", "lamp_weight", "ink_weight"]:
        recipe.pop(key)
    torch.save(
        {
            "config": recipe,
            "epoch": 4,
            "model_config": {},
            "model_state": {},
            "ema_state": {},
            "optimizer_state": {},
            "scheduler_state": {},
        },
        tmp_path / "last.pth",
    )
    _, _, restored = resume_recipe(tmp_path, {}, data="data")
    assert not restored["use_lamps"] and not restored["use_ink"]
    assert restored["lamp_weight"] == restored["ink_weight"] == 0
