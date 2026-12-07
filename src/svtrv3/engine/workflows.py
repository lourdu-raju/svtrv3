"""Resume contracts: restore the saved recipe and allow only explicit run controls."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import TrainingConfig
from ..utils.security import read_checkpoint

RESUME_OVERRIDES = frozenset(
    {
        "epochs",
        "device",
        "workers",
        "compile",
        "allow_busy_gpu",
        "resume_reset_patience",
        "gpu_safe_fraction",
        "gpu_budget_gib",
        "gpu_margin",
        "trusted_legacy",
    }
)
RESUME_STATES = frozenset(
    {"model_state", "ema_state", "optimizer_state", "scheduler_state", "epoch", "config"}
)


def resume_recipe(
    run: str | Path, overrides: dict[str, Any], data: str | Path | None = None
) -> tuple[Path, str, dict[str, Any]]:
    unknown = overrides.keys() - RESUME_OVERRIDES
    if unknown:
        raise ValueError(
            f"Resume cannot change {sorted(unknown)}; use fine-tuning for a new recipe"
        )
    path = Path(run).expanduser().resolve()
    if path.is_file() and path.name != "last.pth":
        raise ValueError(
            "Resume accepts a run directory or last.pth, not a best/inference checkpoint"
        )
    directory = path.parent if path.is_file() else path
    checkpoint = directory / "last.pth"
    saved = read_checkpoint(checkpoint, trusted_legacy=bool(overrides.get("trusted_legacy", False)))
    if saved.get("inference_only") or not RESUME_STATES.issubset(saved):
        raise ValueError(
            "Resume requires a complete last.pth with optimizer, scheduler, EMA, and training recipe"
        )
    recipe = dict(saved["config"])
    architecture = saved.get("model_config") or {}
    for feature, weight, default_weight in (
        ("use_lamps", "lamp_weight", 0.15),
        ("use_ink", "ink_weight", 0.10),
    ):
        recipe.setdefault(feature, bool(architecture.get(feature, False)))
        recipe.setdefault(weight, default_weight if recipe[feature] else 0.0)
    # Loading permission is never inherited from serialized metadata.
    recipe["trusted_legacy"] = False
    recipe["resume_reset_patience"] = False
    recipe.update({k: v for k, v in overrides.items() if v is not None})
    recipe["resume"] = True
    recipe["init_ckpt"] = None
    recipe["backbone_ckpt"] = None
    recipe = TrainingConfig.from_dict(recipe).to_dict()
    if recipe["epochs"] <= int(saved["epoch"]):
        raise ValueError(f"epochs is the target total and must exceed saved epoch {saved['epoch']}")
    if (
        int(saved.get("wait", 0)) >= recipe["patience"]
        and int(saved["epoch"]) >= recipe["min_epochs"]
        and not recipe["resume_reset_patience"]
    ):
        raise ValueError(
            "Run already early-stopped; pass resume_reset_patience=True or start a fine-tuning run"
        )
    if data is None:
        data = saved.get("data_dir")
    if data is None and (directory / "environment.json").is_file():
        data = json.loads((directory / "environment.json").read_text(encoding="utf-8")).get("data")
    if data is None:
        raise ValueError("Provide data=...; this legacy run does not record its dataset path")
    return directory, str(Path(data).expanduser().resolve()), recipe
