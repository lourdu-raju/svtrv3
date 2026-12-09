"""Run management commands: list runs, follow one, print a recipe or a plan."""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from ..utils.artifacts import json_value
from .commands import _emit_json, _recipe_overrides, _table

# Never part of a recipe file: trust is a per-command decision, resume has its own command.
_NOT_RECIPE = ("trusted_legacy", "resume", "resume_reset_patience")


def _duration(seconds: float) -> str:
    minutes = max(0, int(round(seconds / 60)))
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m"


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{value:.2%}"


def _progress(run: dict[str, Any]) -> str:
    return f"{run['epoch']}/{run['epochs']}" if run["epochs"] else str(run["epoch"])


def runs(args: argparse.Namespace) -> int:
    from ..engine.runs import list_runs

    found = list_runs(args.project)
    if args.json:
        _emit_json([{k: v for k, v in run.items() if k != "history"} for run in found])
        return 0
    if not found:
        print(f"  no runs in {Path(args.project).expanduser()}")
        return 0
    rows = [
        [
            run["name"],
            run["state"],
            run["model"] or "-",
            _progress(run),
            _percent(run["best_exact"]),
            str(run["best_epoch"] or "-"),
            _percent((run["test"] or {}).get("exact")),
            datetime.fromisoformat(run["updated_at"]).astimezone().strftime("%Y-%m-%d %H:%M"),
        ]
        for run in found
    ]
    header = ["run", "state", "model", "epoch", "best exact", "at epoch", "test exact", "updated"]
    print(f"\n  {Path(args.project).expanduser()}\n")
    print(_table(rows, header))
    print("\n  Details: svtrv3 status --run NAME")
    return 0


def _epoch_row(row: dict[str, Any]) -> list[str]:
    return [
        str(row["epoch"]),
        f"{row['train_total']:.4f}" if "train_total" in row else "-",
        _percent(row.get("exact")),
        _percent(row.get("digits")),
        f"{row['cer']:.4f}" if "cer" in row else "-",
        f"{row['lr']:.2e}" if "lr" in row else "-",
        f"{row['train_images_per_second']:.0f}" if "train_images_per_second" in row else "-",
    ]


_EPOCH_HEADER = ["epoch", "train loss", "val exact", "val digits", "val cer", "lr", "img/s"]


def _print_status(run: dict[str, Any], last: int) -> None:
    state = run["state"] + (f" (epoch {_progress(run)})" if run["epoch"] else "")
    lines = [
        ["state", state],
        [
            "model",
            f"{run['model']}, batch {run['batch']}" + (", fine-tune" if run["finetune"] else ""),
        ],
        ["data", run["data"] or "not recorded"],
    ]
    if run["error"] and run["state"] in {"failed", "interrupted"}:
        lines.append(["error", run["error"]])
    if run["best_exact"] is not None:
        lines.append(
            [
                "best",
                f"{run['best_exact']:.2%} exact at epoch {run['best_epoch']}  "
                f"({run['epochs_since_best']} epochs since, patience {run['patience']})",
            ]
        )
    if run["train_seconds_per_epoch"]:
        speed = (run["last"] or {}).get("train_images_per_second")
        lines.append(
            [
                "speed",
                (f"{speed:.0f} img/s, " if speed else "")
                + f"{_duration(run['train_seconds_per_epoch'])} of training per epoch",
            ]
        )
    if run["train_seconds_remaining"]:
        lines.append(
            [
                "remaining",
                f"about {_duration(run['train_seconds_remaining'])} of training to reach epoch "
                f"{run['epochs']} (early stopping may end it sooner)",
            ]
        )
    if run["test"]:
        test = run["test"]
        lines.append(
            ["test", f"{test['exact']:.2%} exact, {test['digits']:.2%} digits (n={int(test['n'])})"]
        )
    if run["best_checkpoint"]:
        lines.append(["best.pth", run["best_checkpoint"]])
    if run["resumable"]:
        lines.append(["continue", f"svtrv3 resume --run {run['path']}"])
    width = max(len(key) for key, _ in lines)
    print(f"\n  {run['path']}\n")
    for key, value in lines:
        print(f"  {key.ljust(width)}  {value}")
    if run["history"]:
        print()
        print(_table([_epoch_row(row) for row in run["history"][-last:]], _EPOCH_HEADER))


def status(args: argparse.Namespace) -> int:
    from ..engine.runs import find_run, run_summary

    path = find_run(args.run, args.project)
    run = run_summary(path)
    if args.json:
        _emit_json(run)
        return 0
    _print_status(run, args.last)
    if not args.watch:
        return 0
    if not run["live"]:
        print("\n  not running; nothing to watch")
        return 0
    print(f"\n  watching every {args.watch:g}s; Ctrl-C stops watching, not the training\n")
    seen = run["epoch"]
    while run["live"]:
        time.sleep(args.watch)
        run = run_summary(path)
        for row in run["history"]:
            if row["epoch"] > seen:
                best = "  *best" if row["epoch"] == run["best_epoch"] else ""
                print("  " + "  ".join(_epoch_row(row)) + best, flush=True)
        seen = max(seen, run["epoch"])
    print(f"\n  run is no longer training: {run['state']}")
    return 0


def config(args: argparse.Namespace) -> int:
    import yaml

    from ..api import SVTR
    from ..utils.artifacts import atomic_path

    args.trusted_legacy = False
    overrides = _recipe_overrides(args)
    if args.finetune:
        overrides["finetune"] = True
    recipe = json_value(SVTR().recipe(args.config, **overrides))
    recipe = {key: value for key, value in recipe.items() if key not in _NOT_RECIPE}
    if args.json:
        _emit_json(recipe)
        return 0
    text = yaml.safe_dump(recipe, sort_keys=False, default_flow_style=None, width=100)
    if not args.out:
        print(text, end="")
        return 0
    with atomic_path(args.out) as temporary:
        temporary.write_text(text, encoding="utf-8")
    print(f"  recipe: {args.out}\n  use it with: svtrv3 train --data DATA --config {args.out}")
    return 0


def _recipe_lines(recipe: dict[str, Any]) -> list[list[str]]:
    accum = int(recipe.get("accum_steps", 1))
    batch = f"{recipe['batch']}" + (f" x {accum} accumulated" if accum > 1 else "")
    return [
        ["epochs", f"{recipe['epochs']} (warmup {recipe['warmup_epochs']})"],
        ["batch", batch],
        ["learning rate", f"{recipe['lr']:g}"],
        [
            "early stop",
            f"after {recipe['patience']} epochs without a new best, "
            f"not before epoch {recipe['min_epochs']}",
        ],
        ["balance", f"on, power {recipe['balance_power']:g}" if recipe["balance"] else "off"],
        ["workers", str(recipe["workers"])],
    ]


def _device_line(device: dict[str, Any]) -> str:
    if device["device"] == "cpu":
        return f"cpu ({device['threads']} threads, fp32)"
    return (
        f"{device['device']}: {device['name']} "
        f"({device['free_gib']} of {device['total_gib']} GiB free, {device['amp']})"
    )


def _print_lines(title: str, lines: list[list[str]]) -> None:
    width = max(len(key) for key, _ in lines)
    print(f"\n  {title}\n")
    for key, value in lines:
        print(f"  {key.ljust(width)}  {value}")


def print_plan(kind: str, plan: dict[str, Any]) -> None:
    recipe, counts = plan["recipe"], plan["counts"]
    start = recipe.get("init_ckpt") or recipe.get("backbone_ckpt")
    lines = [
        ["run folder", plan["run_dir"]],
        ["data", plan["data"]],
        ["splits", plan["splits"]],
        [
            "images",
            f"train {counts['train']:,}  |  val {counts['val']:,}  |  test {counts['test']:,}",
        ],
        [
            "model",
            "size and head come from the checkpoint"
            if recipe.get("init_ckpt")
            else recipe["model"],
        ],
        ["starts from", start or "random weights"],
        ["device", _device_line(plan["device"])],
        *_recipe_lines(recipe),
        [
            "work",
            f"about {plan['steps_per_epoch']:,} steps per epoch, "
            f"{plan['total_updates']:,} optimizer updates in total",
        ],
    ]
    _print_lines(f"dry run: {kind} would do this", lines)
    print("\n  Nothing was written. Run the same command without --dry-run to start.")


def print_resume_plan(run: str | Path, overrides: dict[str, Any], data: str | None) -> int:
    from ..engine.runs import run_summary
    from ..engine.runtime import describe_device, resolve_device
    from ..engine.workflows import resume_recipe

    directory, dataset, recipe = resume_recipe(run, overrides, data)
    summary = run_summary(directory)
    if not Path(dataset).is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {dataset}; pass --data")
    lines = [
        ["run folder", str(directory)],
        ["data", dataset],
        ["continues", f"from epoch {summary['epoch']} to epoch {recipe['epochs']}"],
        [
            "best so far",
            f"{_percent(summary['best_exact'])} exact at epoch {summary['best_epoch']}",
        ],
        ["model", str(recipe["model"])],
        ["device", _device_line(describe_device(resolve_device(recipe.get("device"))))],
        *_recipe_lines(recipe),
    ]
    _print_lines("dry run: resume would do this", lines)
    if summary["live"]:
        print("\n  This run is training right now; a second process cannot join it.")
        return 1
    print("\n  Nothing was written. Run the same command without --dry-run to continue.")
    return 0
