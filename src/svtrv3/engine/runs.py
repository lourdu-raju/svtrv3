"""Read-only inspection of run directories: state, progress and best result."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LATEST = "latest"
_MARKERS = ("status.json", "config.json", "last.pth")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def is_run(path: Path) -> bool:
    return path.is_dir() and any((path / name).is_file() for name in _MARKERS)


def is_live(path: str | Path) -> bool:
    """True while a training process holds the run's lease."""
    lock = Path(path) / ".run.lock"
    if not lock.is_file():
        return False
    try:
        handle = lock.open("rb")
    except OSError:
        return False
    with handle:
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                return True
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            return False
        import fcntl

        try:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(handle, fcntl.LOCK_UN)
        return False


def _updated(path: Path) -> float:
    times = [
        (path / name).stat().st_mtime
        for name in ("history.json", "status.json", "last.pth", "config.json")
        if (path / name).is_file()
    ]
    return max(times, default=path.stat().st_mtime)


def run_summary(path: str | Path) -> dict[str, Any]:
    """Everything the run's own files say about it; nothing is loaded onto a device."""
    directory = Path(path).expanduser().resolve()
    if not is_run(directory):
        raise ValueError(f"Not a run directory: {directory}")
    status = _read_json(directory / "status.json") or {}
    config = _read_json(directory / "config.json") or {}
    history = _read_json(directory / "history.json") or []
    environment = _read_json(directory / "environment.json") or {}
    live = is_live(directory)
    state = status.get("status", "unknown")
    if live:
        state = "running"
    elif state == "running":
        # The process died without recording why (killed, power loss, reboot).
        state = "stopped"
    epoch = int(history[-1]["epoch"]) if history else 0
    epochs = config.get("epochs")
    best = max(history, key=lambda row: row.get("exact", -1.0)) if history else None
    recent = [row["train_seconds"] for row in history[-3:] if row.get("train_seconds")]
    seconds = sum(recent) / len(recent) if recent else None
    remaining = max(int(epochs) - epoch, 0) if epochs else None
    finished = state == "completed" or remaining == 0
    return {
        "name": directory.name,
        "path": str(directory),
        "state": state,
        "live": live,
        "error": status.get("error"),
        "model": config.get("model"),
        "batch": config.get("batch"),
        "finetune": bool(config.get("finetune")),
        "data": environment.get("data"),
        "epoch": epoch,
        "epochs": epochs,
        "best_epoch": int(best["epoch"]) if best else None,
        "best_exact": best.get("exact") if best else None,
        "epochs_since_best": epoch - int(best["epoch"]) if best else None,
        "patience": config.get("patience"),
        "last": history[-1] if history else None,
        "train_seconds_per_epoch": seconds,
        "train_seconds_remaining": (
            None if finished or seconds is None or remaining is None else seconds * remaining
        ),
        "test": _read_json(directory / "test.json"),
        "best_checkpoint": str(directory / "best.pth")
        if (directory / "best.pth").is_file()
        else None,
        "resumable": (directory / "last.pth").is_file() and not live and not finished,
        "updated_at": datetime.fromtimestamp(_updated(directory), timezone.utc).isoformat(),
        "history": history,
    }


def list_runs(project: str | Path = "runs") -> list[dict[str, Any]]:
    """Summaries of every run in a project folder, most recently updated first."""
    root = Path(project).expanduser()
    if not root.is_dir():
        return []
    paths = sorted((p for p in root.iterdir() if is_run(p)), key=_updated, reverse=True)
    return [run_summary(path) for path in paths]


def find_run(run: str | Path, project: str | Path = "runs", *, needs: str | None = None) -> Path:
    """Resolve a run given as a path, a name inside ``project``, or ``latest``.

    ``needs`` names a file the run must hold (``last.pth`` to resume, ``best.pth``
    to evaluate); ``latest`` then means the most recent run that has it.
    """
    root = Path(project).expanduser()
    text = str(run)
    if text == LATEST and not Path(text).exists():
        candidates = (
            sorted((p for p in root.iterdir() if is_run(p)), key=_updated, reverse=True)
            if root.is_dir()
            else []
        )
        for candidate in candidates:
            if needs is None or (candidate / needs).is_file():
                return candidate.resolve()
        wanted = f" with {needs}" if needs else ""
        raise ValueError(f"No run{wanted} found in {root}")
    direct = Path(text).expanduser()
    if direct.is_file() and direct.suffix == ".pth":
        direct = direct.parent
    for candidate in (direct, root / text):
        if is_run(candidate):
            if needs and not (candidate / needs).is_file():
                raise ValueError(f"{candidate} has no {needs}")
            return candidate.resolve()
    known = ", ".join(p.name for p in sorted(root.iterdir()) if is_run(p)) if root.is_dir() else ""
    raise ValueError(
        f"Run not found: {text} (looked for a folder and for {root / text})"
        + (f"; runs in {root}: {known}" if known else "")
    )


def next_run_directory(project: str | Path, name: str) -> Path:
    """The folder a new run called ``name`` would get; an existing name gains a number."""
    root = Path(project).expanduser().resolve()
    suffix = 1
    while True:
        candidate = root / (name if suffix == 1 else f"{name}{suffix}")
        if not candidate.exists():
            return candidate
        suffix += 1


def training_plan(
    data: str | Path, cfg: dict[str, Any], project: str | Path = "runs", name: str = "exp"
) -> dict[str, Any]:
    """What a new run would do, checked against the real dataset; writes nothing."""
    from ..data.manifest import parse_manifest
    from ..data.splits import _load_or_make_splits
    from .runtime import describe_device, resolve_device

    root = Path(data).expanduser().resolve()
    samples = parse_manifest(str(root))
    if not samples:
        raise FileNotFoundError(f"no usable samples in {root}")
    split_dir = None
    if cfg.get("split_source_dir"):
        split_dir = Path(cfg["split_source_dir"]).expanduser().resolve()
        if not split_dir.is_dir():
            raise ValueError(f"split_source_dir does not exist: {split_dir}")
    splits = _load_or_make_splits(samples, cfg, str(split_dir) if split_dir else None)
    counts = {key: len(items) for key, items in splits.items()}
    if not counts["train"]:
        raise ValueError("Training split is empty; check the dataset and split settings")
    if not counts["val"]:
        raise ValueError("Validation split is empty; provide more groups or adjust split ratios")
    for key in ("init_ckpt", "backbone_ckpt"):
        if cfg.get(key) and not Path(cfg[key]).expanduser().is_file():
            raise FileNotFoundError(f"{key} does not exist: {cfg[key]}")
    steps = -(-counts["train"] // int(cfg["batch"]))
    updates = -(-steps // int(cfg.get("accum_steps", 1)))
    return {
        "run_dir": str(next_run_directory(project, name)),
        "data": str(root),
        "splits": str(split_dir) if split_dir else "made from the recipe's split ratios",
        "counts": counts,
        "device": describe_device(resolve_device(cfg.get("device"))),
        "steps_per_epoch": steps,
        "updates_per_epoch": updates,
        "total_updates": updates * int(cfg["epochs"]),
        "recipe": cfg,
    }
