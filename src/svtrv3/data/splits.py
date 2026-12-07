"""Group-disjoint dataset splitting and persisted split membership."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..utils.artifacts import atomic_path, write_json
from .manifest import MeterSample, identity_keys


def group_split(
    samples: Sequence[MeterSample],
    ratios: tuple[float, float, float] = (0.92, 0.04, 0.04),
    seed: int = 42,
    by_group: bool = True,
) -> dict[str, list[MeterSample]]:
    """Split into train/val/test, keeping each meter_id inside one split."""
    rng = random.Random(seed)
    if by_group:
        parent = list(range(len(samples)))
        owners: dict[str, int] = {}

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        for index, sample in enumerate(samples):
            for key in identity_keys(sample.fname) | {sample.meter_id}:
                if key in owners:
                    parent[find(index)] = find(owners[key])
                else:
                    owners[key] = index
        groups: dict[int, list[MeterSample]] = defaultdict(list)
        for index, sample in enumerate(samples):
            groups[find(index)].append(sample)
        units = list(groups.values())
    else:
        units = [[s] for s in samples]
    rng.shuffle(units)
    n = len(samples)
    n_train, n_val = int(n * ratios[0]), int(n * ratios[1])
    splits: dict[str, list[MeterSample]] = {"train": [], "val": [], "test": []}
    c_train = c_val = 0
    for u in units:
        if c_train < n_train:
            splits["train"].extend(u)
            c_train += len(u)
        elif c_val < n_val:
            splits["val"].extend(u)
            c_val += len(u)
        else:
            splits["test"].extend(u)
    return splits


def _load_or_make_splits(
    samples: Sequence[MeterSample], cfg: dict[str, Any], split_dir: str | None
) -> dict[str, list[MeterSample]]:
    """Reuse persisted splits so a resumed run never reshuffles the val set."""
    by_name = {s.fname: s for s in samples}
    if len(by_name) != len(samples):
        raise ValueError("Manifest contains duplicate image names")
    if split_dir and Path(split_dir).is_dir():
        metadata = Path(split_dir) / "manifest.json"
        if metadata.is_file():
            saved = json.loads(metadata.read_text(encoding="utf-8"))
            if saved.get("fingerprint") != manifest_fingerprint(samples):
                raise ValueError(
                    "Manifest labels or meter identities changed since splits were saved"
                )
        loaded: dict[str, list[MeterSample]] = {}
        for name in ("train", "val", "test"):
            path = Path(split_dir) / f"{name}.txt"
            if not path.is_file():
                raise ValueError(f"Persisted splits are incomplete: missing {path}")
            names = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
            missing = set(names) - by_name.keys()
            if missing:
                raise ValueError(
                    f"Persisted {name} split references missing samples: {sorted(missing)[:5]}"
                )
            loaded[name] = [by_name[n] for n in names]
        seen_names: set[str] = set()
        seen_groups: set[str] = set()
        for name, items in loaded.items():
            names = {s.fname for s in items}
            groups = {
                key for sample in items for key in identity_keys(sample.fname) | {sample.meter_id}
            }
            if len(names) != len(items) or seen_names & names:
                raise ValueError(f"Duplicate image membership in persisted {name} split")
            if cfg.get("group_split", True) and seen_groups & groups:
                raise ValueError(f"Meter leakage across persisted {name} split")
            seen_names.update(names)
            seen_groups.update(groups)
        if seen_names != by_name.keys():
            raise ValueError("Dataset membership changed since splits were saved; start a new run")
        return loaded
    return group_split(
        samples,
        tuple(cfg.get("split", (0.92, 0.04, 0.04))),
        cfg.get("seed", 42),
        cfg.get("group_split", True),
    )


def save_splits(splits: dict[str, list[MeterSample]], split_dir: Path) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        with atomic_path(split_dir / f"{name}.txt") as temporary:
            temporary.write_text("\n".join(s.fname for s in items), encoding="utf-8")
    write_json(
        split_dir / "manifest.json",
        {
            "schema_version": 1,
            "fingerprint": manifest_fingerprint(
                [sample for items in splits.values() for sample in items]
            ),
            "counts": {name: len(items) for name, items in splits.items()},
        },
    )


def manifest_fingerprint(samples: Sequence[MeterSample]) -> str:
    """Hash sample names, labels, and grouping identities independent of row order."""
    rows = sorted((s.fname, s.label, s.meter_id) for s in samples)
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode("utf-8")).hexdigest()
