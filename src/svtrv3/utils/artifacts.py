"""Atomic artifact publication shared by runs and exports."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic_path(destination: str | Path, *, overwrite: bool = True) -> Iterator[Path]:
    """Publish a complete file by rename; clean up temporary output on failure."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        yield temporary
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def json_value(value: object, key: str = "") -> object:
    if isinstance(value, dict):
        return {name: json_value(item, str(name)) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        if key == "max_ar" and value == float("inf"):
            return None
        raise ValueError("Non-finite metrics cannot be published as JSON")
    return value


def write_json(path: str | Path, value: object) -> None:
    """Write JSON metadata without exposing partially written content."""
    with atomic_path(path) as temporary:
        temporary.write_text(
            json.dumps(json_value(value), indent=2, default=str, allow_nan=False) + "\n",
            encoding="utf-8",
        )


@contextmanager
def artifact_directory(destination: str | Path) -> Iterator[Path]:
    """Reserve a new destination and publish a fully built directory atomically.

    Existing destinations are never overwritten. The reservation stays empty
    until publication; consumers should require manifest.json before loading.
    """
    import shutil

    path = Path(destination).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir()  # Exclusive reservation; FileExistsError is intentional.
    temporary = Path(tempfile.mkdtemp(prefix=f".{path.name}-", dir=path.parent))
    published = False
    try:
        yield temporary
        os.replace(temporary, path)
        published = True
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
        if not published:
            try:
                path.rmdir()
            except OSError:
                pass  # Never delete files created by another actor.
