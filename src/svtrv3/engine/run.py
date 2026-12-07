"""Run directories and durable lifecycle metadata."""

from __future__ import annotations

import hashlib
import os
import platform
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from ..utils.artifacts import write_json


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def source_fingerprint() -> str | None:
    root = Path(__file__).resolve().parents[1]
    paths = sorted(root.rglob("*.py"))
    if not paths:
        return None
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


@dataclass(frozen=True)
class RunDirectory:
    path: Path

    @classmethod
    def create(cls, project: str | Path, name: str, resume: bool = False) -> RunDirectory:
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError("name must be a single directory name")
        root = Path(project).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        path = root / name
        if resume:
            if not (path / "last.pth").is_file():
                raise FileNotFoundError(f"Cannot resume: {path / 'last.pth'} does not exist")
            return cls(path)
        suffix = 1
        while True:
            candidate = path if suffix == 1 else root / f"{name}{suffix}"
            try:
                candidate.mkdir()
                return cls(candidate)
            except FileExistsError:
                suffix += 1

    @contextmanager
    def lease(self) -> Iterator[None]:
        """Hold an OS advisory lock for the run; process exit releases it."""
        with (self.path / ".run.lock").open("a+") as handle:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                if not handle.read(1):
                    handle.write(" ")
                    handle.flush()
                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as error:
                    raise RuntimeError(f"Run is already in use: {self.path}") from error
            else:
                import fcntl

                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise RuntimeError(f"Run is already in use: {self.path}") from error
            try:
                yield
            finally:
                if os.name == "nt":
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle, fcntl.LOCK_UN)

    def record(self, status: str, **metadata: object) -> None:
        write_json(
            self.path / "status.json", {"status": status, "updated_at": utc_now(), **metadata}
        )

    def snapshot(self, config: dict, data: str) -> None:
        destination = self.path / "config.json"
        if not destination.exists():
            write_json(destination, {**config, "trusted_legacy": False})
        packages = {}
        for package in (
            "torch",
            "numpy",
            "opencv-python",
            "albumentations",
            "onnx",
            "onnxruntime",
            "onnxruntime-gpu",
        ):
            try:
                packages[package] = version(package)
            except PackageNotFoundError:
                packages[package] = None
        environment = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": packages,
            "source_sha256": source_fingerprint(),
            "data": str(Path(data).expanduser().resolve()),
        }
        if not (self.path / "environment.json").exists():
            write_json(self.path / "environment.json", environment)
        write_json(self.path / "environment.latest.json", environment)
        attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        write_json(
            self.path / "attempts" / f"{attempt}.json",
            {"environment": environment, "requested_config": {**config, "trusted_legacy": False}},
        )
