"""Restricted checkpoint deserialization and explicit legacy trust boundaries."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import zipfile
from pathlib import Path
from pickle import UnpicklingError  # nosec B403
from typing import Any

import torch

MAX_CHECKPOINT_BYTES = 2 * 1024**3
MAX_ARCHIVE_BYTES = 4 * 1024**3


class CheckpointSecurityError(ValueError):
    """A checkpoint violates the configured loading policy."""


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).expanduser().open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_checkpoint(
    path: str | Path,
    *,
    map_location: Any = "cpu",
    trusted_legacy: bool = False,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Load tensors/plain metadata by default. Never retry with unrestricted pickle.

    ``trusted_legacy=True`` is an explicit arbitrary-code-execution trust decision,
    limited to this call. Size/digest checks are not a sandbox or authenticity proof.
    """
    if not isinstance(trusted_legacy, bool):
        raise TypeError("trusted_legacy must be a boolean")
    version = re.match(r"(\d+)\.(\d+)", str(torch.__version__))
    if version is None or tuple(map(int, version.groups())) < (2, 10):
        raise CheckpointSecurityError(
            "Checkpoint loading requires patched PyTorch >=2.10; update the environment"
        )
    source = Path(path).expanduser()
    with source.open("rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_CHECKPOINT_BYTES:
            raise CheckpointSecurityError(
                "Checkpoint must be a non-empty regular file no larger than 2 GiB"
            )
        if expected_sha256 is not None:
            if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
                raise ValueError("expected_sha256 must contain 64 hexadecimal characters")
            digest = hashlib.sha256()
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
            if digest.hexdigest() != expected_sha256.lower():
                raise CheckpointSecurityError(
                    "Checkpoint SHA-256 does not match the expected digest"
                )
            handle.seek(0)
        if zipfile.is_zipfile(handle):
            handle.seek(0)
            with zipfile.ZipFile(handle) as archive:
                if sum(item.file_size for item in archive.infolist()) > MAX_ARCHIVE_BYTES:
                    raise CheckpointSecurityError(
                        "Checkpoint archive exceeds the 4 GiB expanded-size budget"
                    )
            handle.seek(0)
        else:
            handle.seek(0)
        # This is the single audited load site; unrestricted pickle needs explicit per-call trust.
        try:
            checkpoint = torch.load(  # nosec B614
                handle, map_location=map_location, weights_only=not trusted_legacy
            )
        except UnpicklingError as error:
            raise CheckpointSecurityError(
                "Restricted checkpoint loading failed. Do not enable legacy pickle for an unknown file. "
                "For a verified legacy file only, explicitly pass trusted_legacy=True."
            ) from error
    if not isinstance(checkpoint, dict):
        raise CheckpointSecurityError(
            "Checkpoint root must be a dictionary of tensors and metadata"
        )
    return checkpoint


def normalize_state(state: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Validate named dense weights and remove known compilation wrappers unambiguously."""
    if not isinstance(state, dict):
        raise ValueError("Model state must be a dictionary")
    normalized = {}
    for name, value in state.items():
        if (
            not isinstance(name, str)
            or not isinstance(value, torch.Tensor)
            or value.layout != torch.strided
        ):
            raise ValueError("Model state must contain named dense tensors only")
        if value.is_complex() or value.is_quantized or not bool(torch.isfinite(value).all()):
            raise ValueError("Checkpoint weights must be finite, real, non-quantized tensors")
        key = name.replace("_orig_mod.", "")
        if key in normalized:
            raise ValueError("Duplicate model keys after compilation-wrapper normalization")
        normalized[key] = value
    if "gate.alpha_floor" in normalized:
        floor = normalized["gate.alpha_floor"]
        if floor.numel() != 1 or not 0 <= float(floor) <= 1:
            raise ValueError("gate.alpha_floor must be a scalar in [0, 1]")
    return normalized
