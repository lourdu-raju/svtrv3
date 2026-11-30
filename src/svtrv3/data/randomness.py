"""Deterministic sample/epoch augmentation seeds independent of worker assignment."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np


def sample_seed(seed: int, epoch: int, index: int) -> int:
    return int.from_bytes(
        hashlib.blake2b(f"{seed}:{epoch}:{index}".encode(), digest_size=4).digest(), "little"
    )


@contextmanager
def augmentation_seed(seed: int) -> Iterator[None]:
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
