"""Compatibility imports; dataset implementation lives in :mod:`svtrv3.data`."""

from .data import (
    MeterSample,
    MSRBatchSampler,
    MultiViewMeterDataset,
    build_loaders,
    collate_fn,
    content_span,
    group_split,
    image_size,
    meter_id_of,
    parse_manifest,
    save_splits,
)
from .data.splits import _load_or_make_splits as _load_or_make_splits

__all__ = [
    "MSRBatchSampler",
    "MeterSample",
    "MultiViewMeterDataset",
    "build_loaders",
    "collate_fn",
    "content_span",
    "group_split",
    "image_size",
    "meter_id_of",
    "parse_manifest",
    "save_splits",
]
