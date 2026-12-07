"""Manifest records, parsing, and physical meter identity."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ..decoding.codec import is_valid_label

_SUFFIX = re.compile(r"(_obj\d+|_dial\d+|_copy_\d+|\s*\(\d+\))$", re.I)
# Leading source tags ("t_v1_", "siteA_") in front of a number or an upload id.
_SOURCE = re.compile(r"^(?:(?!upload)[a-z][a-z0-9]*_)+(?=\d{6}|upload)", re.I)


@dataclass(frozen=True)
class MeterSample:
    fname: str
    label: str
    meter_id: str


def meter_id_of(fname: str) -> str:
    """Physical-meter / consumer id from the filename, for group-disjoint splits.

    Every photo of one meter must stay inside one split, or validation scores a
    near-duplicate lookup.  Recognised layouts include a source tag in front
    (``t_v1_``), a consumer number followed by '.' (``10140039131.0_ef34.png``)
    or at the end (``2026-05-02-11-37-26-491_10140039131``), and app uploads
    (``upload_1778063840781_...``).  Unmatched names fall back to the stem.
    """
    fname = Path(fname).name
    b = re.sub(r"\.(jpg|jpeg|png|bmp|webp)$", "", fname, flags=re.I)
    b = _SUFFIX.sub("", b)
    b = _SOURCE.sub("", b)
    m = re.match(r"^\d{20}_(\d+)", b)  # <timestamp>_<consumer>
    if m:
        return "C" + m.group(1)
    m = re.search(r"([QM]MR\d+)", b)  # QMR / MMR register id
    if m:
        return "M" + m.group(1)
    m = re.match(r"^(\d{6,12})(?:[_.\-]|$)", b)  # leading consumer number
    if m:
        return "C" + m.group(1)
    m = re.search(r"_(\d{9,12})$", b)  # trailing consumer number
    if m:
        return "C" + m.group(1)
    m = re.search(r"upload(?:_kvah)?_(\d{13})", b)  # one app upload = one photo
    if m:
        return "U" + m.group(1)
    return "F" + b


def identity_keys(fname: str) -> set[str]:
    """All known meter/photo identities; shared uploads join otherwise different IDs."""
    keys = {meter_id_of(fname)}
    stem = Path(fname).stem
    upload = re.search(r"(?:^|_)upload(?:_kvah)?_(\d{13})(?:_|$)", stem)
    if upload:
        keys.add("U" + upload.group(1))
    return keys


def parse_manifest(data_dir: str, verbose: bool = True) -> list[MeterSample]:
    """Read ``labels.txt``.  Unusable rows are skipped but counted and reported."""
    data_path = Path(data_dir)
    labels_file, images_dir = data_path / "labels.txt", data_path / "images"
    if not labels_file.exists():
        raise FileNotFoundError(f"{labels_file} not found")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"{images_dir} not found")
    image_root = images_dir.resolve()
    out: list[MeterSample] = []
    skipped = {"malformed": 0, "bad_label": 0, "missing_image": 0}
    examples: dict[str, str] = {}
    with open(labels_file, encoding="utf-8") as f:
        for line in f:
            raw = line.rstrip("\n")
            if not raw.strip():
                continue
            parts = raw.split("\t") if "\t" in raw else raw.split()
            if len(parts) < 2:
                skipped["malformed"] += 1
                examples.setdefault("malformed", raw[:60])
                continue
            fname, label = parts[0].strip(), parts[1].strip()
            if not is_valid_label(label):
                skipped["bad_label"] += 1
                examples.setdefault("bad_label", f"{fname} -> {label!r}")
                continue
            image_path = (images_dir / fname).resolve()
            if not image_path.is_relative_to(image_root):
                raise ValueError(f"Manifest image must be inside images/: {fname}")
            if not image_path.is_file():
                skipped["missing_image"] += 1
                examples.setdefault("missing_image", fname)
                continue
            out.append(MeterSample(fname, label, meter_id_of(fname)))
    seen: dict[str, str] = {}
    for sample in out:
        if sample.fname in seen:
            raise ValueError(f"Duplicate manifest image: {sample.fname}")
        seen[sample.fname] = sample.label
    total = sum(skipped.values())
    if verbose and total:
        print(f"  manifest: kept {len(out):,}, skipped {total:,}")
        for reason, n in skipped.items():
            if n:
                print(f"    {reason:>14}: {n:,}  (e.g. {examples[reason]})")
    return out
