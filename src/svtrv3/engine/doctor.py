"""Pre-flight checks: is this machine, dataset and checkpoint ready to use?"""

from __future__ import annotations

import os
import platform
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import cv2
import torch

from ..config import DEFAULT_MSR_BINS, WIDTH_STRIDE, select_msr_bin
from ..data.geometry import image_size
from ..data.manifest import MeterSample, meter_id_of
from ..decoding.codec import MAX_LABEL_LENGTH, is_valid_label
from ..decoding.segments import cells_to_text, text_to_cells
from ..imaging.sources import IMAGE_EXTENSIONS, read_rgb
from ..models.variants import build_model, count_parameters
from .progress import Progress
from .runtime import describe_device, resolve_device

PACKAGES = ("torch", "numpy", "opencv-python", "albumentations", "tqdm", "pyyaml")
OPTIONAL = ("onnx", "onnxruntime", "onnxruntime-gpu")


def _versions(names: tuple[str, ...]) -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for name in names:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


def check_environment(device: str | None = None) -> dict[str, Any]:
    dev = resolve_device(device)
    optional = _versions(OPTIONAL)
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": _versions(PACKAGES),
        "optional": optional,
        "onnx_export": bool(
            optional["onnx"] and (optional["onnxruntime"] or optional["onnxruntime-gpu"])
        ),
        "cuda_available": torch.cuda.is_available(),
        "cuda_devices": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "selected": describe_device(dev),
    }


def self_test(model: str = "base", device: str | None = None) -> dict[str, Any]:
    """One training step and one inference pass on random data: proves the stack runs."""
    dev = resolve_device(device)
    net = build_model(model).to(dev)
    info = DEFAULT_MSR_BINS[1]
    views = torch.rand(2, len(net.config.view_names), info["height"], info["width"], device=dev)
    started = time.perf_counter()
    net.train()
    out = net.forward_train(views)
    log_probs = out["log_probs"].float()
    targets = torch.randint(1, 11, (2, 6), device=dev)
    loss = torch.nn.functional.ctc_loss(
        log_probs.permute(1, 0, 2),
        targets,
        torch.full((2,), log_probs.shape[1], dtype=torch.long, device=dev),
        torch.full((2,), 6, dtype=torch.long, device=dev),
        zero_infinity=True,
    )
    loss.backward()
    gradients = [p.grad for p in net.parameters() if p.grad is not None]
    finite = bool(torch.isfinite(loss)) and all(bool(torch.isfinite(g).all()) for g in gradients)
    net.eval()
    with torch.no_grad():
        predicted = net.predict(views)
    shape_ok = predicted["log_probs"].shape[:2] == (2, info["width"] // WIDTH_STRIDE)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return {
        "model": model,
        "device": str(dev),
        "params": count_parameters(net),
        "train_step": finite and bool(gradients),
        "inference": bool(shape_ok),
        "seconds": time.perf_counter() - started,
        "ok": finite and bool(gradients) and bool(shape_ok),
    }


EXAMPLES_KEPT = 3
MIN_IMAGE_HEIGHT, MIN_IMAGE_WIDTH = 8, 16
MIN_SAMPLES = 20
MIN_METERS = 3

# What training does with each kind of unusable row decides its severity:
# skipped rows only shrink the dataset, the others stop the run outright.
SKIPPED_ROWS = {
    "malformed": "are malformed (expected 'filename<TAB>reading')",
    "invalid_label": "have a label that is not digits with at most one decimal point",
    "missing_image": "name an image that is not in images/",
}
FATAL_ROWS = {
    "duplicate_row": "repeat an earlier row exactly",
    "duplicate_filename": "give an already-listed image a different label",
    "outside_images": "point outside images/",
}


class _Findings:
    """Problems grouped by kind: a full count, but only the first few examples.

    A broken export can produce the same fault on every row, so the report must
    stay readable (and its JSON small) however large the dataset is.
    """

    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self.examples: dict[str, list[str]] = {}

    def add(self, kind: str, example: str) -> None:
        self.counts[kind] += 1
        kept = self.examples.setdefault(kind, [])
        if len(kept) < EXAMPLES_KEPT:
            kept.append(example)

    def sentence(self, kind: str, subject: str, what: str) -> str:
        return f"{self.counts[kind]:,} {subject} {what} (e.g. {'; '.join(self.examples[kind])})"

    def as_dict(self) -> dict[str, dict[str, Any]]:
        return {
            kind: {"count": count, "examples": self.examples[kind]}
            for kind, count in self.counts.items()
        }


def _label_fault(label: str) -> str:
    """Why ``is_valid_label`` refused a label, in words a labeller can act on."""
    if not label:
        return "empty"
    if len(label) > MAX_LABEL_LENGTH:
        return f"longer than {MAX_LABEL_LENGTH} characters"
    if label.count(".") > 1:
        return "more than one decimal point"
    return "characters other than digits and '.'"


def _read_label_lines(labels_file: Path, images_dir: Path) -> tuple[list[str], list[str]]:
    """The non-blank label rows, or the reasons the dataset cannot be read at all.

    These faults are returned rather than raised so ``svtrv3 check`` can print
    them as findings; a traceback would hide the one thing the user must fix.
    """
    errors = []
    lines: list[str] = []
    if not images_dir.is_dir():
        errors.append(f"{images_dir} not found; images belong in an images/ folder")
    if not labels_file.is_file():
        errors.append(f"{labels_file} not found")
        return lines, errors
    try:
        text = labels_file.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        errors.append(
            f"{labels_file} is not UTF-8 text (first bad byte at offset {error.start:,}); "
            "re-save it as UTF-8"
        )
        return lines, errors
    lines = [line for line in text.split("\n") if line.strip()]
    if not lines:
        errors.append(f"{labels_file} is empty; it needs one 'filename<TAB>reading' row per image")
    return lines, errors


def _scan_rows(
    lines: list[str], image_root: Path, findings: _Findings
) -> tuple[list[MeterSample], set[Path]]:
    """Classify every label row; return the usable samples and the images rows name.

    This mirrors ``parse_manifest`` row for row, except that the rows it raises
    on (duplicates, paths escaping images/) are recorded so one run lists them
    all instead of stopping at the first.
    """
    samples: list[MeterSample] = []
    referenced: set[Path] = set()
    labels: dict[str, str] = {}
    for raw in lines:
        parts = raw.split("\t") if "\t" in raw else raw.split()
        fname = parts[0].strip()
        path = (image_root / fname).resolve()
        if path.is_relative_to(image_root):
            referenced.add(path)
        if len(parts) < 2:
            findings.add("malformed", raw[:60])
            continue
        label = parts[1].strip()
        if not is_valid_label(label):
            findings.add("invalid_label", f"{fname} -> {label[:40]!r}: {_label_fault(label)}")
        elif not path.is_relative_to(image_root):
            findings.add("outside_images", fname)
        elif not path.is_file():
            findings.add("missing_image", fname)
        elif fname in labels:
            same = labels[fname] == label
            findings.add(
                "duplicate_row" if same else "duplicate_filename",
                fname if same else f"{fname} -> {labels[fname]} and {label}",
            )
        else:
            labels[fname] = label
            samples.append(MeterSample(fname, label, meter_id_of(fname)))
    return samples, referenced


def _find_orphans(image_root: Path, referenced: set[Path], findings: _Findings) -> None:
    """Record images no label row names: usually labels lost in an export."""
    for path in sorted(image_root.rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
            continue
        if path.resolve() not in referenced:
            findings.add("orphan_image", str(path.relative_to(image_root)))


def _inspect_image(path: Path, deep: bool) -> tuple[tuple[int, int] | None, str]:
    """``((height, width), "")`` for a good image, else ``(None, reason)``.

    A header can be intact on a truncated or mis-saved file, so only the deep
    check, which decodes exactly as training will, proves an image loads.
    """
    try:
        if deep:
            height, width = read_rgb(path).shape[:2]
            return (height, width), ""
        if path.stat().st_size == 0:
            return None, "empty file"
        size = image_size(path)
    except (OSError, ValueError, cv2.error) as error:
        # Messages end with the full path; the example already names the file.
        return None, str(error).rsplit(": ", 1)[0]
    return size, "" if size else "unreadable header"


def _inspect_images(
    image_root: Path, samples: list[MeterSample], deep: bool, findings: _Findings
) -> Counter[str]:
    """Check image files and how labels fit their canvas; return canvas usage."""
    canvases: Counter[str] = Counter()

    def inspect(item: MeterSample) -> tuple[tuple[int, int] | None, str]:
        return _inspect_image(image_root / item.fname, deep)

    # Decoding and file reads release the GIL, so threads scale on both paths.
    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 1)) as pool:
        results = Progress(
            pool.map(inspect, samples),
            desc="decoding images" if deep else "reading image headers",
            total=len(samples),
            unit="img",
        )
        for item, (size, fault) in zip(samples, results, strict=True):
            if size is None:
                findings.add("unreadable_image", f"{item.fname}: {fault}")
                continue
            height, width = size
            if height < MIN_IMAGE_HEIGHT or width < MIN_IMAGE_WIDTH:
                findings.add("tiny_image", f"{item.fname} ({width}x{height})")
            info = select_msr_bin(height, width, DEFAULT_MSR_BINS)
            canvases[str(info["name"])] += 1
            # CTC needs a timestep per character plus one between repeated characters.
            repeats = sum(a == b for a, b in zip(item.label, item.label[1:], strict=False))
            if len(item.label) + repeats > int(info["timesteps"]):
                findings.add("crowded_label", f"{item.fname} -> {item.label}")
    return canvases


def _dataset_errors(samples: list[MeterSample], inspected: int, findings: _Findings) -> list[str]:
    """Everything that would stop training or make it learn from broken data."""
    errors = [
        findings.sentence(kind, "label rows", what)
        for kind, what in FATAL_ROWS.items()
        if findings.counts[kind]
    ]
    if not samples:
        errors.append("no usable samples: no row pairs a valid label with an existing image")
    elif len({s.meter_id for s in samples}) < MIN_METERS:
        # Photos of one meter must share a split, so splits need a meter each.
        errors.append(
            "fewer than three distinct meters; training needs separate meters for the "
            "train, validation and test splits"
        )
    if findings.counts["unrepresentable"]:
        errors.append(
            findings.sentence(
                "unrepresentable",
                "labels",
                "cannot be written as seven-segment cells; Lamp-CTC training will refuse them",
            )
        )
    if findings.counts["unreadable_image"]:
        errors.append(
            findings.sentence(
                "unreadable_image", f"of {inspected:,} inspected images", "cannot be read"
            )
        )
    return errors


def _dataset_warnings(
    samples: list[MeterSample], lengths: Counter[int], decimals: int, findings: _Findings
) -> list[str]:
    """What training tolerates but the user should know it will cost accuracy."""
    warnings = [
        findings.sentence(kind, "label rows", f"{what}; training skips them")
        for kind, what in SKIPPED_ROWS.items()
        if findings.counts[kind]
    ]
    if findings.counts["orphan_image"]:
        warnings.append(
            findings.sentence("orphan_image", "images in images/", "have no row in labels.txt")
        )
    if findings.counts["tiny_image"]:
        warnings.append(
            findings.sentence(
                "tiny_image",
                "inspected images",
                f"are smaller than {MIN_IMAGE_WIDTH}x{MIN_IMAGE_HEIGHT} px, too small to read",
            )
        )
    if findings.counts["crowded_label"]:
        warnings.append(
            findings.sentence("crowded_label", "inspected labels", "are too long for their canvas")
        )
    if 0 < len(samples) < MIN_SAMPLES:
        warnings.append(
            f"only {len(samples):,} usable samples; with fewer than {MIN_SAMPLES} a "
            "representative train/val/test split is impossible"
        )
    if samples and not decimals:
        warnings.append("no label contains a decimal point; the model cannot learn decimals here")
    rare = [n for n in range(1, 11) if 0 < lengths.get(n, 0) < 50]
    if rare:
        warnings.append(
            f"fewer than 50 examples for digit counts {rare}; expect weak accuracy there"
        )
    return warnings


def check_dataset(data: str | Path, sample: int = 2000, *, deep: bool = False) -> dict[str, Any]:
    """Count what a dataset holds and list every problem before training meets it.

    ``errors`` are faults that stop training or corrupt it and make ``ok``
    false; ``warnings`` are tolerated but worth knowing.  By default about
    ``sample`` image headers are read, which is fast on any dataset; ``deep``
    decodes every image the way training will and so finds corrupt files.
    """
    root = Path(data).expanduser().resolve()
    image_root = root / "images"
    findings = _Findings()
    lines, errors = _read_label_lines(root / "labels.txt", image_root)
    samples: list[MeterSample] = []
    inspected: list[MeterSample] = []
    canvases: Counter[str] = Counter()
    warnings: list[str] = []
    lengths: Counter[int] = Counter()
    decimals = 0
    if not errors:
        samples, referenced = _scan_rows(lines, image_root, findings)
        _find_orphans(image_root, referenced, findings)
        for item in samples:
            if cells_to_text(text_to_cells(item.label)) != item.label:
                findings.add("unrepresentable", f"{item.fname} -> {item.label}")
        inspected = samples if deep else samples[:: max(1, len(samples) // sample)]
        canvases = _inspect_images(image_root, inspected, deep, findings)
        lengths = Counter(sum(c.isdigit() for c in s.label) for s in samples)
        decimals = sum("." in s.label for s in samples)
        errors = _dataset_errors(samples, len(inspected), findings)
        warnings = _dataset_warnings(samples, lengths, decimals, findings)
    return {
        "path": str(root),
        "label_rows": len(lines),
        "usable": len(samples),
        "meters": len({s.meter_id for s in samples}),
        "with_decimal": decimals,
        "digit_counts": {str(k): lengths[k] for k in sorted(lengths)},
        "canvases_sampled": dict(canvases),
        "inspected_images": len(inspected),
        "deep": deep,
        "problems": findings.as_dict(),
        "errors": errors,
        "warnings": warnings,
        "ok": not errors,
    }


def check_checkpoint(
    path: str | Path, device: str | None = None, *, trusted_legacy: bool = False
) -> dict[str, Any]:
    """Load a checkpoint strictly and run it once."""
    from .checkpoints import load_checkpoint

    dev = resolve_device(device)
    net, saved = load_checkpoint(str(path), dev, trusted_legacy=trusted_legacy)
    info = net.msr_bins[0]
    with torch.no_grad():
        out = net.predict(
            torch.rand(1, len(net.config.view_names), info["height"], info["width"], device=dev)
        )
    finite = all(bool(torch.isfinite(v).all()) for v in out.values())
    metrics = saved.get("metrics") or {}
    return {
        "path": str(path),
        "model": net.config.variant,
        "head": "plain"
        if not net.config.use_lamps
        else ("lamp-ctc" if net.config.lamp_mode == "ctc" else "auxiliary"),
        "epoch": saved.get("epoch"),
        "exact": metrics.get("exact"),
        "inference_only": bool(saved.get("inference_only", False)),
        "resumable": "optimizer_state" in saved,
        "outputs": sorted(out),
        "ok": finite,
    }
