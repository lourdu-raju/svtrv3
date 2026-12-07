"""Dataset validation: `svtrv3 check --data` must name every problem before training."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from svtrv3.cli import main
from svtrv3.data.manifest import parse_manifest
from svtrv3.engine.doctor import check_dataset

CLI = ["--device", "cpu", "--model", "nano"]


def _image(path: Path, height: int = 40, width: int = 120) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((height, width, 3), 200, np.uint8))


def _dataset(root: Path, n: int = 24, label: str = "0123.4") -> Path:
    """A clean dataset: one meter per image, so splits are possible."""
    rows = []
    for i in range(n):
        name = f"{1000000 + i}_crop.jpg"
        _image(root / "images" / name)
        rows.append(f"{name}\t{label}")
    (root / "labels.txt").write_text("\n".join(rows) + "\n")
    return root


def _add_rows(root: Path, *rows: str) -> None:
    with (root / "labels.txt").open("a") as handle:
        handle.writelines(f"{row}\n" for row in rows)


def _mentions(messages: list[str], *needles: str) -> bool:
    return any(all(needle in message for needle in needles) for message in messages)


def test_clean_dataset_passes_with_errors_and_warnings_kept_apart(tmp_path):
    report = check_dataset(_dataset(tmp_path / "data"))
    assert report["ok"] and report["errors"] == []
    assert report["usable"] == report["label_rows"] == report["meters"] == 24
    assert report["with_decimal"] == 24 and report["inspected_images"] == 24
    assert report["canvases_sampled"] == {"medium": 24} and not report["deep"]
    # Rare digit counts are worth knowing but do not block training.
    assert _mentions(report["warnings"], "fewer than 50 examples")
    assert report["problems"] == {}


@pytest.mark.parametrize("missing", ["labels.txt", "images", "both"])
def test_missing_parts_are_reported_not_raised(tmp_path, missing, capsys):
    root = _dataset(tmp_path / "data", n=3)
    if missing in ("labels.txt", "both"):
        (root / "labels.txt").unlink()
    if missing in ("images", "both"):
        (root / "images").rename(root / "pictures")
    report = check_dataset(root)
    assert not report["ok"] and report["usable"] == 0
    expected = ("labels.txt", "images") if missing == "both" else (missing,)
    assert len(report["errors"]) == len(expected)
    for name in expected:
        assert _mentions(report["errors"], name, "not found")
    assert main(["check", "--data", str(root), *CLI]) == 1
    out = capsys.readouterr().out
    assert "[FAIL] dataset" in out and "error:" in out and "Traceback" not in out


def test_absent_dataset_folder_fails_cleanly(tmp_path):
    report = check_dataset(tmp_path / "nowhere")
    assert not report["ok"] and len(report["errors"]) == 2


@pytest.mark.parametrize(
    ("content", "needle"),
    [(b"", "is empty"), (b"\n  \n\n", "is empty"), (b"a.jpg\t12\xff\xfe\n", "not UTF-8")],
)
def test_empty_or_non_utf8_labels_file_is_an_error(tmp_path, content, needle):
    root = _dataset(tmp_path / "data", n=3)
    (root / "labels.txt").write_bytes(content)
    report = check_dataset(root)
    assert not report["ok"] and report["label_rows"] == 0
    assert _mentions(report["errors"], needle)
    assert main(["check", "--data", str(root), *CLI]) == 1


def test_rows_training_would_skip_are_classified_with_examples(tmp_path):
    root = _dataset(tmp_path / "data")
    _image(root / "images" / "bad.jpg")
    _add_rows(
        root,
        "just_a_name.jpg",
        "bad.jpg\t12a4",
        "bad.jpg\t1.2.3",
        "bad.jpg\t" + "1" * 25,
        "bad.jpg\t",
        "gone1.jpg\t123",
        "gone2.jpg\t123",
        "gone3.jpg\t123",
        "gone4.jpg\t123",
    )
    report = check_dataset(root)
    problems = report["problems"]
    assert report["label_rows"] == 33 and report["usable"] == 24
    assert problems["malformed"] == {"count": 1, "examples": ["just_a_name.jpg"]}
    assert problems["invalid_label"]["count"] == 4
    reasons = " | ".join(problems["invalid_label"]["examples"])
    assert "characters other than digits" in reasons and "more than one decimal" in reasons
    assert "longer than 24" in reasons
    # Counts are complete; examples stop at three so the report stays readable.
    assert problems["missing_image"] == {
        "count": 4,
        "examples": ["gone1.jpg", "gone2.jpg", "gone3.jpg"],
    }
    # Training skips these rows, so they warn rather than fail.
    assert report["ok"]
    for needle in ("malformed", "not digits", "not in images/"):
        assert _mentions(report["warnings"], needle, "training skips them")
    # An image named only by unusable rows is still accounted for, not an orphan.
    assert "orphan_image" not in problems


def test_duplicates_and_escaping_paths_fail_without_raising(tmp_path):
    root = _dataset(tmp_path / "data")
    _image(root / "outside.jpg")
    first = "1000000_crop.jpg"
    _add_rows(root, f"{first}\t0123.4", f"{first}\t999", "../outside.jpg\t123")
    # Training refuses this manifest outright; check must explain all of it at once.
    with pytest.raises(ValueError):
        parse_manifest(str(root), verbose=False)
    report = check_dataset(root)
    problems = report["problems"]
    assert not report["ok"] and report["usable"] == 24
    assert problems["duplicate_row"] == {"count": 1, "examples": [first]}
    assert problems["duplicate_filename"]["count"] == 1
    assert "0123.4 and 999" in problems["duplicate_filename"]["examples"][0]
    assert problems["outside_images"] == {"count": 1, "examples": ["../outside.jpg"]}
    assert _mentions(report["errors"], "repeat an earlier row exactly")
    assert _mentions(report["errors"], "different label")
    assert _mentions(report["errors"], "point outside images/", "../outside.jpg")


def test_label_with_no_cell_for_its_decimal_point_fails(tmp_path):
    root = _dataset(tmp_path / "data")
    _image(root / "images" / "2000000_crop.jpg")
    _add_rows(root, "2000000_crop.jpg\t.5")
    report = check_dataset(root)
    assert not report["ok"] and report["usable"] == 25
    assert report["problems"]["unrepresentable"] == {
        "count": 1,
        "examples": ["2000000_crop.jpg -> .5"],
    }
    assert _mentions(report["errors"], "seven-segment cells")


def test_unlabelled_images_only_warn(tmp_path):
    root = _dataset(tmp_path / "data")
    _image(root / "images" / "extra.png")
    _image(root / "images" / "nested" / "extra.jpg")
    (root / "images" / "notes.txt").write_text("not an image")
    report = check_dataset(root)
    assert report["ok"]
    assert report["problems"]["orphan_image"] == {
        "count": 2,
        "examples": ["extra.png", "nested/extra.jpg"],
    }
    assert _mentions(report["warnings"], "2 images", "no row in labels.txt")


def test_fast_check_flags_empty_files_and_bad_headers(tmp_path):
    root = _dataset(tmp_path / "data")
    (root / "images" / "1000000_crop.jpg").write_bytes(b"")
    (root / "images" / "1000001_crop.jpg").write_bytes(b"this is not an image")
    report = check_dataset(root)
    assert not report["ok"]
    found = report["problems"]["unreadable_image"]
    assert found["count"] == 2
    assert found["examples"] == [
        "1000000_crop.jpg: empty file",
        "1000001_crop.jpg: unreadable header",
    ]
    assert _mentions(report["errors"], "2 of 24 inspected images", "cannot be read")


def test_only_the_deep_check_finds_a_corrupt_body_behind_a_good_header(tmp_path):
    root = _dataset(tmp_path / "data")
    victim = root / "images" / "1000005_crop.png"
    _image(victim)
    victim.write_bytes(victim.read_bytes()[:60])  # PNG signature and size survive
    (root / "images" / "1000005_crop.jpg").unlink()
    labels = root / "labels.txt"
    labels.write_text(labels.read_text().replace("1000005_crop.jpg", victim.name))

    assert check_dataset(root)["ok"]
    report = check_dataset(root, deep=True)
    assert report["deep"] and not report["ok"]
    found = report["problems"]["unreadable_image"]
    assert found["count"] == 1 and found["examples"][0].startswith("1000005_crop.png: ")
    assert str(root) not in found["examples"][0]


def test_deep_check_decodes_every_image_even_past_the_sample_size(tmp_path):
    root = _dataset(tmp_path / "data")
    (root / "images" / "1000023_crop.jpg").write_bytes(b"")
    # Sampling every other image skips the last one; deep must not.
    sampled = check_dataset(root, sample=12)
    assert sampled["inspected_images"] == 12 and sampled["ok"]
    deep = check_dataset(root, sample=12, deep=True)
    assert deep["inspected_images"] == 24 and not deep["ok"]
    assert deep["problems"]["unreadable_image"]["count"] == 1


def test_tiny_images_warn(tmp_path):
    root = _dataset(tmp_path / "data")
    _image(root / "images" / "1000000_crop.jpg", height=7, width=60)
    _image(root / "images" / "1000001_crop.jpg", height=20, width=15)
    for deep in (False, True):
        report = check_dataset(root, deep=deep)
        assert report["ok"]
        assert report["problems"]["tiny_image"] == {
            "count": 2,
            "examples": ["1000000_crop.jpg (60x7)", "1000001_crop.jpg (15x20)"],
        }
        assert _mentions(report["warnings"], "smaller than 16x8 px")


def test_too_few_meters_fails_and_too_few_samples_warns(tmp_path):
    two = check_dataset(_dataset(tmp_path / "two", n=2))
    assert not two["ok"] and two["meters"] == 2
    assert _mentions(two["errors"], "fewer than three distinct meters")

    nineteen = check_dataset(_dataset(tmp_path / "nineteen", n=19))
    assert nineteen["ok"]
    assert _mentions(nineteen["warnings"], "only 19 usable samples")
    assert not _mentions(check_dataset(_dataset(tmp_path / "twenty", n=20))["warnings"], "only 20")


def test_no_usable_rows_is_a_single_clear_error(tmp_path):
    root = _dataset(tmp_path / "data", n=3)
    (root / "labels.txt").write_text("a.jpg\tabc\nb.jpg\n")
    report = check_dataset(root)
    assert not report["ok"] and report["label_rows"] == 2 and report["usable"] == 0
    assert _mentions(report["errors"], "no usable samples")
    assert not _mentions(report["errors"], "meters")


def test_existing_warnings_survive(tmp_path):
    root = _dataset(tmp_path / "data", label="012345")
    _image(root / "images" / "3000000_crop.jpg", height=96, width=100)
    _add_rows(root, "3000000_crop.jpg\t" + "1" * 24)  # 47 timesteps on a 30-step canvas
    report = check_dataset(root)
    assert report["ok"]
    assert _mentions(report["warnings"], "no label contains a decimal point")
    assert _mentions(report["warnings"], "too long for their canvas", "3000000_crop.jpg")
    assert _mentions(report["warnings"], "fewer than 50 examples for digit counts [6]")


def test_cli_prints_errors_and_warnings_and_sets_the_exit_code(tmp_path, capsys):
    root = _dataset(tmp_path / "data")
    assert main(["check", "--data", str(root), "--deep", *CLI]) == 0
    out = capsys.readouterr().out
    assert "[ok  ] dataset" in out and "warning: " in out and "error: " not in out

    (root / "images" / "1000000_crop.jpg").write_bytes(b"\xff\xd8 truncated")
    _add_rows(root, "gone.jpg\t123")
    assert main(["check", "--data", str(root), "--deep", *CLI]) == 1
    out = capsys.readouterr().out
    assert "[FAIL] dataset" in out
    assert "error: 1 of 24 inspected images cannot be read" in out
    assert "warning: 1 label rows name an image that is not in images/" in out


def test_cli_json_carries_the_full_report(tmp_path, capsys):
    import json

    root = _dataset(tmp_path / "data", n=2)
    assert main(["check", "--data", str(root), "--deep", "--json", *CLI]) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["ok"] and report["dataset"]["deep"]
    assert report["dataset"]["errors"] and "problems" in report["dataset"]
