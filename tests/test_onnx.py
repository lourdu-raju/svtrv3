"""ONNX export: every graph matches PyTorch and the bundle reads crops the same way."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from svtrv3.cli import main  # noqa: E402
from svtrv3.config import TrainingConfig  # noqa: E402
from svtrv3.engine.checkpoints import _save  # noqa: E402
from svtrv3.engine.optimization import ModelEMA  # noqa: E402
from svtrv3.models import build_model  # noqa: E402


def _crops(root: Path, n: int = 6) -> Path:
    import cv2

    root.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        label = "".join(str(d) for d in rng.integers(0, 10, 6))
        image = np.full((40, (90, 112, 170)[i % 3], 3), 200, np.uint8)  # one per canvas
        cv2.putText(image, label, (4, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)
        cv2.imwrite(str(root / f"{i}.png"), image)
    return root


@pytest.mark.parametrize("model", ["nano", "small"])
def test_onnx_bundle_matches_pytorch(tmp_path, model, capsys):
    net = build_model(model)
    checkpoint = tmp_path / "model.pth"
    _save(checkpoint, net, ModelEMA(net), TrainingConfig(model=model).to_dict(), 1, {"exact": 0.0})
    crops = _crops(tmp_path / "crops")
    bundle = tmp_path / "onnx"
    assert (
        main(
            [
                "export",
                "--ckpt",
                str(checkpoint),
                "--out",
                str(bundle),
                "--format",
                "onnx",
                "--parity-dir",
                str(crops),
                "--parity-n",
                "2",
            ]
        )
        == 0
    )
    manifest = json.loads((bundle / "manifest.json").read_text())
    assert manifest["model_config"]["dims"] == list(net.config.dims)
    assert len(list(bundle.glob("*.onnx"))) == len(net.msr_bins) == 3
    assert capsys.readouterr().out.count('"parity_ok": true') == 3

    readings = {}
    for name, source in (("onnx", bundle), ("torch", checkpoint)):
        out = tmp_path / f"{name}.jsonl"
        command = ["predict", "--ckpt", str(source), "--src", str(crops), "--out", str(out)]
        assert main([*command, "--device", "cpu", "--fp32"]) == 0
        readings[name] = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["text"] for r in readings["onnx"]] == [r["text"] for r in readings["torch"]]
    for a, b in zip(readings["onnx"], readings["torch"], strict=True):
        assert a["bin"] == b["bin"] and a["confidence"] == pytest.approx(b["confidence"], abs=1e-3)
