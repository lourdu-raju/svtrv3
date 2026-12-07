"""ONNX export must preserve inference behavior in the wrapped recognizer."""

import numpy as np
import pytest
import torch

from svtrv3.engine.onnx_export import InferenceGraph


class TinyRecognizer(torch.nn.Module):
    lamps = None
    lampctc = None

    def __init__(self):
        super().__init__()
        self.norm = torch.nn.BatchNorm1d(4)
        self.dropout = torch.nn.Dropout(0.8)

    def predict(self, views):
        return {"log_probs": self.dropout(self.norm(views)).log_softmax(-1)}


def test_onnx_export_preserves_eval_and_dynamic_batch_parity(tmp_path):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    net = TinyRecognizer().eval()
    graph = InferenceGraph(net)
    path = tmp_path / "inference.onnx"
    torch.onnx.export(
        graph,
        (torch.zeros(2, 4),),
        str(path),
        input_names=["views"],
        output_names=["log_probs"],
        dynamic_axes={"views": {0: "batch"}, "log_probs": {0: "batch"}},
        opset_version=18,
        dynamo=False,
        external_data=False,
    )
    assert not graph.training and not net.training
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for batch in (1, 3):
        views = torch.arange(batch * 4, dtype=torch.float32).reshape(batch, 4) / 4
        with torch.no_grad():
            expected = net.predict(views)["log_probs"].numpy()
        actual = session.run(None, {"views": views.numpy()})[0]
        np.testing.assert_allclose(actual, expected, atol=1e-6)
