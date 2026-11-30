"""Public API contracts and training edge cases."""

import numpy as np
import pytest
import torch

from svtrv3 import SVTR, api
from svtrv3.dataset import MSRBatchSampler
from svtrv3.engine import train_epoch


def test_train_uses_checkpoint_and_overrides(monkeypatch):
    calls = {}

    class FakeTrainer:
        def __init__(self, cfg, callbacks=()):
            calls["cfg"] = cfg

        def fit(self, data, project, name):
            calls.update(data=data, project=project, name=name)
            return "runs/example/best.pth"

    monkeypatch.setattr(api, "Trainer", FakeTrainer)
    model = SVTR("old.pth")
    assert model.train("data", epochs=2, finetune=True) == "runs/example/best.pth"
    assert calls["cfg"]["init_ckpt"] == "old.pth"
    assert calls["cfg"]["epochs"] == 2
    assert model.checkpoint == "runs/example/best.pth"


def test_predict_preserves_order_and_rgb(monkeypatch):
    image = np.zeros((4, 8, 3), dtype=np.uint8)

    class FakePredictor:
        def __init__(self, checkpoint, options):
            assert checkpoint == "model.pth"

        def stream(self, source):
            assert source is image
            yield {"text": "123"}

        def close(self):
            return None

    monkeypatch.setattr(api, "Predictor", FakePredictor)
    assert SVTR("model.pth").predict(image) == [{"text": "123"}]
    with pytest.raises(ValueError, match="checkpoint"):
        SVTR().predict(image)


def test_sampler_keeps_partial_batch():
    class Dataset:
        bin_to_indices = {"short": [0, 1, 2]}

    assert list(MSRBatchSampler(Dataset(), 8, shuffle=False, drop_last=False)) == [[0, 1, 2]]
    with pytest.raises(ValueError, match="positive"):
        MSRBatchSampler(Dataset(), 0)


def test_partial_accumulation_updates_weights():
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(0.0))

        def forward_train(self, views):
            logits = torch.stack((self.weight.expand(1, 3), -self.weight.expand(1, 3)), dim=-1)
            return {"log_probs": logits.log_softmax(-1)}

    model = Tiny()
    optim = torch.optim.SGD(model.parameters(), lr=0.1)
    batch = (
        torch.zeros(1, 1),
        torch.tensor([1]),
        torch.tensor([1]),
        ["0"],
        torch.tensor([[1]]),
        "short",
        torch.tensor([[0, 3]]),
    )
    cfg = {
        "amp": False,
        "accum_steps": 4,
        "ctc_weight": 1.0,
        "align_weight": 0.0,
        "sgm_weight": 0.0,
    }
    train_epoch(model, [batch], optim, torch.device("cpu"), cfg, 1)
    assert model.weight.item() != 0.0
