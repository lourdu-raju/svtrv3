"""Training must apply the last accumulation window and refuse empty updates."""

import pytest
import torch

from svtrv3.data.records import RecognitionBatch
from svtrv3.engine import trainer
from svtrv3.engine.optimization import ModelEMA


class ScalarRecognizer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))

    def forward_train(self, views):
        return {"prediction": views * self.weight}


class SquareObjective:
    def __init__(self, cfg):
        pass

    def __call__(self, net, out, batch, epoch):
        loss = out["prediction"].square().mean()
        return loss, {"ctc": float(loss.detach())}


def sample(value):
    return RecognitionBatch(
        torch.tensor([value]),
        torch.empty(0, dtype=torch.long),
        torch.zeros(1, dtype=torch.long),
        [""],
        torch.empty(1, 0, dtype=torch.long),
        "short",
        torch.tensor([[0, 1]]),
    )


@pytest.mark.parametrize("sized", [False, True])
def test_final_accumulation_window_is_applied(monkeypatch, sized):
    monkeypatch.setattr(trainer, "RecognitionObjective", SquareObjective)
    net = ScalarRecognizer()
    ema = ModelEMA(net)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
    batches = [sample(1.0), sample(2.0), sample(3.0)]
    loader = batches if sized else iter(batches)
    result = trainer.train_epoch(
        net,
        loader,
        optimizer,
        torch.device("cpu"),
        {"accum_steps": 2, "amp": False, "grad_clip": 100.0},
        1,
        ema,
    )
    assert float(net.weight.detach()) == pytest.approx(-0.4)
    assert result["optimizer_steps"] == ema.updates == 2
    assert result["samples"] == 3


def test_all_nonfinite_batches_cannot_complete_an_epoch(monkeypatch):
    monkeypatch.setattr(trainer, "RecognitionObjective", SquareObjective)
    net = ScalarRecognizer()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
    with pytest.raises(RuntimeError, match="refusing to save"):
        trainer.train_epoch(
            net, [sample(float("inf"))], optimizer, torch.device("cpu"), {"amp": False}, 1
        )
    assert float(net.weight.detach()) == 1.0
