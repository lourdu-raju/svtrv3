"""Auxiliary-to-independent transfer must preserve trained segment evidence."""

import pytest
import torch

from svtrv3.models.network import SVTRv3Config, SVTRv3Net


def model(mode):
    return SVTRv3Net(
        SVTRv3Config(dims=(32, 64, 96), depths=(1, 1, 1), lamp_mode=mode), train_heads=True
    )


def test_transfer_preserves_eight_outputs_and_new_blank(tmp_path):
    torch.manual_seed(11)
    source, target = model("aux").eval(), model("ctc").eval()
    checkpoint = tmp_path / "source.pth"
    torch.save({"model_state": source.state_dict()}, checkpoint)
    blank = {
        name: value[0].clone()
        for name, value in target.lampctc.state_dict().items()
        if name.startswith("net.2.")
    }
    target.load_backbone(str(checkpoint), transfer_lamps=True)
    features = torch.randn(2, 20, 96)
    # Same weights, but an 8-wide and a 9-wide layer may round differently.
    torch.testing.assert_close(
        source.lamps(features), target.lampctc(features)[..., 1:], rtol=0, atol=1e-6
    )
    for name, value in blank.items():
        torch.testing.assert_close(target.lampctc.state_dict()[name][0], value, rtol=0, atol=0)


def test_bad_transfer_fails_before_model_mutation(tmp_path):
    source, target = model("aux"), model("ctc")
    state = source.state_dict()
    state.pop("lamps.norm.weight")
    checkpoint = tmp_path / "bad.pth"
    torch.save({"model_state": state}, checkpoint)
    before = {k: v.clone() for k, v in target.state_dict().items()}
    with pytest.raises(ValueError, match="Incompatible auxiliary lamp"):
        target.load_backbone(str(checkpoint), transfer_lamps=True)
    for name, value in target.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_staged_training_freezes_parameters_and_batchnorm_then_unfreezes(monkeypatch):
    from svtrv3.data.records import RecognitionBatch
    from svtrv3.engine import trainer

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4))
            self.lampctc = torch.nn.Linear(4, 9)

        def forward_train(self, views):
            return self.lampctc(self.trunk(views))

    class Objective:
        def __init__(self, cfg):
            pass

        def __call__(self, net, outputs, batch, epoch):
            loss = (outputs - 1).square().mean()
            return loss, {"lamp": float(loss.detach())}

    monkeypatch.setattr(trainer, "RecognitionObjective", Objective)
    net = Tiny()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
    batch = RecognitionBatch(
        torch.randn(4, 4),
        torch.empty(0),
        torch.ones(4),
        ["1"] * 4,
        torch.ones(4, 1),
        "short",
        torch.zeros(4, 2),
    )
    before = {k: v.clone() for k, v in net.trunk.state_dict().items()}
    cfg = {"lamp_head_warmup_epochs": 1, "amp": False}
    trainer.train_epoch(net, [batch], optimizer, torch.device("cpu"), cfg, 1)
    for name, value in net.trunk.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    trainer.train_epoch(net, [batch], optimizer, torch.device("cpu"), cfg, 2)
    assert all(p.requires_grad for p in net.parameters())
    assert not torch.equal(net.trunk[0].weight, before["0.weight"])
    assert not torch.equal(net.trunk[1].running_mean, before["1.running_mean"])
