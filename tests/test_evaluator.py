"""Validation loss must weight crops equally across unequal canvas batches."""

import pytest
import torch

from svtrv3.engine.evaluator import evaluate
from svtrv3.models.network import SVTRv3Config


class IdentityRecognizer(torch.nn.Module):
    config = SVTRv3Config(use_lamps=False, use_ink=False)

    def predict(self, views):
        return {"log_probs": views}


def batch(log_probs):
    n = len(log_probs)
    return (
        log_probs,
        torch.full((n,), 2, dtype=torch.long),
        torch.ones(n, dtype=torch.long),
        ["1"] * n,
        torch.full((n, 1), 2, dtype=torch.long),
        "short",
        torch.tensor([[0, log_probs.shape[1]]] * n),
    )


def test_validation_loss_does_not_change_with_partial_batches():
    logits = torch.zeros(3, 4, 12)
    logits[:, :, 2] = torch.tensor([0.0, 2.0, 5.0]).reshape(3, 1)
    lp = logits.log_softmax(-1)
    net, device = IdentityRecognizer(), torch.device("cpu")
    singles = evaluate(net, [batch(lp[i : i + 1]) for i in range(3)], device, {"amp": False})
    mixed = evaluate(net, [batch(lp[:2]), batch(lp[2:])], device, {"amp": False})
    assert mixed["loss"] == pytest.approx(singles["loss"], abs=1e-6)
    assert mixed["n"] == singles["n"] == 3
