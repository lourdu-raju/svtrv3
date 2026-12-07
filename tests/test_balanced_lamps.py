"""State balancing math and independent lamp sequence regression checks."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from svtrv3.decoding.lampctc import LampCTCDecoder, LampCTCLoss, lamp_ctc_log_probs
from svtrv3.decoding.segments import text_to_lamps
from svtrv3.losses.reconstruction import LampLoss, training_lamp_weights


def test_unweighted_lamp_loss_matches_smoothed_bce():
    z = torch.linspace(-3, 3, 16).reshape(1, 2, 8).requires_grad_()
    target = torch.tensor([text_to_lamps("17")]).float()
    loss = LampLoss(mode="uniform")(z, target, torch.tensor([2]))
    expected = F.binary_cross_entropy_with_logits(z, target * 0.98 + 0.01, reduction="sum") / 2
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_balancing_weights_expected_scale_and_off_gradient():
    labels = ["8"] * 90 + ["1"] * 10
    weights = torch.tensor(training_lamp_weights(labels))
    lamps = torch.tensor([text_to_lamps(s)[0] for s in labels]).float()
    frequency = lamps.mean(0)
    torch.testing.assert_close(
        weights[:, 0] * (1 - frequency) + weights[:, 1] * frequency, torch.ones(8)
    )
    assert weights[0, 0] > weights[0, 1]  # a is rare OFF
    assert weights[2].tolist() == [1, 1]  # c never OFF: no invented evidence
    z = torch.zeros(1, 1, 8, requires_grad=True)
    loss = LampLoss(label_smoothing=0, state_weights=weights.tolist())(
        z, lamps[-1:].unsqueeze(0), torch.tensor([1])
    )
    loss.backward()
    assert z.grad[0, 0, 0] > 0.5  # stronger descent toward OFF


def test_independent_lamp_sequence_preserves_repeats_and_decimal():
    cells = text_to_lamps("11.2")
    z = torch.full((7, 9), -12.0)
    z[:, 0] = 12
    for index, cell in zip([0, 2, 4], cells, strict=True):
        z[index, 0] = -12
        z[index, 1:] = torch.tensor(cell) * 24 - 12
    assert LampCTCDecoder().decode(z.numpy())["text"] == "11.2"
    torch.testing.assert_close(lamp_ctc_log_probs(z).exp().sum(-1), torch.ones(7))
    loss = LampCTCLoss()(
        z.unsqueeze(0).requires_grad_(), torch.tensor([cells]).float(), torch.tensor([3])
    )
    assert torch.isfinite(loss)
    loss.backward()


def test_lamp_ctc_dot_bias_changes_point_decision_without_changing_digit():
    z = torch.full((3, 9), -12.0)
    z[:, 0] = 12.0
    for index, digit in ((0, "1"), (2, "2")):
        z[index, 0] = -12.0
        z[index, 1:8] = torch.tensor(text_to_lamps(digit)[0][:7]) * 24.0 - 12.0
    z[0, 8] = -0.5
    assert LampCTCDecoder().decode(z.numpy())["text"] == "12"
    assert LampCTCDecoder(dot_bias=1.0).decode(z.numpy())["text"] == "1.2"


def test_impossible_repeated_cell_target_fails_instead_of_zero_loss():
    with pytest.raises(ValueError, match="insufficient timesteps"):
        LampCTCLoss()(torch.zeros(1, 2, 9), torch.tensor([text_to_lamps("11")]), torch.tensor([2]))


@pytest.mark.parametrize("weights", [[[1, 1]]] * 1 + [[[np.nan, 1]] * 8, [[0, 1]] * 8])
def test_bad_state_weights_rejected(weights):
    with pytest.raises(ValueError, match="state_weights"):
        LampLoss(state_weights=weights)


def test_balanced_ctc_alignment_does_not_depend_on_character_predictions():
    from svtrv3.data.records import RecognitionBatch
    from svtrv3.engine.objective import RecognitionObjective

    lamps = torch.tensor([text_to_lamps("11.")]).float()
    batch = RecognitionBatch(
        torch.zeros(1, 9, 8, 8),
        torch.tensor([2, 2, 11]),
        torch.tensor([3]),
        ["11."],
        torch.tensor([[2, 2, 11]]),
        "short",
        torch.tensor([[0, 5]]),
        {"cell_lamps": lamps, "cell_lengths": torch.tensor([2])},
    )
    cfg = dict(
        lamp_balance=True,
        lamp_state_weights=training_lamp_weights(["11.", "8"]),
        lamp_weight=1.0,
        lamp_start_epoch=1,
        lamp_warmup_epochs=0,
        align_weight=0.0,
        sgm_weight=0.0,
        ink_weight=0.0,
    )
    objective = RecognitionObjective(cfg)
    z = torch.randn(1, 5, 9, requires_grad=True)
    values = []
    for blank_bias in [-5.0, 5.0]:
        chars = torch.zeros(1, 5, 12)
        chars[:, :, 0] = blank_bias
        loss, parts = objective(
            None, {"log_probs": chars.log_softmax(-1), "lampctc_logits": z}, batch, 1
        )
        values.append(parts["lamp"])
        loss.backward()
        assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0
    assert values[0] == values[1]


def test_soft_alignment_weights_states_before_smoothing(monkeypatch):
    import svtrv3.losses.reconstruction as losses

    gamma = torch.tensor([[[0.25, 0.75]]])
    monkeypatch.setattr(
        losses, "cell_posteriors", lambda *args, **kwargs: (gamma, torch.zeros(1, 1))
    )
    z = torch.linspace(-2, 2, 8).reshape(1, 1, 8)
    cells = torch.tensor([text_to_lamps("18")]).float()
    states = torch.tensor([[3.0, 0.5]] * 8)
    actual = LampLoss(label_smoothing=0.2, state_weights=states.tolist())(
        z,
        cells,
        torch.tensor([2]),
        log_probs=torch.zeros(1, 1, 12),
        targets=torch.tensor([[2, 9]]),
        target_lengths=torch.tensor([2]),
        cell_of=torch.tensor([[0, 1]]),
    )
    expected = 0.0
    for index, probability in enumerate([0.25, 0.75]):
        bits = cells[:, index : index + 1]
        true_weight = bits * 0.5 + (1 - bits) * 3.0
        expected += (
            probability
            * (
                true_weight
                * F.binary_cross_entropy_with_logits(z, bits * 0.8 + 0.1, reduction="none")
            ).sum()
        )
    torch.testing.assert_close(actual, expected)
