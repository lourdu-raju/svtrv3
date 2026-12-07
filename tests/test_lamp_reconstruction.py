"""Independent numerical and boundary checks for lamp reconstruction only."""

import itertools

import numpy as np
import pytest
import torch

from svtrv3.decoding.codec import CTCCodec
from svtrv3.decoding.repair import RepairDecoder
from svtrv3.decoding.segments import LEGAL, char_to_cell, lamp_code, repair, text_to_lamps
from svtrv3.losses.align import cell_posteriors, ctc_state_posteriors, ctc_viterbi_states
from svtrv3.losses.reconstruction import LampLoss
from svtrv3.models.heads import LampHead


def enumerate_paths(log_probs, target, usable):
    """Reference occupancy by enumerating CTC class paths, without a lattice."""
    time, classes = log_probs.shape
    occupancy = torch.zeros(time, len(target), dtype=torch.float64)
    blanks = torch.zeros(time, dtype=torch.float64)
    hard = torch.zeros_like(occupancy)
    total, best_probability, best_positions = 0.0, -1.0, []
    for path in itertools.product(range(classes), repeat=usable):
        collapsed, positions, previous = [], [], None
        for value in path:
            if value != 0 and value != previous:
                collapsed.append(value)
            positions.append(len(collapsed) - 1 if value else -1)
            previous = value
        if collapsed != target:
            continue
        probability = float(
            np.prod([float(log_probs[t, value].exp()) for t, value in enumerate(path)])
        )
        total += probability
        for t, position in enumerate(positions):
            if position >= 0:
                occupancy[t, position] += probability
            else:
                blanks[t] += probability
        if probability > best_probability:
            best_probability, best_positions = probability, positions
    if total:
        occupancy /= total
        blanks[:usable] /= total
    else:
        blanks[:usable] = 1
    blanks[usable:] = 1
    for t, position in enumerate(best_positions):
        if position >= 0:
            hard[t, position] = 1
    return occupancy, blanks, hard


@pytest.mark.parametrize("target", [[], [1], [1, 1], [1, 2], [1, 3, 2]])
@pytest.mark.parametrize("usable", [0, 2, 4])
def test_lamp_alignment_matches_exhaustive_paths(target, usable):
    logits = torch.randn(1, 4, 4, generator=torch.Generator().manual_seed(7))
    log_probs = logits.log_softmax(-1)
    targets = torch.tensor([target], dtype=torch.long)
    lengths = torch.tensor([len(target)])
    input_lengths = torch.tensor([usable])
    expected, blank_expected, hard_expected = enumerate_paths(log_probs[0].double(), target, usable)
    actual, blank_actual = ctc_state_posteriors(log_probs, targets, lengths, input_lengths)
    hard = ctc_viterbi_states(log_probs, targets, lengths, input_lengths)
    torch.testing.assert_close(actual[0].double(), expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(blank_actual[0].double(), blank_expected, atol=2e-5, rtol=2e-5)
    assert torch.equal(hard[0].double(), hard_expected)


def test_decimal_occupancy_belongs_to_preceding_cell():
    label = "11.0"
    assert char_to_cell(label) == [0, 1, 1, 2]
    assert text_to_lamps(label) == [lamp_code("1"), lamp_code("1", True), lamp_code("0")]
    lp = torch.randn(1, 6, 12).log_softmax(-1)
    target = torch.tensor([CTCCodec().encode(label)])
    lengths = torch.tensor([len(label)])
    mapping = torch.tensor([char_to_cell(label)])
    chars, _ = ctc_state_posteriors(lp, target, lengths)
    cells, _ = cell_posteriors(lp, target, lengths, mapping, 3)
    torch.testing.assert_close(cells[:, :, 0], chars[:, :, 0])
    torch.testing.assert_close(cells[:, :, 1], chars[:, :, 1] + chars[:, :, 2])
    torch.testing.assert_close(cells[:, :, 2], chars[:, :, 3])


@pytest.mark.parametrize("slots", [0, 1])
def test_no_cell_supervision_has_zero_loss_and_gradient(slots):
    logits = torch.randn(2, 3, 8, requires_grad=True)
    loss = LampLoss(mode="uniform")(
        logits, torch.zeros(2, slots, 8), torch.zeros(2, dtype=torch.long)
    )
    loss.backward()
    assert float(loss.detach()) == 0
    assert torch.equal(logits.grad, torch.zeros_like(logits))


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_lamp_smoothing_is_rejected(value):
    with pytest.raises(ValueError, match="label_smoothing"):
        LampLoss(label_smoothing=value)


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_posterior_sharpening_is_rejected(value):
    with pytest.raises(ValueError, match="sharpen"):
        LampLoss(sharpen=value)


@pytest.mark.parametrize("length", [-1, 2])
def test_invalid_cell_lengths_are_rejected(length):
    with pytest.raises(ValueError, match="cell_lengths"):
        LampLoss()(torch.zeros(1, 2, 8), torch.zeros(1, 1, 8), torch.tensor([length]))


@pytest.mark.parametrize("kernel", [0, 2, 4, -1, 2.5, True])
def test_invalid_temporal_kernel_is_rejected(kernel):
    with pytest.raises(ValueError, match="positive odd"):
        LampHead(32, kernel=kernel)


def test_lamp_loss_backpropagates_through_head_not_alignment_targets():
    seq = torch.randn(2, 6, 32, requires_grad=True)
    head = LampHead(32)
    lp = torch.randn(2, 6, 12).log_softmax(-1).detach().requires_grad_()
    cells = torch.tensor([text_to_lamps("1.2"), text_to_lamps("11")], dtype=torch.float32)
    targets = torch.tensor([[2, 11, 3], [2, 2, 0]])
    loss = LampLoss()(
        head(seq),
        cells,
        torch.tensor([2, 2]),
        log_probs=lp,
        targets=targets,
        target_lengths=torch.tensor([3, 2]),
        cell_of=torch.tensor([[0, 0, 1], [0, 1, 0]]),
    )
    loss.backward()
    assert lp.grad is None
    for gradient in [seq.grad, head.temporal.weight.grad, head.net[-1].weight.grad]:
        assert bool(torch.isfinite(gradient).all())
        assert float(gradient.abs().sum()) > 0


def test_lamp_fusion_can_repair_an_ambiguous_character():
    probs = np.full((1, 12), 1e-8, dtype=np.float32)
    probs[0, 1], probs[0, 9] = 0.55, 0.45  # CTC prefers 0 to 8.
    lamps = np.array([lamp_code("8")], dtype=np.float32) * 0.98 + 0.01
    assert RepairDecoder(lamp_weight=0).decode(np.log(probs), lamps)["text"] == "0"
    repaired = RepairDecoder().decode(np.log(probs), lamps)
    assert repaired["text"] == "8" and len(repaired["repairs"]) == 1


def test_disagreeing_lamp_winner_cannot_override_a_correct_digit():
    probabilities = np.full((1, 12), 1e-8, dtype=np.float32)
    probabilities[0, 5] = 0.5696  # Character head prefers 4.
    probabilities[0, 10] = 0.30
    probabilities[0, 9] = 0.10
    lamps = np.array([[0.871, 0.871, 0.975, 0.891, 0.526, 0.954, 0.753, 0.194]], dtype=np.float32)
    assert RepairDecoder(repair_margin=0).decode(np.log(probabilities), lamps)["text"] == "9"
    guarded = RepairDecoder().decode(np.log(probabilities), lamps)
    assert guarded["text"] == "4" and guarded["repairs"] == []


def test_strong_character_prediction_is_protected_from_conflicting_lamps():
    probabilities = np.full((1, 12), 1e-8, dtype=np.float32)
    probabilities[0, 9], probabilities[0, 2] = 0.95, 0.04
    lamps = np.array([lamp_code("1")], dtype=np.float32) * 0.98 + 0.01
    assert RepairDecoder(repair_margin=0).decode(np.log(probabilities), lamps)["text"] == "1"
    assert RepairDecoder().decode(np.log(probabilities), lamps)["text"] == "8"


@pytest.mark.parametrize("margin", [-1, float("nan"), float("inf")])
def test_invalid_fusion_guard_is_rejected(margin):
    with pytest.raises(ValueError, match="repair_margin"):
        RepairDecoder(repair_margin=margin)


def test_requested_repair_margin_is_enforced():
    with pytest.raises(ValueError, match="below min_margin"):
        repair([0.5] * 8, min_margin=1.0)
    probabilities = np.array(lamp_code("8"), dtype=np.float32) * 0.98 + 0.01
    digit, point, margin, _ = repair(probabilities, min_margin=1.0)
    assert digit == "8" and not point and margin >= 1.0


@pytest.mark.parametrize("probabilities", [[0.5] * 7, [float("nan")] * 8, [1.5] * 8])
def test_invalid_repair_probabilities_are_rejected(probabilities):
    with pytest.raises(ValueError, match="probabilities"):
        repair(probabilities)


@pytest.mark.parametrize("code,expected", list(LEGAL.items()))
def test_every_legal_lamp_pattern_reconstructs_its_cell(code, expected):
    digit, point = expected
    probs = np.full((1, 12), 1e-8, dtype=np.float32)
    probs[0, int(digit) + 1] = 1.0
    lamps = np.array([code], dtype=np.float32) * 0.98 + 0.01
    output = RepairDecoder(dp_min=0.7).decode(np.log(probs), lamps)
    assert output["text"] == digit + ("." if point else "")


def test_legacy_decoder_can_enable_guard_without_mutating_saved_config():
    from svtrv3.decoding.prediction import PredictionDecoder
    from svtrv3.models.network import SVTRv3Config

    saved = SVTRv3Config.from_dict({"use_lamps": True})
    assert saved.decode_repair_margin == 0
    assert PredictionDecoder(saved).decoder.repair_margin == 0
    assert PredictionDecoder(saved, repair_margin=0.5).decoder.repair_margin == 0.5
    assert saved.decode_repair_margin == 0


@pytest.mark.parametrize("margin", [-1, float("nan"), float("inf"), True])
def test_invalid_prediction_repair_override_fails_early(margin):
    from svtrv3.engine.predictor import PredictOptions

    with pytest.raises(ValueError, match="repair_margin"):
        PredictOptions(repair_margin=margin)
