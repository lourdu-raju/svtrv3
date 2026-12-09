"""Label-balanced sampling: rare kinds of reading are drawn more often."""

from collections import Counter

import pytest

from svtrv3.config import load_config
from svtrv3.data.batching import REPEAT_CAP, MSRBatchSampler, label_balance_weights


class _Dataset:
    def __init__(self, labels):
        self.labels = labels
        self.bin_to_indices = {"short": list(range(len(labels)))}

    def __len__(self):
        return len(self.labels)


def test_weights_favour_rare_groups_and_average_one():
    labels = [f"00{i:04d}" for i in range(900)] + [f"12{i:01d}" for i in range(9)] + ["1.5"]
    weights = label_balance_weights(labels, power=0.5)
    assert sum(weights) / len(weights) == pytest.approx(1.0)
    assert weights[0] < weights[900] < weights[-1]
    assert label_balance_weights(labels, power=0.0) == pytest.approx([1.0] * len(labels))
    assert label_balance_weights([]) == []
    with pytest.raises(ValueError):
        label_balance_weights(labels, power=1.5)


def test_repeated_reading_is_capped():
    labels = ["000000"] * (REPEAT_CAP * 10) + [f"00{i:04d}" for i in range(1, 501)]
    weights = label_balance_weights(labels, power=0.0)
    assert weights[0] * 10 == pytest.approx(weights[-1])


def test_sampler_keeps_epoch_length_and_changes_the_mix():
    labels = ["000000"] * 950 + ["12.5"] * 50
    dataset = _Dataset(labels)
    plain = MSRBatchSampler(dataset, 32, drop_last=False)
    balanced = MSRBatchSampler(
        dataset, 32, drop_last=False, weights=label_balance_weights(labels, power=1.0)
    )
    assert len(plain) == len(balanced)
    drawn = Counter(labels[i] for batch in balanced for i in batch)
    assert sum(drawn.values()) == len(labels)
    assert drawn["12.5"] > 300
    balanced.set_epoch(1)
    assert Counter(labels[i] for batch in balanced for i in batch) != drawn
    with pytest.raises(ValueError):
        MSRBatchSampler(dataset, 32, weights=[1.0])


def test_balance_keys_are_validated(tmp_path):
    recipe = tmp_path / "r.yaml"
    recipe.write_text("balance: true\nbalance_power: 0.7\n")
    cfg = load_config(str(recipe))
    assert cfg["balance"] is True and cfg["balance_power"] == 0.7
    recipe.write_text("balance_power: 2\n")
    with pytest.raises(ValueError):
        load_config(str(recipe))
