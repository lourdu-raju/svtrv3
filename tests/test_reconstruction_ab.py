"""An ink-head ablation must not change the lamp model's input augmentation."""

import cv2
import numpy as np
import pytest
import torch

from svtrv3.config import load_config
from svtrv3.data.dataset import MultiViewMeterDataset
from svtrv3.data.manifest import MeterSample


@pytest.mark.parametrize("width", [80, 112, 160], ids=["short", "medium", "long"])
@pytest.mark.parametrize("epoch", [1, 7])
def test_ink_ablation_preserves_identical_augmented_inputs(tmp_path, width, epoch):
    image = np.random.default_rng(3).integers(0, 256, (40, width, 3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "crop.png"), image)
    sample = MeterSample("crop.png", "12.3", "meter")
    common = load_config(aug_level="digital", crop_jitter=0.1)
    without_ink = MultiViewMeterDataset(
        tmp_path, [sample], {**common, "use_ink": False, "ink_weight": 0.0}, True
    )
    with_ink = MultiViewMeterDataset(tmp_path, [sample], common, True)
    without_ink.set_epoch(epoch)
    with_ink.set_epoch(epoch)
    a, b = without_ink[0], with_ink[0]
    assert torch.equal(a[0], b[0])
    assert a[3:6] == b[3:6]
    assert "ink_target" not in a[6] and "ink_target" in b[6]
    assert torch.equal(with_ink[0][0], b[0])
