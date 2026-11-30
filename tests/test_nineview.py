"""Guarantees the 9-view package is shipped on.

* config / geometry: bins validated, no process-global state, unknown keys refused
* decoder: runs, repeats, decimal folding
* model: shapes per canvas, SGM excluded from inference
* checkpoint guards: missing gate floor or foreign heads refuse to load
* golden parity: the shipped checkpoint reproduces the *pre-cleanup* code's
  log-probs and readings on 18 real crops (fixture captured from tag
  svtrv3-pre-nineview-cleanup)
* views: the batched GPU views are bit-identical to the numpy reference
* training: a tiny run trains, checkpoints, reloads and exports
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from svtrv3.config import (
    DEFAULT_MSR_BINS,
    load_config,
    make_msr_bins,
    select_msr_bin,
    validate_bins,
)
from svtrv3.decode import CTCDecoder
from svtrv3.engine import export_inference_checkpoint, load_checkpoint
from svtrv3.model import SVTRv3Config, SVTRv3Net
from svtrv3.security import read_checkpoint
from svtrv3.views import VIEW_NAMES, build_views

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "golden18.npz"
SHIPPED = ROOT / "runs" / "prod" / "nineview" / "best.pth"
CUDA = torch.cuda.is_available()


# ----------------------------------------------------------------- config


def test_bins_validate_and_select():
    assert validate_bins(DEFAULT_MSR_BINS) == DEFAULT_MSR_BINS
    assert select_msr_bin(96, 200, DEFAULT_MSR_BINS)["name"] == "short"
    assert select_msr_bin(96, 260, DEFAULT_MSR_BINS)["name"] == "medium"
    assert select_msr_bin(96, 900, DEFAULT_MSR_BINS)["name"] == "long"
    bad = [dict(b) for b in DEFAULT_MSR_BINS]
    bad[1]["timesteps"] = 37
    with pytest.raises(ValueError):
        validate_bins(bad)
    bad = [dict(b) for b in DEFAULT_MSR_BINS]
    bad[1]["min_ar"] = 2.6
    with pytest.raises(ValueError):
        validate_bins(bad)
    assert make_msr_bins(96, (2.5, 3.1))[1]["width"] == 304


def test_config_refuses_unknown_keys():
    assert load_config()["views"] == list(VIEW_NAMES)
    with pytest.raises(ValueError, match="obsolete_research_key"):
        load_config(obsolete_research_key=0.2)


def test_two_models_keep_their_own_geometry():
    a = SVTRv3Net(SVTRv3Config(), train_heads=False)
    b = SVTRv3Net(SVTRv3Config(msr_bins=list(make_msr_bins(96, (2.0, 3.5)))), train_heads=False)
    assert a.msr_bins == DEFAULT_MSR_BINS
    assert b.msr_bins != a.msr_bins


# --------------------------------------------------------- data grouping


@pytest.mark.parametrize(
    "fname,expected",
    [
        ("bihar46k_10140039131.0_bb84833a.png", "C10140039131"),  # consumer then '.'
        ("2026-05-02-11-37-26-491_10140039131.jpg", "C10140039131"),  # trailing consumer
        ("bihar46k_upload_1778495785299_9b6206e5.jpg", "U1778495785299"),  # one app upload
        ("t_v1_100002251.jpg", "C100002251"),  # source tag stripped
        ("t_v1_21012025D1R54QMR501379919.jpg", "MQMR501379919"),  # register id, not the date
        ("100003166_copy_3.jpeg", "C100003166"),
    ],
)
def test_meter_id_groups_photos_of_one_meter(fname, expected):
    from svtrv3.dataset import meter_id_of

    assert meter_id_of(fname) == expected


def test_group_split_keeps_meters_disjoint():
    from svtrv3.dataset import MeterSample, group_split, meter_id_of

    names = [f"bihar46k_{10140039000 + i // 3}.0_{i:04x}.png" for i in range(300)]
    samples = [MeterSample(n, "123", meter_id_of(n)) for n in names]
    sp = group_split(samples, (0.8, 0.1, 0.1), seed=1)
    ids = {k: {s.meter_id for s in v} for k, v in sp.items()}
    assert (
        not (ids["train"] & ids["val"])
        and not (ids["train"] & ids["test"])
        and not (ids["val"] & ids["test"])
    )


def test_leakage_keys_ignore_dates_but_catch_meters():
    from svtrv3.data.manifest import identity_keys

    assert not (
        identity_keys("t_v1_21012025D1R54QMR501379919.jpg")
        & identity_keys("21012025E4G18QMR105323886.jpeg")
    )
    assert identity_keys("bihar46k_10530053171.0_3eef.png") & identity_keys(
        "upload_kvah_2026-05-26-18-07-24_10530053171.jpg"
    )
    assert identity_keys("bihar46k_upload_1778063840781_aa.jpg") & identity_keys(
        "upload_1778063840781_230707941184.jpg"
    )


def test_image_size_reads_png_header(tmp_path):
    import cv2

    from svtrv3.dataset import image_size

    p = tmp_path / "x.png"
    cv2.imwrite(str(p), np.zeros((37, 113, 3), np.uint8))
    assert image_size(p) == (37, 113)


# ---------------------------------------------------------------- decoder


def _lp(seq, t=12):
    lp = np.full((len(seq), t), -20.0, dtype=np.float32)
    for i, c in enumerate(seq):
        lp[i, c] = 0.0
    return lp


def test_decoder_runs_repeats_and_point():
    d = CTCDecoder()
    # classes: 0 blank, 1..10 digits '0'..'9', 11 '.'
    assert d.decode(_lp([2, 2, 0, 2, 3]))["text"] == "112"  # blank separates a repeat
    assert d.decode(_lp([5, 11, 6]))["text"] == "4.5"  # point folds onto the digit before
    assert d.decode(_lp([11, 5]))["text"] == "4"  # leading point dropped
    assert d.decode(_lp([0, 0, 0]))["text"] == ""
    r = d.decode(_lp([2, 3]))
    assert len(r["char_confidences"]) == 2 and r["confidence"] == pytest.approx(1.0, abs=1e-6)


def test_dot_bias_recovers_underconfident_point():
    import numpy as np

    from svtrv3.config import DEFAULT_DOT_BIAS

    d = CTCDecoder()
    # '4', then a frame where '5'(0.40) beats '.'(0.36) by a hair, then '5'
    lp = np.full((3, 12), -20.0, dtype=np.float32)
    lp[0, 5] = 0.0
    lp[1, 6] = np.log(0.40)
    lp[1, 11] = np.log(0.36)
    lp[2, 6] = 0.0
    assert d.decode(lp)["text"] == "45"  # plain argmax drops the point
    assert d.decode(lp, dot_bias=1.0)["text"] == "4.5"  # the nudge recovers it
    # a non-decimal read has ~0 dot probability, so the bias cannot invent a point
    nod = np.full((2, 12), -20.0, dtype=np.float32)
    nod[0, 5] = 0.0
    nod[1, 6] = 0.0
    assert d.decode(nod, dot_bias=1.0)["text"] == "45"
    # the shipped default is the tuned value and the reader applies it
    assert DEFAULT_DOT_BIAS == 1.0
    assert CTCDecoder(dot_bias=1.0).decode(lp)["text"] == "4.5"


# ------------------------------------------------------------------ model


@pytest.mark.parametrize("b", DEFAULT_MSR_BINS, ids=lambda b: b["name"])
def test_forward_shapes(b):
    net = SVTRv3Net(SVTRv3Config(), train_heads=False).eval()
    x = torch.zeros(2, 9, int(b["height"]), int(b["width"]))
    assert net(x).shape == (2, int(b["timesteps"]), 12)


def test_inference_net_has_no_sgm():
    full = SVTRv3Net(SVTRv3Config(), train_heads=True)
    inf = SVTRv3Net(SVTRv3Config(), train_heads=False)
    assert inf.sgm is None
    assert not any(k.startswith("sgm.") for k in full.inference_state_dict())
    assert set(full.inference_state_dict()) == set(inf.state_dict())


def _save_tmp(tmp_path, state, mc):
    p = tmp_path / "ck.pth"
    torch.save(dict(model_config=mc, ema_state=state), p)
    return str(p)


def test_load_refuses_missing_gate_floor(tmp_path):
    net = SVTRv3Net(SVTRv3Config(), train_heads=False)
    state = {k: v for k, v in net.state_dict().items() if k != "gate.alpha_floor"}
    with pytest.raises(ValueError, match="alpha_floor"):
        load_checkpoint(_save_tmp(tmp_path, state, net.config.to_dict()), torch.device("cpu"))


def test_load_refuses_undeclared_heads_and_omits_training_ink(tmp_path):
    net = SVTRv3Net(SVTRv3Config(), train_heads=False)
    state = dict(net.state_dict())
    state["lampctc.net.0.weight"] = torch.zeros(1)
    with pytest.raises(ValueError, match="Incompatible checkpoint tensors"):
        load_checkpoint(_save_tmp(tmp_path, state, net.config.to_dict()), torch.device("cpu"))
    mc = net.config.to_dict()
    mc["use_ink"] = True
    loaded, _ = load_checkpoint(
        _save_tmp(tmp_path, dict(net.state_dict()), mc), torch.device("cpu")
    )
    assert loaded.config.use_ink and loaded.ink is None


# ---------------------------------------------------------- golden parity


@pytest.mark.skipif(not SHIPPED.exists(), reason="shipped checkpoint not present")
def test_shipped_checkpoint_reproduces_pre_cleanup_code(monkeypatch):
    # The fixture was computed by the old code in strict fp32 at batch 6 per
    # canvas.  TF32 (on by default for cuDNN) makes results batch-dependent, so
    # it is off here too.
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    dev = torch.device("cuda" if CUDA else "cpu")
    net, _ = load_checkpoint(str(SHIPPED), dev)
    assert net.sgm is None and abs(net.gate_mix - 0.5204) < 1e-3
    f = np.load(FIX)
    dec = CTCDecoder()
    for bn in ("short", "medium", "long"):
        v = np.stack([build_views(c, net.config.view_names) for c in f[f"{bn}_canvas"]])
        with torch.no_grad():
            lp = net(torch.from_numpy(v).to(dev)).float().cpu().numpy()
        assert np.abs(lp - f[f"{bn}_logp"]).max() < (1e-5 if CUDA else 1e-3)
        assert [dec.decode(x)["text"] for x in lp] == [str(t) for t in f[f"{bn}_text"]]


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
def test_gpu_views_bit_identical_to_reference():
    from svtrv3.views_gpu import GPUViews

    gv = GPUViews(VIEW_NAMES, torch.device("cuda"))
    f = np.load(FIX)
    for bn in ("short", "medium", "long"):
        canv = list(f[f"{bn}_canvas"])
        ref = np.stack([build_views(c, VIEW_NAMES) for c in canv])
        got = gv(canv).cpu().numpy()
        for k, name in enumerate(VIEW_NAMES):
            assert np.array_equal(got[:, k], ref[:, k]), f"{bn}/{name} differs"


# --------------------------------------------------------------- training


def _tiny_dataset(root: Path, n: int = 24) -> Path:
    import cv2

    (root / "images").mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        label = "".join(str(d) for d in rng.integers(0, 10, 6))
        img = np.full((40, 120 + 30 * (i % 3), 3), 200, np.uint8)
        cv2.putText(img, label, (4, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
        name = f"{1000000 + i}_crop.jpg"
        cv2.imwrite(str(root / "images" / name), img)
        rows.append(f"{name}\t{label}")
    (root / "labels.txt").write_text("\n".join(rows))
    return root


@pytest.mark.skipif(not CUDA, reason="training smoke test needs CUDA")
def test_train_smoke_checkpoint_and_export(tmp_path):
    from svtrv3.engine import fit

    data = _tiny_dataset(tmp_path / "data")
    cfg = load_config(
        epochs=1,
        batch=4,
        accum_steps=1,
        workers=0,
        compile=False,
        allow_busy_gpu=True,
        split=(0.5, 0.25, 0.25),
        patience=5,
        warmup_epochs=2,
    )
    best = fit(str(data), cfg, str(tmp_path / "runs"), "smoke")
    net, ck = load_checkpoint(best, torch.device("cuda"))
    assert ck["epoch"] == 1 and net.sgm is None
    import json

    history = json.loads((Path(best).parent / "history.json").read_text())
    assert history[0]["lr"] == pytest.approx(cfg["lr"] / cfg["warmup_epochs"])
    assert history[0]["next_lr"] == pytest.approx(cfg["lr"])
    assert net.lamps is not None and net.config.use_ink
    assert history[0]["train_lamp"] > 0 and history[0]["train_ink"] > 0
    info = export_inference_checkpoint(best, str(tmp_path / "inf.pth"))
    assert info["params"] < sum(v.numel() for v in read_checkpoint(best)["ema_state"].values())
