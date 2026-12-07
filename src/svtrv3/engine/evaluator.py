"""Batched recognition evaluation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.amp import autocast

from ..decoding.ctc import CTCDecoder
from ..decoding.prediction import PredictionDecoder
from ..models.network import SVTRv3Net
from .metrics import compute_metrics, confidence_report, digits_norm, head_agreement
from .progress import Progress
from .runtime import amp_dtype


@torch.no_grad()
def evaluate(
    net: SVTRv3Net, loader, device, cfg, desc: str = "val", confidence: bool = False
) -> dict[str, Any]:
    """Exact match / CER with the shipping decoder, plus the digits_norm benchmark metric.

    ``confidence=True`` adds a nested ``"confidence"`` report (calibration and
    review thresholds).  It is opt-in because the trainer stores this dict in
    every checkpoint and ranks on its scalar values; validation asks for it.
    """
    net.eval()
    use_amp = cfg.get("amp", True) and device.type == "cuda"
    dec = PredictionDecoder(net.config)
    plain = CTCDecoder(dot_bias=net.config.decode_dot_bias)
    plain_preds: list[str] = []
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    preds: list[str] = []
    gts: list[str] = []
    confidences: list[float] = []
    heads_agree: list[bool] = []
    total = 0.0
    progress = Progress(loader, desc=desc, unit="batch")
    correct = 0
    for views, targets, lengths, labels, _padded, _bin, _span in progress:
        views = views.to(device, non_blocking=True)
        with autocast(device.type, dtype=amp_dtype(cfg, device), enabled=use_amp):
            outputs = net.predict(views)
            lp_t = outputs["log_probs"]
        lp = lp_t.float().cpu().numpy()
        total += lp.shape[0] * float(
            ctc(
                lp_t.float().permute(1, 0, 2),
                targets.to(device),
                torch.full((lp.shape[0],), lp.shape[1], dtype=torch.long, device=device),
                lengths.to(device),
            )
        )
        arrays = {name: value.float().cpu().numpy() for name, value in outputs.items()}
        decoded = dec.decode(arrays)
        batch_preds = [d["text"] for d in decoded]
        confidences.extend(float(d["confidence"]) for d in decoded)
        heads_agree.extend(d["char_ctc"]["text"] == d["text"] for d in decoded if "char_ctc" in d)
        preds.extend(batch_preds)
        plain_preds.extend(d["text"] for d in plain.decode_batch(lp))
        gts.extend(labels)
        correct += sum(p == g for p, g in zip(batch_preds, labels, strict=True))
        progress.set(exact=f"{correct / len(gts):.1%}", loss=total / len(gts), images=len(gts))
    m: dict[str, Any] = dict(compute_metrics(preds, gts))
    m["digits"] = sum(
        digits_norm(p) == digits_norm(g) for p, g in zip(preds, gts, strict=True)
    ) / max(len(gts), 1)
    m["exact_plain"] = compute_metrics(plain_preds, gts)["exact"]
    m["loss"] = total / max(len(gts), 1)
    if confidence:
        right = [p == g for p, g in zip(preds, gts, strict=True)]
        m["confidence"] = confidence_report(confidences, right)
        if len(heads_agree) == len(right) and right:
            m["confidence"]["heads_agree"] = head_agreement(heads_agree, right)
    return m
