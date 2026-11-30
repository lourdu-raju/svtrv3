"""Batched recognition evaluation."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.amp import autocast

from ..decode import CTCDecoder
from ..decoding import PredictionDecoder
from ..model import SVTRv3Net
from .metrics import compute_metrics, digits_norm
from .runtime import amp_dtype


@torch.no_grad()
def evaluate(net: SVTRv3Net, loader, device, cfg) -> dict[str, float]:
    """Exact match / CER with the shipping decoder, plus the digits_norm benchmark metric."""
    net.eval()
    use_amp = cfg.get("amp", True) and device.type == "cuda"
    dec = PredictionDecoder(net.config)
    plain = CTCDecoder(dot_bias=net.config.decode_dot_bias)
    plain_preds: list[str] = []
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    preds: list[str] = []
    gts: list[str] = []
    total = 0.0
    for views, targets, lengths, labels, _padded, _bin, _span in loader:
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
        preds.extend(d["text"] for d in dec.decode(arrays))
        plain_preds.extend(d["text"] for d in plain.decode_batch(lp))
        gts.extend(labels)
    m = compute_metrics(preds, gts)
    m["digits"] = sum(
        digits_norm(p) == digits_norm(g) for p, g in zip(preds, gts, strict=True)
    ) / max(len(gts), 1)
    m["exact_plain"] = compute_metrics(plain_preds, gts)["exact"]
    m["loss"] = total / max(len(gts), 1)
    return m
