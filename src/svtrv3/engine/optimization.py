"""Optimizer, learning-rate schedule, and exponential moving average."""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn

from ..models.network import SVTRv3Net


class ModelEMA:
    """Exponential moving average of the weights; ``best.pth`` stores it."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        self.updates = 0
        for p in self.ema.parameters():
            p.requires_grad_(False)

    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        with torch.no_grad():
            for ep, mp in zip(self.ema.parameters(), model.parameters(), strict=True):
                ep.mul_(d).add_(mp.detach(), alpha=1 - d)
            for eb, mb in zip(self.ema.buffers(), model.buffers(), strict=True):
                eb.copy_(mb)


def build_scheduler(optimizer, cfg: dict[str, Any]):
    warmup, total = cfg.get("warmup_epochs", 3), cfg["epochs"]
    min_ratio = cfg.get("min_lr", 1e-6) / cfg["lr"]

    def lr_fn(epoch: int) -> float:
        if epoch < warmup:
            return (epoch + 1) / max(warmup, 1)
        prog = (epoch - warmup) / max(total - warmup, 1)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)


def build_optimizer(net: SVTRv3Net, cfg: dict[str, Any]):
    """Small lr for the warm-started trunk, ``fresh_lr_mult`` x for the new gate.

    The gate sits in *front* of the trunk: at the trunk's lr it would stay
    random for epochs while feeding the trunk noise; at the gate's lr the trunk
    would lose what it knew.
    """
    base = float(cfg["lr"])
    mult = float(cfg.get("fresh_lr_mult", 10.0))
    wd = float(cfg.get("weight_decay", 1e-4))
    fresh_prefixes = tuple(cfg.get("fresh_modules", ("gate.",)))
    trunk, fresh = [], []
    for name, prm in net.named_parameters():
        if prm.requires_grad:
            (fresh if name.startswith(fresh_prefixes) else trunk).append(prm)
    groups = [{"params": trunk, "lr": base, "weight_decay": wd}]
    if fresh:
        groups.append({"params": fresh, "lr": base * mult, "weight_decay": wd})
    return torch.optim.AdamW(groups, lr=base, weight_decay=wd)
