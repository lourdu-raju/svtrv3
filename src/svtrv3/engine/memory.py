"""GPU memory preflight for training."""

from __future__ import annotations

import os
from typing import Any

import torch
from torch.amp import autocast

from ..data.records import RecognitionBatch
from ..decoding.segments import text_to_lamps
from ..models.network import SVTRv3Net
from .objective import RecognitionObjective
from .runtime import amp_dtype


def preflight_memory(net: SVTRv3Net, cfg: dict[str, Any], device: torch.device) -> dict[str, float]:
    """Refuse a run that will not fit, without ever allocating it.

    On unified memory an oversized batch is a SIGKILL, not an exception, so the
    peak is extrapolated from two tiny probes on the widest canvas (activation
    memory is linear in batch size).  An occupied GPU is refused unless
    ``allow_busy_gpu``.
    """
    if device.type != "cuda":
        return {}
    fraction = float(cfg.get("gpu_safe_fraction", 0.80))
    margin = float(cfg.get("gpu_margin", 1.12))
    widest = max(net.msr_bins, key=lambda b: int(b["height"]) * int(b["width"]))
    h, w = int(widest["height"]), int(widest["width"])
    batch, views = int(cfg["batch"]), len(cfg["views"])
    if not cfg.get("allow_busy_gpu"):
        import shutil

        # Fixed local GPU status query; never invokes a shell or accepts command input.
        import subprocess  # nosec B404

        try:
            executable = shutil.which("nvidia-smi")
            if executable is None:
                raise FileNotFoundError("nvidia-smi unavailable")
            completed = subprocess.run(  # nosec B603
                [executable, "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=20,
            )
            out = completed.stdout.strip()

            # Desktop compositors (browser / editor GPU processes) hold a few
            # hundred MiB on a workstation GPU; only a process with >= 1 GiB is
            # treated as another workload.  Some unified-memory machines (DGX Spark,
            # Jetson) can report "[N/A]" per process: that is "unknown", not "large",
            # and the free-memory budget below still protects the run.
            def _mib(ln: str) -> float:
                try:
                    return float(ln.split(",")[1].strip().split()[0])
                except (IndexError, ValueError):
                    return 0.0

            others = [
                ln
                for ln in out.splitlines()
                if ln.strip()
                and ln.split(",")[0].strip().isdigit()
                and int(ln.split(",")[0]) != os.getpid()
                and _mib(ln) >= 1024
            ]
            if others:
                raise RuntimeError(
                    "GPU is not free -- another process is using it:\n    "
                    + "\n    ".join(others)
                    + "\n  Stop it, or set allow_busy_gpu: true."
                )
        except (FileNotFoundError, subprocess.SubprocessError):
            pass
    free_b, _ = torch.cuda.mem_get_info()
    budget = fraction * free_b
    if cfg.get("gpu_budget_gib"):
        budget = min(budget, float(cfg["gpu_budget_gib"]) * 2**30)
    probe_cfg = dict(cfg)
    for branch in ("lamp", "ink", "sgm"):
        probe_cfg[f"{branch}_start_epoch"] = 1
        probe_cfg[f"{branch}_warmup_epochs"] = 0
    objective = RecognitionObjective(probe_cfg)

    def probe(n: int) -> int:
        net.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        L = 9
        x = torch.randn(n, views, h, w, device=device)
        tgt = torch.full((n, L), 2, dtype=torch.long, device=device)
        tl = torch.full((n,), L, dtype=torch.long, device=device)
        auxiliary = {}
        if net.config.use_lamps:
            auxiliary = {
                "cell_lamps": torch.tensor(
                    [text_to_lamps("1" * L)] * n, device=device, dtype=torch.float32
                ),
                "cell_lengths": tl,
                "cell_of": torch.arange(L, device=device).expand(n, -1),
            }
        if net.config.use_ink:
            auxiliary["ink_target"] = torch.zeros(n, h, w, device=device)
        batch_data = RecognitionBatch(
            x,
            tgt.flatten(),
            tl,
            ["1" * L] * n,
            tgt,
            "probe",
            torch.tensor([[0, w // 8]] * n, device=device),
            auxiliary,
        )
        with autocast(
            device.type, dtype=amp_dtype(cfg, device), enabled=bool(cfg.get("amp", True))
        ):
            out = net.forward_train(x)
            loss, _ = objective(net, out, batch_data, 1)
        loss.backward()
        peak = torch.cuda.max_memory_allocated()
        del x, tgt, tl, out, loss, batch_data
        net.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        return peak

    hi_n = min(batch, 16)
    lo_n = max(1, hi_n // 4)
    p_lo = probe(lo_n)
    p_hi = probe(hi_n) if hi_n != lo_n else p_lo
    per_sample = max(0.0, (p_hi - p_lo) / float(hi_n - lo_n)) if hi_n != lo_n else 0.0
    fixed = max(0.0, p_lo - per_sample * lo_n)
    predicted = (fixed + per_sample * batch) * margin
    torch.cuda.reset_peak_memory_stats()
    gib = 2**30
    if predicted > budget:
        safe = int((budget / margin - fixed) / max(per_sample, 1.0)) if per_sample > 0 else 0
        if safe < 1:
            raise RuntimeError(
                "Memory preflight predicts no batch fits this model/canvas and GPU budget"
            )
        raise RuntimeError(
            f"batch {batch} is predicted to peak at {predicted / gib:.1f} GiB on "
            f"{h}x{w}x{views}, over the budget of {budget / gib:.1f} GiB. "
            f"Largest batch that fits: {safe}."
        )
    print(
        f"  preflight: batch {batch} predicted {predicted / gib:.1f} GiB on {h}x{w}x{views} "
        f"({predicted / budget:.0%} of budget {budget / gib:.1f} GiB)"
    )
    return {"predicted_gib": predicted / gib, "budget_gib": budget / gib}
