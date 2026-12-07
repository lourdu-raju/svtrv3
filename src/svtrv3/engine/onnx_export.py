"""ONNX export of plain and segment-aware recognizers.

One graph per MSR canvas, dynamic batch and fixed spatial shape. Exported heads
match PredictionDecoder: log_probs plus lamp_probs or lampctc_logits when enabled.
Training-only SGM and ink heads are excluded. The export workflow checks every
output and decoded reading against PyTorch before publishing its manifest.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from ..decoding.prediction import PredictionDecoder
from ..utils.artifacts import artifact_directory, json_value, write_json
from ..utils.security import file_sha256
from .checkpoints import load_checkpoint


def output_names(net) -> list[str]:
    names = ["log_probs"]
    if net.lamps is not None:
        names.append("lamp_probs")
    if net.lampctc is not None:
        names.append("lampctc_logits")
    return names


class InferenceGraph(torch.nn.Module):
    """Expose every head needed by the selected decoder, excluding training heads."""

    def __init__(self, net) -> None:
        super().__init__()
        self.net = net
        self.names = output_names(net)
        # The legacy exporter restores the wrapper's original training flag
        # recursively. Keep it in eval mode so parity uses the exported behavior.
        self.eval()

    def forward(self, views):
        predictions = self.net.predict(views)
        return tuple(predictions[name] for name in self.names)


def _parity(path: str, net, views: np.ndarray, providers: list[str]) -> dict[str, Any]:
    import onnxruntime as ort

    names = output_names(net)
    provs = [(p, {"use_tf32": 0}) if p == "CUDAExecutionProvider" else p for p in providers]
    session = ort.InferenceSession(path, providers=provs)
    got = dict(zip(names, session.run(names, {"views": views.astype(np.float32)}), strict=True))
    matmul_tf32, cudnn_tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.no_grad():
            outputs = net.predict(torch.from_numpy(views).to(next(net.parameters()).device))
            ref = {name: value.float().cpu().numpy() for name, value in outputs.items()}
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = (
            matmul_tf32,
            cudnn_tf32,
        )
    decoder = PredictionDecoder(net.config)
    decoded_got, decoded_ref = decoder.decode(got), decoder.decode(ref)
    differences = {name: float(np.abs(got[name] - ref[name]).max()) for name in names}
    return {
        "provider": session.get_providers()[0],
        "per_output_max_abs_diff": differences,
        "max_abs_diff": max(differences.values()),
        "max_prob_diff": float(np.abs(np.exp(got["log_probs"]) - np.exp(ref["log_probs"])).max()),
        "max_conf_diff": max(
            abs(a["confidence"] - b["confidence"])
            for a, b in zip(decoded_got, decoded_ref, strict=True)
        ),
        "text_mismatches": sum(
            a["text"] != b["text"] for a, b in zip(decoded_got, decoded_ref, strict=True)
        ),
        "n": len(views),
    }


def export_onnx(
    ckpt: str,
    out_dir: str,
    opset: int = 18,
    parity_views: dict[str, np.ndarray] | None = None,
    tol: float = 1e-3,
    trusted_legacy: bool = False,
    device: str | None = "cpu",
) -> dict[str, Any]:
    """Export every canvas of ``ckpt`` to ``out_dir``; returns a manifest (also written).

    ``parity_views`` maps bin name -> (N, 9, H, W) float32 views to check on
    (real crops recommended); random views are used for a bin without any.
    """
    import math

    import onnxruntime as ort

    from .runtime import resolve_device

    if not isinstance(opset, int) or opset < 18:
        raise ValueError("opset must be an integer >=18")
    if not math.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be finite and positive")
    device = resolve_device(device)
    net, ck = load_checkpoint(
        ckpt, device, prefer_ema=None, train_heads=False, trusted_legacy=trusted_legacy
    )
    out = Path(out_dir).expanduser()
    providers = ["CPUExecutionProvider"]
    if device.type == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
        providers.insert(0, "CUDAExecutionProvider")
    manifest: dict[str, Any] = dict(
        schema_version=2,
        format="onnx",
        source=dict(path=str(ckpt), sha256=file_sha256(ckpt)),
        validation={"epoch": ck.get("epoch"), "metrics": ck.get("metrics")},
        view_names=list(net.config.view_names),
        pad_mode=net.config.pad_mode,
        gate_mix=net.gate_mix,
        charset="0123456789.",
        blank=0,
        opset=opset,
        model_config=net.config.to_dict(),
        outputs=output_names(net),
        decoder={
            "mode": net.config.lamp_mode if net.config.use_lamps else "plain",
            "lamp_weight": net.config.decode_lamp_weight,
            "repair_margin": net.config.decode_repair_margin,
            "pool_radius": net.config.decode_pool_radius,
            "dp_min": net.config.decode_dp_min,
            "dp_trust": net.config.decode_dp_trust,
            "dot_bias": net.config.decode_dot_bias,
        },
        graphs={},
    )
    with artifact_directory(out) as staging:
        for b in net.msr_bins:
            h, w = int(b["height"]), int(b["width"])
            path = staging / f"svtrv3-9view-{b['name']}-{h}x{w}.onnx"
            dummy = torch.zeros(2, len(net.config.view_names), h, w, device=device)
            torch.onnx.export(
                InferenceGraph(net),
                (dummy,),
                str(path),
                input_names=["views"],
                output_names=output_names(net),
                dynamic_axes={name: {0: "batch"} for name in ["views", *output_names(net)]},
                opset_version=opset,
                do_constant_folding=True,
                dynamo=False,
                external_data=False,
            )
            pv = (parity_views or {}).get(b["name"])
            if pv is None:
                pv = (
                    np.random.default_rng(0)
                    .uniform(-1, 1, (8, dummy.shape[1], h, w))
                    .astype(np.float32)
                )
            if (
                pv.ndim != 4
                or pv.shape[0] < 1
                or tuple(pv.shape[1:]) != (len(net.config.view_names), h, w)
                or not np.isfinite(pv).all()
            ):
                raise ValueError(f"Invalid parity tensor for {b['name']}")
            par = _parity(str(path), net, pv, providers)
            ok = par["max_abs_diff"] <= tol and par["text_mismatches"] == 0
            manifest["graphs"][b["name"]] = dict(
                file=path.name,
                sha256=file_sha256(path),
                height=h,
                width=w,
                timesteps=int(b["timesteps"]),
                min_ar=b["min_ar"],
                max_ar=b["max_ar"],
                parity=par,
                parity_ok=ok,
            )
            if not ok:
                raise RuntimeError(f"ONNX parity failed for {b['name']}: {par}")
        write_json(staging / "manifest.json", manifest)
    return cast(dict[str, Any], json_value(manifest))
