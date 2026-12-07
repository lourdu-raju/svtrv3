"""Verified-bundle ONNX inference with the same crop/decoder contract as PyTorch."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from ..config import CHARSET
from ..models.network import SVTRv3Config
from ..utils.security import file_sha256
from .reader import CropReader


def _reject_external_tensors(message) -> None:
    """Bundles contain inline weights; reject external file references before ORT loads."""
    if message.DESCRIPTOR.full_name == "onnx.TensorProto" and message.data_location == 1:
        raise ValueError("External ONNX tensor files are not supported by this bundle reader")
    for field, value in message.ListFields():
        if field.type == field.TYPE_MESSAGE:
            repeated = getattr(field, "is_repeated", None)
            if repeated is None:
                repeated = field.label == field.LABEL_REPEATED
            if repeated:
                for item in value:
                    _reject_external_tensors(item)
            else:
                _reject_external_tensors(value)


class OnnxReader(CropReader):
    """Load only trusted local bundles; checksums detect changes, not malicious authors."""

    def __init__(
        self,
        bundle: str,
        device: str | None = None,
        views: str = "cpu",
        amp: bool = False,
        batch: int = 32,
        canvases: int = 1,
        dot_bias: float | None = None,
        trusted_legacy: bool = False,
        expected_sha256: str | None = None,
        repair_margin: float | None = None,
    ) -> None:
        import onnx
        import onnxruntime as ort

        if trusted_legacy:
            raise ValueError("trusted_legacy only applies to PyTorch checkpoints")
        root = Path(bundle).expanduser().resolve()
        manifest_path = (root / "manifest.json").resolve()
        if not manifest_path.is_relative_to(root) or not manifest_path.is_file():
            raise ValueError("Manifest must be a file inside the ONNX bundle")
        if manifest_path.stat().st_size > 1024 * 1024:
            raise ValueError("ONNX manifest exceeds 1 MiB")
        if expected_sha256 is not None and file_sha256(manifest_path) != expected_sha256.lower():
            raise ValueError("ONNX manifest SHA-256 does not match expected digest")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != 2 or manifest.get("format") != "onnx":
            raise ValueError("Unsupported ONNX bundle manifest")
        config = SVTRv3Config.from_dict(manifest["model_config"])
        if manifest.get("charset") != CHARSET or manifest.get("blank") != 0:
            raise ValueError("ONNX charset/blank metadata does not match this reader")
        if (
            device is not None
            and device not in {"auto", "cpu"}
            and not re.fullmatch(r"cuda(?::[0-9]+)?", device)
        ):
            raise ValueError("ONNX device must be auto, cpu, cuda, or cuda:N")
        expected_decoder = {
            "mode": config.lamp_mode if config.use_lamps else "plain",
            "lamp_weight": config.decode_lamp_weight,
            "pool_radius": config.decode_pool_radius,
            "dp_min": config.decode_dp_min,
            "dp_trust": config.decode_dp_trust,
            "dot_bias": config.decode_dot_bias,
        }
        if (
            "repair_margin" in manifest.get("decoder", {})
            or "decode_repair_margin" in manifest["model_config"]
        ):
            expected_decoder["repair_margin"] = config.decode_repair_margin
        if (
            manifest.get("decoder") != expected_decoder
            or manifest.get("view_names") != config.view_names
            or manifest.get("pad_mode") != config.pad_mode
        ):
            raise ValueError("ONNX decoder/preprocessing metadata contradicts model_config")
        cuda = device is not None and device.startswith("cuda")
        if device == "auto":
            cuda = "CUDAExecutionProvider" in ort.get_available_providers()
        if cuda and "CUDAExecutionProvider" not in ort.get_available_providers():
            raise ValueError("ONNX Runtime CUDA provider is unavailable; use device=cpu")
        index = int(device.split(":", 1)[1]) if device is not None and ":" in device else 0
        providers = (
            [("CUDAExecutionProvider", {"device_id": index}), "CPUExecutionProvider"]
            if cuda
            else ["CPUExecutionProvider"]
        )
        names = ["log_probs"]
        if config.use_lamps:
            names.append("lamp_probs" if config.lamp_mode == "aux" else "lampctc_logits")
        if manifest["outputs"] != names:
            raise ValueError("Manifest outputs do not match the declared decoder")
        self.sessions = {}
        self.output_names = names
        # Keep preprocessing on CPU; ORT independently owns GPU execution if selected.
        super().__init__(config, "cpu", views, False, batch, canvases, dot_bias, repair_margin)
        for info in self.bins:
            graph = manifest["graphs"][info["name"]]
            path = (root / graph["file"]).resolve()
            if (
                not path.is_relative_to(root)
                or not path.is_file()
                or path.stat().st_size > 2 * 1024**3
            ):
                raise ValueError("ONNX graph must be a bounded file inside its bundle")
            if not graph.get("parity_ok") or file_sha256(path) != graph["sha256"]:
                raise ValueError(f"ONNX graph parity/digest metadata is invalid: {info['name']}")
            model = onnx.load_model(str(path), load_external_data=False)
            _reject_external_tensors(model)
            session = ort.InferenceSession(str(path), providers=providers)
            if cuda and session.get_providers()[0] != "CUDAExecutionProvider":
                raise ValueError("ONNX Runtime failed to activate its requested CUDA provider")
            inputs = session.get_inputs()
            if (
                len(inputs) != 1
                or inputs[0].name != "views"
                or inputs[0].type != "tensor(float)"
                or inputs[0].shape[1:] != [config.views, info["height"], info["width"]]
            ):
                raise ValueError("ONNX graph input shape/type does not match the manifest")
            if [item.name for item in session.get_outputs()] != names:
                raise ValueError("ONNX graph outputs do not match the bundle manifest")
            self.sessions[(int(info["height"]), int(info["width"]))] = session

    def predict_canvases(self, canvases: list[np.ndarray]) -> dict[str, np.ndarray]:
        x = self._views(canvases).numpy()
        shape = tuple(x.shape[-2:])
        outputs = self.sessions[shape].run(self.output_names, {"views": x})
        if any(not np.isfinite(value).all() for value in outputs):
            raise ValueError("ONNX inference returned non-finite values")
        return dict(zip(self.output_names, outputs, strict=True))

    def close(self) -> None:
        self.sessions.clear()
        super().close()
