"""The SVTRv3 network: nine views -> ViewGate -> SVTR backbone -> FRM -> heads.

The character CTC head is always present.  The lamp head is either the
factorized blank-plus-eight-lamps Lamp-CTC head (default) or the auxiliary
eight-lamp head.  SGM and the ink decoder are training-only.  Attribute names
are checkpoint keys, and the canvas geometry and the gate alpha floor are part
of the checkpoint contract: the layout is frozen.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import DEFAULT_DOT_BIAS, DEFAULT_MSR_BINS, NUM_CLASSES, validate_bins
from ..imaging.views import NUM_VIEWS, VIEW_NAMES
from .backbone import FeatureRearrangementModule, SemanticGuidanceModule, SVTRBlock, _svtrv2_heads
from .heads import InkDecoder, LampHead


class ViewGate(nn.Module):
    """Fuse V single-channel views into the backbone's 3-channel input.

    A per-view reliability map competes pixel-by-pixel through a softmax across
    views ("which view do I believe *here*"), estimated at stride 4 and
    bilinearly upsampled; the weighted views (scaled by V) are projected to 3
    channels by a 1x1 conv.  See the module docstring for the bypass/floor.
    """

    def __init__(
        self,
        num_views: int = NUM_VIEWS,
        hidden: int = 16,
        out_ch: int = 3,
        temperature: float = 1.0,
        bypass_view: int = 0,
        bypass_init: float = -3.0,
        stride: int = 4,
        alpha_floor: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_views = num_views
        self.temperature = temperature
        self.bypass_view = bypass_view
        self.stride = int(stride)
        self.probe = nn.Sequential(
            nn.Conv2d(1, hidden, 5, self.stride, 2),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, 1, 3, 1, 1),
        )
        self.project = nn.Conv2d(num_views, out_ch, 1)
        self.alpha = nn.Parameter(torch.tensor(float(bypass_init)))
        self.register_buffer("alpha_floor", torch.tensor(float(alpha_floor)), persistent=True)
        self.last_weights: torch.Tensor | None = None

    def mix(self) -> torch.Tensor:
        """The mixing coefficient in force: floor + (1 - floor) * sigmoid(alpha).

        An affine lower bound rather than ``torch.maximum``: a max routes all
        gradient to the larger input, so alpha froze once the floor passed it.
        """
        floor = self.alpha_floor
        return floor + (1.0 - floor) * torch.sigmoid(self.alpha)

    def forward(self, x: torch.Tensor, keep_weights: bool = False) -> torch.Tensor:
        """(B, V, H, W) -> (B, out_ch, H, W)."""
        b, v, h, w = x.shape
        if v != self.num_views:
            raise ValueError(f"expected {self.num_views} views, got {v}")
        probe = self.probe(x.reshape(b * v, 1, h, w))
        weights = torch.softmax(
            probe.reshape(b, v, probe.shape[-2], probe.shape[-1]) / self.temperature, dim=1
        )
        if weights.shape[-2:] != (h, w):
            weights = F.interpolate(weights, size=(h, w), mode="bilinear", align_corners=False)
        if keep_weights:
            self.last_weights = weights.detach()
        learned = self.project(x * weights * float(v))
        bypass = x[:, self.bypass_view : self.bypass_view + 1].expand(-1, learned.shape[1], -1, -1)
        a = self.mix().to(x.dtype)
        return a * learned + (1.0 - a) * bypass


@dataclass
class SVTRv3Config:
    """Declarative form of the network.  Stored in every checkpoint."""

    model_name: str = "svtrv3-lamp-reconstruction"
    num_classes: int = NUM_CLASSES
    blank_idx: int = 0
    views: int = NUM_VIEWS
    view_names: list[str] = field(default_factory=lambda: list(VIEW_NAMES))
    dims: tuple[int, int, int] = (96, 192, 384)
    depths: tuple[int, int, int] = (3, 6, 3)
    mixers: Sequence[str] | None = None
    drop: float = 0.05
    drop_path: float = 0.08
    mlp_ratio: float = 4.0
    gate_hidden: int = 16
    gate_temperature: float = 1.0
    gate_stride: int = 4
    sgm_layers: int = 2
    sgm_max_len: int = 32
    use_lamps: bool = True
    lamp_mode: str = "ctc"
    use_ink: bool = True
    decode_lamp_weight: float = 0.30
    decode_repair_margin: float = 0.5
    decode_pool_radius: int = 1
    decode_dp_min: float = 0.70
    decode_dp_trust: float = 0.35
    decode_dot_bias: float = DEFAULT_DOT_BIAS
    blank_bias: float = -2.0
    pad_mode: str = "edge"
    msr_bins: list[dict[str, Any]] = field(
        default_factory=lambda: [dict(b) for b in DEFAULT_MSR_BINS]
    )

    def __post_init__(self) -> None:
        if len(self.dims) != 3 or any(
            not isinstance(d, int) or isinstance(d, bool) or d < 32 or d > 1024 or d % 32
            for d in self.dims
        ):
            raise ValueError("dims must contain three multiples of 32 in [32, 1024]")
        if (
            len(self.depths) != 3
            or any(
                not isinstance(d, int) or isinstance(d, bool) or not 1 <= d <= 24
                for d in self.depths
            )
            or sum(self.depths) > 48
        ):
            raise ValueError(
                "depths must contain three positive counts, at most 24 each and 48 total"
            )
        if (
            sum(depth * dim * dim * 16 for depth, dim in zip(self.depths, self.dims, strict=True))
            > 100_000_000
        ):
            raise ValueError("Requested model exceeds the supported allocation budget")
        if self.num_classes != NUM_CLASSES or self.blank_idx != 0:
            raise ValueError(
                "This reader requires the fixed digit/decimal charset and blank index 0"
            )
        if (
            not 1 <= self.views <= NUM_VIEWS
            or len(self.view_names) != self.views
            or len(set(self.view_names)) != self.views
            or set(self.view_names) - set(VIEW_NAMES)
            or self.view_names[0] != "luma"
        ):
            raise ValueError("view_names must be unique supported views beginning with luma")
        if (
            not 1 <= self.sgm_layers <= 8
            or not 1 <= self.sgm_max_len <= 128
            or not 1 <= self.gate_hidden <= 128
        ):
            raise ValueError("Auxiliary head dimensions exceed supported bounds")
        self.msr_bins = list(validate_bins(self.msr_bins))
        if self.lamp_mode not in {"aux", "ctc"}:
            raise ValueError("lamp_mode must be aux or ctc")
        if not isinstance(self.use_lamps, bool) or not isinstance(self.use_ink, bool):
            raise ValueError("use_lamps and use_ink must be booleans")
        if self.decode_pool_radius < 0 or not isinstance(self.decode_pool_radius, int):
            raise ValueError("decode_pool_radius must be a non-negative integer")
        if not math.isfinite(self.decode_lamp_weight) or self.decode_lamp_weight < 0:
            raise ValueError("decode_lamp_weight must be finite and non-negative")
        if not math.isfinite(self.decode_repair_margin) or self.decode_repair_margin < 0:
            raise ValueError("decode_repair_margin must be finite and non-negative")
        if not 0 <= self.decode_dp_min <= 1 or not 0 <= self.decode_dp_trust <= 1:
            raise ValueError("Decimal thresholds must be in [0, 1]")
        if not math.isfinite(self.decode_dot_bias):
            raise ValueError("decode_dot_bias must be finite")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SVTRv3Config:
        """Read a saved architecture; absent head flags mean the head is absent.

        Construct ``SVTRv3Config()`` directly for a new reconstruction model.
        """
        known = {f.name for f in fields(cls)}
        values = {k: v for k, v in d.items() if k in known}
        # Old checkpoints predate these fields. New-model defaults must never
        # silently add randomly initialized heads to a serialized architecture.
        values.setdefault("use_lamps", False)
        values.setdefault("lamp_mode", "aux")
        values.setdefault("use_ink", False)
        values.setdefault("model_name", "svtrv3-9view")
        values.setdefault("decode_repair_margin", 0.0)
        if "msr_bins" in values:
            values["msr_bins"] = [
                {**item, "max_ar": float("inf") if item.get("max_ar") is None else item["max_ar"]}
                for item in values["msr_bins"]
            ]
        return cls(**values)

    @property
    def variant(self) -> str:
        """Registered size name for these widths and depths, or ``custom``."""
        from .variants import variant_name

        return variant_name(self.dims, self.depths)

    def to_dict(self) -> dict[str, Any]:
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["dims"], out["depths"] = list(self.dims), list(self.depths)
        out["msr_bins"] = [dict(b) for b in self.msr_bins]
        return out


class SVTRv3Net(nn.Module):
    """Nine views to lamp states, character alignment and training ink reconstruction."""

    def __init__(self, config: SVTRv3Config | None = None, train_heads: bool = True) -> None:
        super().__init__()
        config = config or SVTRv3Config()
        if len(config.view_names) != config.views:
            raise ValueError(f"views={config.views} but {len(config.view_names)} view_names")
        if config.lamp_mode not in {"aux", "ctc"}:
            raise ValueError("lamp_mode must be aux or ctc")
        self.config = config
        self.msr_bins = validate_bins(config.msr_bins)
        dims, depths = tuple(config.dims), tuple(config.depths)
        heads = tuple(_svtrv2_heads(d) for d in dims)
        mixers = _group_mixers(config.mixers, depths) if config.mixers else _default_mixers(depths)

        self.gate = ViewGate(
            config.views, config.gate_hidden, 3, config.gate_temperature, stride=config.gate_stride
        )

        # --- SVTRv2 backbone (attribute names are checkpoint keys) ---
        self.patch_embed = nn.Sequential(
            nn.Conv2d(3, dims[0] // 2, 3, 2, 1, bias=False),
            nn.BatchNorm2d(dims[0] // 2),
            nn.GELU(),
            nn.Conv2d(dims[0] // 2, dims[0], 3, 2, 1, bias=False),
            nn.BatchNorm2d(dims[0]),
            nn.GELU(),
        )
        dpr = [x.item() for x in torch.linspace(0, config.drop_path, sum(depths))]
        idx = 0
        self.stage1 = nn.ModuleList(
            [
                SVTRBlock(
                    dims[0],
                    heads[0],
                    mixer=mixers[0][i],
                    mlp_ratio=config.mlp_ratio,
                    drop=config.drop,
                    drop_path=dpr[idx + i],
                )
                for i in range(depths[0])
            ]
        )
        idx += depths[0]
        self.merge1 = nn.Conv2d(dims[0], dims[1], 3, (2, 1), 1)
        self.merge1_norm = nn.LayerNorm(dims[1])
        self.stage2 = nn.ModuleList(
            [
                SVTRBlock(
                    dims[1],
                    heads[1],
                    mixer=mixers[1][i],
                    mlp_ratio=config.mlp_ratio,
                    drop=config.drop,
                    drop_path=dpr[idx + i],
                )
                for i in range(depths[1])
            ]
        )
        idx += depths[1]
        self.merge2 = nn.Conv2d(dims[1], dims[2], 3, (1, 2), 1)
        self.merge2_norm = nn.LayerNorm(dims[2])
        self.stage3 = nn.ModuleList(
            [
                SVTRBlock(
                    dims[2],
                    heads[2],
                    mixer=mixers[2][i],
                    mlp_ratio=config.mlp_ratio,
                    drop=config.drop,
                    drop_path=dpr[idx + i],
                )
                for i in range(depths[2])
            ]
        )
        self.norm = nn.LayerNorm(dims[2])
        self.frm = FeatureRearrangementModule(
            dims[2], heads[2], config.drop, mlp_ratio=config.mlp_ratio
        )
        self.head = nn.Linear(dims[2], config.num_classes)
        self.lamps = LampHead(dims[2]) if config.use_lamps and config.lamp_mode == "aux" else None
        self.lampctc = (
            LampHead(dims[2], out_dim=9) if config.use_lamps and config.lamp_mode == "ctc" else None
        )
        self.ink = InkDecoder(dims[2]) if train_heads and config.use_ink else None
        self.sgm = (
            SemanticGuidanceModule(
                dims[2],
                config.num_classes,
                heads[2],
                num_layers=config.sgm_layers,
                max_len=config.sgm_max_len,
                drop=config.drop,
                mlp_ratio=config.mlp_ratio,
            )
            if train_heads
            else None
        )

        self.feature_dim = dims[2]
        self.num_classes = config.num_classes
        self._init_weights()

    # ---------------------------------------------------------------- gate
    def set_gate_floor(self, floor: float) -> None:
        with torch.no_grad():
            self.gate.alpha_floor.fill_(float(max(0.0, min(1.0, floor))))

    @property
    def gate_mix(self) -> float:
        with torch.no_grad():
            return float(self.gate.mix())

    @staticmethod
    def gate_floor_at(epoch: int, cfg: dict) -> float:
        """Ramp the floor in after the trunk has had a few stable epochs."""
        start = int(cfg.get("gate_open_start", 3))
        length = int(cfg.get("gate_open_epochs", 15))
        target = float(cfg.get("gate_open_target", 0.5))
        if cfg.get("finetune"):
            return target
        if epoch < start or target <= 0:
            return 0.0
        if length <= 0:
            return target
        return target * min(1.0, (epoch - start + 1) / length)

    # ---------------------------------------------------------------- init
    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].zero_()
        nn.init.trunc_normal_(self.frm.select_token, std=0.02)
        if self.sgm is not None:
            nn.init.trunc_normal_(self.sgm.pos_embed, std=0.02)
            nn.init.trunc_normal_(self.sgm.side_embed, std=0.02)
        with torch.no_grad():
            self.head.bias.zero_()
            self.head.bias[0] = self.config.blank_bias  # anti-collapse start
            for lamp_head in (self.lamps, self.lampctc):
                if lamp_head is not None:
                    nn.init.zeros_(lamp_head.temporal.weight)
                    nn.init.zeros_(lamp_head.temporal.bias)
            if self.lampctc is not None:
                self.lampctc.net[-1].bias[0] = self.config.blank_bias

    # ------------------------------------------------------------- forward
    @staticmethod
    def _to_2d(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, _, c = x.shape
        return x.transpose(1, 2).contiguous().view(b, c, h, w)

    def _run_stage(self, blocks: nn.ModuleList, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        seq = x.flatten(2).transpose(1, 2)
        for block in blocks:
            seq = block(seq, (h, w))
        return self._to_2d(seq, h, w)

    def _apply_norm_2d(self, norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        return self._to_2d(norm(x.flatten(2).transpose(1, 2)), h, w)

    def forward_feature_map(self, views: torch.Tensor, keep_weights: bool = False) -> torch.Tensor:
        x = self.gate(views, keep_weights=keep_weights)
        x = self.patch_embed(x)
        x = self._run_stage(self.stage1, x)
        x = self._apply_norm_2d(self.merge1_norm, self.merge1(x))
        x = self._run_stage(self.stage2, x)
        x = self._apply_norm_2d(self.merge2_norm, self.merge2(x))
        x = self._run_stage(self.stage3, x)
        h, w = x.shape[2], x.shape[3]
        return self._to_2d(self.norm(x.flatten(2).transpose(1, 2)), h, w)

    def forward_features(self, views: torch.Tensor) -> torch.Tensor:
        return self.frm(self.forward_feature_map(views))

    def _log_probs(self, feats: torch.Tensor) -> torch.Tensor:
        # The head runs in true fp32 even under autocast: CTC on bf16 logits
        # loses the small probability differences that decide a close digit.
        with torch.autocast(device_type=feats.device.type, enabled=False):
            return self.head(feats.float()).log_softmax(2)

    def _heads(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.autocast(device_type=features.device.type, enabled=False):
            features = features.float()
            out = {"log_probs": self.head(features).log_softmax(2)}
            if self.lamps is not None:
                out["lamp_logits"] = self.lamps(features)
            if self.lampctc is not None:
                out["lampctc_logits"] = self.lampctc(features)
            return out

    def forward_train(self, views: torch.Tensor) -> dict[str, torch.Tensor]:
        fmap = self.forward_feature_map(views)
        features = self.frm(fmap)
        out = {"features": features, **self._heads(features)}
        if self.ink is not None:
            with torch.autocast(device_type=fmap.device.type, enabled=False):
                out["ink_logits"] = self.ink(fmap.float())
        return out

    def forward_sgm(self, features: torch.Tensor, padded: torch.Tensor) -> torch.Tensor:
        if self.sgm is None:
            raise RuntimeError("built with train_heads=False: no semantic guidance module")
        return self.sgm(features, padded)

    def forward(self, views: torch.Tensor) -> torch.Tensor:
        """Inference signature: (B, V, H, W) views -> (B, T, 12) log-probabilities."""
        return self._log_probs(self.forward_features(views))

    @torch.no_grad()
    def predict(self, views: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self._heads(self.forward_features(views))
        if "lamp_logits" in out:
            out["lamp_probs"] = out.pop("lamp_logits").sigmoid()
        return out

    # ------------------------------------------------------------ transfer
    def load_backbone(
        self,
        path: str,
        prefer_ema: bool = True,
        *,
        trusted_legacy: bool = False,
        transfer_lamps: bool = False,
    ) -> dict[str, int]:
        """Warm-start the trunk from another checkpoint (name+shape matches only)."""
        from ..utils.security import normalize_state, read_checkpoint

        ckpt = read_checkpoint(path, trusted_legacy=trusted_legacy)
        state = ckpt.get("ema_state" if prefer_ema and "ema_state" in ckpt else "model_state", ckpt)
        state = normalize_state(state)
        own = self.state_dict()
        take = {
            k: v for k, v in state.items() if k in own and tuple(v.shape) == tuple(own[k].shape)
        }
        if transfer_lamps:
            if self.lampctc is None:
                raise ValueError("Lamp transfer requires an independent lamp-CTC destination")
            # Validate the complete source head before mutating any model tensors.
            expected = self.lampctc.state_dict()
            mapped = {}
            for name, destination in expected.items():
                source = state.get("lamps." + name)
                shape = destination.shape
                output = name in ("net.2.weight", "net.2.bias")
                wanted = (8, *shape[1:]) if output else shape
                if source is None or tuple(source.shape) != tuple(wanted):
                    raise ValueError(f"Incompatible auxiliary lamp tensor: lamps.{name}")
                value = destination.detach().clone()
                if output:
                    value[1:].copy_(source)
                else:
                    value.copy_(source)
                mapped["lampctc." + name] = value
            take.update(mapped)
        self.load_state_dict(take, strict=False)
        return {"loaded": len(take), "checkpoint_tensors": len(state), "model_tensors": len(own)}

    def inference_state_dict(self) -> dict[str, torch.Tensor]:
        """State without training-only SGM and ink reconstruction: what serving needs."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith(("sgm.", "ink."))}


def _default_mixers(depths: Sequence[int]) -> tuple[tuple[str, ...], ...]:
    half = depths[1] // 2
    return (
        ("Local",) * depths[0],
        ("Local",) * half + ("Global",) * (depths[1] - half),
        ("Global",) * depths[2],
    )


def _group_mixers(mixers: Sequence[str], depths: Sequence[int]) -> tuple[tuple[str, ...], ...]:
    full = {"L": "Local", "G": "Global", "Local": "Local", "Global": "Global"}
    names = [full[str(m)] for m in mixers]
    if len(names) != sum(depths):
        raise ValueError(f"{len(names)} mixers for {sum(depths)} blocks")
    out, i = [], 0
    for d in depths:
        out.append(tuple(names[i : i + d]))
        i += d
    return tuple(out)
