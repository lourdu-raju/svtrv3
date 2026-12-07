"""The six SVTRv3 sizes.

Every size is the same network -- ViewGate, three SVTR stages, feature
rearrangement and the recognition heads -- at a different width and depth.
``base`` is the reference size: its dimensions are the ones every checkpoint
trained before the registry existed was built with, so those checkpoints are
``base`` checkpoints and load unchanged.

Parameter counts are for the default Lamp-CTC model.  ``train`` includes the
training-only semantic-guidance and ink heads; ``inference`` is what an
exported model carries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .network import SVTRv3Config, SVTRv3Net


@dataclass(frozen=True)
class Variant:
    name: str
    dims: tuple[int, int, int]
    depths: tuple[int, int, int]
    drop_path: float
    train_params: int
    inference_params: int
    summary: str


VARIANTS: dict[str, Variant] = {
    v.name: v
    for v in (
        Variant(
            "nano",
            (64, 128, 192),
            (2, 3, 2),
            0.02,
            4_467_186,
            3_124_837,
            "Smallest; embedded CPUs and very high throughput",
        ),
        Variant(
            "small",
            (64, 128, 256),
            (3, 6, 3),
            0.05,
            8_695_922,
            6_392_933,
            "CPU serving with most of the base capacity",
        ),
        Variant(
            "base",
            (96, 192, 384),
            (3, 6, 3),
            0.08,
            18_674_786,
            13_664_085,
            "Reference size; balanced accuracy and speed",
        ),
        Variant(
            "medium",
            (128, 256, 384),
            (3, 6, 6),
            0.10,
            26_740_178,
            21_729_477,
            "Deeper final stage for larger datasets",
        ),
        Variant(
            "large",
            (128, 256, 512),
            (6, 6, 6),
            0.12,
            42_887_890,
            34_120_901,
            "Wide and deep; GPU training and serving",
        ),
        Variant(
            "xlarge",
            (160, 320, 640),
            (6, 8, 6),
            0.15,
            68_654_178,
            55_082_325,
            "Largest; needs a large, clean dataset to pay off",
        ),
    )
}
DEFAULT_VARIANT = "base"


def get_variant(name: str) -> Variant:
    """The registered size called ``name``; raises with the valid names otherwise."""
    if not isinstance(name, str) or name not in VARIANTS:
        raise ValueError(f"model must be one of {', '.join(VARIANTS)}; got {name!r}")
    return VARIANTS[name]


def variant_name(dims: Any, depths: Any) -> str:
    """The registered name for a width/depth pair, or ``custom``."""
    key = (tuple(int(d) for d in dims), tuple(int(d) for d in depths))
    for variant in VARIANTS.values():
        if (variant.dims, variant.depths) == key:
            return variant.name
    return "custom"


def model_config(name: str = DEFAULT_VARIANT, **overrides: Any) -> SVTRv3Config:
    """Architecture description for a registered size; ``overrides`` set other fields."""
    variant = get_variant(name)
    if "dims" in overrides or "depths" in overrides:
        raise ValueError(
            "dims and depths come from the variant; build SVTRv3Config for a custom size"
        )
    overrides.setdefault("drop_path", variant.drop_path)
    return SVTRv3Config(dims=variant.dims, depths=variant.depths, **overrides)


def build_model(
    name: str = DEFAULT_VARIANT, *, train_heads: bool = True, **overrides: Any
) -> SVTRv3Net:
    """A freshly initialised network of a registered size."""
    return SVTRv3Net(model_config(name, **overrides), train_heads=train_heads)


def count_parameters(net: SVTRv3Net) -> dict[str, int]:
    """Parameters held while training and those an exported model keeps."""
    total = sum(p.numel() for p in net.parameters())
    training_only = sum(
        p.numel() for n, p in net.named_parameters() if n.startswith(("sgm.", "ink."))
    )
    return {"train": total, "inference": total - training_only}
