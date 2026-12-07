"""Network, heads and the registry of model sizes."""

from .network import SVTRv3Config, SVTRv3Net, ViewGate
from .variants import (
    DEFAULT_VARIANT,
    VARIANTS,
    Variant,
    build_model,
    count_parameters,
    get_variant,
    model_config,
    variant_name,
)

__all__ = [
    "DEFAULT_VARIANT",
    "VARIANTS",
    "SVTRv3Config",
    "SVTRv3Net",
    "Variant",
    "ViewGate",
    "build_model",
    "count_parameters",
    "get_variant",
    "model_config",
    "variant_name",
]
