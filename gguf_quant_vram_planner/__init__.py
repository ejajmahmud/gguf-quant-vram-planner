"""GGUF Quant VRAM Planner: weights, GQA KV-cache, scratchpad, and offload splits."""
from .core import (
    MODEL_PRESETS,
    QUANT_SPECS,
    GGUFVramPlanner,
    ModelArch,
    OffloadPlan,
    QuantSpec,
)

__version__ = "0.1.0"
__all__ = [
    "MODEL_PRESETS",
    "QUANT_SPECS",
    "GGUFVramPlanner",
    "ModelArch",
    "OffloadPlan",
    "QuantSpec",
]
