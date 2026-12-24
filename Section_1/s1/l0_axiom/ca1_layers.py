# -*- coding: utf-8 -*-
# Layer: L0_axiom
# Role: Canonical CA1 z-bounds and short-layer classification (SO/SP/SR/SLM).
from __future__ import annotations

from typing import Dict, Optional, Tuple

# Mutable dict on purpose: Section_5 may assign ranges in-place.
CA1_LAYER_Z_RANGES: Dict[str, Tuple[float, float]] = {
    "SO": (-250.0, -125.0),
    "SP": (-125.0, -50.0),
    "SR": (-50.0, 175.0),
    "SLM": (175.0, 250.0),
}


def determine_ca1_layer_short(z_position: Optional[float]) -> str:
    """Map z (μm) to CA1 short layer name for Mechanism 1 ECS lookup (SO/SP/SR/SLM).

    SO/SLM extend beyond nominal ±250 μm so SWC coordinates slightly out of range still map
    to a layer; only ``None`` yields ``unknown``.
    """
    if z_position is None:
        return "unknown"
    z = float(z_position)
    if z < CA1_LAYER_Z_RANGES["SP"][0]:
        return "SO"
    if z < CA1_LAYER_Z_RANGES["SR"][0]:
        return "SP"
    if z < CA1_LAYER_Z_RANGES["SLM"][0]:
        return "SR"
    return "SLM"
