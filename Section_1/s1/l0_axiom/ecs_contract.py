# -*- coding: utf-8 -*-
# Layer: L0_axiom
# Role: ECS JSON naming rules, field keys, and folder layer-name map (no I/O).
from __future__ import annotations

from typing import Dict

# Folder basename segment used under Section_1/
LAYER_FOLDER_BY_SHORT: Dict[str, str] = {
    "SO": "stratum_oriens",
    "SP": "pyramidal_layer",
    "SR": "stratum_radiatum",
    "SLM": "stratum_lacunosum",
}

ECS_VOLUME_JSON_NAME = "ecs_volume_data.json"
ECS_VOLUME_FACTOR_KEY = "ecs_volume_factor"
MECH1_V_MY_PLUS_KEY = "mech1_v_MY_plus"
MECH1_V_MY_MINUS_KEY = "mech1_v_MY_minus"
MECH1_ENDPOINT_KEY = "mech1_endpoint"

# same a as Section_6 MyelinDynamics recovery mapping
MECH1_ECS_LAYER_LOG_A = 5.0


def new_run_folder_name(sim_i: int, section_1_layer_name: str) -> str:
    """Return Simulation_{sim_i}_{layer}_New folder name."""
    return f"Simulation_{int(sim_i)}_{section_1_layer_name}_New"
