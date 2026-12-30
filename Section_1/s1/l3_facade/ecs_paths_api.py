# -*- coding: utf-8 -*-
# Layer: L3_facade
# Role: Load ECS volume factors from *_New JSON and compute Mechanism-1 interpolants.
from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

from s1.l0_axiom.ca1_layers import CA1_LAYER_Z_RANGES, determine_ca1_layer_short
from s1.l0_axiom.ecs_contract import (
    ECS_VOLUME_FACTOR_KEY,
    ECS_VOLUME_JSON_NAME,
    MECH1_ECS_LAYER_LOG_A,
    MECH1_V_MY_MINUS_KEY,
    MECH1_V_MY_PLUS_KEY,
    new_run_folder_name,
)

# Re-export axioms for facade consumers / shim.
__all__ = [
    "CA1_LAYER_Z_RANGES",
    "determine_ca1_layer_short",
    "MECH1_ECS_LAYER_LOG_A",
    "ecs_volume_json_path",
    "ecs_run_completeness",
    "load_ecs_volume_factor_from_new_run",
    "ecs_sim_indices_my_plus_minus",
    "load_mech1_pair_from_single_run",
    "load_ecs_volume_factors_my_plus_minus",
    "ecs_volume_factor_log_interpolate_layers",
    "compute_ecs_volume_factor_for_mech1",
]


def ecs_volume_json_path(section_1_dir: str, sim_i: int, section_1_layer_name: str) -> str:
    """Absolute path to Simulation_{sim_i}_{layer}_New/ecs_volume_data.json."""
    folder = new_run_folder_name(sim_i, section_1_layer_name)
    return os.path.join(section_1_dir, folder, ECS_VOLUME_JSON_NAME)


def ecs_run_completeness(
    section_1_dir: str, sim_i: int, layer_name_map: Dict[str, str]
) -> Tuple[bool, List[str], List[str]]:
    found: List[str] = []
    missing: List[str] = []
    for lk, lk_s1 in layer_name_map.items():
        p = ecs_volume_json_path(section_1_dir, sim_i, lk_s1)
        if os.path.isfile(p):
            found.append(lk)
        else:
            missing.append(lk)
    return len(missing) == 0, missing, found


def load_ecs_volume_factor_from_new_run(
    section_1_dir: str,
    sim_i: int,
    section_1_layer: str,
    layer_name_map: Dict[str, str],
) -> float:
    complete, missing, found = ecs_run_completeness(section_1_dir, sim_i, layer_name_map)
    if len(found) > 0 and len(missing) > 0:
        raise RuntimeError(
            f"Partial ECS data for Section 1 run {sim_i} (Simulation_*_*_New only): "
            f"missing layers {missing}. All four layers (SO/SP/SR/SLM) need ecs_volume_data.json."
        )
    if not complete:
        raise RuntimeError(
            f"Incomplete ECS data for Section 1 run {sim_i} under Simulation_{sim_i}_*_New: "
            f"missing layers {missing}. Run: python section1_regenerate_new_outputs.py"
        )
    path = ecs_volume_json_path(section_1_dir, sim_i, section_1_layer)
    if not os.path.isfile(path):
        raise RuntimeError(f"ECS JSON not found (expected *_New only): {path}")
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        raise RuntimeError(f"Failed to read ECS JSON: {path}: {e}") from e
    if section_1_layer not in data:
        raise RuntimeError(f"ECS JSON missing key {section_1_layer!r}: {path}")
    v = data[section_1_layer].get(ECS_VOLUME_FACTOR_KEY, None)
    if v is None:
        raise RuntimeError(f"ecs_volume_factor is null in {path}")
    return float(v)


def ecs_sim_indices_my_plus_minus(repeat_index: int | None) -> tuple[int, int]:
    if repeat_index is None:
        return (1, 1)
    sim_i = int(repeat_index) + 1
    return (sim_i, sim_i)


def load_mech1_pair_from_single_run(
    section_1_dir: str,
    sim_i: int,
    section_1_layer: str,
    layer_name_map: Dict[str, str],
) -> tuple[float, float]:
    path = ecs_volume_json_path(section_1_dir, sim_i, section_1_layer)
    return _verified_pair(path, sim_i, section_1_layer)


@lru_cache(maxsize=128)
def _verified_pair(path, sim_i, section_1_layer):
    """Each simulation process consumes an immutable, complete geometry batch."""
    if not os.path.isfile(path):
        raise RuntimeError(f"ECS JSON not found (expected *_New only): {path}")
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        raise RuntimeError(f"Failed to read ECS JSON: {path}: {e}") from e
    if section_1_layer not in data:
        raise RuntimeError(f"ECS JSON missing key {section_1_layer!r}: {path}")

    layer_payload = data[section_1_layer]
    if (layer_payload["current_layer"] != section_1_layer or layer_payload["section1_sim_index"] != sim_i
            or layer_payload["mech1_pair_repeat_index"] != sim_i - 1):
        raise ValueError(f"Wrong ECS layer or repeat in {path}")
    ref = float(layer_payload["mech1_ref_myelin_porosity"])
    plus, minus = float(layer_payload["porosity_myelin"]), float(layer_payload["porosity_bare"])
    v_plus, v_minus = float(layer_payload[MECH1_V_MY_PLUS_KEY]), float(layer_payload[MECH1_V_MY_MINUS_KEY])
    if not (0 < ref < 1 and 0 < plus < minus < 1 and math.isclose(v_plus, plus / ref)
            and math.isclose(v_minus, minus / ref)
            and math.isclose(float(layer_payload[ECS_VOLUME_FACTOR_KEY]), minus / plus)):
        raise ValueError(f"Inconsistent ECS normalisation in {path}")
    return v_plus, v_minus


def load_ecs_volume_factors_my_plus_minus(
    section_1_dir: str,
    sim_index_a: int,
    sim_index_b: int,
    section_1_layer: str,
    layer_name_map: Dict[str, str],
) -> tuple[float, float]:
    v_a = load_ecs_volume_factor_from_new_run(
        section_1_dir, sim_index_a, section_1_layer, layer_name_map
    )
    v_b = load_ecs_volume_factor_from_new_run(
        section_1_dir, sim_index_b, section_1_layer, layer_name_map
    )
    fa, fb = float(v_a), float(v_b)
    return (min(fa, fb), max(fa, fb))


def ecs_volume_factor_log_interpolate_layers(
    myelin_layers: int,
    normal_layers: int,
    low_layers: int,
    v_my_plus: float,
    v_my_minus: float,
    log_a: float | None = None,
) -> tuple[float, float]:
    if log_a is None:
        log_a = float(MECH1_ECS_LAYER_LOG_A)
    ref_max = max(float(v_my_plus), float(v_my_minus))
    if myelin_layers >= normal_layers:
        return float(v_my_plus), ref_max
    if myelin_layers <= low_layers:
        return float(v_my_minus), ref_max
    t = (float(myelin_layers) - float(low_layers)) / (float(normal_layers) - float(low_layers))
    t = max(0.0, min(1.0, t))
    w = math.log(1.0 + log_a * t) / math.log(1.0 + log_a)
    vf = float(v_my_minus) + w * (float(v_my_plus) - float(v_my_minus))
    return vf, ref_max


def compute_ecs_volume_factor_for_mech1(
    section_1_dir: str,
    layer_short: str,
    myelin_layers: int,
    pre_type: str,
    repeat_index: int | None,
    layer_name_map: Dict[str, str],
    low_layers: int = 2,
) -> tuple[float, float]:
    if layer_short not in layer_name_map or pre_type not in ("pyramidal", "interneuron"):
        raise ValueError(f"Invalid ECS layer/cell: {layer_short!r}, {pre_type!r}")
    section_1_layer = layer_name_map[layer_short]
    normal_layers = 16 if pre_type == "pyramidal" else 8
    if repeat_index not in range(8) or not low_layers <= myelin_layers <= normal_layers:
        raise ValueError(f"Invalid ECS repeat/wraps: {repeat_index!r}, {myelin_layers!r} ({pre_type})")
    v_plus, v_minus = load_mech1_pair_from_single_run(
        section_1_dir, int(repeat_index) + 1, section_1_layer, layer_name_map
    )

    return ecs_volume_factor_log_interpolate_layers(
        int(myelin_layers), int(normal_layers), int(low_layers), v_plus, v_minus
    )
