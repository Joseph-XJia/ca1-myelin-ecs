# -*- coding: utf-8 -*-
# Layer: L3_facade
# Role: Load ECS volume factors from *_New JSON and compute Mechanism-1 interpolants.
from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Tuple

from s1.l0_axiom.ca1_layers import CA1_LAYER_Z_RANGES, determine_ca1_layer_short
from s1.l0_axiom.ecs_contract import (
    ECS_VOLUME_FACTOR_KEY,
    ECS_VOLUME_JSON_NAME,
    MECH1_ECS_LAYER_LOG_A,
    MECH1_ENDPOINT_KEY,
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
    v_plus = layer_payload.get(MECH1_V_MY_PLUS_KEY, None)
    v_minus = layer_payload.get(MECH1_V_MY_MINUS_KEY, None)
    if v_plus is not None and v_minus is not None:
        return float(v_plus), float(v_minus)

    v = layer_payload.get(ECS_VOLUME_FACTOR_KEY, None)
    endpoint = layer_payload.get(MECH1_ENDPOINT_KEY, None)
    if v is None:
        raise RuntimeError(f"ecs_volume_factor is null in {path}")
    vf = float(v)
    if endpoint == "MY_plus":
        return vf, max(vf, 1.35)
    if endpoint == "MY_minus":
        return min(vf, 1.0), vf
    return 1.0, vf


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
    section_1_layer = layer_name_map.get(layer_short, "stratum_radiatum")
    normal_layers = 16 if pre_type == "pyramidal" else 8
    sim_i = int(repeat_index) + 1 if repeat_index is not None else 1

    v_plus: float | None = None
    v_minus: float | None = None
    try:
        v_plus, v_minus = load_mech1_pair_from_single_run(
            section_1_dir, sim_i, section_1_layer, layer_name_map
        )
    except RuntimeError:
        try:
            v_single = load_ecs_volume_factor_from_new_run(
                section_1_dir, sim_i, section_1_layer, layer_name_map
            )
            v_plus, v_minus = 1.0, float(v_single)
            logging_mod = __import__("logging", level=0)
            logging_mod.getLogger(__name__).warning(
                "ECS MY+/MY- pair unavailable for sim (%s) layer %s; using MY+=%.4f (fixed), MY-=%.4f (single run %s)",
                sim_i,
                section_1_layer,
                v_plus,
                v_minus,
                sim_i,
            )
        except RuntimeError:
            ecs_data_file = os.path.join(section_1_dir, "ecs_volume_data.json")
            if os.path.isfile(ecs_data_file):
                try:
                    with open(ecs_data_file, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    if section_1_layer in data:
                        v = data[section_1_layer].get(ECS_VOLUME_FACTOR_KEY, None)
                        if v is not None:
                            v_plus, v_minus = 1.0, float(v)
                except (json.JSONDecodeError, OSError, KeyError, TypeError, ValueError):
                    pass
            if v_plus is None or v_minus is None:
                v_plus, v_minus = 1.0, 1.35
                logging_mod = __import__("logging", level=0)
                logging_mod.getLogger(__name__).warning(
                    "ECS data missing; using fallback MY+=1.0 MY-=1.35 for layer %s", section_1_layer
                )

    return ecs_volume_factor_log_interpolate_layers(
        int(myelin_layers), int(normal_layers), int(low_layers), v_plus, v_minus
    )
