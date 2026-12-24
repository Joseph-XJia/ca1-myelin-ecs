# -*- coding: utf-8 -*-
"""Compatibility shim for S3-S6: import section1_ecs_paths via Section_1 on sys.path.

Implementation lives in s1.l0_axiom + s1.l3_facade.ecs_paths_api.
"""
from __future__ import annotations

import os
import sys

_S1_DIR = os.path.dirname(os.path.abspath(__file__))
if _S1_DIR not in sys.path:
    sys.path.insert(0, _S1_DIR)

from s1.l3_facade.ecs_paths_api import *  # noqa: F401,F403
from s1.l3_facade.ecs_paths_api import (  # noqa: F401
    CA1_LAYER_Z_RANGES,
    MECH1_ECS_LAYER_LOG_A,
    compute_ecs_volume_factor_for_mech1,
    determine_ca1_layer_short,
    ecs_run_completeness,
    ecs_sim_indices_my_plus_minus,
    ecs_volume_factor_log_interpolate_layers,
    ecs_volume_json_path,
    load_ecs_volume_factor_from_new_run,
    load_ecs_volume_factors_my_plus_minus,
    load_mech1_pair_from_single_run,
)
