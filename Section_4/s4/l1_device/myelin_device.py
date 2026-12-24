# -*- coding: utf-8 -*-
# Layer: L1_device
# Role: Dynamic myelin classes and QD helpers.
# Note: symbols are re-exported from monolith_body (shared namespace / mutation-safe via root alias).
from __future__ import annotations

from s4.l2_pipeline.monolith_body import (  # noqa: F401
    MyelinDynamics,
    MyelinatedAxon,
    add_myelin,
    update_myelin_parameters,
    layers_to_quandt_davis_myelin_index,
    quandt_davis_myelin_index_to_layers,
    calculate_qd_parameters,
    get_myelin_index_min,
    safe_mechanism_switch
)
