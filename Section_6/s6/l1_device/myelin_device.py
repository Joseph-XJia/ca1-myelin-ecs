# -*- coding: utf-8 -*-
# Layer: L1_device
# Role: Myelin / glia device symbols.
# Note: symbols are re-exported from monolith_body (shared namespace / mutation-safe via root alias).
from __future__ import annotations

from s6.l2_pipeline.monolith_body import (  # noqa: F401
    MyelinParameters,
    MyelinDynamics,
    MyelinatedAxon,
    add_myelin,
    update_myelin_parameters,
    layers_to_quandt_davis_myelin_index,
    OligodendrocytePopulation,
    safe_mechanism_switch
)
