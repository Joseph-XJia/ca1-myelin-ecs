# -*- coding: utf-8 -*-
# Layer: L1_device
# Role: Myelin parameters and apply_myelin_to_cell.
# Note: symbols are re-exported from monolith_body (shared namespace / mutation-safe via root alias).
from __future__ import annotations

from s3.l2_pipeline.monolith_body import (  # noqa: F401
    MyelinParameters,
    layers_to_quandt_davis_myelin_index,
    quandt_davis_myelin_index_to_layers,
    build_myelin_index_series,
    apply_myelin_to_cell,
    _continuous_conduction_internode_gnabar,
    _myelinated_ranvier_node_gnabar_gkbar_gl
)
