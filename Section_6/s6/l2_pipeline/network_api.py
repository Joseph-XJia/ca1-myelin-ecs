# -*- coding: utf-8 -*-
# Layer: L2_pipeline
# Role: Network construction and validation.
# Note: symbols are re-exported from monolith_body (shared namespace / mutation-safe via root alias).
from __future__ import annotations

from s6.l2_pipeline.monolith_body import (  # noqa: F401
    create_neural_network,
    create_synaptic_connections,
    validate_network,
    SynapticConnection,
    safe_run_simulation
)
