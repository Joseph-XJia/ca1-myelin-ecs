# -*- coding: utf-8 -*-
# Layer: L3_facade
# Role: Stable symbols for local probes and sensitivity scripts.
# Note: symbols are re-exported from monolith_body (shared namespace / mutation-safe via root alias).
from __future__ import annotations

from s3.l2_pipeline.monolith_body import (  # noqa: F401
    SimConfig,
    MyelinParameters,
    simulate_connection,
    simulate_myelin_gradient,
    main,
    LOCAL_USE_HH_SLOWK,
    LOCAL_NTAU_SCALE,
    LOCAL_CELSIUS_OVERRIDE,
    ENABLE_MECHANISM1_ECS
)
