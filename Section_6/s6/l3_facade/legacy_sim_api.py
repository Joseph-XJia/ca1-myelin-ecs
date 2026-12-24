# -*- coding: utf-8 -*-
# Layer: L3_facade
# Role: Stable symbols for schedulers and probes.
# Note: symbols are re-exported from monolith_body (shared namespace / mutation-safe via root alias).
from __future__ import annotations

from s6.l2_pipeline.monolith_body import (  # noqa: F401
    main,
    safe_run_simulation,
    create_neural_network,
    SECTION6_NUM_REPEATS,
    SIMULATION_STATE,
    USE_BALL_STICK_MODEL,
    USE_SPATIAL_HYBRID_MORPHOLOGY,
    ENABLE_MECHANISM1_ECS,
    SKIP_CLOUD_SPIKE_LFP_METRICS,
    ENABLE_SCHAFFER_ECS_DRIVE
)
