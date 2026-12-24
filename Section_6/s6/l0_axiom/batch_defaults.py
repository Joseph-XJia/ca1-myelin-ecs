# -*- coding: utf-8 -*-
# Layer: L0_axiom
# Role: Batch / morphology / mech1 module globals.
# Note: symbols are re-exported from monolith_body (shared namespace / mutation-safe via root alias).
from __future__ import annotations

from s6.l2_pipeline.monolith_body import (  # noqa: F401
    SECTION6_NUM_REPEATS,
    USE_BALL_STICK_MODEL,
    USE_SPATIAL_HYBRID_MORPHOLOGY,
    SIMULATION_STATE,
    ENABLE_MECHANISM1_ECS,
    ENABLE_BIOLOGICAL_NOISE,
    SKIP_CLOUD_SPIKE_LFP_METRICS,
    ENABLE_SCHAFFER_ECS_DRIVE,
    MECH1_LAYER_NAME_MAP
)
