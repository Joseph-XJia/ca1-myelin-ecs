# -*- coding: utf-8 -*-
# Layer: L0_axiom
# Role: Mechanism-1 / batch / stim related module globals.
# Note: symbols are re-exported from monolith_body (shared namespace / mutation-safe via root alias).
from __future__ import annotations

from s4.l2_pipeline.monolith_body import (  # noqa: F401
    ENABLE_MECHANISM1_ECS,
    MECH1_LAYER_NAME_MAP,
    MECH1_LEAK_DEPOLARIZATION_MAX_MV,
    MECH1_K_HYPERPOLARIZATION_MAX_MV,
    MECH1_EPSP_EREV_SHIFT_MAX_MV,
    MECH1_IPSP_EREV_SHIFT_MAX_MV,
    MECH1_ECS_NORM_MODE,
    GLOBAL_NUM_REPEATS,
    USE_BALL_STICK_MODEL,
    SECTION_ONLY_REPEAT_INDICES,
    DEBUG_CONNECTION,
    ENABLE_BIOLOGICAL_NOISE
)
