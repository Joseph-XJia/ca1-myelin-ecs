# -*- coding: utf-8 -*-
# Layer: L0_axiom
# Role: Mechanism-1 / NetCon / stim related module globals.
# Note: symbols are re-exported from monolith_body (shared namespace / mutation-safe via root alias).
from __future__ import annotations

from s3.l2_pipeline.monolith_body import (  # noqa: F401
    ENABLE_MECHANISM1_ECS,
    MECH1_LAYER_NAME_MAP,
    MECH1_LEAK_DEPOLARIZATION_MAX_MV,
    MECH1_K_HYPERPOLARIZATION_MAX_MV,
    MECH1_EPSP_EREV_SHIFT_MAX_MV,
    MECH1_IPSP_EREV_SHIFT_MAX_MV,
    MECH1_ECS_NORM_MODE,
    NETCON_RELEASE_THRESHOLD_MV_PYR,
    NETCON_RELEASE_THRESHOLD_MV_INT,
    LOCAL_USE_HH_SLOWK,
    LOCAL_NTAU_SCALE,
    LOCAL_CELSIUS_OVERRIDE
)
