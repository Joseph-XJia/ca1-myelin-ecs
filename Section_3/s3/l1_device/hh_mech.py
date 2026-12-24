# -*- coding: utf-8 -*-
# Layer: L1_device
# Role: HH / hh_slowk insertion helpers.
# Note: symbols are re-exported from monolith_body (shared namespace / mutation-safe via root alias).
from __future__ import annotations

from s3.l2_pipeline.monolith_body import (  # noqa: F401
    _hh_mech_name,
    _hh_insert,
    _hh_uninsert,
    _hh_has_at,
    _hh_has,
    _hh_seg,
    _hh_set_section_params,
    _hh_set_el,
    safe_mechanism_switch
)
