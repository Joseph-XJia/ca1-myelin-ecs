# -*- coding: utf-8 -*-
# Layer: L2_pipeline
# Role: Repeated stim batch and main entry.
# Note: symbols are re-exported from monolith_body (shared namespace / mutation-safe via root alias).
from __future__ import annotations

from s4.l2_pipeline.monolith_body import (  # noqa: F401
    run_single_simulation,
    analyze_separated_stimulations,
    save_separated_results,
    analyze_repeated_experiments,
    main,
    GLOBAL_NUM_REPEATS
)
