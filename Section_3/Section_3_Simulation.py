#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Section 3 entry facade (L0-L3 package under ``s3/``).

Implementation: ``s3.l2_pipeline.monolith_body``.
This module object is *replaced* by that body in ``sys.modules`` so that
``import Section_3_Simulation as s3`` followed by ``s3.LOCAL_*=...`` mutates the
same globals closed over by ``simulate_connection`` / ``_hh_*``.
"""
from __future__ import annotations

import os
import sys

_S3_DIR = os.path.dirname(os.path.abspath(__file__))
if _S3_DIR not in sys.path:
    sys.path.insert(0, _S3_DIR)

from s3.l2_pipeline import monolith_body as _body  # noqa: E402

# Alias: importers receive monolith_body; attribute writes hit function globals.
sys.modules[__name__] = _body

if __name__ == "__main__":
    _body.main()
