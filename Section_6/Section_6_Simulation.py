#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Section 6 entry facade (L0-L3 package under ``s6/``).

Implementation: ``s6.l2_pipeline.monolith_body``.
This module object is *replaced* by that body in ``sys.modules`` so attribute /
env-style overrides hit the same globals closed over by ``main``.
Schedulers keep launching this file path. MT/CoreNRN experiment forks are separate.

IMPORTANT (revision): call ``run_cli`` (one directory per repeat, ECS repeat index,
run_done.json), not ``main`` (a single simulation written into ``Section_6/``).  The facade
called ``main`` since the package split of 2026-08-04, which the schedulers cannot use.
"""
from __future__ import annotations

import os
import sys

_S6_DIR = os.path.dirname(os.path.abspath(__file__))
if _S6_DIR not in sys.path:
    sys.path.insert(0, _S6_DIR)

from s6.l2_pipeline import monolith_body as _body  # noqa: E402

sys.modules[__name__] = _body

if __name__ == "__main__":
    _body.run_cli()
