# -*- coding: utf-8 -*-
# Layer: L2_pipeline
# Role: Imports/config for homogenization pipeline.
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="backslashreplace")
    except Exception:
        pass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

try:
    from scipy import io as sio
    _SCIPY_IO = True
except Exception:
    _SCIPY_IO = False

try:
    import scipy.ndimage as ndi
    _NDIMAGE = True
except Exception:
    _NDIMAGE = False

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import erfc, erfcinv

for _f in ("Microsoft YaHei", "SimHei", "SimSun"):
    try:
        matplotlib.rcParams["font.sans-serif"] = [_f]
        matplotlib.rcParams["axes.unicode_minus"] = False
        break
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
_SOLVER = "cg"


