# -*- coding: utf-8 -*-
"""Save figures at a prescribed final size, so that panels placed in one row of an assembled figure have the same height at 100 % and the
fonts keep their point size (no rescaling when assembling).

Import after _tiff_export_patch.  Targets come from two environment variables, JSON objects keyed by file-stem patterns (fnmatch, e.g.
"*_SLIM2"; the first matching pattern applies):
  FIG_TARGET_HEIGHTS  {pattern: final height in inches}
  FIG_TARGET_SCALE    {pattern: factor}: final width and height = factor x the size the figure would have been saved at, so the panel keeps
                      its proportions; with a height target as well, the height target applies and only the width is scaled
  FIG_TARGET_WIDTHS   {pattern: final width in inches}; takes precedence over FIG_TARGET_SCALE for the width; without a height target
                      the height the figure would have been saved at is kept
Only savefig calls with bbox_inches='tight' are adjusted: the figure size is changed (secant iteration) until the tight bounding box plus
the padding equals the target.  Fonts and line widths are not touched, so the difference is taken up by the axes.
"""
from __future__ import annotations

import fnmatch
import json
import os

import matplotlib as mpl
import matplotlib.figure

_TARGETS = json.loads(os.environ.get("FIG_TARGET_HEIGHTS", "") or "{}")
_SCALES = json.loads(os.environ.get("FIG_TARGET_SCALE", "") or "{}")
_WIDTHS = json.loads(os.environ.get("FIG_TARGET_WIDTHS", "") or "{}")
_prev_savefig = matplotlib.figure.Figure.savefig
_TOL_IN = 0.001


def _lookup(table, stem):
    for pat, v in table.items():
        if fnmatch.fnmatch(stem, pat):
            return float(v)
    return None


def _final_size(fig, kwargs):
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer(), bbox_extra_artists=kwargs.get("bbox_extra_artists"))
    pad = kwargs.get("pad_inches", mpl.rcParams["savefig.pad_inches"])
    pad = 0.0 if pad == "layout" else float(pad)
    return bb.width + 2.0 * pad, bb.height + 2.0 * pad


def _secant(x_a, x_b, f_a, f_b):
    slope = (f_b - f_a) / (x_b - x_a) if x_b != x_a else 1.0
    return slope if 0.05 < slope < 5.0 else 1.0


def _fit(fig, target_w, target_h, kwargs):
    """target_w None: the width of the figure is kept."""
    w_a, h_a = fig.get_size_inches()
    fw_a, fh_a = _final_size(fig, kwargs)
    slope_w = slope_h = 1.0
    for _ in range(12):
        done_w = target_w is None or abs(fw_a - target_w) < _TOL_IN
        if done_w and abs(fh_a - target_h) < _TOL_IN:
            return
        w_b = w_a if target_w is None else max(0.3, w_a + (target_w - fw_a) / slope_w)
        h_b = max(0.3, h_a + (target_h - fh_a) / slope_h)
        fig.set_size_inches(w_b, h_b)
        fw_b, fh_b = _final_size(fig, kwargs)
        if target_w is not None:
            slope_w = _secant(w_a, w_b, fw_a, fw_b)
        slope_h = _secant(h_a, h_b, fh_a, fh_b)
        w_a, h_a, fw_a, fh_a = w_b, h_b, fw_b, fh_b
    print(f"[_fixed_height_patch] WARNING: {target_w} x {target_h:.3f} in not reached ({fw_a:.3f} x {fh_a:.3f} in)")


def _patched_savefig(self, fname, *args, **kwargs):
    if isinstance(fname, (str, os.PathLike)) and kwargs.get("bbox_inches") == "tight":
        stem = os.path.splitext(os.path.basename(os.fspath(fname)))[0]
        height, scale, width = _lookup(_TARGETS, stem), _lookup(_SCALES, stem), _lookup(_WIDTHS, stem)
        if height is not None or scale is not None or width is not None:
            # measure at the resolution of the file: text extents are rounded per pixel, so a measurement at the screen dpi is a few
            # pixels off at 400 dpi
            dpi = kwargs.get("dpi", mpl.rcParams["savefig.dpi"])
            old_dpi = self.dpi
            if dpi not in (None, "figure"):
                self.set_dpi(float(dpi))
            try:
                target_w = None
                if scale is not None or (width is not None and height is None):
                    # the natural size is taken once per figure: the PNG, SVG and TIFF of one figure are saved one after the other
                    natural = getattr(self, "_fhp_natural_size", None)
                    if natural is None:
                        natural = _final_size(self, kwargs)
                        self._fhp_natural_size = natural
                    if scale is not None:
                        target_w = scale * natural[0]
                    height = height if height is not None else (scale or 1.0) * natural[1]
                if width is not None:
                    target_w = width
                if dpi not in (None, "figure"):
                    # the pixel size of the file is rounded down; aim half a pixel above
                    height += 0.5 / float(dpi)
                    target_w = None if target_w is None else target_w + 0.5 / float(dpi)
                _fit(self, target_w, height, kwargs)
            finally:
                self.set_dpi(old_dpi)
    return _prev_savefig(self, fname, *args, **kwargs)


matplotlib.figure.Figure.savefig = _patched_savefig
