# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import matplotlib.figure

_orig_savefig = matplotlib.figure.Figure.savefig
_TIFF_DPI = 1000


def _patched_savefig(self, fname, *args, **kwargs):
    result = _orig_savefig(self, fname, *args, **kwargs)
    try:
        fname_str = os.fspath(fname) if isinstance(fname, (str, os.PathLike)) else None
        if fname_str and fname_str.lower().endswith('.png'):
            tiff_name = fname_str[:-4] + '.tiff'
            tiff_kwargs = dict(kwargs)
            tiff_kwargs['dpi'] = _TIFF_DPI
            tiff_kwargs.setdefault('bbox_inches', 'tight')
            tiff_kwargs.pop('facecolor', None)
            tiff_kwargs.pop('edgecolor', None)
            tiff_kwargs['transparent'] = True
            _orig_savefig(self, tiff_name, *args, **tiff_kwargs)
    except Exception as exc:
        print(f'[_tiff_export_patch] WARNING: failed to save TIFF sibling for {fname}: {exc}')
    return result


matplotlib.figure.Figure.savefig = _patched_savefig
print(f'[_tiff_export_patch] Active: every .png savefig will also emit a {_TIFF_DPI}dpi transparent .tiff sibling.')
