"""Labels of the published figures. Put this folder on PYTHONPATH before running a panel script.

The panel scripts keep some labels of earlier versions; here they become those of the paper, one name for one quantity: power (PSD is the postsynaptic
density only), band names in words, constrictivity alone is delta, the mean pore speed is u with a bar, exponents of spectra are powers of k.
LABEL_WRAPS=1   'Myelin Wraps' instead of 'Myelin Layers' (Fig. 3, Supplementary Fig. 5)
LABEL_T=1       T10, T50 and T90 instead of italic T with a subscript (Fig. 2j, k, Supplementary Fig. 3i)
ASM_ON=1        text size and resolution of the assembled figures (asm_rules.py)
"""
import os
import matplotlib.text as _t
_set = _t.Text.set_text
_map = [("(Section 3)", "(Part 3)"), ("(Section 4)", "(Part 4)"), ("PSD (", "Power ("), (r"$\theta$ PPC", "Theta PPC"),
        (r"Rule $\propto e^{-d/300\,\mu m}$", "Rule (300 μm decay)"), (r"$\mathit{v} \propto", r"$\bar{\mathit{u}} \propto")]
import re as _re
_slope = _re.compile("α=([−-]?)(\d+\.\d+)")
_band = _re.compile(r"^((?:Pyr|Int)\. )?\$\\(delta|theta|beta|gamma)\$$")
if os.environ.get("LABEL_WRAPS") == "1":
    _map.append(("Myelin Layers", "Myelin Wraps"))
if os.environ.get("LABEL_T") == "1":            # Fig 2j, k and Supp Fig 3i as assembled: T50, not an italic T with a subscript
    _map += [(r"$\mathit{T}_{\mathrm{%s}}$" % n, "T" + n) for n in ("10", "50", "90")] + [(r"$T_{%s}$" % n, "T" + n) for n in ("10", "50", "90")]
def _new(self, s):
    if isinstance(s, str):
        for a, b in _map:
            s = s.replace(a, b)
        s = _slope.sub(lambda m: "$k^{" + ("-" if m[1] else "") + m[2] + "}$", s)
        m = _band.match(s)
        if m:
            s = (m[1] or "") + (m[2] if m[1] else m[2].capitalize())
    return _set(self, s)
_t.Text.set_text = _new
import asm_rules  # noqa: F401  (acts only with ASM_ON=1)
