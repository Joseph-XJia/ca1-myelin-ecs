"""Grid test of the homogenisation solver (Appendix D.1): the 5 um x 5 um sub-region of the flow grid test at 5, 2.5 and 1.25 nm per node.

    python Section_2/grid_convergence.py results/geometry/gap20/dense20_1_stratum_radiatum.npz results/homogenisation/grid_convergence.json

The outlines do not change: every node is divided into 2 x 2 at the next level. The sub-region has no walls and is periodic in both directions,
as in production. The grid convergence index follows ASME V&V 20 (Celik et al., 2008): three grids, refinement ratio 2, observed order,
safety factor 1.25. One core, a few minutes.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from homog32 import homogenise  # noqa: E402

CROP = (1500, 2500, 1500, 2500)


def gci(f, fs=1.25, r=2.0):
    """f at 5, 2.5 and 1.25 nm: observed order, extrapolated limit, error at 5 nm (% of the limit), index (% of the value) at 5 and 1.25 nm."""
    change = [100 * (f[1] / f[0] - 1), 100 * (f[2] / f[1] - 1)]
    c = (f[0] - f[1]) / (f[1] - f[2])
    if c <= 1:
        return dict(monotone=False, change=change)
    limit = f[2] - (f[1] - f[2]) / (c - 1)
    return dict(monotone=True, order=math.log(c) / math.log(r), limit=limit, error5=100 * (f[0] / limit - 1), gci5=100 * fs * abs(f[0] - limit) / f[0],
                gci125=100 * fs * abs(f[2] - limit) / f[2], change=change)


def main(geometry, out):
    z = np.load(geometry)
    a, b, c, d = CROP
    runs = {}
    for state, key in (("MY+", "obst_myelin"), ("MY-", "obst_bare")):
        pore = ~z[key].astype(bool)[a:b, c:d]
        for u in (1, 2, 4):
            t = time.time()
            runs[f"{state}|{u}"] = s = homogenise(np.repeat(np.repeat(pore, u, axis=0), u, axis=1))
            print(state, f"{5 / u} nm", {k: round(s[k], 5) for k in ("alpha", "lambda", "Dstar_over_Dfree")}, f"{time.time() - t:.0f} s", flush=True)
    value = {f"{k} {s}": [runs[f"{s}|{u}"][k] for u in (1, 2, 4)] for k in ("Dstar_over_Dfree", "lambda") for s in ("MY+", "MY-")}
    value |= {f"{k} MY-/MY+": [m / p for m, p in zip(value[f"{k} MY-"], value[f"{k} MY+"])] for k in ("Dstar_over_Dfree", "lambda")}
    result = {k: dict(values=v, **gci(v)) for k, v in value.items()}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(dict(geometry=Path(geometry).name, crop=CROP, dx_nm=[5, 2.5, 1.25], runs=runs, gci=result), indent=1))
    for k, v in result.items():
        print(k, {x: np.round(y, 4).tolist() if isinstance(y, list) else y if isinstance(y, bool) else round(y, 4) for x, y in v.items()})


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
