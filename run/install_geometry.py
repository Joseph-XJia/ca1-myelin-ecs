"""Verify a full fine-packing batch and install its small ECS inputs in a new directory."""
import argparse
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np

from preflight import ROOT, LAYER_FOLDER_BY_SHORT, check_geometry, require


def verify_masks(src, gap):
    check_geometry(src / "Section_1", gap, smoke=False)
    for rep in range(1, 9):
        for layer in LAYER_FOLDER_BY_SHORT.values():
            key = f"dense{gap}_{rep}_{layer}"
            meta = json.loads((src / f"{key}.ref.json").read_text(encoding="utf-8"))
            require(meta["packing_version"] == "periodic-x-v2" and meta["dense_fill"]["gap_nm"] == gap, key)
            item = src / "Section_1" / f"Simulation_{rep}_{layer}_New" / "ecs_volume_data.json"
            record = json.loads(item.read_text(encoding="utf-8"))[layer]
            with (np.load(src / f"{key}.npz", allow_pickle=False) as z,
                  np.load(src / f"homog_{key}.npz", allow_pickle=False) as h):
                require(str(h["packing_version"]) == meta["packing_version"] and int(h["gap_nm"]) == gap, key)
                require(h["repeat"] == rep and str(h["layer"]) == layer and
                        str(h["mat"]) + ".npz" == record["source_geometry"] + ".npz" == meta["source"], key)
                for state, name in (("myelin", "ecs"), ("bare", "bare")):
                    solid = z[f"obst_{state}"].astype(bool)
                    require(np.array_equal(~solid, h[name]), f"LBM/diffusion mismatch: {key}")
                    alpha = 1.0 - solid.mean()
                    require(math.isclose(alpha, record[f"porosity_{state}"]), f"Stale ECS fraction: {key}")
                    area = round((meta[f"porosity_{state}_before"] - alpha) * solid.size)
                    require(area == meta["fine_area_px"], f"Seam overlap: {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory holding gap20/ and gap38/")
    src = parser.parse_args().root
    dst = ROOT / "data" / "periodic_x_v2"
    if dst.exists():
        raise FileExistsError(f"Already installed: {dst}")
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        staged = Path(tmp) / dst.name
        for gap in (20, 38):
            batch = src / f"gap{gap}"
            verify_masks(batch, gap)
            output = staged / f"gap_{gap}nm"
            shutil.copytree(batch / "Section_1", output)
            print(f"{gap} nm: 32 matched mask pairs verified", check_geometry(output, gap, smoke=False), flush=True)
        staged.rename(dst)


if __name__ == "__main__":
    main()
