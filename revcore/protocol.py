"""CA1 rerun: shared recording conventions and verified reconstruction library.

No simulation imports here: the same checks must run before starting NEURON.
"""
from __future__ import annotations

import csv
from functools import lru_cache
import hashlib
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "ca1-only-soma-20-terminal0-v1"
BILATERAL_PROTOCOL = "ca1-only-soma-20-terminal0-p3-bilateral-v1"
S3_POST_MODE = "NIMG_REV_S3_POST_MYELIN"
MATCHED_WRAPS = "matched_fraction"
SOMA_MV = -20.0
AXON_MV = 0.0
HYSTERESIS_MV = 15.0
FULL_WRAPS = {"pyramidal": 16, "interneuron": 8}
STATIC_BATCH = "s5u2_ca1_n500"
CONTROL_BATCH = "s5u2_ca1_controls_n500"
NETWORK_TAGS = {
    "G1_high": "normal_high", "G1_low": "normal_low", "G2_high": "csds_high", "G2_low": "csds_low",
    "schaffer_sites_4": "pos_exc4of6", "schaffer_sites_5": "pos_exc5of6",
    "I-P_x0.5": "pos_inhx0p5", "I-P_x2": "pos_inhx2", "I-P_x1.5": "sens_i2p1p5",
    "refractory_3ms": "sens_refrac3", "no_conductance_variation": "sens_novar",
    "refractory_3ms_no_variation": "sens_refrac3novar",
    **{f"P-I_x{x}": f"sens_p2ix{x}" for x in (0.25, 0.5, 0.75)},
    **{f"wraps_{p}_{i}": f"normal_L{p}{i}" for p, i in ((3, 2), (4, 2), (5, 3), (6, 3))},
    **{f"{arm}_{p}_{i}": f"map_{short}_L{p}{i}" for p, i in ((4, 2), (5, 3))
       for arm, short in (("mapping_off", "off"), ("mapping_strong", "strong"), ("floor_0.70", "expl"))},
}


def output_protocol(env):
    """The opt-in static experiment must never share a result namespace with the original one."""
    if S3_POST_MODE not in env:
        return PROTOCOL
    if env[S3_POST_MODE] == MATCHED_WRAPS:
        return BILATERAL_PROTOCOL
    raise ValueError(f"Unknown static postsynaptic myelin mode: {env[S3_POST_MODE]!r}")


def static_post_layers(pre_type, post_type, pre_layers, env):
    """Match structural position between two wraps and each cell's own full count.

    The presynaptic grid is unchanged. Do not transfer an absolute thickness,
    electrical index or diameter between cell types. No 16/8 mapping has a half tie.
    """
    pre_max, post_max = FULL_WRAPS[pre_type], FULL_WRAPS[post_type]
    n = int(pre_layers)
    if n != pre_layers or not 2 <= n <= pre_max:
        raise ValueError(f"Invalid presynaptic wraps: {pre_type} {pre_layers}")
    if output_protocol(env) == PROTOCOL:
        return post_max
    return 2 + round((n - 2) * (post_max - 2) / (pre_max - 2))


def network_location(arm, repeat):
    if arm == "dynamic":
        return "dynamic", f"r{repeat}"
    return (STATIC_BATCH if arm.startswith(("G1_", "G2_")) else CONTROL_BATCH,
            f"{NETWORK_TAGS[arm]}_r{repeat}")

# Network library order is independent of the roles in the pair experiments.
PYRAMIDAL = ("c10261.CNG.swc", "c20465.CNG.swc")
PAIR_PYRAMIDAL_PRE = PYRAMIDAL[1]
INTERNEURON = ("TF35-Axo-axonic-cell.CNG.swc", "DL43j_LK.CNG.swc")
PAIR = {"pyramidal": PYRAMIDAL, "interneuron": INTERNEURON}
NETWORK = {
    "pyramidal": PYRAMIDAL,
    "interneuron": INTERNEURON[:1],
    "astrocyte": ("GW-PE-168-Cell-1.CNG.swc", "GW-PE-168-Cell-2.CNG.swc", "GW-PE-170-Cell-2.CNG.swc"),
    "oligodendrocyte": ("OPC1_042012c_with-scale.CNG.swc", "OPC2_041612b_with-scale.CNG.swc",
                        "OPC3_053012c_withscale.CNG.swc"),
    "microglia": ("7_83.CNG.swc", "11_92.CNG.swc", "3-4_6.CNG.swc", "14-4_4.CNG.swc", "9-4_4.CNG.swc"),
}


def cell_folder(kind):
    return "pyramidal_neuron" if kind == "pyramidal" else kind


def swc_digest(data: bytes) -> str:
    lines = (s.strip() for s in data.splitlines() if s.strip() and not s.lstrip().startswith(b"#"))
    return hashlib.sha256(b"\n".join(lines)).hexdigest()


@lru_cache(maxsize=1)
def catalog():
    """Reject non-CA1 entries, even if added to a local download directory."""
    records = {}
    with (ROOT / "data/morphologies/morphologies.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = row["file"]
            region = [s.strip() for s in row["region"].split(";")]
            # NeuroMorpho labels these three OPCs only as 'hippocampus'. The
            # source study explicitly localises the recorded OPCs to CA1 SR:
            # Chan et al. 2013, Results, PMC3800458. Do not generalise to other files.
            opc = (name in NETWORK["oligodendrocyte"] and row["folder"] == "oligodendrocyte"
                   and row["archive"] == "Lien" and row["reference_doi"] == "10.1113/jphysiol.2013.257113"
                   and region == ["hippocampus"])
            if row["species"] != "rat" or not (region[:2] == ["hippocampus", "CA1"] or opc):
                raise ValueError(f"Unverified CA1 source: {name}: {region}")
            if name in records or Path(name).name != name or name != row["neuromorpho_name"] + ".CNG.swc":
                raise ValueError(f"Ambiguous reconstruction: {name}")
            records[name] = row
    return records


def verify_swc(path, kind=None):
    path = Path(path)
    row = catalog().get(path.name)
    if not row or (kind is not None and row["folder"] != cell_folder(kind)):
        raise ValueError(f"Unexpected CA1 morphology for {kind}: {path}")
    if swc_digest(path.read_bytes()) != row["sha256"]:
        raise ValueError(f"Reconstruction does not match the verified SWC data: {path}")
    return row


def morphology_paths(section):
    if section not in (3, 4, 6):
        raise ValueError(f"Unsupported section {section}")
    groups = NETWORK if section == 6 else PAIR
    paths = {}
    for kind, names in groups.items():
        folder = ROOT / f"Section_{section}" / "neuron_morphologies" / cell_folder(kind)
        paths[kind] = []
        for name in names:
            path = folder / name
            row = verify_swc(path, kind)
            if f"Section_{section}" not in row["programs"].split():
                raise ValueError(f"Unapproved morphology for Section_{section}: {name}")
            paths[kind].append(str(path))
    return paths


def pair_files(library, pre_type, post_type, *, presynaptic=None):
    """The two CA1 pyramidal templates are distinct; I-P keeps its own reference target."""
    primary = presynaptic or os.environ.get("NIMG_REV_PAIR_PYRAMIDAL_PRE", PAIR_PYRAMIDAL_PRE)
    position = PYRAMIDAL.index(primary)
    i = position if pre_type == "pyramidal" else 1
    j = 1 - position if pre_type == post_type == "pyramidal" else 0
    pre, post = library[pre_type][i], library[post_type][j]
    expected = (PAIR[pre_type][i], PAIR[post_type][j])
    if (Path(pre).name, Path(post).name) != expected:
        raise ValueError(f"Wrong pair for {pre_type} -> {post_type}: {pre}, {post}")
    return pre, post


def event_metadata(terminal_mv=AXON_MV, hysteresis_mv=HYSTERESIS_MV):
    return dict(soma_threshold_mV=SOMA_MV, axon_threshold_mV=terminal_mv,
                soma_rearm_mV=SOMA_MV - hysteresis_mv, axon_rearm_mV=terminal_mv - hysteresis_mv)
