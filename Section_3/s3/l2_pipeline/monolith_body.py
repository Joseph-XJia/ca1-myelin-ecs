
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.figure import Figure
import pandas as pd
from neuron import h
import os
import json
import pickle
import time
import warnings
import logging
import traceback
from scipy.io import savemat
import itertools
from fpdf import FPDF
import copy
import math
import gc
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
import sys
import builtins as _builtins

_ORIGINAL_PRINT = _builtins.print


def _safe_print(*args, **kwargs):
    try:
        _ORIGINAL_PRINT(*args, **kwargs)
    except OSError:
        pass


print = _safe_print
_builtins.print = _safe_print

# Body may live at Section_3/s3/l2_pipeline/monolith_body.py — climb to Section_3 root.
_HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.basename(_HERE) == "l2_pipeline":
    _ROOT_S3 = os.path.dirname(os.path.dirname(_HERE))  # .../Section_3
else:
    _ROOT_S3 = _HERE
_SECTION1_DIR_FOR_ECS = os.path.join(os.path.dirname(_ROOT_S3), "Section_1")
if _SECTION1_DIR_FOR_ECS not in sys.path:
    sys.path.insert(0, _SECTION1_DIR_FOR_ECS)
try:
    from section1_ecs_paths import (
        CA1_LAYER_Z_RANGES,
        determine_ca1_layer_short,
        load_ecs_volume_factor_from_new_run,
        compute_ecs_volume_factor_for_mech1,
    )
except ImportError as e:
    raise ImportError(
        "Section_1/section1_ecs_paths.py is required (Simulation_*_*_New ECS paths)."
    ) from e

# ---- revision: shared corrected building blocks (see revcore/flags.py) ----
_REPO_ROOT_FOR_REV = os.path.dirname(_ROOT_S3)
if _REPO_ROOT_FOR_REV not in sys.path:
    sys.path.insert(0, _REPO_ROOT_FOR_REV)
from revcore import flags as _rev_flags          # noqa: E402
from revcore import pair_cell as _rev_pair       # noqa: E402
from revcore import manifest as _rev_manifest    # noqa: E402
# Revision (NIMG_REV_ECS_DATA_DIR): the ECS volume data may come from another set of Section 1 geometries; the s1 package stays
# imported from Section_1 (sys.path above), only the data lookups below use this directory.
_SECTION1_DIR_FOR_ECS = _rev_flags.ecs_data_dir(_SECTION1_DIR_FOR_ECS)

MECH1_LAYER_NAME_MAP = {
    'SR': 'stratum_radiatum',
    'SP': 'pyramidal_layer',
    'SO': 'stratum_oriens',
    'SLM': 'stratum_lacunosum',
}

_ECS_REPEAT_INDEX = None

# ======================== Mechanism 1 (ECS) tunables =========================
ENABLE_MECHANISM1_ECS = True
MECH1_LEAK_DEPOLARIZATION_MAX_MV = 4.0
MECH1_K_HYPERPOLARIZATION_MAX_MV = 3.0
MECH1_EPSP_EREV_SHIFT_MAX_MV = 6.0
MECH1_IPSP_EREV_SHIFT_MAX_MV = 10.0
MECH1_IPSP_EREV_LAYER_BASED = False
# Revision (NIMG_REV_PAIR_IPSP_EREV): 'layer' gives the rule of Sections 5 and 6 (True); the default 'ecs' keeps the value above.
if _rev_flags.pair_ipsp_erev() == 'layer':
    MECH1_IPSP_EREV_LAYER_BASED = True
MECH1_ECS_NORM_MODE = "absolute"
MECH1_ECS_ABSOLUTE_MAX_DILUTION = 0.5  # d_norm = clip(d / this, 0, 1), d = 1 - 1/volume_factor
MECH1_PRESYNAPTIC_WEIGHT_SCALE_MIN_E = 0.28
MECH1_PRESYNAPTIC_WEIGHT_SCALE_MIN_I = 0.70
MECH1_PRESYNAPTIC_WEIGHT_SCALE_MIN = 0.52
MECH1_PRESYNAPTIC_WEIGHT_LAYER_EXPONENT = 1.4


# Revision: each MECH1 constant above can be replaced by the environment variable
# NIMG_REV_MECH1_<NAME> (names in revcore/flags.py MECH1_OVERRIDE_NAMES, as in Sections 5 and 6); unset = nothing changes.
def _rev_mech1_env_override():
    _g = globals()
    for _n in _rev_flags.MECH1_OVERRIDE_NAMES:
        _v = os.environ.get("NIMG_REV_MECH1_" + _n, "").strip()
        if _v:
            _g["MECH1_" + _n] = float(_v)


_rev_mech1_env_override()
# ==============================================================================

# ======================== Synaptic base weights (NetCon, µS) ===================
SYN_WEIGHT_PYR_PYR = 0.02
# ==============================================================================

# ======================== NetCon source (conductance–synapse coupling) =========
NETCON_ALLOW_SOMA_FALLBACK = False
NETCON_DISABLE_THRESHOLD_MV = 200.0
NETCON_RELEASE_THRESHOLD_MV_PYR = -34.0
NETCON_RELEASE_THRESHOLD_MV_INT = -28.0
_rev_rt = _rev_flags.pair_release_threshold()     # Revision (NIMG_REV_PAIR_RELEASE_THRESHOLD_MV="pyr,int"; unset = as copied)
if _rev_rt is not None:
    NETCON_RELEASE_THRESHOLD_MV_PYR, NETCON_RELEASE_THRESHOLD_MV_INT = _rev_rt
NETCON_RELEASE_THRESHOLD_MV = NETCON_RELEASE_THRESHOLD_MV_PYR


def _netcon_release_threshold_for(pre_type):
    if str(pre_type).lower() == 'interneuron':
        return float(NETCON_RELEASE_THRESHOLD_MV_INT)
    return float(NETCON_RELEASE_THRESHOLD_MV_PYR)


def _rev_uniform_trace(t, v, dt=0.025):
    """Revision: resample a trace recorded with CVode's variable step to a uniform grid (identity for uniform data).

    The PSP metrics (energy = sum(v^2)*dt, Welch spectrum with fs = 1/dt, skewness and the other sample-index statistics, the
    baseline window) assume uniform sampling.  With variable-step integration they used the first sample interval (microseconds)
    as dt, found empty baseline windows, and interp1d failed on the duplicate time stamps CVode writes at every NetCon event.
    The last sample of a duplicate time stamp (the value after the event) is kept.
    """
    t = np.asarray(t, dtype=float)
    v = np.asarray(v, dtype=float)
    if t.size < 3:
        return t, v
    d = np.diff(t)
    if d.min() > 0 and (d.max() - d.min()) <= 1e-9 * max(1.0, abs(float(t[-1]))):
        return t, v
    keep = np.concatenate([d > 0, [True]])
    t, v = t[keep], v[keep]
    tu = np.arange(np.ceil(t[0] / dt) * dt, t[-1] + 0.5 * dt, dt)
    return tu, np.interp(tu, t, v)
# ==============================================================================

# ======================== Local AP-width probe (second-order) ==================
# Default OFF → production always uses built-in hh. Only the local slow-K sweep
# flips these; requires mod/nrnmech.dll containing hh_slowk (ntau_scale).
LOCAL_USE_HH_SLOWK = False
LOCAL_NTAU_SCALE = 1.0
LOCAL_CELSIUS_OVERRIDE = None  # None => SimConfig keeps 37.0


def _hh_mech_name():
    return "hh_slowk" if LOCAL_USE_HH_SLOWK else "hh"


def _hh_insert(section):
    """Insert active HH family mechanism; optionally set GLOBAL ntau_scale."""
    mech = _hh_mech_name()
    other = "hh" if mech == "hh_slowk" else "hh_slowk"
    if hasattr(section(0.5), other):
        try:
            section.uninsert(other)
        except Exception:
            pass
    if not hasattr(section(0.5), mech):
        section.insert(mech)
    if mech == "hh_slowk":
        try:
            h.ntau_scale_hh_slowk = float(LOCAL_NTAU_SCALE)
        except Exception:
            pass
    return mech


def _hh_uninsert(section):
    for mech in ("hh", "hh_slowk"):
        if hasattr(section(0.5), mech):
            try:
                section.uninsert(mech)
            except Exception:
                pass


def _hh_has_at(section, x=0.5):
    seg = section(x)
    return hasattr(seg, "hh") or hasattr(seg, "hh_slowk")


def _hh_has(section):
    return _hh_has_at(section, 0.5)


def _hh_seg(seg):
    mech = _hh_mech_name()
    if hasattr(seg, mech):
        return getattr(seg, mech)
    if hasattr(seg, "hh"):
        return seg.hh
    if hasattr(seg, "hh_slowk"):
        return seg.hh_slowk
    raise AttributeError("segment has neither hh nor hh_slowk")


def _hh_set_section_params(sec, gnabar, gkbar, gl, el):
    mech = _hh_insert(sec)
    setattr(sec, f"gnabar_{mech}", float(gnabar))
    setattr(sec, f"gkbar_{mech}", float(gkbar))
    setattr(sec, f"gl_{mech}", float(gl))
    setattr(sec, f"el_{mech}", float(el))


def _hh_set_el(sec, el):
    """Set leak reversal on whichever HH-family mechanism is present."""
    mech = _hh_mech_name()
    for m in (mech, "hh", "hh_slowk"):
        if hasattr(sec(0.5), m):
            setattr(sec, f"el_{m}", float(el))
            return
# ==============================================================================

# Import LFPy for extracellular potential calculations
try:
    import LFPy
    from lfpykit import CellGeometry, RecExtElectrode
    LFPY_AVAILABLE = True
    # print("LFPy successfully imported - will use proper extracellular potential calculations")
except ImportError:
    LFPY_AVAILABLE = False
    # print("LFPy not available - using simplified LFP simulation")

# ======================== Global Repeat Count Control =========================
GLOBAL_NUM_REPEATS = 8
USE_BALL_STICK_MODEL = False
SECTION_ONLY_REPEAT_INDICES = None
# ==============================================================================

# ======================== Parameter audit / PSP detection =======================
PSP_DETECT_AMPLITUDE_MV = 0.05
SAVE_PER_REPEAT_PARAMETER_AUDIT_JSON = True
# ==============================================================================

# ======================== Resume / Checkpoint Control =========================
ENABLE_TASK_RESUME = True
ENABLE_TIMESTEP_RESUME = False
# ==============================================================================

# ===================== Debug / Fail-fast Controls =====================
FAIL_FAST_ON_NONE_RESULT = True
SUPPRESS_NONE_RESULT_WARNING = True

# ===================== Strict imem (no fallback) =====================
STRICT_IMEM_MODE = True
REQUIRE_SEGMENT_WISE_IMEM = True
REQUIRE_GEOMETRY_SEGMENTS = True

ENABLE_CVODE_FAST_IMEM_FOR_IMEM_RECORDING = True

NON_SOMA_NA_SCALE_PYRAMIDAL = 2.5
NON_SOMA_NA_SCALE_INTERNEURON = 1.3
NON_SOMA_NA_SCALE = NON_SOMA_NA_SCALE_PYRAMIDAL

PYRAMIDAL_RANVIER_GNABAR_BOOST_MIN_LAYERS = 10
PYRAMIDAL_RANVIER_GNABAR_BOOST_FACTOR = 1.22
AXON_NODE_GNABAR_PYRAMIDAL = 0.12
AXON_NODE_GNABAR_INTERNEURON = 0.75
AXON_NODE_GKBAR = 0.3
AXON_NODE_GL = 0.001

# Revision: optional overrides (same names and meaning as in Section_5/6), used by the conduction
# characterisation and by explicitly labelled runs of the full-length-axon option.  Unset = the
# values above (the published parameter set).  Any value set here is in the run manifest.
#   NIMG_REV_PYR_NODE_GNABAR_BASE   pyramidal nodal gNa before the axonal factor 2.5 (S/cm2)
#   NIMG_REV_PYR_NODE_BOOST         factor applied for N >= 10 (published 1.22; 1 = none)
_rev_v = os.environ.get("NIMG_REV_PYR_NODE_GNABAR_BASE", "").strip()
if _rev_v:
    AXON_NODE_GNABAR_PYRAMIDAL = float(_rev_v)
_rev_v = os.environ.get("NIMG_REV_PYR_NODE_BOOST", "").strip()
if _rev_v:
    PYRAMIDAL_RANVIER_GNABAR_BOOST_FACTOR = float(_rev_v)
del _rev_v

ENABLE_CONTINUOUS_CONDUCTION_2B = False
CC2B_LAYERS_NONE = 2
CC2B_LAYERS_FULL = 12
CC2B_INTERNODE_GNABAR_MAX_PYR = 0.03
CC2B_INTERNODE_GNABAR_MAX_INT = 0.03


def _continuous_conduction_internode_gnabar(myelin_layers, cell_type):
    if not ENABLE_CONTINUOUS_CONDUCTION_2B or myelin_layers is None:
        return 0.0
    L = float(myelin_layers)
    lo = float(CC2B_LAYERS_NONE)
    hi = float(CC2B_LAYERS_FULL)
    if L <= lo or L >= hi or hi <= lo:
        return 0.0
    frac = (L - lo) / (hi - lo)
    gmax = CC2B_INTERNODE_GNABAR_MAX_INT if cell_type == 'interneuron' else CC2B_INTERNODE_GNABAR_MAX_PYR
    return float(gmax) * frac

ENABLE_INTERNODE_OPTIMAL_CAP = True
INTERNODE_OPTIMAL_BASE_COEFF = 80.0
INTERNODE_OPTIMAL_THIN_SCALE = {2: 0.85, 4: 0.90, 6: 0.95}
INTERNODE_OPTIMAL_THICK_SCALE = 1.0


def _optimal_internode_length(axon_diameter, myelin_layers):
    d = axon_diameter if (axon_diameter and axon_diameter > 0) else 1.0
    base_optimal = INTERNODE_OPTIMAL_BASE_COEFF * np.sqrt(d)
    if 0 < myelin_layers < 8:
        scale = INTERNODE_OPTIMAL_THIN_SCALE.get(int(myelin_layers), 0.85)
    else:
        scale = INTERNODE_OPTIMAL_THICK_SCALE
    return base_optimal * scale


def _non_soma_na_scale_for(cell_type):
    return NON_SOMA_NA_SCALE_INTERNEURON if cell_type == 'interneuron' else NON_SOMA_NA_SCALE_PYRAMIDAL


def _effective_pyramidal_ranvier_gnabar(myelin_layers):
    gnabar = float(AXON_NODE_GNABAR_PYRAMIDAL)
    if myelin_layers is not None:
        ml = int(myelin_layers)
        if ml >= int(PYRAMIDAL_RANVIER_GNABAR_BOOST_MIN_LAYERS):
            gnabar *= float(PYRAMIDAL_RANVIER_GNABAR_BOOST_FACTOR)
    return gnabar


def _myelinated_ranvier_node_gnabar_gkbar_gl(cell_type, myelin_layers=None):
    """Myelinated Ranvier node HH (gnabar before NON_SOMA scaling)."""
    if cell_type == 'interneuron':
        return AXON_NODE_GNABAR_INTERNEURON, AXON_NODE_GKBAR, AXON_NODE_GL
    return _effective_pyramidal_ranvier_gnabar(myelin_layers), AXON_NODE_GKBAR, AXON_NODE_GL

ENABLE_PARALLEL_CONTEXT = False
# ======================================================================
# ======================================================================

AUTO_SAVE_PLOTDATA = True

def _serialize_figure_to_plotdata(fig):
    payload = {"axes_count": np.int32(len(fig.axes))}
    for ai, ax in enumerate(fig.axes):
        payload[f"ax_{ai}_title"] = np.array([ax.get_title()])
        payload[f"ax_{ai}_xlabel"] = np.array([ax.get_xlabel()])
        payload[f"ax_{ai}_ylabel"] = np.array([ax.get_ylabel()])
        # lines
        for li, line in enumerate(ax.lines):
            try:
                payload[f"ax_{ai}_line_{li}_x"] = np.asarray(line.get_xdata(), dtype=np.float32)
                payload[f"ax_{ai}_line_{li}_y"] = np.asarray(line.get_ydata(), dtype=np.float32)
                payload[f"ax_{ai}_line_{li}_label"] = np.array([str(line.get_label())])
            except Exception:
                continue
        # images (imshow)
        for ii, im in enumerate(ax.images):
            try:
                payload[f"ax_{ai}_image_{ii}"] = np.asarray(im.get_array(), dtype=np.float32)
            except Exception:
                continue
        # scatter/collections
        for ci, coll in enumerate(ax.collections):
            try:
                offs = coll.get_offsets()
                if offs is not None:
                    payload[f"ax_{ai}_collection_{ci}_offsets"] = np.asarray(offs, dtype=np.float32)
            except Exception:
                continue
    return payload

def _save_plotdata_snapshot_for_figure(fig, fname):
    if not AUTO_SAVE_PLOTDATA:
        return
    try:
        if fname is None:
            return
        fpath = os.fspath(fname)
        root, _ = os.path.splitext(fpath)
        np.savez_compressed(f"{root}_plotdata.npz", **_serialize_figure_to_plotdata(fig))
    except Exception:
        pass

_ORIGINAL_FIG_SAVEFIG = Figure.savefig

def _figure_savefig_with_plotdata(self, fname, *args, **kwargs):
    result = _ORIGINAL_FIG_SAVEFIG(self, fname, *args, **kwargs)
    _save_plotdata_snapshot_for_figure(self, fname)
    return result

Figure.savefig = _figure_savefig_with_plotdata

def _flatten_snapshot_for_rows(prefix, value, rows):
    """Flatten nested parameter dict/list into key-value rows."""
    if isinstance(value, dict):
        for k, v in value.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            _flatten_snapshot_for_rows(key, v, rows)
        return
    if isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            key = f"{prefix}[{i}]"
            _flatten_snapshot_for_rows(key, v, rows)
        return
    rows.append({"parameter": prefix, "value": value})


def _json_safe_snapshot(obj):
    """Deep-copy for JSON: tuple (and other) dict keys -> str; numpy scalars/arrays -> Python types."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if isinstance(k, (str, int, float, bool)) or k is None:
                nk = k
            else:
                nk = str(k)
            out[nk] = _json_safe_snapshot(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_json_safe_snapshot(x) for x in obj]
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def save_initial_parameter_snapshot(save_dir, config=None):
    """Save static initial parameters for reproducibility."""
    try:
        os.makedirs(save_dir, exist_ok=True)
        tracked_keys = [
            "GLOBAL_NUM_REPEATS",
            "ENABLE_TASK_RESUME",
            "ENABLE_TIMESTEP_RESUME",
            "FAIL_FAST_ON_NONE_RESULT",
            "SUPPRESS_NONE_RESULT_WARNING",
            "STRICT_IMEM_MODE",
            "REQUIRE_SEGMENT_WISE_IMEM",
            "REQUIRE_GEOMETRY_SEGMENTS",
            "ENABLE_CVODE_FAST_IMEM_FOR_IMEM_RECORDING",
            "ENABLE_PARALLEL_CONTEXT",
            "ENABLE_MECHANISM1_ECS",
            "NON_SOMA_NA_SCALE_PYRAMIDAL",
            "NON_SOMA_NA_SCALE_INTERNEURON",
            "AXON_NODE_GNABAR_PYRAMIDAL",
            "AXON_NODE_GNABAR_INTERNEURON",
            "AXON_NODE_GKBAR",
            "AXON_NODE_GL",
            "ENABLE_BIOLOGICAL_NOISE",
            "VARIATION_USE_FIXED_SEED",
            "ENABLE_SIGNAL_NOISE",
            "STIM_DUR_PYRAMIDAL",
            "STIM_AMP_PYRAMIDAL",
            "STIM_DUR_INTERNEURON",
            "STIM_AMP_INTERNEURON",
            "STIM_BURST_START_MS",
            "STIM_BURST_COUNT",
            "STIM_BURST_INTERVAL_MS",
            "STIM_FIRST_MS",
            "STIM_PAIR_MS",
            "STIM_TIMES_MS",
            "SIM_TIME_MS",
            "PLOT_TIME_XMIN_MS",
            "PLOT_TIME_XMAX_MS",
            "PSP_DETECT_AMPLITUDE_MV",
            "DEBUG_CONNECTION",
            "MYELIN_LAYERS_CUSTOM",
        ]
        config_snapshot = {}
        if config is not None:
            for attr in [
                "sim_time", "stim_time", "stim_start", "stim_dur", "stim_amp",
                "v_init", "dt", "model_type", "save_lfp", "save_dir",
            ]:
                if hasattr(config, attr):
                    config_snapshot[attr] = copy.deepcopy(getattr(config, attr))
            if hasattr(config, "syn_params"):
                config_snapshot["syn_params"] = copy.deepcopy(getattr(config, "syn_params"))

        snapshot = {
            "section": "Section_3",
            "recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "static_globals": {k: copy.deepcopy(globals().get(k)) for k in tracked_keys if k in globals()},
            "config": config_snapshot,
        }

        safe_snapshot = _json_safe_snapshot(snapshot)

        txt_path = os.path.join(save_dir, "initial_parameters_snapshot.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(safe_snapshot, ensure_ascii=False, indent=2, default=str))

        rows = []
        _flatten_snapshot_for_rows("", safe_snapshot, rows)
        csv_path = os.path.join(save_dir, "initial_parameters_snapshot.csv")
        pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
        logging.info(f"Initial parameter snapshot saved: {txt_path}, {csv_path}")
    except Exception as e:
        logging.warning(f"Failed to save initial parameter snapshot: {e}")

# ===================== Time-step resume helpers (NEURON SaveState) =====================
def _neuron_savestate_save(path):
    """Save NEURON full simulation state to file."""
    try:
        ss = h.SaveState()
        ss.save()
        f = h.File()
        f.wopen(path)
        ss.fwrite(f)
        f.close()
        return True
    except Exception as e:
        logging.warning(f"SaveState save failed: {e}")
        return False


def _neuron_savestate_restore(path):
    """Restore NEURON full simulation state from file."""
    try:
        ss = h.SaveState()
        f = h.File()
        ok = f.ropen(path)
        if ok == 0:
            raise OSError(f"Cannot open SaveState file: {path}")
        ss.fread(f)
        f.close()
        ss.restore()
        return True
    except Exception as e:
        logging.warning(f"SaveState restore failed: {e}")
        return False


def _save_signal_chunk_npz(chunk_path, t_vec, v_pre_vec, v_post_vec, axon_vs, start_idx):
    """Save a segment of recordings (t, v_pre, v_post, axon_vs[*]) into NPZ."""
    try:
        t_arr = np.asarray(t_vec)[start_idx:]
        if len(t_arr) == 0:
            return start_idx, False
        data = {
            "t": t_arr.astype(np.float32, copy=False),
            "v_pre": np.asarray(v_pre_vec)[start_idx:].astype(np.float32, copy=False),
            "v_post": np.asarray(v_post_vec)[start_idx:].astype(np.float32, copy=False),
        }
        if axon_vs:
            for i, v in enumerate(axon_vs):
                try:
                    data[f"axon_{i}"] = np.asarray(v)[start_idx:].astype(np.float32, copy=False)
                except Exception:
                    pass
        np.savez(chunk_path, **data)
        return start_idx + len(t_arr), True
    except Exception as e:
        logging.warning(f"Failed to save signal chunk: {e}")
        return start_idx, False


def _load_signal_chunks_npz(chunk_paths):
    """Load and concatenate chunks; return (t, v_pre, v_post, axon_list)."""
    t_all = []
    vpre_all = []
    vpost_all = []
    axon_all = None  # list of lists of arrays
    last_t = None
    for p in chunk_paths:
        try:
            d = np.load(p, allow_pickle=False)
            t = d["t"]
            vpre = d["v_pre"]
            vpost = d["v_post"]
            # discover axon channels
            ax_keys = sorted([k for k in d.files if k.startswith("axon_")], key=lambda x: int(x.split("_")[1]))
            if axon_all is None:
                axon_all = [[] for _ in ax_keys]
            if last_t is not None and len(t) > 0 and t[0] <= last_t:
                keep = t > last_t
                t = t[keep]
                vpre = vpre[keep]
                vpost = vpost[keep]
                for i, k in enumerate(ax_keys):
                    ax = d[k]
                    ax = ax[keep] if len(ax) == len(keep) else ax
                    axon_all[i].append(ax)
            else:
                for i, k in enumerate(ax_keys):
                    axon_all[i].append(d[k])
            if len(t) == 0:
                continue
            t_all.append(t)
            vpre_all.append(vpre)
            vpost_all.append(vpost)
            last_t = float(t[-1])
        except Exception as e:
            logging.warning(f"Failed to load signal chunk {p}: {e}")
    if not t_all:
        return np.array([]), np.array([]), np.array([]), []
    t_full = np.concatenate(t_all, axis=0)
    vpre_full = np.concatenate(vpre_all, axis=0)
    vpost_full = np.concatenate(vpost_all, axis=0)
    axon_list = []
    if axon_all:
        for parts in axon_all:
            if parts:
                axon_list.append(np.concatenate(parts, axis=0))
            else:
                axon_list.append(np.array([]))
    return t_full, vpre_full, vpost_full, axon_list
# ============================================================================================

# ======================== Biological Noise Control ============================
ENABLE_BIOLOGICAL_NOISE = True
VARIATION_USE_FIXED_SEED = False
# ==============================================================================

# ======================== Signal Noise Control =================================
"""
Signal Noise Control:
---------------
Control whether to add signal noise (measurement noise and physiological background noise) to voltage signals
- ENABLE_SIGNAL_NOISE = True:   Add signal noise to voltage signals (white noise, 1/f noise, oscillations)
- ENABLE_SIGNAL_NOISE = False:  Use clean voltage signals without signal noise
"""
ENABLE_SIGNAL_NOISE = False  # Set to False to disable signal noise (keep only parameter variation)
# ==============================================================================

# ======================== Stimulation Parameters Control ======================
"""
Stimulation Parameters Control:
--------------
Control stimulation parameters for different neuron types
- STIM_DUR_PYRAMIDAL: Stimulation duration (ms) for pyramidal neurons
- STIM_AMP_PYRAMIDAL: Stimulation amplitude (nA) for pyramidal neurons
- STIM_DUR_INTERNEURON: Stimulation duration (ms) for interneuron neurons
- STIM_AMP_INTERNEURON: Stimulation amplitude (nA) for interneuron neurons
- STIM_TIMES_MS: Full presynaptic IClamp delay list (ms)
- STIM_FIRST_MS / STIM_PAIR_MS: Single PSP metrics use first pulse only; window ends before pair
- SIM_TIME_MS: Total NEURON tstop and default plot window length (ms)
"""
STIM_DUR_PYRAMIDAL = 0.3  # Stimulation duration (ms) for pyramidal neurons
STIM_AMP_PYRAMIDAL = 6.0  # Stimulation amplitude (nA) for pyramidal neurons
STIM_DUR_INTERNEURON = 0.3  # Stimulation duration (ms) for interneuron neurons
STIM_AMP_INTERNEURON = 3.0  # Stimulation amplitude (nA) for interneuron neurons
STIM_FIRST_MS = 50.0
STIM_PAIR_MS = [150.0, 152.0]
STIM_BURST_START_MS = 250.0
STIM_BURST_COUNT = 8
STIM_BURST_INTERVAL_MS = 2.0
STIM_TIMES_MS = [STIM_FIRST_MS] + list(STIM_PAIR_MS) + [
    STIM_BURST_START_MS + i * STIM_BURST_INTERVAL_MS for i in range(STIM_BURST_COUNT)
]
SIM_TIME_MS = 500.0
PLOT_TIME_XMIN_MS = 0.0
PLOT_TIME_XMAX_MS = 500.0
PSP_ANALYSIS_YLIM_MV = (-75.0, -62.0)
SOMA_DEND_GNABAR_SCALE = 1.00
# ==============================================================================

# ===================== Connection Type Debug Control ==========================
"""
Connection Type Debug Control:
------------------
Set the connection type to run, for quick debugging of specific connections:
- 'ALL': run all 4 connection types (P-P, P-I, I-P, I-I)
- 'P-P': Run pyramidal -> pyramidal only
- 'P-I': Run pyramidal -> interneuron only
- 'I-P': Run interneuron -> pyramidal only
- 'I-I': Run interneuron -> interneuron only
- Can also be set to run multiple: ['P-P', 'I-I'] or ['I-P', 'I-I']

Examples:
  DEBUG_CONNECTION = 'ALL'      # Run all 4 connection types (P-P, P-I, I-P, I-I).
  DEBUG_CONNECTION = 'I-I'      # Debug I-I connection only
  DEBUG_CONNECTION = ['P-P', 'I-I']  # Debug P-P and I-I connections only
"""
DEBUG_CONNECTION = 'ALL'
# ==============================================================================

_s3_conn_override = os.environ.get('S3_DEBUG_CONNECTION_OVERRIDE', '').strip()
if _s3_conn_override:
    if _s3_conn_override.upper() == 'ALL':
        DEBUG_CONNECTION = 'ALL'
    else:
        DEBUG_CONNECTION = [c.strip() for c in _s3_conn_override.split(',') if c.strip()]

_s3_repeats_override = os.environ.get('S3_ONLY_REPEAT_INDICES_OVERRIDE', '').strip()
if _s3_repeats_override:
    SECTION_ONLY_REPEAT_INDICES = [int(x.strip()) for x in _s3_repeats_override.split(',') if x.strip() != '']

# =================== Myelin Layers Range Control ==============================
"""
Myelin Layer Range Control:
------------------
Customize the myelin layer range to test, to avoid running data that already exists

Usage:
1. Default range (MY- to MY+):
   MYELIN_LAYERS_CUSTOM = None  # Use default (Pyramidal: [2, 4, 6, 8, 10, 12, 14, 16], Interneuron: [2, 4, 6, 8])
   Note: 0-layer (completely unmyelinated) is excluded as it's not the focus of this study (MY- = 2 layers, MY+ = 16/8 layers)

2. Complete scan (include intermediate values):
   MYELIN_LAYERS_CUSTOM = {
       'pyramidal': [2, 4, 6, 8, 10, 12, 14, 16],
       'interneuron': [2, 4, 6, 8]
   }

3. Skip existing data (only run new layers):
   MYELIN_LAYERS_CUSTOM = {
       'pyramidal': [4, 6, 8],  # Skip already completed layers
       'interneuron': [4, 6, 8]  # Skip already completed layers
   }
"""
MYELIN_LAYERS_CUSTOM = {
    #'pyramidal': [10, 16],
    'pyramidal': [2, 4, 6, 8, 10, 12, 14, 16],
    #'interneuron': [6, 8]
    'interneuron': [2, 4, 6, 8]
}

_s3_layers_pyr_override = os.environ.get('S3_MYELIN_LAYERS_PYRAMIDAL_OVERRIDE', '').strip()
if _s3_layers_pyr_override:
    MYELIN_LAYERS_CUSTOM['pyramidal'] = [int(x.strip()) for x in _s3_layers_pyr_override.split(',') if x.strip() != '']
_s3_layers_int_override = os.environ.get('S3_MYELIN_LAYERS_INTERNEURON_OVERRIDE', '').strip()
if _s3_layers_int_override:
    MYELIN_LAYERS_CUSTOM['interneuron'] = [int(x.strip()) for x in _s3_layers_int_override.split(',') if x.strip() != '']

# Electrophysiology-priority sweep:
# True  -> sweep myelin index first, derive structural layers for reporting/structure.
# False -> legacy behavior: sweep layers directly.
USE_EPHYS_PRIORITY_MYELIN_INDEX = False
# Index sampling mode for electrophysiology-priority sweep:
# - "linear": equal spacing in index domain
# - "log_recovery": denser near low index (simulate logarithmic recovery trajectory)
# - "exp_demyelination": denser near high index (simulate exponential demyelination trajectory)
MYELIN_INDEX_SAMPLING_MODE = "exp_demyelination"
MYELIN_INDEX_SAMPLING_POINTS = 8
MYELIN_INDEX_CUSTOM = {
    'pyramidal': [0.125, 1.0],
    'interneuron': [0.0625, 1.0],
}
# Mechanism-faithful axon mode (aligned with Section_5_test):
# True  -> explicit section-level node/internode chain (node=hh, internode=pas+Q-D)
# False -> legacy per-existing-section assignment
ENABLE_SECTIONAL_NODE_INTERNODE_CHAIN = True
# ==============================================================================

# ======================= Global Visualization Settings ========================
"""
Visualization Format Control Description:
------------------
1. SAVE_AS_SVG: Control save format
   - True: Save as SVG vector format (suitable for publication, editing)
   - False: Save as PNG raster format (suitable for quick viewing)

2. Visualization style follows MATLAB standard:
   - Font: Arial, 7pt, bold
   - Axes linewidth: 0.75pt
   - PNG resolution: 600 DPI
   - tick direction: outward
   - All axes borders visible

3. Modify the method:
   - Directly modify the SAVE_AS_SVG variable below
   - Or call save_figure(fig, path, use_svg=True/False) in the code to control separately
"""
# Visualization format control: True=SVG, False=PNG
SAVE_AS_SVG = False  # Set to True to save SVG, False to save PNG

VIS_FONTNAME = 'Arial'
VIS_FONTSIZE = 10  # GraphPad Prism: 10pt for better readability (can be adjusted to 7pt if needed)
AX_LINEWIDTH = 1.0  # Axes linewidth: 1pt

# PNG resolution
PNG_DPI = 600  # PNG resolution: 600 (MATLAB: 600)

# LFP heatmap colorbar normalization settings
# Use percentile method to automatically adapt data distribution, remove outlier effects
LFP_COLORBAR_PERCENTILE_LOW = 2.5   # Low percentile (remove low outlier values)
LFP_COLORBAR_PERCENTILE_HIGH = 97.5  # High percentile (remove high outlier values)
# Hard display cap for LFP plots
LFP_ABS_MAX_UV = 5000.0
# If data range is small, use actual range; if range is large, use percentile range
# This can better utilize the entire range of the colormap, while maintaining comparability between different layer numbers

# Set matplotlib global default parameters
plt.rcParams.update({
    'font.family': VIS_FONTNAME,
    'font.size': VIS_FONTSIZE,
    'font.weight': 'normal',  # Normal weight for most text
    'axes.labelweight': 'bold',  # Axis labels bold
    'axes.titleweight': 'bold',  # Titles bold
    'axes.linewidth': AX_LINEWIDTH,
    'axes.labelsize': VIS_FONTSIZE,
    'axes.titlesize': VIS_FONTSIZE,
    'xtick.labelsize': VIS_FONTSIZE,
    'ytick.labelsize': VIS_FONTSIZE,
    'legend.fontsize': VIS_FONTSIZE,
    'figure.titlesize': VIS_FONTSIZE,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'axes.spines.top': False,  # GraphPad Prism: remove top spine
    'axes.spines.right': False,  # GraphPad Prism: remove right spine
    'axes.spines.left': True,
    'axes.spines.bottom': True,
    'legend.frameon': True,
    'legend.framealpha': 1.0,
    'legend.edgecolor': 'black',
    'savefig.dpi': PNG_DPI,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})
# ==============================================================================

# ======================= Visualization Helper Functions =======================
def style_axes(ax, linewidth=None):
    """
    Uniform axis appearance (GraphPad Prism style)
    
    Parameters:
    ax: matplotlib axes object
    linewidth: Axes linewidth, default using global setting
    """
    if linewidth is None:
        linewidth = AX_LINEWIDTH
    
    ax.tick_params(direction='out', width=linewidth, length=4)  # Slightly longer ticks (Prism style)
    
    # GraphPad Prism: remove top and right spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(linewidth)
    ax.spines['bottom'].set_linewidth(linewidth)
    
    ax.set_axisbelow(True)  # Grid lines behind data (Prism style)
    
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily('Arial')
        label.set_fontweight('normal')  # Tick labels not bold in Prism
    ax.xaxis.label.set_fontfamily('Arial')
    ax.xaxis.label.set_fontweight('bold')  # Axis labels bold
    ax.yaxis.label.set_fontfamily('Arial')
    ax.yaxis.label.set_fontweight('bold')  # Axis labels bold
    if ax.get_title():
        ax.title.set_fontfamily('Arial')
        ax.title.set_fontweight('bold')  # Titles bold

def apply_prism_style(ax):
    """
    Apply GraphPad Prism style to axes
    Uniformly remove top and right borders, set grid line style, etc.
    """
    # Remove top and right spines (GraphPad Prism style)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    # Apply style_axes for consistent formatting
    style_axes(ax)

def save_figure(fig, base_path_no_ext, use_svg=None, dpi=None):
    """
    Uniform save figure function (corresponding to MATLAB's saveBoth function)
    Save SVG or PNG format according to global settings
    
    Parameters:
    fig: matplotlib figure object
    base_path_no_ext: Save path (without extension)
    use_svg: Whether to save as SVG, None uses global setting SAVE_AS_SVG
    dpi: PNG resolution, None uses global setting PNG_DPI
    
    Returns:
    Saved file path
    """
    if use_svg is None:
        use_svg = SAVE_AS_SVG
    if dpi is None:
        dpi = PNG_DPI
    
    if use_svg:
        save_path = f"{base_path_no_ext}.svg"
        try:
            fig.savefig(save_path, format='svg', bbox_inches='tight', 
                       pad_inches=0.1, backend='svg')
            logging.info(f"Figure saved as SVG: {save_path}")
        except Exception as e:
            logging.error(f"Failed to save SVG: {e}")
            # Downgrade to save as PNG
            save_path = f"{base_path_no_ext}.png"
            fig.savefig(save_path, dpi=dpi, bbox_inches='tight', 
                       pad_inches=0.1, facecolor='white', edgecolor='none')
            logging.info(f"Downgraded to save as PNG: {save_path}")
    else:
        save_path = f"{base_path_no_ext}.png"
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight', 
                   pad_inches=0.1, facecolor='white', edgecolor='none')
        logging.info(f"Figure saved as PNG: {save_path}")
    
    return save_path

def create_figure_with_style(figsize=None, name=''):
    """
    Create figure with uniform style (corresponding to MATLAB's newSquareAxes function)
    
    Parameters:
    figsize: Figure size (width, height), in inches
    name: Figure name
    
    Returns:
    fig, ax: matplotlib figure and axes objects
    """
    if figsize is None:
        figsize = (8, 6)
    
    fig = plt.figure(figsize=figsize, facecolor='white')
    if name:
        fig.canvas.manager.set_window_title(name)
    
    ax = fig.add_subplot(111)
    style_axes(ax)
    
    return fig, ax
# ==============================================================================

# GraphPad Prism color scheme (soft, professional colors)
PRISM_COLORS = {
    'blue': '#4472C4',      # GraphPad Prism default blue (soft, professional)
    'red': '#E74C3C',      # GraphPad Prism default red
    'green': '#2E7D32',    # GraphPad Prism default green
    'orange': '#F39C12',   # GraphPad Prism default orange
    'purple': '#9C27B0',   # GraphPad Prism default purple
    'grey': '#757575',     # GraphPad Prism default grey
    'lightblue': '#90CAF9', # Light blue for secondary data
    'lightgreen': '#81C784', # Light green for secondary data
    'lightred': '#EF5350',  # Light red
    'lightorange': '#FFB74D' # Light orange
}

# Keep NATURE_COLORS for backward compatibility, but use PRISM_COLORS
NATURE_COLORS = PRISM_COLORS

UNIFIED_CELL_COLORS = {
    "pyramidal": "#FFA07A",  # 255,160,122
    "interneuron": "#FFFFE0",  # 255,255,224
    "astrocyte": "#8A7197",  # 138,113,151
    "oligodendrocyte": "#B0C4DE",  # 176,196,222
    "microglia": "#FF8C8C",  # 255,140,140
}

# GraphPad Prism style settings
PRISM_STYLE = {
    # Font settings (GraphPad Prism: Arial, 10pt for readability, bold titles/labels)
    'main_title': {'size': 10, 'weight': 'bold', 'family': 'Arial'},
    'subtitle': {'size': 10, 'weight': 'bold', 'family': 'Arial'},
    'axis_label': {'size': 10, 'weight': 'bold', 'family': 'Arial'},
    'tick_label': {'size': 9, 'weight': 'normal', 'family': 'Arial'},  # Tick labels not bold in Prism
    'legend': {'prop': {'family': 'Arial', 'weight': 'normal', 'size': 9}, 'frameon': True, 'edgecolor': 'black', 'framealpha': 0.9, 'facecolor': 'white'},
    'annotation': {'size': 9, 'weight': 'normal', 'family': 'Arial'},

    # Line settings (GraphPad Prism: thicker data lines, thinner grid lines)
    'major_line': {'linewidth': 1.5, 'solid_capstyle': 'round'},  # Data lines: 1.5pt (thicker)
    'minor_line': {'linewidth': 1.0, 'alpha': 0.8},  # Secondary lines
    'error_line': {'linewidth': 0.8, 'alpha': 0.5},  # Error bars
    'grid_line': {'linewidth': 0.5, 'alpha': 0.15, 'linestyle': '--'},  # Very light grid lines (Prism style)
    'axes_linewidth': 1.0,  # Axes: 1pt (slightly thicker)

    # Color settings (using PRISM_COLORS)
    'primary': PRISM_COLORS['blue'],
    'secondary': PRISM_COLORS['red'],
    
    # Publication settings
    'dpi': 600,  # High-resolution for publication
}

# Keep NATURE_STYLE for backward compatibility, but use PRISM_STYLE
NATURE_STYLE = PRISM_STYLE

def layers_to_quandt_davis_myelin_index(num_layers, cell_type='pyramidal'):
    """Discrete one-to-one mapping between structural layers and myelin index."""
    idx_min = 0.0625 if cell_type == 'interneuron' else 0.125
    idx_max = 1.0
    if cell_type == 'interneuron':
        L_min, L_max = 2, 8
    else:
        L_min, L_max = 2, 16
    try:
        L = int(round(float(num_layers)))
    except Exception:
        L = L_min
    L = int(np.clip(L, L_min, L_max))
    if L_max <= L_min:
        return float(idx_min)
    step = (idx_max - idx_min) / float(L_max - L_min)
    _iota = float(idx_min + (L - L_min) * step)
    _p = _rev_flags.qd_iota_exponent()      # Revision (NIMG_REV_QD_IOTA_EXPONENT, default 1 = unchanged)
    return _iota if _p == 1.0 else float(_iota ** _p)

def quandt_davis_myelin_index_to_layers(myelin_index, cell_type='pyramidal'):
    """Inverse mapping: myelin index -> nearest valid structural layers."""
    idx_min = 0.0625 if cell_type == 'interneuron' else 0.125
    idx_max = 1.0
    if cell_type == 'interneuron':
        L_min, L_max = 2, 8
    else:
        L_min, L_max = 2, 16
    idx = float(np.clip(float(myelin_index), idx_min, idx_max))
    if idx_max <= idx_min:
        return int(L_min)
    ratio = (idx - idx_min) / float(idx_max - idx_min)
    layers = int(round(L_min + ratio * (L_max - L_min)))
    return int(np.clip(layers, L_min, L_max))

def build_myelin_index_series(idx_min=0.125, idx_max=1.0, num_points=8, mode="linear"):
    """Build monotonic index samples with selectable linear/log/exp trajectory."""
    n = max(2, int(num_points))
    i0 = float(idx_min)
    i1 = float(idx_max)
    if i1 <= i0:
        return [i0, i0]

    x = np.linspace(0.0, 1.0, n)
    mode_norm = str(mode or "linear").strip().lower()
    if mode_norm == "log_recovery":
        # Dense near low-index region: fast early gain then saturate.
        k = 9.0
        y = np.log1p(k * x) / np.log1p(k)
    elif mode_norm == "exp_demyelination":
        # Dense near high-index region when traversing low->high.
        k = 4.0
        y = (np.exp(k * x) - 1.0) / (np.exp(k) - 1.0)
    else:
        y = x

    values = (i0 + (i1 - i0) * y).astype(float)
    values[0] = i0
    values[-1] = i1
    return [float(v) for v in values]

class MyelinParameters:
    """Myelin parameter class, used to manage all myelin-related parameters"""
    def __init__(self, layers=None, thickness=None, integrity=None, cell_type='pyramidal', morph_file=None, myelin_index_override=None):
        if morph_file is not None:
            filename = os.path.basename(morph_file)
            # Filename starts with 'c' is pyramidal, non-'c' is interneuron
            if filename.startswith('c'):
                cell_type = 'pyramidal'
            else:
                cell_type = 'interneuron'
        self.cell_type = cell_type
        # print(f"[DEBUG] MyelinParameters.__init__: morph_file={morph_file}, cell_type={cell_type}, layers={layers}, thickness={thickness}, integrity={integrity}")
        """Initialize myelin parameters

        Parameters:
        layers (int): Number of myelin layers
        thickness (float): Myelin thickness (μm)
        integrity (float): Myelin integrity (0-1)
        cell_type (str): Cell type ('pyramidal' or 'interneuron')
        morph_file (str): Morphology file path, used to extract axon diameter
        """
        # Basic parameters
        self.g_ratio = 0.7  # Default g-ratio

        # Extract axon diameter from morphology file
        self.diameter = self.extract_axon_diameter_from_morph(morph_file) if morph_file else 1.0

        # Calculate internode length based on axon diameter and cell type
        # Use different internode length coefficients based on cell type
        if self.cell_type == 'interneuron':
            internode_coefficient = 30.0  # Interneuron: shorter internode length (local connection, low myelination)
        else:  # pyramidal
            internode_coefficient = 80.0  # Pyramidal: coefficient (was 100)
        
        self.internodal_length = internode_coefficient * self.diameter

        # Standard thickness per myelin layer (μm)
        self.layer_thickness = 0.015  # ~15nm per layer (unified with Section_1)
        self.myelin_index_override = myelin_index_override

        # If layers are provided, calculate corresponding thickness
        self.layers = layers if layers is not None else 0

        # If thickness is provided, calculate corresponding layers
        if thickness is not None:
            self.thickness = thickness
            self.layers = self.calculate_layers_from_thickness(thickness)
        else:
            self.thickness = self.calculate_thickness_from_layers(self.layers)

        # Default parameters
        self.integrity = 1.0 if integrity is None else integrity
        self.resistivity = 100.0 * (2.0 - self.integrity)  # Ωcm, increases with damage
        self.capacitance = 1.0 * self.integrity  # μF/cm², decreases with damage

        # Ion channel models
        self.channel_models = {
            'delta_a': 0.5  # Axon surface area coefficient
        }
        
    def extract_axon_diameter_from_morph(self, morph_file):
        """Extract axon diameter from morphology file

        Parameters:
        morph_file (str): SWC file path

        Returns:
        float: Axon diameter (μm), if not extracted, return default value 1.0
        """
        try:
            if not morph_file or not os.path.exists(morph_file):
                logging.warning(f"Morphology file does not exist: {morph_file}, using default axon diameter 1.0μm")
                return 1.0

            axon_radii = []

            with open(morph_file, 'r') as f:
                for line in f:
                    if line.startswith('#') or not line.strip():
                        continue
                    data = line.strip().split()
                    if len(data) == 7:
                        point_type = int(data[1])
                        radius = float(data[5])

                        # In SWC format, type=2 represents axon
                        if point_type == 2:
                            axon_radii.append(radius)

            if axon_radii:
                # Calculate average axon diameter (radius*2)
                avg_diameter = np.mean(axon_radii) * 2.0
                # logging.info(f"Axon diameter extracted from morphology file {morph_file}: {avg_diameter:.3f}μm")
                return avg_diameter
            else:
                logging.warning(f"No axon data found in morphology file {morph_file}, using default diameter 1.0μm")
                return 1.0

        except Exception as e:
            logging.error(f"Error extracting axon diameter: {str(e)}, using default diameter 1.0μm")
            return 1.0

    def calculate_thickness_from_layers(self, n_layers):
        """Calculate myelin thickness based on number of layers

        Parameters:
        n_layers (int): Number of myelin layers

        Returns:
        float: Myelin thickness in μm
        """
        return n_layers * self.layer_thickness

    def calculate_layers_from_thickness(self, thickness):
        """Calculate number of myelin layers based on thickness

        Parameters:
        thickness (float): Myelin thickness in μm

        Returns:
        int: Number of myelin layers
        """
        return max(0, round(thickness / self.layer_thickness))

    def get_geometric_factors(self):
        """Calculate geometric factors for the axon with myelin

        Returns:
        dict: Dictionary of geometric factors
        """
        # Basic axon parameters
        axon_radius = self.diameter / 2.0

        # Myelin parameters - handle special case where layers = 0
        if self.layers <= 0 or self.thickness <= 0:
            total_radius = axon_radius  # Total radius without myelin
            total_diameter = self.diameter  # Total diameter without myelin
            self.g_ratio = 1.0  # g-ratio is 1 without myelin
            cross_section_area = np.pi * axon_radius ** 2  # Cross-section area without myelin
            surface_area_ratio = 1.0  # Surface area ratio without myelin
        else:
            total_radius = axon_radius + self.thickness
            total_diameter = 2.0 * total_radius
            cross_section_area = np.pi * total_radius ** 2  # Calculate total cross-section area
            surface_area_ratio = total_radius / axon_radius  # Calculate surface area ratio
            # Calculate g-ratio (axon diameter / total diameter)
            if total_radius > 0:
                self.g_ratio = axon_radius / total_radius
            else:
                self.g_ratio = 1.0

        return {
            'axon_radius': axon_radius,
            'myelin_thickness': self.thickness,
            'total_radius': total_radius,
            'total_diameter': total_diameter,
            'g_ratio': self.g_ratio,
            'cross_section_area': cross_section_area,
            'surface_area_ratio': surface_area_ratio,
        }

    def get_all_parameters(self):
        """Get all parameters as a dictionary

        Returns:
        dict: All myelin parameters
        """
        # Basic parameters
        params = {
            'layers': self.layers,
            'thickness': self.thickness,
            'myelin_thickness': self.thickness,  # Add myelin_thickness field
            'integrity': self.integrity,
            'g_ratio': self.g_ratio,
            'resistivity': self.resistivity,
            'capacitance': self.capacitance,
            'layer_thickness': self.layer_thickness
        }

        # Add geometric factors
        params.update(self.get_geometric_factors())

        # Standard Quandt-Davis model calculation of electrophysiological parameters
        if self.layers <= 0:
            # Parameters without myelin
            params['Ra'] = 100.0  # Basic axon resistance
            params['cm'] = 1.0  # Standard membrane capacitance
            params['g_node'] = 0.48  # Same as myelination_params['g_na_node'] - Same as old file
            params['g_myelin'] = 0.0001  # Basic ion conductance
            params['cm_myelin'] = 1.0  # Standard membrane capacitance
            params['g_k_node'] = 0.1  # Same as myelination_params['g_k_node'] - Same as old file
            params['g_leak_node'] = 0.0001  # Same as myelination_params['g_leak_node']
            params['periaxonal_resistance'] = 100.0  # Basic axonal periaxonal resistance
            params['internode_length'] = self.internodal_length  # Internode length
            params['node_length'] = 1.0  # Node length
        else:
            # Basic parameters with myelin (no Q-D calculation, only provide basic parameters)
            Ra_base = 100.0
            # 🔄 Use physical formula based on diameter instead of simple layer number formula
            axon_diameter = self.diameter  # Use axon diameter extracted from morphology file
            effective_diameter = axon_diameter + 2 * self.thickness

            if axon_diameter > 0:
                diameter_factor = effective_diameter / axon_diameter
                # A_total = A_core * (diameter_factor^2)
                # Ra_new = Ra_base * (A_total / A_core) = Ra_base * diameter_factor^2
                Ra = Ra_base * (diameter_factor ** 2)
            else:
                Ra = Ra_base

            # Basic parameters (Q-D calculation will be performed in apply_myelin_to_cell)
            params['Ra'] = Ra
            params['cm'] = 1.0  # Placeholder, actual value calculated in apply_myelin_to_cell
            params['g_node'] = 0.48  # Same as myelination_params['g_na_node'] - Same as old file
            params['g_myelin'] = 0.0001  # Placeholder, actual value calculated in apply_myelin_to_cell
            params['cm_myelin'] = 1.0  # Placeholder, actual value calculated in apply_myelin_to_cell
            params['g_k_node'] = 0.1  # Same as old file potassium channel density
            params['g_leak_node'] = 0.0001
            params['periaxonal_resistance'] = Ra
            
            # 🔄 CRITICAL FIX: Scale internode length with total fiber diameter for reporting
            reported_internode_length = self.internodal_length
            if self.layers > 0 and self.thickness > 0 and self.diameter > 0:
                 total_diameter = self.diameter + 2 * self.thickness
                 diameter_ratio = total_diameter / self.diameter
                 reported_internode_length = self.internodal_length * diameter_ratio
            
            params['internode_length'] = reported_internode_length
            params['node_length'] = 1.0

        return params

    def __str__(self):
        """String representation of myelin parameters

        Returns:
        str: Description of myelin parameters
        """
        return (f"Myelin Parameters:\n"
                f"  - Layers: {self.layers}\n"
                f"  - Thickness: {self.thickness:.3f} μm\n"
                f"  - Integrity: {self.integrity:.2f}\n"
                f"  - G-ratio: {self.g_ratio:.2f}\n"
                )

    _myelin_index_printed = False  # Class variable, control only print once
    def calculate_static_myelin_index(self, cell_type='pyramidal'):
        if not MyelinParameters._myelin_index_printed:
            # print(f"[DEBUG] calculate_static_myelin_index: cell_type={cell_type}")
            MyelinParameters._myelin_index_printed = True
        """Layer-index one-to-one mapping (aligned with Section_5_test)."""
        if self.myelin_index_override is not None:
            return float(np.clip(float(self.myelin_index_override), 0.1, 1.0))
        return layers_to_quandt_davis_myelin_index(self.layers, cell_type)

class SimConfig:
    def __init__(self, model_type='detailed', save_dir='results'):
        """Initialize simulation configuration with default parameters

        Parameters:
        model_type (str): Type of model ('detailed' only, ball_stick removed)
        save_dir (str): Directory to save results
        """
        # Section_3 package root (stable after move to s3/l2_pipeline/monolith_body.py)
        script_dir = _ROOT_S3

        # Model type
        self.model_type = model_type

        # Global simulation parameters
        self.sim_time = SIM_TIME_MS  # Total simulation time (ms)
        self.stim_time = STIM_FIRST_MS  # First stimulation (ms); PSP metrics anchor
        self.stim_start = STIM_FIRST_MS
        self.stim_dur = 0.3  # Stimulation duration (ms), reduced by 20% from 2.0ms
        self.stim_amp = STIM_AMP_PYRAMIDAL
        self.v_init = -70  # Initial membrane potential (mV) - should reach steady state at -70 mV
        self.dt = 0.025  # Time step (ms) - unified with Section_5/6
        
        # Set simulation temperature (CRITICAL for physiological conduction velocity)
        # Comment historically noted 34°C for rat hippocampus; production uses 37.0.
        # Local AP-width probe may override via LOCAL_CELSIUS_OVERRIDE.
        if LOCAL_CELSIUS_OVERRIDE is not None:
            h.celsius = float(LOCAL_CELSIUS_OVERRIDE)
        else:
            h.celsius = 37.0
        # Revision (NIMG_REV_HH_CELSIUS): celsius only sets the hh rate factor; 15 calibrates the somatic action potential
        # to 0.63 ms half-width (run/test_s6_ap_width.py).  Unset = 37 as published.
        h.celsius = _rev_flags.hh_celsius(h.celsius)

        self.save_signals = True

        # Debug mode
        self.debug = False

        # Save path
        self.save_dir = os.path.join(script_dir, save_dir)

        # Morphology directory - use Section_3 directory as base for relative paths
        self.morph_dir = 'Section_3'  # Use Section_3 as base directory for morphology file paths

        # Synaptic parameters (globally fixed, independent of conditions)
        self.syn_params = {
            'global_params': {
                'pyramidal': {
                    'e_rev': 0,  # mV
                    'tau1': 5.0,  # ms
                    'tau2': 12.5
                },
                'interneuron': {
                    'e_rev': -80,  # mV
                    'tau1': 5.0,  # ms
                    'tau2': 35.0
                }
            },
            'connection_weights': {
                ('pyramidal', 'pyramidal'): SYN_WEIGHT_PYR_PYR,
                ('pyramidal', 'interneuron'): 0.002,  # Maintain original P2I weight
                ('interneuron', 'interneuron'): 0.2,  # I-I weight x2
                ('interneuron', 'pyramidal'): 0.2  # I-P weight x2
            }
        }

        # Load morphology files using the new function
        self.morphology_data = load_morphology_files()

        # Add model pair configuration - use full paths from morphology_data
        self.model_pairs = []
        if self.morphology_data.get('pyramidal') and self.morphology_data.get('interneuron'):
            # Use first available files for each type
            pyr_files = self.morphology_data['pyramidal']
            int_files = self.morphology_data['interneuron']
            
            self.model_pairs = [
                {
                    'pre': pyr_files[0] if len(pyr_files) > 0 else 'c10261.CNG.swc',
                    'post': pyr_files[1] if len(pyr_files) > 1 else pyr_files[0],
                    'name': 'pyr_pyr',
                    'description': 'pyramidal-pyramidal connection'
                },
                {
                    'pre': int_files[1] if len(int_files) > 1 else int_files[0] if len(int_files) > 0 else 'DL43j_LK.CNG.swc',
                    'post': int_files[0] if len(int_files) > 0 else 'TF35-Axo-axonic-cell.CNG.swc',
                    'name': 'int_int',
                    'description': 'interneuron-interneuron connection'
                },
                {
                    'pre': pyr_files[0] if len(pyr_files) > 0 else 'c10261.CNG.swc',
                    'post': int_files[0] if len(int_files) > 0 else 'TF35-Axo-axonic-cell.CNG.swc',
                    'name': 'pyr_int',
                    'description': 'pyramidal-interneuron connection'
                },
                {
                    'pre': int_files[1] if len(int_files) > 1 else int_files[0] if len(int_files) > 0 else 'DL43j_LK.CNG.swc',
                    'post': pyr_files[0] if len(pyr_files) > 0 else 'c11471.CNG.swc',
                    'name': 'int_pyr',
                    'description': 'interneuron-pyramidal connection'
                }
            ]

        # Modify myelin parameters to dynamic calculation function
        # Get default pyramidal morphology file to extract axon diameter
        default_pyramidal_morph = self.get_default_morphology('pyramidal')
        # default_pyramidal_morph may already be a relative path like
        # "Section_3/neuron_morphologies/pyramidal_neuron/xxx.swc" (from morphology_data).
        # Avoid double-joining which would create a non-existent duplicated path.
        if isinstance(default_pyramidal_morph, str) and (
            os.path.isabs(default_pyramidal_morph) or os.path.exists(default_pyramidal_morph)
            or default_pyramidal_morph.startswith('Section_3')
        ):
            morph_file_path = default_pyramidal_morph
        else:
            morph_file_path = os.path.join('Section_3', 'neuron_morphologies', 'pyramidal_neuron', default_pyramidal_morph)

        # Extract axon diameter from morphology file
        temp_myelin_params = MyelinParameters(morph_file=morph_file_path, cell_type='pyramidal')
        axon_diameter = temp_myelin_params.diameter

        self.myelination_params = {
            'myelin_layers': 20,  # Default normal myelin layer number
            'node_length': 1.0,  # μm
            'internode_length': None,  # Will be calculated dynamically based on axon diameter
            'axon_diameter': axon_diameter,  # Extracted from morphology file
            'g_leak_node': 0.0003,  # S/cm²
            'g_na_node': 2.0,  # S/cm², Increase sodium channel density to enhance Ranvier node excitability
            'g_k_node': 0.3,  # S/cm², Increase potassium channel density to balance sodium channel
        }

        # Calculate internode length based on axon diameter (L = 100 * axon diameter)
        self.myelination_params['internode_length'] = self.calculate_internode_length(self.myelination_params['axon_diameter'])
        # Modify ion channel parameters of pre-synaptic neurons
        self.ion_channel_params = {
            'pyramidal': {
                'gnabar_hh': 1.2,
                'gkbar_hh': 0.35,
                'gl_hh': 0.001,  # Leak conductance
                'el_hh': -60  # Resting potential
            },
            'interneuron': {
                'gnabar_hh': 0.75,  # Significantly increase interneuron somatic sodium channel density
                'gkbar_hh': 0.3,   # Decrease interneuron somatic potassium channel density
                'gl_hh': 0.001,  # Decrease leak conductance
                'el_hh': -60       # Increase resting potential (easier to excite)
            }
        }

    def calculate_internode_length(self, axon_diameter, cell_type='pyramidal'):
        """Calculate internode length based on axon diameter and cell type

        Parameters:
        axon_diameter (float): Axon diameter in μm
        cell_type (str): Cell type ('pyramidal' or 'interneuron')

        Returns:
        float: Internode length in μm
        """
        # Use different internode length coefficients based on cell type
        if cell_type == 'interneuron':
            internode_coefficient = 30.0  # Interneuron: shorter internode length (local connection, low myelination)
        else:  # pyramidal
            internode_coefficient = 80.0  # Pyramidal: coefficient (was 100)
        
        return internode_coefficient * axon_diameter

    def get_default_morphology(self, cell_type):
        """Get default morphology file for cell type - use full paths from morphology_data"""
        if hasattr(self, 'morphology_data') and self.morphology_data:
            if cell_type == 'pyramidal' and self.morphology_data.get('pyramidal'):
                return self.morphology_data['pyramidal'][0]
            elif cell_type == 'interneuron' and self.morphology_data.get('interneuron'):
                return self.morphology_data['interneuron'][0]
        
        # Fallback to original filenames
        if cell_type == 'pyramidal':
            return 'c10261.CNG.swc'
        elif cell_type == 'interneuron':
            return 'TF35-Axo-axonic-cell.CNG.swc'
        else:
            return 'c10261.CNG.swc'  # Default to pyramidal

    def update_myelination(self, myelin_layers, morph_file=None, pre_type=None, post_type=None):
        """Update myelination parameters based on layer count
        (Simplified version: only update layer count, Q-D calculation performed in apply_myelin_to_cell)
        """
        # Change the myelin parameters based on number of layers
        self.myelination_params['myelin_layers'] = myelin_layers

        # Extract axon diameter from morphology file, if not provided use existing
        if morph_file:
            tmp_params = MyelinParameters(morph_file=morph_file, integrity=1.0)
            d_axon = tmp_params.diameter
            thickness = tmp_params.thickness
            # Determine cell type based on pre_type
            cell_type = pre_type if pre_type else 'pyramidal'
            # Update into config
            self.myelination_params['axon_diameter'] = d_axon
            self.myelination_params['internode_length'] = self.calculate_internode_length(d_axon, cell_type)
            self.myelination_params['thickness'] = thickness


    def normalize_conduction_velocity(self, velocity, axon_length):
        """Normalize conduction velocity considering axon length effects"""
        # Normalize conduction velocity using standard axon length (e.g. 500μm)
        standard_length = 500.0
        return velocity * (standard_length / axon_length)


def _resolve_morphology_file(filename, subfolder):
    if not filename:
        return None
    candidates = [
        os.path.join(_ROOT_S3, 'neuron_morphologies', subfolder, filename),
        os.path.join(_ROOT_S3, filename),
    ]
    for p in candidates:
        try:
            if p and os.path.isfile(p):
                return os.path.normpath(os.path.abspath(p))
        except (OSError, TypeError, ValueError):
            continue
    return None


def load_morphology_files():
    """Load multiple morphology files and create morphology library - adapted from Section_6"""
    morphology_data = {
        'pyramidal': [],    # Pyramidal cell morphology library
        'interneuron': [],  # Interneuron morphology library
    }

    try:
        pyramidal_files = ['c10261.CNG.swc', 'c11471.CNG.swc', 'c20465.CNG.swc']
        for file in pyramidal_files:
            try:
                resolved = _resolve_morphology_file(file, 'pyramidal_neuron')
                if resolved:
                    morphology_data['pyramidal'].append(resolved)
                    print(f"Successfully loaded pyramidal morphology: {resolved}")
            except Exception as e:
                print(f"Error loading pyramidal morphology {file}: {e}")
                
        # Interneuron morphology (choose 1 of 2) - same as Section_6
        interneuron_files = ['TF35-Axo-axonic-cell.CNG.swc', 'DL43j_LK.CNG.swc']
        for file in interneuron_files:
            try:
                resolved = _resolve_morphology_file(file, 'interneuron')
                if resolved:
                    morphology_data['interneuron'].append(resolved)
                    print(f"Successfully loaded interneuron morphology: {resolved}")
            except Exception as e:
                print(f"Error loading interneuron morphology {file}: {e}")
                
        # Verify that at least one morphology file is loaded for each cell type
        for cell_type, morphologies in morphology_data.items():
            if not morphologies:
                print(f"Warning: No morphology files loaded for {cell_type}!")
            else:
                print(f"Loaded {len(morphologies)} morphology files for {cell_type}")
                
    except Exception as e:
        print(f"Error loading morphology files: {e}")
        return {}
        
    return morphology_data

def find_morphology_file(filename):
    for sub in ('pyramidal_neuron', 'interneuron'):
        resolved = _resolve_morphology_file(filename, sub)
        if resolved:
            print(f"Found morphology file: {resolved}")
            return resolved

    print(f"Warning: Morphology file {filename} not found")
    return None

def safe_mechanism_switch(section, target_mechanism):
    """Safely switch the ion channel mechanism of section, avoid NEURON's tree_changed error
    
    Parameters:
        section: NEURON section object
        target_mechanism: Target mechanism name ('hh' or 'pas')
    """
    try:
        section.push()
        
        # Check current mechanism
        has_hh = _hh_has(section)
        has_pas = hasattr(section(0.5), 'pas')
        
        if target_mechanism == 'hh':
            if not hasattr(section(0.5), _hh_mech_name()):
                if has_pas:
                    section.uninsert('pas')
                _hh_insert(section)
                # print(f"[SAFE_SWITCH] Switch to HH mechanism: {section.name}")
            else:
                # print(f"[SAFE_SWITCH] Already has HH mechanism: {section.name}")
                if LOCAL_USE_HH_SLOWK:
                    try:
                        h.ntau_scale_hh_slowk = float(LOCAL_NTAU_SCALE)
                    except Exception:
                        pass
                
        elif target_mechanism == 'pas':
            if not has_pas:
                if has_hh:
                    _hh_uninsert(section)
                section.insert('pas')
                # print(f"[SAFE_SWITCH] Switch to PAS mechanism: {section.name}")
            else:
                # print(f"[SAFE_SWITCH] Already has PAS mechanism: {section.name}")
                pass
        
        h.pop_section()
        return True
        
    except Exception as e:
        # print(f"[SAFE_SWITCH] Mechanism switch failed: {section.name}, error: {e}")
        h.pop_section()
        return False

def apply_myelin_to_cell(cell, myelin_params, config, params_override=None, pre_type=None, post_type=None):
    """Apply myelin parameters to neuron

    Parameters:
        cell: Neuron object
        myelin_params: Myelin parameter object
        config: Configuration object
        params_override: Optional parameter override dictionary, used to add variability
        pre_type: Presynaptic neuron type ('pyramidal' or 'interneuron')
        post_type: Postsynaptic neuron type ('pyramidal' or 'interneuron')
    """
    try:
        # Add safety mechanism: pause NEURON's automatic update before modifying neuron structure
        print(f"      [apply_myelin_to_cell] 开始，finitialize...", flush=True)
        h.finitialize()  # Ensure NEURON is in stable state
        print(f"      [apply_myelin_to_cell] finitialize 完成", flush=True)
        # Check if it is an I-P connection (determined by cell's morph_file)
        is_i_p_connection = False
        if hasattr(cell, 'morph_file'):
            morph_file = cell.morph_file
            if 'BC' in morph_file:  # BC file represents interneuron
                is_i_p_connection = True

        if hasattr(cell, 'axon') and isinstance(cell.axon, list) and len(cell.axon) > 0:
            axon_sections = cell.axon
        elif hasattr(cell, 'axons') and isinstance(cell.axons, list) and len(cell.axons) > 0:
            axon_sections = cell.axons
        else:
            logging.warning("No usable axon segments found, cannot apply myelin parameters")
            logging.warning("This is the fundamental reason why myelin cannot affect PSP!")
            return

        # Infer neuron type (based on morphology file name or other features)
        cell_type = 'pyramidal'  # Default type
        if hasattr(cell, 'morph_file'):
            morph_file = cell.morph_file
        elif hasattr(cell, 'name'):
            morph_file = cell.name
        else:
            morph_file = ''

        # Infer neuron type based on morphology file name
        # Filename starts with 'c' is pyramidal, non-'c' is interneuron
        filename = os.path.basename(morph_file)
        if filename.startswith('c'):
            cell_type = 'pyramidal'
        else:
            cell_type = 'interneuron'

        # Directly use the incoming myelin_params, avoid duplicate creation
        axon_diameter = myelin_params.diameter
        _rev_ax = _rev_flags.pair_axon_scale()       # Revision (NIMG_REV_PAIR_AXON_SCALE, default 1.0 = unchanged): calibre axis of the OAT sweep
        if _rev_ax != 1.0:
            axon_diameter = axon_diameter * _rev_ax
        internode_length = myelin_params.internodal_length
        myelin_layers = myelin_params.layers
        
        # 🔄 CRITICAL FIX for 0-layer axons: Unmyelinated axons have NO internodes
        # For unmyelinated axons, segment length is purely for NEURON numerical discretization
        # There is NO biological "internode length" for unmyelinated axons (continuous conduction)
        # Segment length choice is a trade-off:
        #   - Shorter segments: better numerical accuracy but slower computation
        #   - Longer segments: faster computation but may lose accuracy and reduce conduction velocity
        # To make 0-layer slower than 2-layer, we use LONGER segment length (fewer segments) + lower conductance
        if myelin_layers == 0:
            # Unmyelinated axons: segment length has NO biological meaning
            # These values are chosen to:
            #   1. Ensure numerical stability (segment length < space constant λ)
            #   2. Reduce conduction velocity (longer segments = more signal decay between segments)
            #   3. Match the computational approach used for myelinated axons (for code consistency)
            # 
            # Note: For unmyelinated axons, space constant λ ≈ sqrt(Rm/(Ra+Ri)) ≈ 100-200 μm
            # Segment length should be < λ/5 to λ/10 for accuracy, but we use longer values to reduce velocity
            if cell_type == 'interneuron':
                # Interneuron: 30×diameter is NOT a biological parameter
                # It's a numerical discretization parameter chosen to reduce conduction velocity
                # Typical diameter ~0.5-1.0 μm → segment length ~15-30 μm
                segment_length = 30.0 * axon_diameter if axon_diameter > 0 else 30.0
            else:  # pyramidal
                # Pyramidal: 80×diameter is NOT a biological parameter
                # It's a numerical discretization parameter chosen to reduce conduction velocity
                # Typical diameter ~0.5-1.0 μm → segment length ~40-80 μm
                segment_length = 80.0 * axon_diameter if axon_diameter > 0 else 80.0
            # Use segment_length instead of internode_length for 0-layer axons
            internode_length = segment_length
            logging.info(f"0-layer {cell_type} axon: using segment_length={segment_length:.1f}μm (numerical discretization, NOT biological internode length)")
        
        # 🔄 CRITICAL FIX: Scale internode length with total fiber diameter (axon + myelin)
        # Biology: L/D ≈ 100 (Rushton 1951), where D is total outer diameter.
        # The original internode_length is calculated based on axon_diameter (d).
        # We need to scale it by the ratio of total diameter to axon diameter.
        # However, we MUST NOT scale too aggressively or we might lose signal propagation (safety factor).
        # Let's limit the scaling or verify if it is too long.
            
        if myelin_layers > 0 and myelin_params.thickness > 0:
            # Calculate total diameter
            total_diameter = axon_diameter + 2 * myelin_params.thickness
            
            # Scale factor: D/d
            diameter_ratio = total_diameter / axon_diameter
            
            # Apply scaling to internode length
            # Original: L = k * d
            # New: L = k * D = k * d * (D/d)
            internode_length = internode_length * diameter_ratio

            if ENABLE_INTERNODE_OPTIMAL_CAP:
                optimal_internode_length = _optimal_internode_length(axon_diameter, myelin_layers)
                if internode_length > optimal_internode_length:
                    scaled_value = internode_length
                    internode_length = optimal_internode_length
                    logging.info(
                        f"Applied optimal internode length cap: {optimal_internode_length:.2f}μm "
                        f"(uncapped={scaled_value:.2f}μm, layers={myelin_layers}, D/d={diameter_ratio:.2f})"
                    )

            # Hard safety check: absolute maximum internode length
            # Based on SD rat hippocampus CA1 data: max internode length ~400-500um
            # For small diameter axons (~1um), L typically ~100-200um, but can reach 400-500um for larger axons
            max_internode_length = 500.0  # Limit max internode length to 500um (based on SD rat hippocampus CA1 data)
            if internode_length > max_internode_length:
                # Calculate base length before scaling for diagnostic info
                base_length_before_scaling = myelin_params.internodal_length if hasattr(myelin_params, 'internodal_length') else (80.0 * axon_diameter if cell_type == 'pyramidal' else 30.0 * axon_diameter)
                logging.warning(
                    f"Internode length {internode_length:.2f}um exceeds hard limit {max_internode_length}um, capping it. "
                    f"(axon_diam={axon_diameter:.2f}um, thickness={myelin_params.thickness:.2f}um, "
                    f"total_diam={total_diameter:.2f}um, ratio={diameter_ratio:.2f}, "
                    f"base_length={base_length_before_scaling:.2f}um, layers={myelin_layers})"
                )
                internode_length = max_internode_length
            
            logging.info(f"Scaled internode length for {myelin_layers} layers: {internode_length:.2f}μm (Ratio D/d={diameter_ratio:.2f})")

        # Revision (NIMG_REV_PAIR_GEOMETRY, default 'initial'): the internode length of the chain is that of the fully myelinated
        # axon for every wrap number (the rule above evaluated at 16 / 8 wraps), as in Sections 4 to 6; the wrap number of the run
        # acts through cm and g_pas of the internodes only.  'legacy' keeps the length matched to the wrap number (as copied).
        if myelin_layers > 0 and _rev_flags.pair_geometry() == 'initial':
            internode_length = _rev_flags.pair_reference_internode_um(cell_type, axon_diameter)
        
        # Q-D model basic parameters (different membrane capacitance and ion conductance based on cell type)
        if cell_type == 'interneuron':
            C_m = 1.0  # Interneuron membrane capacitance (μF/cm²)
            g_i = 3e-5  # Interneuron ion conductance (S/cm²) - 0.003 mS/cm², myelin section low leak conductance
        else:  # pyramidal
            C_m = 1.0   # Pyramidal membrane capacitance (μF/cm²)
            g_i = 3e-4  # Pyramidal ion conductance (S/cm²) - 0.01 mS/cm², myelin section low leak conductance

        # Add key parameter debugging - show new parameter source
        # print(f"\n[SELF_SUFFICIENT] ===== {cell_type} Self-sufficient parameters =====")
        # print(f"[SELF_SUFFICIENT] morph_file: {morph_file}")
        # print(f"[SELF_SUFFICIENT] myelin_params.diameter: {axon_diameter}")
        # print(f"[SELF_SUFFICIENT] myelin_params.internodal_length: {internode_length}")
        # print(f"[SELF_SUFFICIENT] myelin_params.layers: {myelin_layers}")
        # print(f"[SELF_SUFFICIENT] Fixed C_m: {C_m}, Fixed g_i: {g_i}")

        # Apply parameter variation (if any)
        node_spacing_variation_factor = 1.0  # Store variation factor separately
        if params_override:
            # Use node_spacing_var to vary internode length
            if 'node_spacing_var' in params_override:
                node_spacing_variation_factor = params_override.get('node_spacing_var', 1.0)
                internode_length *= node_spacing_variation_factor
            # Use axon_diam_var to vary axon diameter
            if 'axon_diam_var' in params_override:
                axon_diameter *= params_override.get('axon_diam_var', 1.0)
            # Use layers to vary myelin layers
            if 'layers' in params_override:
                myelin_layers = params_override['layers']
            # print(f"[SELF_SUFFICIENT] After variation: diameter={axon_diameter:.3f}, internode_length={internode_length:.1f}, layers={myelin_layers}")

        # Hard safety check (must apply AFTER variation too)
        max_internode_length = 500.0  # μm
        if internode_length > max_internode_length:
            logging.warning(
                f"Internode length {internode_length:.2f}um exceeds hard limit {max_internode_length}um after variation, capping it. "
                f"(node_spacing_var={node_spacing_variation_factor:.6f}, layers={myelin_layers}, cell_type={cell_type})"
            )
            internode_length = max_internode_length

        # 🔑 Determine connection type upfront, avoid repeating calculation in loop
        if pre_type and post_type:
            if pre_type == 'pyramidal' and post_type == 'pyramidal':
                connection_type = "P-P"
            elif pre_type == 'pyramidal' and post_type == 'interneuron':
                connection_type = "P-I"
            elif pre_type == 'interneuron' and post_type == 'pyramidal':
                connection_type = "I-P"
            elif pre_type == 'interneuron' and post_type == 'interneuron':
                connection_type = "I-I"
            else:
                connection_type = "P-P"  # Default value
        else:
            connection_type = "P-P"  # Default value

        # 🔄 CRITICAL FIX for 0 layers (NaN issue)
        # When layers = 0 (no myelin), apply_myelin_to_cell might calculate Ra, cm, g_pas correctly but
        # the node distribution logic might be problematic if internode_length is very large or small.
        # Also, unmyelinated axons should have HH channels everywhere or be treated as continuous.
        # In our model, unmyelinated axon (layers=0) is treated as segments with NO myelin sheath but 
        # still segmented.
        # We need to ensure excitability is sufficient for propagation at 34°C.
        
        if myelin_layers == 0:
            # For unmyelinated case, ensure sufficient excitability
            # Increase sodium conductance slightly if needed, or rely on HH default
            # Also check leakage.
            # Ra is already set to 100 in the loop below.
            pass

        # Calculate total length and node positions
        total_length = sum(sec.L for sec in axon_sections)
        n_axon_sec = len(axon_sections)
        print(f"      [apply_myelin_to_cell] 轴突共 {n_axon_sec} 段，总长 {total_length:.1f} μm，开始逐段处理...", flush=True)
        # print(f"[SELF_SUFFICIENT] Total axon length: {total_length:.1f}μm")

        # Revision: with the corrected import the axon handed in is the reconstructed initial
        # segment and the chain is laid along the reconstructed main axon (revcore.pair_cell).
        # The two adjustments below fit the internode length to the summed length of the SWC axon
        # sections; they do not apply to that layout (the fit is done by the chain builder and
        # is written to cell.rev).
        _rev_chain_mode = _rev_pair.has_chain_anchor(cell)

        # Dynamically adjust internodal length, ensuring nodes can be reasonably distributed
        if (not _rev_chain_mode) and total_length < internode_length * 2:
            # If axon is too short, decrease internode length
            adjusted_internode_length = total_length / 3  # Divide into 3 segments
            # print(f"[SELF_SUFFICIENT] Axon too short, adjust internode length: {internode_length:.1f} -> {adjusted_internode_length:.1f}")
            internode_length = adjusted_internode_length

        # Limit maximum node count, avoid generating too many nodes
        max_nodes = 100  # Limit maximum node count
        num_nodes = min(max_nodes, max(2, int(total_length / internode_length)))  # Ensure at least 2 nodes, but not exceed max_nodes
        # print(f"[SELF_SUFFICIENT] Calculate node count: {num_nodes} (max_nodes={max_nodes}, total_length/internode_length={total_length/internode_length:.1f})")

        # 🔄 CRITICAL FIX: Recalculate internode length while preserving biological variation
        # When recalculating internode_length for node distribution, we must preserve the node_spacing_var variation factor
        # Otherwise, all repeats will have identical node positions and conduction velocities
        if num_nodes > 1 and not _rev_chain_mode:
            old_internode_length = internode_length
            # Calculate base internode length without variation
            base_internode_length = (total_length - axon_sections[0].L) / (num_nodes - 1)
            # Apply the variation factor to maintain biological variability
            internode_length = base_internode_length * node_spacing_variation_factor
            logging.debug(f"Recalculated internode length: {old_internode_length:.1f} -> {internode_length:.1f} (base={base_internode_length:.1f}, variation_factor={node_spacing_variation_factor:.6f})")
            # print(f"[SELF_SUFFICIENT] Recalculate internode length: {old_internode_length:.1f} -> {internode_length:.1f} (preserving variation factor {node_spacing_variation_factor:.6f})")

            # Hard safety check (must apply AFTER recalculation too)
            if internode_length > max_internode_length:
                logging.warning(
                    f"Internode length {internode_length:.2f}um exceeds hard limit {max_internode_length}um after recalculation, capping it. "
                    f"(base={base_internode_length:.2f}um, node_spacing_var={node_spacing_variation_factor:.6f}, layers={myelin_layers}, cell_type={cell_type})"
                )
                internode_length = max_internode_length

        # Initialize Ranvier node list
        node_sections = []

        # Set AIS (first axon segment) - marked as Ranvier node, adjust based on cell type
        ais = axon_sections[0]
        # print(f"[SELF_SUFFICIENT] AIS (axon_0) length: {ais.L:.1f}μm")
        
        ais.push()
        if not hasattr(ais(0.5), _hh_mech_name()):
            _hh_insert(ais)
        
        # Set AIS parameters based on cell type and myelin layers
        # For 0-layer (unmyelinated) axons, reduce AIS sodium density to ensure slower conduction
        if myelin_layers == 0:
            # Unmyelinated axon: reduce AIS sodium density for slower conduction
            if cell_type == 'interneuron':
                ais_gnabar = 0.12  # Reduced to ensure slower than myelinated (1.0)
                ais_gkbar = 0.3
            else:  # pyramidal
                ais_gnabar = 0.5  # Reduced to ensure slower than myelinated (0.8)
                ais_gkbar = 0.3
        else:
            # Myelinated axon: standard AIS parameters
            if cell_type == 'interneuron':
                ais_gnabar = 1.0  # Significantly increase interneuron AIS sodium channel density
                ais_gkbar = 0.3   # Significantly decrease interneuron AIS potassium channel density
            else:  # pyramidal
                ais_gnabar = 0.8  # Slightly decrease AIS sodium channel density
                ais_gkbar = 0.3   # Slightly decrease AIS potassium channel density
        
        _na_scale = _non_soma_na_scale_for(cell_type)
        for seg in ais:
            _m = _hh_seg(seg)
            _m.gnabar = ais_gnabar * _na_scale
            _m.gkbar = ais_gkbar
            _m.gl = 0.001   # Adjust leak conductance
            seg.cm = 1.0

        # Immediately verify AIS settings
        has_hh_before = _hh_has(ais)
        has_pas_before = hasattr(ais(0.5), 'pas')
        # print(f"[AIS_IMMEDIATE] {cell_type} AIS settings completed: has_hh={has_hh_before}, has_pas={has_pas_before}")
        # if has_hh_before:
        #     print(f"[AIS_IMMEDIATE] AIS HH params: gnabar={ais(0.5).hh.gnabar:.3f}")
        # if has_pas_before:
        #     print(f"[AIS_IMMEDIATE] WARNING AIS has PAS unexpectedly: g_pas={ais(0.5).pas.g:.6f}")
        h.pop_section()

        # Add AIS to Ranvier node list
        node_sections.append(0)

        # Calculate Ranvier node positions (start from after AIS)
        # First Ranvier node is at internode_length distance after AIS
        # NOTE: i starts at 1 to avoid placing a "node" exactly at AIS boundary (pos=ais.L),
        # which can fall into the first internode section and incorrectly become PAS-only.
        node_positions = [ais.L + (i + 1) * internode_length for i in range(max(0, num_nodes - 1))]

        # Check if Ranvier node positions exceed axon length, if so, adjust
        adjusted_node_positions = []
        for i, pos in enumerate(node_positions):
            if pos >= total_length:
                if is_i_p_connection:
                    logging.warning(f"[I-P DEBUG] Ranvier node position {i} ({pos}μm) exceeds total axon length ({total_length}μm), skip this node")
                else:
                    logging.warning(f"Ranvier node position {i} ({pos}μm) exceeds total axon length ({total_length}μm), skip this node")
            else:
                adjusted_node_positions.append(pos)
        
        # Use adjusted node positions
        node_positions = adjusted_node_positions

        # Add node calculation detailed debugging
        # print(f"   Total axon length: {total_length:.1f}μm")
        # print(f"  AIS length: {ais.L:.1f}μm") 
        # print(f"  Final internode length: {internode_length:.1f}μm")
        # print(f"  Calculate node count: {num_nodes}")
        # print(f"  Original node positions: {[ais.L + i * internode_length for i in range(num_nodes - 1)][:5]}...") # Only show first 5
        # print(f"  Adjusted node positions: {adjusted_node_positions[:5]}...")
        # print(f"  Total node positions: {len(adjusted_node_positions)}")

        # Calculate myelin_index and axon_radius upfront, avoid repeating calculation in loop
        myelin_index = myelin_params.calculate_static_myelin_index(cell_type)

        # Section-level mechanism-faithful chain (aligned with Section_5_test).
        if ENABLE_SECTIONAL_NODE_INTERNODE_CHAIN:
            try:
                total_length = float(max(sum(sec.L for sec in axon_sections), 1.0))
                node_len_nominal = 1.0
                internode_len_nominal = float(max(internode_length, 1e-3))
                sec_diam = float(max(axon_diameter, 0.1))

                # Use soma as anchor when possible.
                anchor = getattr(cell, 'soma', None)
                if isinstance(anchor, list) and anchor:
                    anchor = anchor[0]
                if anchor is None:
                    anchor = axon_sections[0]

                chain_secs = []
                cursor = 0.0
                node_idx = 0
                prev_sec = anchor
                node_positions = []
                if _rev_chain_mode:
                    # soma -> reconstructed initial segment (AIS parameters set above) -> chain.
                    # Length and fit of the chain: NIMG_REV_CHAIN_LENGTH_UM / NIMG_REV_CHAIN_FIT.
                    # node_positions = centre of every node, um from the start of the chain.
                    _rev_cell_key = id(cell)
                    _rev_ch = _rev_pair.attach_chain(
                        cell, node_len=node_len_nominal, internode_len=internode_len_nominal, diam=sec_diam,
                        node_name=lambda i: f"s3_axon_node_{i}_{_rev_cell_key}",
                        internode_name=lambda i: f"s3_axon_internode_{i}_{_rev_cell_key}",
                        Ra=_rev_flags.pair_ra(),
                    )
                    chain_secs = list(_rev_ch["sections"])
                    node_positions = [float(x) for x in _rev_ch["node_mid_um"]]
                    internode_len_nominal = float(_rev_ch["internode_len"])
                while (not _rev_chain_mode) and cursor < total_length - 1e-9:
                    node_len = min(node_len_nominal, total_length - cursor)
                    node_sec = h.Section(name=f"s3_axon_node_{node_idx}_{id(cell)}")
                    node_sec.L = max(node_len, 1e-3)
                    node_sec.diam = sec_diam
                    node_sec.nseg = 1
                    node_sec.connect(prev_sec(1.0))
                    chain_secs.append(node_sec)
                    node_positions.append(cursor + 0.5 * node_sec.L)
                    prev_sec = node_sec
                    cursor += node_sec.L
                    if cursor >= total_length - 1e-9:
                        break

                    inter_len = min(internode_len_nominal, total_length - cursor)
                    inter_sec = h.Section(name=f"s3_axon_internode_{node_idx}_{id(cell)}")
                    inter_sec.L = max(inter_len, 1e-3)
                    inter_sec.diam = sec_diam
                    inter_sec.nseg = int(max(3, 2 * int(inter_sec.L / 20.0) + 1))
                    inter_sec.connect(prev_sec(1.0))
                    chain_secs.append(inter_sec)
                    prev_sec = inter_sec
                    cursor += inter_sec.L
                    node_idx += 1

                if chain_secs:
                    axon_sections = chain_secs
                    cell.axon = chain_secs
                    if hasattr(cell, 'axons'):
                        cell.axons = chain_secs

                _na_scale = _non_soma_na_scale_for(cell_type)
                denominator = myelin_index * myelin_layers + 1
                calculated_cm = C_m / denominator
                calculated_gi = g_i / denominator
                final_cm = calculated_cm
                final_gi = calculated_gi

                for i, section in enumerate(axon_sections):
                    sec_name = section.name().lower()
                    is_node_sec = ('_node_' in sec_name) or sec_name.startswith('s3_axon_node')
                    if myelin_layers == 0:
                        is_node_sec = True
                    section.Ra = _rev_flags.pair_ra()

                    if is_node_sec:
                        safe_mechanism_switch(section, 'hh')
                        if myelin_layers == 0:
                            if cell_type == 'interneuron':
                                base_gnabar, base_gkbar, base_gl = 0.10, 0.3, 0.001
                            else:
                                base_gnabar, base_gkbar, base_gl = 0.8, 0.3, 0.001
                        else:
                            base_gnabar, base_gkbar, base_gl = _myelinated_ranvier_node_gnabar_gkbar_gl(
                                cell_type, myelin_layers=myelin_layers
                            )
                        for seg in section:
                            _m = _hh_seg(seg)
                            _m.gnabar = base_gnabar * _na_scale
                            _m.gkbar = base_gkbar
                            _m.gl = base_gl
                            seg.cm = 1.0
                    else:
                        safe_mechanism_switch(section, 'pas')
                        for seg in section:
                            seg.cm = calculated_cm
                            seg.g_pas = calculated_gi
                            seg.e_pas = -65
                        _cc_gnabar = _continuous_conduction_internode_gnabar(myelin_layers, cell_type)
                        if _cc_gnabar > 0.0:
                            if not hasattr(section(0.5), _hh_mech_name()):
                                _hh_insert(section)
                            for seg in section:
                                _m = _hh_seg(seg)
                                _m.gnabar = _cc_gnabar * _na_scale
                                _m.gkbar = AXON_NODE_GKBAR
                                _m.gl = 0.0
                        if i > 0:
                            final_cm = section(0.5).cm
                            final_gi = section(0.5).pas.g

                cell.node_positions = node_positions
                cell.internode_length = internode_len_nominal
                if _rev_chain_mode and isinstance(getattr(cell, "rev", None), dict):
                    _rev_nodes = [s for s in axon_sections if '_node_' in s.name().lower()]
                    cell.rev.update(
                        myelin_layers=int(myelin_layers), cell_type=cell_type,
                        myelin_param_diameter_um=float(axon_diameter),
                        internode_requested_um=float(max(internode_length, 1e-3)),
                        node_spacing_var=float(node_spacing_variation_factor),
                        ais_gnabar=float(_hh_seg(ais(0.5)).gnabar), ais_nseg=int(ais.nseg),
                        node_gnabar=float(_hh_seg(_rev_nodes[0](0.5)).gnabar) if _rev_nodes else None,
                        internode_cm=float(final_cm), internode_g_pas=float(final_gi),
                    )
                logging.info(
                    f"[SECTIONAL_CHAIN] built {len(axon_sections)} sections "
                    f"(nodes={len(node_positions)}), internode_length={internode_len_nominal:.2f}μm"
                )
                print(f"      [apply_myelin_to_cell] section级node/internode链完成: {len(axon_sections)}段", flush=True)
                return final_cm, final_gi
            except Exception as e:
                if _rev_chain_mode:
                    raise  # no silent fall-back to another axon layout
                logging.warning(f"[SECTIONAL_CHAIN] fallback to legacy axon assignment due to: {e}")
        
        # Process remaining axon segments
        current_length = ais.L  # Start from AIS length
        _progress_interval = max(1, (len(axon_sections) - 1) // 10)  # print ~10 times over the loop

        for i, section in enumerate(axon_sections[1:], 1):
            if (i - 1) % _progress_interval == 0 or i == len(axon_sections) - 1:
                print(f"      [apply_myelin_to_cell] 处理轴突段 {i}/{len(axon_sections)-1}...", flush=True)
            section.push()

            # Check if this segment contains any nodes
            section_start = current_length
            section_end = current_length + section.L

            # Check if this segment overlaps with any node positions
            contains_node = any(pos >= section_start and pos < section_end for pos in node_positions)
            
            # 🔄 CRITICAL FIX for 0 layers (Unmyelinated Axon)
            # If myelin_layers == 0, the entire axon should be excitable (HH mechanism).
            # We should NOT use 'pas' mechanism even for "internode" segments because there is no myelin.
            # Unmyelinated axons conduct continuously, so they need sodium channels everywhere.
            if myelin_layers == 0:
                contains_node = True  # Force HH mechanism for all segments

            if contains_node:
                # Ranvier node (or unmyelinated axon) - use safe mechanism switch
                safe_mechanism_switch(section, 'hh')

                # Ranvier node already inserted HH mechanism, this can be used as a marker
                node_sections.append(i)

                # ======= Adjust axon node ion channel density based on connection type ========
                # 🔄 CRITICAL FIX: For unmyelinated axons (0 layers), reduce sodium channel density
                # Unmyelinated axons conduct continuously, which is slower than saltatory conduction.
                # Lower sodium density simulates the slower continuous propagation.
                # Further reduced to ensure 0-layer conduction is slower than 2-layer conduction
                if myelin_layers == 0:
                    # Unmyelinated axon: lower sodium density for slower continuous conduction
                    # Must be significantly lower than thin myelin (2-4 layers) to ensure slower conduction
                    if cell_type == 'interneuron':
                        base_gnabar = 0.10  # Increased from 0.06 to ensure AP generation, but still lower than 2-layer (1.2)
                        base_gkbar = 0.3
                        base_gl = 0.001
                        node_cm = 1.0
                    else:  # pyramidal
                        base_gnabar = 0.8  # Increased from 0.35 to enhance excitability for unmyelinated pyramidal axons
                        base_gkbar = 0.3
                        base_gl = 0.001
                        node_cm = 1.0
                else:
                    base_gnabar, base_gkbar, base_gl = _myelinated_ranvier_node_gnabar_gkbar_gl(
                        cell_type, myelin_layers=myelin_layers
                    )
                    node_cm = 1.0
                # ======================================================

                for seg in section:
                    _m = _hh_seg(seg)
                    _m.gnabar = base_gnabar * _na_scale
                    _m.gkbar = base_gkbar
                    _m.gl = base_gl
                    seg.cm = node_cm

                # Modify debugging code - correctly check mechanism
                has_hh = _hh_has(section)
                has_pas = hasattr(section(0.5), 'pas')
                if has_hh:
                    try:
                        gnabar = _hh_seg(section(0.5)).gnabar
                        gkbar = _hh_seg(section(0.5)).gkbar
                        # print(f"[DEBUG_HH] {section.name}: HH OK (gnabar={gnabar:.3f}, gkbar={gkbar:.3f})")
                    except: 
                        # print(f"[DEBUG_HH] {section.name}: HH FAIL (cannot read parameters)")
                        pass
                else:
                    # print(f"[DEBUG_HH] {section.name}: No HH mechanism")
                    pass

            else:
                # Myelin segment - use safe mechanism switch
                safe_mechanism_switch(section, 'pas')

                # Myelin segment uses pas mechanism, no HH mechanism
                for seg in section:
                    # 🔑 Fully use myelin_params parameters
                    layers = myelin_layers

                    # Apply parameter variation (if any)
                    if params_override and 'layers' in params_override:
                        layers = params_override['layers']

                    # Q-D calculation (connection_type computed at start of function)
                    # Use logging.debug to avoid flooding I/O in hot loop (was logging.info, caused severe slowdown with many segments)
                    logging.debug(f"{connection_type} connection type, apply_myelin_to_cell before calculation: C_m={C_m}, g_i={g_i}")

                    # Standard Q-D model formula: Ci = (2*π*axon_radius*internodal_distance*membrane_capacitance)/(myelin_index*layers + 1)
                    denominator = myelin_index * layers + 1
                    seg.cm = C_m / denominator

                    # Standard Q-D model formula: g^i_l = (2*π*axon_radius*internodal_distance*internodal_membrane_conduction)/(myelin_index*layers + 1)
                    seg.g_pas = g_i / denominator
                    seg.e_pas = -65

                    logging.debug(f"{connection_type} connection type, apply_myelin_to_cell after calculation: cm={seg.cm}, g_pas={seg.g_pas}")

                # Modify debugging code - correctly check mechanism
                has_hh = _hh_has(section)
                has_pas = hasattr(section(0.5), 'pas')
                if has_pas:
                    try:
                        g_pas = section(0.5).pas.g
                        e_pas = section(0.5).pas.e
                        # print(f"[DEBUG_PAS] {section.name}: PAS OK (g={g_pas:.6f}, e={e_pas:.1f})")
                    except:
                        # print(f"[DEBUG_PAS] {section.name}: PAS FAIL (cannot read parameters)")
                        pass
                else:
                    # print(f"[DEBUG_PAS] {section.name}: No PAS mechanism")
                    pass
                
                # if has_hh:
                #     print(f"[DEBUG_PAS] {section.name}: Warning: Myelin segment still has HH mechanism!")
                #     pass

            # Update axial resistance Ra for this section
            # Ra should be the axial resistivity of the axoplasm (core).
            # Since NEURON's section.diam represents the core diameter (we didn't change it to total diameter),
            # sec.Ra should be the base Ra (100 Ohm*cm).
            # Previous scaling logic was incorrect because it assumed diam was total diameter.
            
            base_Ra = _rev_flags.pair_ra()  # Basic axon resistance (Ω·cm); 100 as copied, NIMG_REV_PAIR_RA
            
            # Set Ra for this section (applies to all segments in the section)
            section.Ra = base_Ra

            # Important: Pop section at the end of each loop iteration
            h.pop_section()
            
            # Update current length
            current_length += section.L

        # Calculate and return actual used Q-D parameters values
        final_cm = None
        final_gi = None
        
        # Get actual used parameters values from first myelin segment
        for section in axon_sections[1:]:
            if hasattr(section(0.5), 'pas'):
                final_cm = section(0.5).cm
                final_gi = section(0.5).pas.g
                break
        
        # If no myelin segment found, use default values
        if final_cm is None or final_gi is None:
            final_cm = 1.0
            final_gi = 0.0001

        # Final verify AIS state
        # print(f"\n[AIS_FINAL] All processing completed, verify AIS...")
        ais.push()
        has_hh_after = _hh_has(ais)
        has_pas_after = hasattr(ais(0.5), 'pas')
        # print(f"[AIS_FINAL] {cell_type} AIS final state: has_hh={has_hh_after}, has_pas={has_pas_after}")
        # if has_hh_after:
        #     print(f"[AIS_FINAL] AIS HH params: gnabar={ais(0.5).hh.gnabar:.3f}")
        # if has_pas_after:
        #     print(f"[AIS_FINAL] WARNING AIS final has PAS: g_pas={ais(0.5).pas.g:.6f}")
        h.pop_section()

        # Check axon continuity (use debug to avoid I/O flood with many sections)
        for i, section in enumerate(axon_sections):
            try:
                logging.debug(f"Axon segment {i}: {section.name()}, length: {section.L:.2f}μm, diameter: {section.diam:.2f}μm")
            except Exception as e:
                logging.error(f"Error checking axon segment {i} continuity: {str(e)}")
        logging.debug(f"[SELF_SUFFICIENT] morph_file={morph_file}, filename={filename}, cell_type={cell_type}, layers={myelin_layers}, diameter={axon_diameter}")

        # 🔄 Store REAL node positions and internode length into cell object
        # This is CRITICAL for conduction velocity calculation
        # We need to inform select_axon_recording_points about the ACTUAL node positions
        cell.node_positions = node_positions
        cell.internode_length = internode_length
        logging.info(f"Stored real node positions into cell object: {len(node_positions)} nodes, internode_length={internode_length:.2f}μm")

        # Return final applied cm and gi values (recalculate Q-D model values)
        final_cm = None
        final_gi = None
        
        # Recalculate Q-D model values, ensure consistent with values applied to cell
        try:
            # Use parameters same as in loop (myelin_index and axon_radius have been calculated at the beginning of the loop)
            denominator = myelin_index * myelin_layers + 1
            
            # Recalculate Q-D model values
            calculated_cm = C_m / denominator
            calculated_gi = g_i / denominator
            
            # Try to read actual applied values from myelin segment (not Ranvier node)
            if hasattr(cell, 'axon') and len(cell.axon) > 1:  # Ensure there are multiple axon segments
                # Find first myelin segment (has PAS mechanism, no HH mechanism)
                myelin_section = None
                for section in cell.axon[1:]:  # Skip first (maybe AIS)
                    section.push()
                    has_hh = _hh_has(section)
                    has_pas = hasattr(section(0.5), 'pas')
                    h.pop_section()
                    
                    if has_pas and not has_hh:  # This is myelin segment
                        myelin_section = section
                        break
                
                if myelin_section is not None:
                    myelin_section.push()
                    final_cm = myelin_section(0.5).cm
                    if hasattr(myelin_section(0.5), 'pas'):
                        final_gi = myelin_section(0.5).pas.g
                    else:
                        final_gi = calculated_gi
                    h.pop_section()
                    
                    logging.info(f"[DEBUG] Read from myelin segment: cm={final_cm}, gi={final_gi}")
                    logging.info(f"[DEBUG] Calculated values: cm={calculated_cm}, gi={calculated_gi}")
                else:
                    # No myelin segment found, use calculated values
                    final_cm = calculated_cm
                    final_gi = calculated_gi
                    logging.info(f"[DEBUG] No myelin segment found, use calculated values: cm={final_cm}, gi={final_gi}")
            else:
                final_cm = calculated_cm
                final_gi = calculated_gi
                logging.info(f"[DEBUG] No axon segment, use calculated values: cm={final_cm}, gi={final_gi}")
                
        except Exception as e:
            logging.error(f"[DEBUG] Error calculating final cm and gi: {str(e)}")
            final_cm = None
            final_gi = None

        print(f"      [apply_myelin_to_cell] 完成", flush=True)
        return final_cm, final_gi

    except Exception as e:
        logging.error(f"Error applying myelin parameters: {str(e)}")
        raise

def is_axon_connected(sec1, sec2):
    """Check if two axon segments are connected
    
    Parameters:
        sec1: First axon segment
        sec2: Second axon segment
        
    Returns:
        bool: Whether connected
    """
    try:
        # Check if sec2 is connected to sec1
        if hasattr(sec2, 'parent') and sec2.parent() == sec1:
            return True
        # Or check if sec1 is connected to sec2
        if hasattr(sec1, 'parent') and sec1.parent() == sec2:
            return True
        # If cannot determine connection, assume it is connected (more relaxed strategy)
        return True
    except:
        # If check fails, assume it is connected
        return True

def _parse_recording_point(point_info):
    """Return tuple (section_idx, point_type, rel_pos, abs_pos) with safe defaults."""
    if isinstance(point_info, (list, tuple)):
        if len(point_info) >= 4:
            return point_info[0], point_info[1], point_info[2], point_info[3]
        if len(point_info) == 3:
            return point_info[0], point_info[1], point_info[2], None
        if len(point_info) == 2:
            return point_info[0], point_info[1], 0.5, None
        if len(point_info) == 1:
            return point_info[0], "", 0.5, None
    return point_info, "", 0.5, None


def select_axon_recording_points(axon_sections, config, pre_type=None, post_type=None, myelin_params=None, params_override=None):
    """Simplify axon recording point selection, only record one representative axon position

    Parameters:
        axon_sections: Axon sections list
        config: Configuration object, contains internode_length etc. parameters
        pre_type: Presynaptic neuron type (optional)
        post_type: Postsynaptic neuron type (optional)
        myelin_params: Myelin parameters object (optional)
        params_override: Parameter override dictionary containing variation factors (optional)

    Returns:
        list: List of recording points containing (index, type description, rel_pos, abs_pos)
    """
    recording_points = []

    if not axon_sections:
        logging.warning("Axon sections list is empty")
        return recording_points

    # Build connection type description
    if pre_type and post_type:
        connection_desc = f"{pre_type[:3].upper()}-{post_type[:3].upper()}"  # e.g. PYR-PYR, INT-PYR
    else:
        connection_desc = "Unknown"

    # Record multiple axon positions (for conduction velocity calculation)
    # Strategy: Use uniform Ranvier node position formula, regardless of whether there is myelin
        
    if len(axon_sections) > 0:
        num_sections = len(axon_sections) # Define num_sections locally for fallback logic
        # Get AIS length (from config or cell)
        ais_length = axon_sections[0].L if len(axon_sections) > 0 else 0.0
        
        # 🔄 NEW STRATEGY: Try to retrieve real node positions stored in the cell object
        # Since we can't easily access 'cell' here, we rely on the fact that 'internode_length' logic
        # must match what was used in apply_myelin_to_cell.
        
        # Get internode length (internode_length)
        # Prioritize from myelin_params, then from config, then use default value
        internode_length = None
        
        # Method 1: Get from myelin_params (most accurate)
        if myelin_params is not None:
            # Get base parameters
            thickness = getattr(myelin_params, 'thickness', 0.0)
            layers = myelin_params.layers
            if thickness == 0 and layers > 0:
                thickness = layers * 0.015
            
            if hasattr(myelin_params, 'diameter'):
                axon_diameter = myelin_params.diameter
            else:
                axon_diameter = 1.0
                
            # Calculate base internode length (based on diameter and cell type)
            if hasattr(myelin_params, 'cell_type') and myelin_params.cell_type != pre_type:
                if pre_type == 'interneuron':
                    base_internode_length = 30.0 * axon_diameter
                else:
                    base_internode_length = 80.0 * axon_diameter # Match the updated coefficient 80.0
            elif hasattr(myelin_params, 'internodal_length'):
                base_internode_length = myelin_params.internodal_length
            else:
                if pre_type == 'interneuron':
                    base_internode_length = 30.0 * axon_diameter
                else:
                    base_internode_length = 80.0 * axon_diameter # Match the updated coefficient 80.0
            
            # 🔄 REPLICATE THE SCALING AND CLAMPING LOGIC from apply_myelin_to_cell
            internode_length = base_internode_length
            
            if layers > 0: # Only scale if there is myelin
                # Recalculate total diameter and scaling
                total_diameter = axon_diameter + 2 * thickness
                diameter_ratio = total_diameter / axon_diameter
                
                # Apply scaling
                internode_length = internode_length * diameter_ratio
                
                # 🔄 COMMENTED OUT: REPLICATE STRICT OPTIMAL INTERNODE LENGTH LOGIC from apply_myelin_to_cell
                # Calculate optimal internode length based on axon diameter and myelin thickness
                # base_optimal = 80.0 * np.sqrt(axon_diameter) if axon_diameter > 0 else 80.0  # Reduced from 100 to 80
                # 
                # if layers < 8 and layers > 0:
                #     # Thin myelin: use moderately shorter optimal value (85% of base)
                #     optimal_internode_length = base_optimal * 0.85
                # else:
                #     # Thick myelin: use standard optimal value
                #     optimal_internode_length = base_optimal
                # 
                # # 🔄 STRICT LIMIT: Hard cap at optimal value (same as apply_myelin_to_cell)
                # if internode_length > optimal_internode_length:
                #     scaled_value = internode_length
                #     internode_length = optimal_internode_length
                #     logging.info(f"Applied strict optimal internode length constraint in selection: {optimal_internode_length:.2f}μm (scaled value was {scaled_value:.2f}μm, layers={layers})")
                
                # Hard safety check: absolute maximum internode length
                # Based on SD rat hippocampus CA1 data: max internode length ~400-500um
                max_internode_length = 500.0  # Limit max internode length to 500um (based on SD rat hippocampus CA1 data)
                if internode_length > max_internode_length:
                    logging.warning(
                        f"Internode length {internode_length:.2f}um exceeds hard limit {max_internode_length}um, capping it. "
                        f"(axon_diam={axon_diameter:.2f}um, thickness={thickness:.2f}um, "
                        f"total_diam={total_diameter:.2f}um, ratio={diameter_ratio:.2f}, "
                        f"base_length={base_internode_length:.2f}um, layers={layers})"
                    )
                    internode_length = max_internode_length
                    logging.info(f"Clamped internode length in selection to {max_internode_length}um")
                
                logging.info(f"Scaled internode length for recording selection: {internode_length:.2f}μm (Ratio D/d={diameter_ratio:.2f})")
            else:
                # If 0 layers, apply_myelin_to_cell uses base internode_length (without scaling)
                # But wait, apply_myelin_to_cell loop uses `internode_length` variable.
                # In apply_myelin_to_cell:
                # internode_length = myelin_params.internodal_length
                # if layers > 0: scale it.
                # So for 0 layers, it uses base length.
                pass

        # Method 2: Get from config
        if internode_length is None:
            if hasattr(config, 'myelination_params') and 'internode_length' in config.myelination_params:
                internode_length = config.myelination_params['internode_length']
            elif hasattr(config, 'internode_length'):
                internode_length = config.internode_length
        
        # Method 3: Use default value (based on cell type)
        if internode_length is None:
            # Get diameter from available sources
            diameter = None
            if myelin_params is not None and hasattr(myelin_params, 'diameter'):
                diameter = myelin_params.diameter
            elif hasattr(config, 'myelination_params') and 'axon_diameter' in config.myelination_params:
                diameter = config.myelination_params['axon_diameter']
            elif hasattr(config, 'axon_diameter'):
                diameter = config.axon_diameter
            elif axon_sections and len(axon_sections) > 0:
                # Try to get diameter from first axon section
                try:
                    diameter = axon_sections[0].diam
                except:
                    pass
            
            # If still no diameter, use default value 1.0
            if diameter is None:
                diameter = 1.0
            
            # Calculate internode_length based on diameter and cell type
            if pre_type == 'interneuron':
                internode_length = 30.0 * diameter  # Interneuron: 30 * diameter
            else:
                internode_length = 80.0 * diameter  # Pyramidal: 80 * diameter (Updated default)
            logging.warning(f"Cannot get internodal length, calculate from diameter: {internode_length:.1f}μm (diameter={diameter:.1f}μm, cell type: {pre_type})")
        
        # Apply node_spacing_var variation factor (if provided)
        if params_override and 'node_spacing_var' in params_override:
            node_spacing_var = params_override['node_spacing_var']
            internode_length *= node_spacing_var
            logging.debug(f"Apply node_spacing_var variation factor ({node_spacing_var:.6f}) to internodal length: {internode_length:.1f}μm")
        
        # Method 2: Get from config
        if internode_length is None:
            if hasattr(config, 'myelination_params') and 'internode_length' in config.myelination_params:
                internode_length = config.myelination_params['internode_length']
            elif hasattr(config, 'internode_length'):
                internode_length = config.internode_length
        
        # Method 3: Use default value (based on cell type)
        if internode_length is None:
            # Get diameter from available sources
            diameter = None
            if myelin_params is not None and hasattr(myelin_params, 'diameter'):
                diameter = myelin_params.diameter
            elif hasattr(config, 'myelination_params') and 'axon_diameter' in config.myelination_params:
                diameter = config.myelination_params['axon_diameter']
            elif hasattr(config, 'axon_diameter'):
                diameter = config.axon_diameter
            elif axon_sections and len(axon_sections) > 0:
                # Try to get diameter from first axon section
                try:
                    diameter = axon_sections[0].diam
                except:
                    pass
            
            # If still no diameter, use default value 1.0
            if diameter is None:
                diameter = 1.0
                logging.warning(f"Cannot get axon diameter, use default value: {diameter:.1f}μm")
            
            # Calculate internode_length based on diameter and cell type
            # Default: 100 * diameter (pyramidal) or 30 * diameter (interneuron)
            if pre_type == 'interneuron':
                internode_length = 30.0 * diameter  # Interneuron: 30 * diameter
            else:
                internode_length = 100.0 * diameter  # Pyramidal: 100 * diameter
            logging.warning(f"Cannot get internodal length, calculate from diameter: {internode_length:.1f}μm (diameter={diameter:.1f}μm, cell type: {pre_type})")
        
        # Apply node_spacing_var variation factor (if provided)
        if params_override and 'node_spacing_var' in params_override:
            node_spacing_var = params_override['node_spacing_var']
            internode_length *= node_spacing_var
            logging.debug(f"Apply node_spacing_var variation factor ({node_spacing_var:.6f}) to internodal length: {internode_length:.1f}μm")
        
        # If caller provided real node positions (from apply_myelin_to_cell), use them directly.
        # This avoids selecting internode (PAS-only) segments and makes velocity measurement consistent.
        node_positions = getattr(config, "node_positions_override", None)
        if node_positions is not None and isinstance(node_positions, (list, tuple)) and len(node_positions) >= 2:
            try:
                node_positions_sorted = sorted([float(p) for p in node_positions if p is not None])
            except Exception:
                node_positions_sorted = []
        else:
            node_positions_sorted = []

        if len(node_positions_sorted) >= 2:
            first_node_position = node_positions_sorted[0]
            second_node_position = node_positions_sorted[1]
        else:
            # Calculate first and second Ranvier node positions (using uniform formula)
            first_node_position = ais_length + internode_length
            second_node_position = ais_length + 2 * internode_length
        logging.debug(f"DEBUG select_axon_recording_points: ais_length={ais_length:.2f}μm, internode_length={internode_length:.2f}μm")
        logging.debug(f"DEBUG select_axon_recording_points: first_node_position={first_node_position:.2f}μm, second_node_position={second_node_position:.2f}μm, 差值={second_node_position-first_node_position:.2f}μm")
        
        # Calculate total axon length
        total_length = sum(sec.L for sec in axon_sections)
        
        # Find axon segments corresponding to first and second Ranvier nodes
        first_node_section_idx = None
        second_node_section_idx = None
        
        current_length = 0.0
        for i, sec in enumerate(axon_sections):
            section_start = current_length
            section_end = current_length + sec.L
            
            # Check if first Ranvier node is within this segment
            if first_node_section_idx is None and first_node_position >= section_start and first_node_position < section_end:
                first_node_section_idx = i
                rel_pos = (first_node_position - section_start) / sec.L if sec.L > 0 else 0.5
                rel_pos = min(max(rel_pos, 0.0), 1.0)
                recording_points.append((i, f"{connection_desc} Node-1 (pos={first_node_position:.1f}μm)", rel_pos, first_node_position))
                logging.info(f"选择轴突记录点 ({connection_desc}): 第一个郎飞氏结在段 {i} (位置 {first_node_position:.1f}μm)")
            
            # Check if second Ranvier node is within this segment
            # Note: If second Ranvier node is also within the same segment, we need to ensure recording two different positions
            if second_node_section_idx is None and second_node_position >= section_start and second_node_position < section_end:
                second_node_section_idx = i
                # If two nodes are within the same segment, we need to record two different positions (different positions within the segment)
                if first_node_section_idx == i:
                    # Two nodes are within the same segment, record different positions within the segment
                    # Use relative positions within the segment to differentiate
                    first_node_rel_pos = (first_node_position - section_start) / sec.L if sec.L > 0 else 0.5
                    second_node_rel_pos = (second_node_position - section_start) / sec.L if sec.L > 0 else 0.5
                    logging.warning(f"Warning: First and second Ranvier nodes are within the same segment {i}!")
                    logging.warning(f"  First node relative position: {first_node_rel_pos:.3f}, second node relative position: {second_node_rel_pos:.3f}")
                    logging.warning(f"  Segment length: {sec.L:.2f}μm, distance between nodes: {second_node_position - first_node_position:.2f}μm")
                    # Still record second node, but will use actual position difference when calculating distance
                rel_pos = (second_node_position - section_start) / sec.L if sec.L > 0 else 0.5
                rel_pos = min(max(rel_pos, 0.0), 1.0)
                recording_points.append((i, f"{connection_desc} Node-2 (pos={second_node_position:.1f}μm)", rel_pos, second_node_position))
                logging.info(f"Select axon recording point ({connection_desc}): second Ranvier node in segment {i} (position {second_node_position:.1f}μm)")
            
            current_length = section_end
            
            # If both nodes are found, can exit early
            if first_node_section_idx is not None and second_node_section_idx is not None:
                break
        
        # If two nodes are found, record them
        if first_node_section_idx is not None and second_node_section_idx is not None:
            logging.info(f"Two Ranvier nodes found: first in segment {first_node_section_idx} (position {first_node_position:.1f}μm), second in segment {second_node_section_idx} (position {second_node_position:.1f}μm)")
        elif first_node_section_idx is not None:
            logging.warning(f"Only first Ranvier node found (segment {first_node_section_idx}), second node exceeds axon length ({second_node_position:.1f}μm > {total_length:.1f}μm)")
            # If only first Ranvier node found, use first Ranvier node and axon terminal (or further segments) to calculate conduction velocity
            # Find axon terminal or furthest segment
            if num_sections >= 2:
                # Use first Ranvier node and axon terminal (last segment)
                terminal_idx = num_sections - 1
                recording_points.append((terminal_idx, f"{connection_desc} Axon Terminal (pos={total_length:.1f}μm)", 0.5, total_length))
                logging.info(f"Use first Ranvier node and axon terminal (segment {terminal_idx}) to calculate conduction velocity")
            else:
                # If only one segment, use first segment after AIS (if exists)
                if num_sections >= 2:
                    recording_points.append((1, f"{connection_desc} Axon Post-AIS-1", 0.5, None))
        else:
            logging.warning(f"No Ranvier node position found, axon may be too short (total length: {total_length:.1f}μm, first node position: {first_node_position:.1f}μm)")
            if num_sections >= 2:
                recording_points.append((1, f"{connection_desc} Axon Post-AIS-1", 0.5, None))
            if num_sections >= 3:
                recording_points.append((2, f"{connection_desc} Axon Post-AIS-2", 0.5, None))
    else:
        logging.warning("No axon segments to record")
    
    return recording_points


def run_dedicated_conduction_probe(pre_cell, axon_sections, recording_points, config, pre_type='pyramidal'):
    """Run a short, isolated stimulation to measure conduction velocity between the first two nodes.
    
    Parameters:
        pre_cell: Presynaptic neuron cell object
        axon_sections: List of axon sections
        recording_points: List of recording point information
        config: Simulation configuration object
        pre_type: Presynaptic neuron type ('pyramidal' or 'interneuron')
    """
    try:
        if not axon_sections or not isinstance(axon_sections, list) or len(axon_sections) < 2:
            return None
        if not recording_points:
            return None

        parsed_points = [_parse_recording_point(p) for p in recording_points]
        first_node = next((p for p in parsed_points if 'node-1' in p[1].lower()), None)
        second_node = next((p for p in parsed_points if 'node-2' in p[1].lower()), None)
        if not first_node or not second_node:
            return None

        def clamp_pos(value):
            return min(max(value, 0.0), 1.0)

        first_idx, _, first_rel, first_abs = first_node
        second_idx, _, second_rel, second_abs = second_node

        if first_idx >= len(axon_sections) or second_idx >= len(axon_sections):
            return None

        t_vec = h.Vector()
        t_vec.record(h._ref_t)
        v_soma = h.Vector()
        v_soma.record(pre_cell.soma(0.5)._ref_v)

        v_node1 = h.Vector()
        v_node1.record(axon_sections[first_idx](clamp_pos(first_rel))._ref_v)
        v_node2 = h.Vector()
        v_node2.record(axon_sections[second_idx](clamp_pos(second_rel))._ref_v)

        # Use cell-type specific stimulation parameters
        # Use cell-type specific stimulation parameters (using global config)
        if pre_type == 'interneuron':
            probe_stim_dur = STIM_DUR_INTERNEURON
            probe_stim_amp = STIM_AMP_INTERNEURON
        else:  # pyramidal
            probe_stim_dur = STIM_DUR_PYRAMIDAL
            probe_stim_amp = STIM_AMP_PYRAMIDAL

        probe_stim = h.IClamp(pre_cell.soma(0.5))
        probe_stim.delay = getattr(config, 'stim_start', 25.0)
        probe_stim.dur = probe_stim_dur
        probe_stim.amp = probe_stim_amp

        v_init = getattr(config, 'v_init', -65.0)
        probe_tstop = probe_stim.delay + probe_stim.dur + 20.0

        h.finitialize(v_init)
        h.continuerun(probe_tstop)

        t_np = np.array(t_vec)
        soma_np = np.array(v_soma)
        node1_np = np.array(v_node1)
        node2_np = np.array(v_node2)

        probe_stim.amp = 0.0
        del probe_stim

        soma_aps = detect_ap_events(t_np, soma_np, threshold=-40, neuron_type="probe_soma")
        node1_aps = detect_ap_events(t_np, node1_np, threshold=-40, neuron_type="probe_node1")
        node2_aps = detect_ap_events(t_np, node2_np, threshold=-40, neuron_type="probe_node2")
        if not soma_aps or not node1_aps or not node2_aps:
            return None

        conduction_time = node2_aps[0]['time'] - node1_aps[0]['time']
        if conduction_time <= 0:
            return None

        if first_abs is not None and second_abs is not None:
            distance = abs(second_abs - first_abs)
        else:
            distance = abs(conduction_time) * 500.0

        if distance <= 0:
            return None

        velocity_ms = distance / conduction_time
        velocity = velocity_ms / 1000.0
        if velocity <= 0:
            return None

        return {
            'velocity': velocity,
            'conduction_time': conduction_time,
            'conduction_distance': distance,
            'method': 'dedicated_probe'
        }
    except Exception as exc:
        logging.warning(f"Dedicated conduction probe failed: {exc}")
        return None


def simulate_connection(pre_type, post_type, config, myelin_params, repeat_index=None):
    """Simulate connection between two neurons"""
    try:
        print(f"    [simulate_connection] 已进入，{pre_type}->{post_type}（预计需数分钟，请稍候）...")
        # Check if it is I-P connection
        is_i_p_connection = (pre_type == 'interneuron' and post_type == 'pyramidal')
        
        # Record original parameters, and add parameter random variation
        original_params = {}
        varied_params_dict = {}

        # If MyelinParameters object, handle special case
        if isinstance(myelin_params, MyelinParameters):
            # Save original parameters
            original_params = myelin_params.get_all_parameters()
            # Get varied parameters but do not modify original object
            # Pass repeat_index to ensure different variations for each repeat
            varied_params_dict = add_parameter_variation(original_params, repeat_index=repeat_index, variation_seed_offset=0)

        # Initialize NEURON
        print(f"    [simulate_connection] 加载 NEURON stdrun...")
        h.load_file('stdrun.hoc')
        # ParallelContext (optional)
        # If disabled, keep pc=None and skip set_maxstep logic.
        pc = None
        if ENABLE_PARALLEL_CONTEXT:
            # Use a single ParallelContext instance throughout this run.
            # This helps ensure pc.set_maxstep actually affects NetCon event scheduling.
            try:
                pc = h.ParallelContext()
            except Exception:
                pc = None
        # Ensure NEURON time step matches config (for consistent sampling across sections)
        if hasattr(config, "dt"):
            try:
                h.dt = float(config.dt)
                try:
                    h.steps_per_ms = 1.0 / h.dt
                except Exception:
                    pass
            except Exception:
                pass

        # Get morphology files
        pre_morph_file = None
        post_morph_file = None

        # Use fixed morphology file combinations, ensure complete determinism - use full path
        fixed_combinations = {}
        if hasattr(config, 'morphology_data') and config.morphology_data:
            pyr_files = config.morphology_data.get('pyramidal', [])
            int_files = config.morphology_data.get('interneuron', [])
            
            if pyr_files and int_files:
                fixed_combinations = {
                    ('pyramidal', 'pyramidal'): (pyr_files[0], pyr_files[1] if len(pyr_files) > 1 else pyr_files[0]),
                    ('pyramidal', 'interneuron'): (pyr_files[0], int_files[0]),
                    ('interneuron', 'pyramidal'): (int_files[1] if len(int_files) > 1 else int_files[0], pyr_files[0]),
                    ('interneuron', 'interneuron'): (int_files[1] if len(int_files) > 1 else int_files[0], int_files[0])
                }
        
        # Fallback to original filenames if morphology_data is not available
        if not fixed_combinations:
            fixed_combinations = {
                ('pyramidal', 'pyramidal'): ('c10261.CNG.swc', 'c11471.CNG.swc'),
                ('pyramidal', 'interneuron'): ('c10261.CNG.swc', 'TF35-Axo-axonic-cell.CNG.swc'),
                ('interneuron', 'pyramidal'): ('DL43j_LK.CNG.swc', 'c11471.CNG.swc'),
                ('interneuron', 'interneuron'): ('DL43j_LK.CNG.swc', 'TF35-Axo-axonic-cell.CNG.swc')
            }
        
        connection_key = (pre_type, post_type)
        if connection_key in fixed_combinations:
            pre_morph_file, post_morph_file = fixed_combinations[connection_key]
            logging.info(f"Use fixed morphology combination: {pre_type}->{post_type} = {pre_morph_file} -> {post_morph_file}")
        else:
            # If connection type not in fixed combinations, use default files
            logging.warning(f"No fixed combination found for connection type {connection_key}, use default files")
            pre_morph_file = None
            post_morph_file = None

        # If no morphology file specified, use default file
        if pre_morph_file is None:
            pre_morph_file = config.get_default_morphology(pre_type)

        if post_morph_file is None:
            post_morph_file = config.get_default_morphology(post_type)

        # logging.info(f"Morphology file: {pre_type}={pre_morph_file}, {post_type}={post_morph_file}")

        # Create neuron - support fast ball-and-stick mode for debug
        print(f"    [simulate_connection] 创建 pre 细胞 ({pre_morph_file})...")
        if USE_BALL_STICK_MODEL:
            pre_cell = create_ball_stick_cell(pre_morph_file, config)
        else:
            pre_cell = create_detailed_cell(pre_morph_file, 'normal', config)
        print(f"    [simulate_connection] 创建 post 细胞 ({post_morph_file})...")
        if USE_BALL_STICK_MODEL:
            post_cell = create_ball_stick_cell(post_morph_file, config)
        else:
            post_cell = create_detailed_cell(post_morph_file, 'normal', config)

        # Save morphology file path to neuron object
        pre_cell.morph_file = pre_morph_file
        post_cell.morph_file = post_morph_file

        # ECS coupling is geometry-driven:
        # different neuronal sections can fall into different CA1 layers (SO/SP/SR/SLM),
        # and each layer uses its own Section_1 volume-factor path for the same repeat index.

        # Apply myelin parameters (with variation)
        if isinstance(myelin_params, MyelinParameters) and varied_params_dict:
            # If there are varied parameters, apply varied parameters
            pre_myelin = copy.deepcopy(myelin_params)
            post_myelin = copy.deepcopy(myelin_params)
            if _rev_flags.fixed_import() and _rev_flags.pair_myelin_from_morph():
                # Revision: the object handed in was built without a morphology file, i.e. with
                # d = 1.0 um and the pyramidal coefficient (80 d) for both cells whatever their
                # type.  Here each cell gets the calibre and internode coefficient of its own
                # reconstruction and type, as in the branch without parameter variation below and
                # as in Section_5/6.  NIMG_REV_PAIR_MYELIN_FROM_MORPH=0 keeps the copies above.
                _rev_myelin_kw = dict(
                    layers=myelin_params.layers, thickness=myelin_params.thickness,
                    integrity=myelin_params.integrity if myelin_params.integrity is not None else 1.0,
                    myelin_index_override=getattr(myelin_params, 'myelin_index_override', None),
                )
                pre_myelin = MyelinParameters(
                    cell_type=pre_type, morph_file=getattr(pre_cell, '_rev_morph_path', pre_morph_file), **_rev_myelin_kw)
                post_myelin = MyelinParameters(
                    cell_type=post_type, morph_file=getattr(post_cell, '_rev_morph_path', post_morph_file), **_rev_myelin_kw)

            # Apply different variation to each neuron to increase statistical difference
            print(f"    [simulate_connection] 对 pre 细胞应用髓鞘 (apply_myelin_to_cell)，轴突段多时可能较慢...")
            pre_final_cm, pre_final_gi = apply_myelin_to_cell(pre_cell, pre_myelin, config, params_override=varied_params_dict, pre_type=pre_type, post_type=post_type)
            print(f"    [simulate_connection] pre 髓鞘应用完成")

            # Create new variation for post-neuron
            # Use offset=1 to ensure different variation from pre-neuron
            post_varied_params = add_parameter_variation(original_params, repeat_index=repeat_index, variation_seed_offset=1)
            print(f"    [simulate_connection] 对 post 细胞应用髓鞘 (apply_myelin_to_cell)...")
            post_final_cm, post_final_gi = apply_myelin_to_cell(post_cell, post_myelin, config, params_override=post_varied_params, pre_type=pre_type, post_type=post_type)
            print(f"    [simulate_connection] post 髓鞘应用完成")
            
            # Apply dynamic resting potential based on myelin layers
            # Apply to pre-neuron (presynaptic)
            print(f"    [simulate_connection] 计算 pre 静息电位 (calculate_dynamic_resting_potential)...", flush=True)
            pre_v_rest = calculate_dynamic_resting_potential(
                myelin_layers=pre_myelin.layers,
                base_v_rest=config.v_init,
                cell_type=pre_type,
                cell=pre_cell,
                repeat_index=repeat_index
            )
            print(f"    [simulate_connection] 对 pre 应用静息电位 (apply_resting_potential_to_cell)...", flush=True)
            apply_resting_potential_to_cell(
                pre_cell, pre_v_rest, pre_type,
                myelin_layers=pre_myelin.layers, repeat_index=repeat_index, base_v_rest=config.v_init
            )
            print(f"    [simulate_connection] pre 静息电位完成", flush=True)
            
            # Apply to post-neuron (postsynaptic)
            print(f"    [simulate_connection] 计算 post 静息电位...", flush=True)
            post_v_rest = calculate_dynamic_resting_potential(
                myelin_layers=post_myelin.layers,
                base_v_rest=config.v_init,
                cell_type=post_type,
                cell=post_cell,
                repeat_index=repeat_index
            )
            print(f"    [simulate_connection] 对 post 应用静息电位...", flush=True)
            apply_resting_potential_to_cell(
                post_cell, post_v_rest, post_type,
                myelin_layers=post_myelin.layers, repeat_index=repeat_index, base_v_rest=config.v_init
            )
            print(f"    [simulate_connection] post 静息电位完成", flush=True)
            
            # Record parameter variation information
            connection_name = f"{pre_type}_to_{post_type}"
            
            # Add actual Q-D parameters to varied parameters dictionary (myelin segment parameters)
            if pre_final_cm is not None and pre_final_gi is not None:
                varied_params_dict['actual_cm'] = pre_final_cm
                varied_params_dict['actual_gi'] = pre_final_gi
                # Add clearer parameter names
                varied_params_dict['myelin segment membrane capacitance_QD calculation'] = pre_final_cm
                varied_params_dict['myelin segment ion conductance_QD calculation'] = pre_final_gi
            
            print(f"    [simulate_connection] 写入参数变异日志 (log_parameter_variation)...", flush=True)
            log_parameter_variation(pre_type, post_type, myelin_params.layers, original_params, 
                                  varied_params_dict, config.sim_time, config.save_dir, 
                                  connection_name=connection_name)
            print(f"    [simulate_connection] 参数变异日志完成", flush=True)
        else:
            # Directly apply original myelin parameters, but need to create myelin parameters with morphology file information for each neuron but need to create myelin parameters with morphology file information for each neuron
            if isinstance(myelin_params, MyelinParameters):
                # Create myelin parameters with morphology file information for pre-neuron
                pre_myelin = MyelinParameters(
                    layers=myelin_params.layers,
                    thickness=myelin_params.thickness,
                    integrity=myelin_params.integrity if myelin_params.integrity is not None else 1.0,
                    cell_type=pre_type,
                    morph_file=pre_morph_file,
                    myelin_index_override=getattr(myelin_params, 'myelin_index_override', None)
                )
                # Create myelin parameters with morphology file information for post-neuron
                post_myelin = MyelinParameters(
                    layers=myelin_params.layers,
                    thickness=myelin_params.thickness,
                    integrity=myelin_params.integrity if myelin_params.integrity is not None else 1.0,
                    cell_type=post_type,
                    morph_file=post_morph_file,
                    myelin_index_override=getattr(myelin_params, 'myelin_index_override', None)
                )
                pre_final_cm, pre_final_gi = apply_myelin_to_cell(pre_cell, pre_myelin, config, pre_type=pre_type, post_type=post_type)
                post_final_cm, post_final_gi = apply_myelin_to_cell(post_cell, post_myelin, config, pre_type=pre_type, post_type=post_type)
                
                # Apply dynamic resting potential based on myelin layers
                pre_v_rest = calculate_dynamic_resting_potential(
                    myelin_layers=pre_myelin.layers,
                    base_v_rest=config.v_init,
                    cell_type=pre_type,
                    cell=pre_cell,
                    repeat_index=repeat_index
                )
                apply_resting_potential_to_cell(
                    pre_cell, pre_v_rest, pre_type,
                    myelin_layers=pre_myelin.layers, repeat_index=repeat_index, base_v_rest=config.v_init
                )
                
                post_v_rest = calculate_dynamic_resting_potential(
                    myelin_layers=post_myelin.layers,
                    base_v_rest=config.v_init,
                    cell_type=post_type,
                    cell=post_cell,
                    repeat_index=repeat_index
                )
                apply_resting_potential_to_cell(
                    post_cell, post_v_rest, post_type,
                    myelin_layers=post_myelin.layers, repeat_index=repeat_index, base_v_rest=config.v_init
                )
            else:
                # If not MyelinParameters object, directly apply
                pre_final_cm, pre_final_gi = apply_myelin_to_cell(pre_cell, myelin_params, config, pre_type=pre_type, post_type=post_type)
                post_final_cm, post_final_gi = apply_myelin_to_cell(post_cell, myelin_params, config, pre_type=pre_type, post_type=post_type)
                
                # Apply dynamic resting potential if myelin_params has layers attribute
                if hasattr(myelin_params, 'layers'):
                    pre_v_rest = calculate_dynamic_resting_potential(
                        myelin_layers=myelin_params.layers,
                        base_v_rest=config.v_init,
                        cell_type=pre_type,
                        cell=pre_cell,
                        repeat_index=repeat_index
                    )
                    apply_resting_potential_to_cell(
                        pre_cell, pre_v_rest, pre_type,
                        myelin_layers=myelin_params.layers, repeat_index=repeat_index, base_v_rest=config.v_init
                    )
                    
                    post_v_rest = calculate_dynamic_resting_potential(
                        myelin_layers=myelin_params.layers,
                        base_v_rest=config.v_init,
                        cell_type=post_type,
                        cell=post_cell,
                        repeat_index=repeat_index
                    )
                    apply_resting_potential_to_cell(
                        post_cell, post_v_rest, post_type,
                        myelin_layers=myelin_params.layers, repeat_index=repeat_index, base_v_rest=config.v_init
                    )

        print(f"    [simulate_connection] 建立连接：选择轴突记录点、创建突触、运行仿真...", flush=True)
        # Determine connection type
        if pre_type == 'pyramidal' and post_type == 'pyramidal':
            connection_type = "P-P"
        elif pre_type == 'pyramidal' and post_type == 'interneuron':
            connection_type = "P-I"
        elif pre_type == 'interneuron' and post_type == 'pyramidal':
            connection_type = "I-P"
        elif pre_type == 'interneuron' and post_type == 'interneuron':
            connection_type = "I-I"
        else:
            connection_type = "P-P"  # Default value

        # Get final used cm and gi values (using values returned by function)
        try:
            final_cm = pre_final_cm
            final_gi = pre_final_gi
        except NameError:
            final_cm = None
            final_gi = None

        # Print final used cm and gi
        if final_cm is not None and final_gi is not None:
            logging.info(f"Final used cm and gi: cm={final_cm}, gi={final_gi}")
        else:
            logging.info(f"Final used cm and gi: cm=unknown, gi=unknown")

        axon_sections = []
        recording_points_cache = []
        if hasattr(pre_cell, 'axon'):
            if isinstance(pre_cell.axon, list):
                axon_sections = pre_cell.axon
            else:
                try:
                    axon_sections = list(pre_cell.axon)
                except TypeError:
                    axon_sections = [pre_cell.axon]

        if axon_sections:
            print(f"    [simulate_connection] 选择轴突记录点 (select_axon_recording_points)...", flush=True)
            # Prefer real node positions stored by apply_myelin_to_cell (if available) to avoid PAS-only internode selection.
            if hasattr(pre_cell, "node_positions") and pre_cell.node_positions:
                config.node_positions_override = pre_cell.node_positions
                if (getattr(pre_cell, "_rev_chain", None) is not None and _rev_flags.pair_output_at_last_node()
                        and len(pre_cell.node_positions) >= 2):
                    # Revision: the two recorded nodes are the first and the LAST node of the chain;
                    # the last node is the release site (NetCon source below takes the most distal
                    # recorded node).  As copied, the first two nodes were used, i.e. release was
                    # triggered one internode away from the start of the chain.
                    config.node_positions_override = [pre_cell.node_positions[0], pre_cell.node_positions[-1]]
            recording_points_cache = select_axon_recording_points(
                axon_sections, config, pre_type=pre_type, post_type=post_type,
                myelin_params=myelin_params, params_override=varied_params_dict
            )
            # Clean override to avoid cross-call leakage
            if hasattr(config, "node_positions_override"):
                try:
                    delattr(config, "node_positions_override")
                except Exception:
                    config.node_positions_override = None
            print(f"    [simulate_connection] 轴突记录点完成", flush=True)
        else:
            recording_points_cache = []

        print(f"    [simulate_connection] 运行传导探针 (run_dedicated_conduction_probe)...", flush=True)
        dedicated_probe_result = run_dedicated_conduction_probe(
            pre_cell,
            axon_sections if len(axon_sections) >= 2 else [],
            recording_points_cache,
            config,
            pre_type=pre_type
        )
        print(f"    [simulate_connection] 传导探针完成，创建突触 (create_synapse)...", flush=True)
        # Create synapse connection
        # Pass varied_params_dict and myelin_params to apply biological variation and dynamic reversal potential
        syn, weight, syn_section, syn_location = create_synapse(post_cell, pre_type, post_type, config, 
                                                                 varied_params_dict=varied_params_dict, 
                                                                 myelin_params=myelin_params,
                                                                 pre_cell=pre_cell,
                                                                 repeat_index=repeat_index)

        # Create stimulator with cell-type specific parameters
        stims = []
        stim_times = list(STIM_TIMES_MS)
        
        # Set stimulation parameters based on presynaptic neuron type (using global config)
        if pre_type == 'interneuron':
            stim_dur = STIM_DUR_INTERNEURON
            stim_amp = STIM_AMP_INTERNEURON
        else:  # pyramidal
            stim_dur = STIM_DUR_PYRAMIDAL
            stim_amp = STIM_AMP_PYRAMIDAL
        
        for stim_time in stim_times:
            stim = h.IClamp(pre_cell.soma(0.5))
            stim.delay = stim_time
            stim.dur = stim_dur
            stim.amp = stim_amp
            stims.append(stim)

        # Create synapse connection
        # Use the most distal HH (Ranvier node) axon section as NetCon event
        # source so that conduction delays are preserved.  Strategy:
        #   1. Try recording-point candidates that carry a "node" label AND
        #      actually have HH mechanism (label can be stale after internode
        #      length changes).
        #   2. If none found, walk backwards from the axon terminal (section
        #      n-1, n-2, …) until we find a section with HH mechanism.
        #   3. Only fall back to soma if the entire axon has no HH section.
        pre_sec = pre_cell.soma
        netcon_source_x = 0.5
        threshold = -55.0
        netcon_source_mode = "soma_default"
        if dedicated_probe_result is None:
            logging.warning(
                "Dedicated conduction probe failed; NetCon still uses distal axon HH if available "
                "(probe result does not gate NetCon placement)."
            )
        if axon_sections and recording_points_cache:
            try:
                # --- Phase 1: verified recording-point candidates ---
                node_candidates = []
                for point_info in recording_points_cache:
                    idx, point_type, rel_pos, abs_pos = _parse_recording_point(point_info)
                    if idx >= len(axon_sections):
                        continue
                    if 'node' in str(point_type).lower():
                        candidate_sec = axon_sections[idx]
                        candidate_rel = min(max(float(rel_pos), 0.0), 1.0)
                        candidate_sec.push()
                        has_hh = _hh_has_at(candidate_sec, candidate_rel)
                        h.pop_section()
                        if not has_hh:
                            logging.warning(
                                f"NetCon candidate sec_idx={idx} rel={candidate_rel:.3f} "
                                f"labelled as '{point_type}' but has NO HH mechanism — skipping"
                            )
                            continue
                        score = float(abs_pos) if abs_pos is not None else float(idx)
                        node_candidates.append((score, idx, rel_pos))

                if node_candidates:
                    node_candidates.sort(key=lambda x: x[0])
                    _, src_idx, src_rel = node_candidates[-1]
                    src_rel = min(max(float(src_rel), 0.0), 1.0)
                    pre_sec = axon_sections[src_idx]
                    netcon_source_x = src_rel
                    threshold = _netcon_release_threshold_for(pre_type)
                    netcon_source_mode = "distal_axon_node"
                    logging.info(
                        f"NetCon source switched to distal axon node: sec_idx={src_idx}, rel={src_rel:.3f}, threshold={threshold}"
                    )
                else:
                    # --- Phase 2: walk backwards from terminal to find nearest HH section ---
                    found_hh = False
                    for back_idx in range(len(axon_sections) - 1, -1, -1):
                        sec = axon_sections[back_idx]
                        sec.push()
                        has_hh = _hh_has(sec)
                        h.pop_section()
                        if has_hh:
                            pre_sec = sec
                            netcon_source_x = 0.5
                            threshold = _netcon_release_threshold_for(pre_type)
                            found_hh = True
                            netcon_source_mode = "distal_axon_hh_scan"
                            logging.info(
                                f"NetCon source: backward scan found HH at axon sec_idx={back_idx}, "
                                f"rel=0.500, threshold={threshold}"
                            )
                            break
                    if not found_hh:
                        if NETCON_ALLOW_SOMA_FALLBACK:
                            netcon_source_mode = "soma_fallback"
                            logging.warning(
                                "No HH section in entire axon — using soma as NetCon source (threshold=-55)"
                            )
                        else:
                            netcon_source_mode = "disabled_no_distal_hh"
                            threshold = float(NETCON_DISABLE_THRESHOLD_MV)
                            logging.warning(
                                "No HH section in entire axon — NetCon disabled (NETCON_ALLOW_SOMA_FALLBACK=False)"
                            )
            except Exception as e:
                if NETCON_ALLOW_SOMA_FALLBACK:
                    logging.warning(f"Failed to switch NetCon source to axon node, fallback to soma: {e}")
                else:
                    threshold = float(NETCON_DISABLE_THRESHOLD_MV)
                    netcon_source_mode = "disabled_selection_error"
                    logging.warning(
                        f"Failed to switch NetCon source to axon node; NetCon disabled: {e}"
                    )
        elif axon_sections:
            try:
                found_hh = False
                for back_idx in range(len(axon_sections) - 1, -1, -1):
                    sec = axon_sections[back_idx]
                    sec.push()
                    has_hh = _hh_has(sec)
                    h.pop_section()
                    if has_hh:
                        pre_sec = sec
                        netcon_source_x = 0.5
                        threshold = _netcon_release_threshold_for(pre_type)
                        found_hh = True
                        netcon_source_mode = "distal_axon_hh_scan"
                        break
                if not found_hh and not NETCON_ALLOW_SOMA_FALLBACK:
                    threshold = float(NETCON_DISABLE_THRESHOLD_MV)
                    netcon_source_mode = "disabled_no_distal_hh"
            except Exception:
                if not NETCON_ALLOW_SOMA_FALLBACK:
                    threshold = float(NETCON_DISABLE_THRESHOLD_MV)
                    netcon_source_mode = "disabled_selection_error"
        elif not NETCON_ALLOW_SOMA_FALLBACK:
            threshold = float(NETCON_DISABLE_THRESHOLD_MV)
            netcon_source_mode = "disabled_no_axon"

        delay = 0.5
        synapse_nc_delay_hint = float(delay)
        pre_sec.push()
        nc = h.NetCon(pre_sec(netcon_source_x)._ref_v, syn, threshold, delay, weight)
        # NEURON parallel event scheduling note:
        # When using CVode + ParallelContext, events can appear "out of order"
        # unless pc.set_maxstep is called *after* NetCon.delay is assigned.
        # ParallelContext maxstep (optional)
        # If ENABLE_PARALLEL_CONTEXT is False, we skip this entirely.
        try:
            # Explicitly set delay again to satisfy NEURON's ordering requirement.
            nc.delay = delay
            if pc is not None:
                conservative = float(delay) * 0.1
                dt = float(getattr(h, "dt", conservative))
                maxstep = min(max(1e-9, conservative), max(1e-9, dt))
                pc.set_maxstep(maxstep)
                msg = (
                    f"[PC] set_maxstep={maxstep:.6g} after NetCon.delay={float(nc.delay):.3f} "
                    f"(delay*0.1, dt={dt:.6g})"
                )
                print(msg)
                logging.info(msg)
        except Exception as e:
            msg = f"[PC] set_maxstep failed: {e}"
            print(msg)
            logging.warning(msg)
        h.pop_section()

        # set recording
        t = h.Vector()
        t.record(h._ref_t)

        v_pre = h.Vector()
        v_pre.record(pre_cell.soma(0.5)._ref_v)

        # Record the voltage at the NetCon source node (the distal axon node that
        # actually gates synaptic release). This lets us compute the terminal AP
        # peak and the *true* synaptic transmission success against the NetCon
        # release threshold, instead of the misleading conduction-velocity proxy.
        netcon_release_threshold = float(threshold)
        v_netcon_src = h.Vector()
        try:
            pre_sec.push()
            v_netcon_src.record(pre_sec(netcon_source_x)._ref_v)
            h.pop_section()
        except Exception as _e:
            logging.warning(f"Failed to record NetCon source voltage: {_e}")
            v_netcon_src = None

        v_post = h.Vector()
        # Record PSP at synapse location (dendrite or soma) for accurate measurement
        # PSP at synapse location is more accurate than at soma due to dendritic attenuation
        # [REV] The Methods state that PSPs are recorded at the postsynaptic soma.  The copied code
        # records at the synapse site and calls spikes found in that trace "post soma AP".  With
        # the corrected import the trace used for the PSP metrics and the postsynaptic spike count
        # is the somatic potential (NIMG_REV_PAIR_PSP_AT_SOMA=1); the potential at the other of the
        # two places is recorded as a diagnostic.
        _rev_psp_at_soma = bool(_rev_flags.fixed_import() and _rev_flags.pair_psp_at_soma())
        _rev_v_post_other = h.Vector()
        if _rev_psp_at_soma:
            v_post.record(post_cell.soma(0.5)._ref_v)
            _rev_v_post_other.record(syn_section(syn_location)._ref_v)
        else:
            syn_section.push()
            v_post.record(syn_section(syn_location)._ref_v)
            h.pop_section()
            _rev_v_post_other.record(post_cell.soma(0.5)._ref_v)

        # record axon voltage
        axon_vs = []
        axon_point_types = []  # store type description of recording points
        if axon_sections:
            if not recording_points_cache:
                recording_points_cache = select_axon_recording_points(
                    axon_sections, config, pre_type=pre_type, post_type=post_type,
                    myelin_params=myelin_params, params_override=varied_params_dict
                )
            try:
                for point_info in recording_points_cache:
                    idx, point_type, rel_pos, _ = _parse_recording_point(point_info)
                    if idx >= len(axon_sections):
                        continue
                    rel_pos = min(max(rel_pos, 0.0), 1.0)
                    v = h.Vector()
                    v.record(axon_sections[idx](rel_pos)._ref_v)
                    axon_vs.append(v)
                    axon_point_types.append(point_type)

                    section = axon_sections[idx]
                    section.push()
                    pos_section = rel_pos
                    has_hh = _hh_has_at(section, pos_section)
                    has_pas = hasattr(section(pos_section), 'pas')
                    if has_hh:
                        logging.info(f"  - {point_type} is Ranvier node (has HH mechanism)")
                    else:
                        logging.warning(f"  - {point_type} is not Ranvier node (no HH mechanism, has PAS mechanism: {has_pas})")
                    h.pop_section()
            except Exception as e:
                logging.error(f"Error recording axon voltage: {str(e)}")
        elif hasattr(pre_cell, 'axon'):
            try:
                v = h.Vector()
                v.record(pre_cell.axon(0.5)._ref_v)
                axon_vs.append(v)
                axon_point_types = ["AIS"]
                axon_sections = [pre_cell.axon]
            except Exception as e:
                logging.error(f"Error recording axon voltage (single axon section): {str(e)}")

        # Revision: potential at the centre of every node of the presynaptic chain; conduction from
        # the first to the last node is evaluated from these traces after the run.
        _rev_node_vecs = []
        _rev_chain_pre = getattr(pre_cell, "_rev_chain", None)
        if _rev_chain_pre is not None:
            for _rev_sec in _rev_chain_pre["nodes"]:
                _rev_vec = h.Vector()
                _rev_vec.record(_rev_sec(0.5)._ref_v)
                _rev_node_vecs.append(_rev_vec)

        # record all segments' imem, for subsequent LFPy calculation
        pre_imem_vectors = []  # store pre_cell all segments' imem recording
        post_imem_vectors = []  # store post_cell all segments' imem recording
        pre_imem_segments = []  # store corresponding segment information
        post_imem_segments = []  # store corresponding segment information
        
        # Enable fast_imem before segment-wise recording so that seg._ref_imem exists.
        # For debugging stability, this can be disabled to avoid CVode+ParallelContext
        # event scheduling issues.
        if ENABLE_CVODE_FAST_IMEM_FOR_IMEM_RECORDING:
            try:
                cv = h.CVode()
                cv.use_fast_imem(1)
                # Some NEURON builds only expose imem pointers after activating CVode.
                # [REV] This call makes every Section_3 run a variable-step (CVode) integration,
                # whereas the Methods state a fixed step of 0.025 ms.  NIMG_REV_PAIR_FIXED_STEP=1
                # keeps the fixed-step method (i_membrane_ is available with use_fast_imem alone).
                try:
                    cv.active(0 if _rev_flags.pair_fixed_step() else 1)
                except Exception:
                    pass
                # [REV] tolerances for convergence tests (NEURON defaults when the variables are unset)
                try:
                    if (not _rev_flags.pair_fixed_step()) and _rev_flags.pair_cvode_atol() is not None:
                        cv.atol(float(_rev_flags.pair_cvode_atol()))
                    if (not _rev_flags.pair_fixed_step()) and _rev_flags.pair_cvode_rtol() is not None:
                        cv.rtol(float(_rev_flags.pair_cvode_rtol()))
                    logging.info(f"[REV] CVode active={cv.active()} atol={cv.atol()} rtol={cv.rtol()} h.dt={h.dt}")
                except Exception as _e:
                    logging.warning(f"[REV] could not set CVode tolerances: {_e}")
                # Re-apply ParallelContext maxstep AFTER enabling CVode fast_imem.
                # This avoids the "Event arrived out of order" warning when CVode
                # changes the internal event scheduling state.
                try:
                    if pc is not None:
                        conservative = float(delay) * 0.1
                        dt_local = float(getattr(h, "dt", conservative))
                        maxstep_local = min(max(1e-9, conservative), max(1e-9, dt_local))
                        pc.set_maxstep(maxstep_local)
                        print(f"[PC] re-set_maxstep={maxstep_local:.6g} after cv.use_fast_imem")
                        logging.info(f"[PC] re-set_maxstep={maxstep_local:.6g} after cv.use_fast_imem")
                except Exception:
                    pass
                logging.info("Enabled CVode fast_imem=1 (and tried cv.active=1) for segment-wise imem recording")
            except Exception as e:
                logging.warning(f"Could not enable CVode fast_imem=1: {e}")
        else:
            logging.info("Skip CVode fast_imem enabling (debug) to stabilize ParallelContext event ordering")

        # Revision: i_membrane_ is the current of a whole NEURON segment (nA).  The loops below take
        # one sample per 3-D interval at the segment that contains the interval's midpoint, so a
        # segment that spans k intervals is entered k times (and one that contains no midpoint not
        # at all).  With the corrected import every segment is recorded once and its current is
        # spread over the intervals it covers (revcore.pair_cell.SegmentCurrents); the matrix handed
        # on has the same layout (one row per 3-D interval, sections in all_sections order).
        _rev_seg_pre = None
        _rev_seg_post = None
        if _rev_flags.fixed_import():
            _rev_seg_pre = _rev_pair.SegmentCurrents(pre_cell.all_sections)
            _rev_seg_post = _rev_pair.SegmentCurrents(post_cell.all_sections)
            pre_imem_vectors = _rev_seg_pre.vectors
            post_imem_vectors = _rev_seg_post.vectors
            logging.info(
                f"[REV] segment currents: pre {_rev_seg_pre.n_segments} segments -> {_rev_seg_pre.n_intervals} intervals, "
                f"post {_rev_seg_post.n_segments} segments -> {_rev_seg_post.n_intervals} intervals"
            )

        try:
            # record pre_cell all segments' imem
            pre_failed = 0
            pre_first_err = None
            logging.info("Start recording pre_cell's imem...")
            for sec in ([] if _rev_seg_pre is not None else pre_cell.all_sections):
                sec.push()
                # IMPORTANT:
                n3d = int(h.n3d(sec=sec))
                if n3d < 2:
                    h.pop_section()
                    continue
                sec_L = float(getattr(sec, "L", 0.0))
                if sec_L <= 0:
                    h.pop_section()
                    continue

                for j in range(n3d - 1):
                    try:
                        # segment midpoint in arc-length coordinates -> map to sec(x)
                        s0 = float(h.arc3d(j, sec=sec))
                        s1 = float(h.arc3d(j + 1, sec=sec))
                        s_mid = 0.5 * (s0 + s1)
                        x_mid = s_mid / sec_L if sec_L > 0 else 0.5
                        x_mid = min(max(x_mid, 1e-9), 1.0 - 1e-9)
                        seg = sec(x_mid)

                        imem_vec = h.Vector()
                        imem_vec.record(seg._ref_i_membrane_)
                        pre_imem_vectors.append(imem_vec)
                        pre_imem_segments.append((sec, j, n3d - 1))
                    except Exception as e:
                        pre_failed += 1
                        if pre_first_err is None:
                            pre_first_err = repr(e)
                h.pop_section()
            logging.info(f"Recorded {len(pre_imem_vectors)} segments' imem for pre_cell")
            if len(pre_imem_vectors) == 0:
                logging.warning(f"Pre_cell imem recording failed for {pre_failed} segments; first_error={pre_first_err}")
                print(f"[imem-debug] pre-cell segment-wise imem failed: pre_failed={pre_failed}, first_error={pre_first_err}", flush=True)
            
            # record post_cell all segments' imem
            post_failed = 0
            post_first_err = None
            logging.info("Start recording post_cell's imem...")
            for sec in ([] if _rev_seg_post is not None else post_cell.all_sections):
                sec.push()
                n3d = int(h.n3d(sec=sec))
                if n3d < 2:
                    h.pop_section()
                    continue
                sec_L = float(getattr(sec, "L", 0.0))
                if sec_L <= 0:
                    h.pop_section()
                    continue

                for j in range(n3d - 1):
                    try:
                        s0 = float(h.arc3d(j, sec=sec))
                        s1 = float(h.arc3d(j + 1, sec=sec))
                        s_mid = 0.5 * (s0 + s1)
                        x_mid = s_mid / sec_L if sec_L > 0 else 0.5
                        x_mid = min(max(x_mid, 1e-9), 1.0 - 1e-9)
                        seg = sec(x_mid)

                        imem_vec = h.Vector()
                        imem_vec.record(seg._ref_i_membrane_)
                        post_imem_vectors.append(imem_vec)
                        post_imem_segments.append((sec, j, n3d - 1))
                    except Exception as e:
                        post_failed += 1
                        if post_first_err is None:
                            post_first_err = repr(e)
                h.pop_section()
            logging.info(f"Recorded {len(post_imem_vectors)} segments' imem for post_cell")
            if len(post_imem_vectors) == 0:
                logging.warning(f"Post_cell imem recording failed for {post_failed} segments; first_error={post_first_err}")
                print(f"[imem-debug] post-cell segment-wise imem failed: post_failed={post_failed}, first_error={post_first_err}", flush=True)
        except Exception as e:
            logging.warning(f"Error recording imem: {str(e)}, will use voltage approximation calculation")
            pre_imem_vectors = []
            post_imem_vectors = []

        # If imem was not available:
        # STRICT mode: raise instead of falling back to soma i_membrane_.
        if len(pre_imem_vectors) == 0:
            print("[imem] pre-cell segment-wise imem=0")
            logging.error(
                f"[imem] pre-cell segment-wise imem recording failed; first_error={locals().get('pre_first_err', None)}"
            )
            if REQUIRE_SEGMENT_WISE_IMEM:
                raise RuntimeError("Segment-wise imem required but pre_imem_vectors is empty.")
            # (kept for future reuse) fallback to soma i_membrane_
            print("[imem] pre-cell falling back to soma i_membrane_ (fallback mode)")
            pre_imem_vectors = []
            v = h.Vector()
            v.record(pre_cell.soma(0.5)._ref_i_membrane_)
            pre_imem_vectors.append(v)
            pre_imem_segments = [(pre_cell.soma, 0, 1)]
            logging.info("Recorded pre_cell soma i_membrane_ as fallback for LFP/imem")

        if len(post_imem_vectors) == 0:
            print("[imem] post-cell segment-wise imem=0")
            logging.error(
                f"[imem] post-cell segment-wise imem recording failed; first_error={locals().get('post_first_err', None)}"
            )
            if REQUIRE_SEGMENT_WISE_IMEM:
                raise RuntimeError("Segment-wise imem required but post_imem_vectors is empty.")
            # (kept for future reuse) fallback to soma i_membrane_
            print("[imem] post-cell falling back to soma i_membrane_ (fallback mode)")
            post_imem_vectors = []
            v = h.Vector()
            v.record(post_cell.soma(0.5)._ref_i_membrane_)
            post_imem_vectors.append(v)
            post_imem_segments = [(post_cell.soma, 0, 1)]
            logging.info("Recorded post_cell soma i_membrane_ as fallback for LFP/imem")

        # run simulation
        tstop_ms = float(getattr(config, "sim_time", SIM_TIME_MS)) or float(SIM_TIME_MS)
        _ckpt_ms = min(float(SIM_TIME_MS), max(20.0, tstop_ms / 5.0)) if ENABLE_TIMESTEP_RESUME else tstop_ms
        _n_chunks = max(1, int(tstop_ms / _ckpt_ms))
        print(f"    [simulate_connection] 开始运行 NEURON 仿真 (tstop={tstop_ms:.0f} ms，分 {_n_chunks} 段，每段约 {_ckpt_ms:.0f} ms)，请稍候...", flush=True)
        # Use dynamic v_init if available (from resting potential adjustment)
        # Calculate based on pre-neuron's myelin layers
        v_init_to_use = config.v_init
        if isinstance(myelin_params, MyelinParameters) and hasattr(myelin_params, 'layers'):
            v_init_to_use = calculate_dynamic_resting_potential(
                myelin_layers=myelin_params.layers,
                base_v_rest=config.v_init,
                cell_type=pre_type,
                cell=pre_cell,
                repeat_index=repeat_index
            )
        # [REV] NEURON's default fixed-step method (secondorder = 0) is first order in time; the
        # integration-step study (Option R) showed errors that halve with dt.  NIMG_REV_SECONDORDER=2
        # selects Crank-Nicolson (second order); unset = NEURON default.  Only affects fixed-step runs.
        try:
            if _rev_flags.secondorder() is not None:
                h.secondorder = int(_rev_flags.secondorder())
            logging.info(f"[REV] h.secondorder={int(h.secondorder)} h.dt={float(h.dt)} cvode_active={bool(h.CVode().active())}")
        except Exception as _e:
            logging.warning(f"[REV] could not set secondorder: {_e}")
        h.finitialize(v_init_to_use)
        h.fcurrent()

        # IMPORTANT:
        # NEURON sometimes assigns/locks internal "minimum NetCon.delay" during/after
        # finitialize/fcurrent. To satisfy the requirement, set ParallelContext maxstep
        # again here (after CVode init and before continuerun).
        pc_maxstep_for_events = None
        try:
            if pc is not None and synapse_nc_delay_hint is not None and synapse_nc_delay_hint > 0:
                dt_local = float(getattr(h, "dt", 0.05))
                # Keep maxstep much smaller than the synapse NetCon delay.
                maxstep_local = min(float(synapse_nc_delay_hint) * 1e-3, dt_local * 0.1)
                maxstep_local = max(1e-9, float(maxstep_local))
                pc_maxstep_for_events = maxstep_local
                pc.set_maxstep(pc_maxstep_for_events)
                msg = f"[PC] set_maxstep={pc_maxstep_for_events:.6g} after finitialize/fcurrent"
                print(msg)
                logging.info(msg)
        except Exception as e:
            logging.warning(f"[PC] set_maxstep(after finitialize/fcurrent) failed: {e}")

        # -------------------- Time-step resume (SaveState + chunks) --------------------
        checkpoint_dir = os.path.join(getattr(config, "save_dir", "."), "checkpoints")
        latest_meta_path = os.path.join(checkpoint_dir, "checkpoint_latest.pkl")
        latest_state_path = os.path.join(checkpoint_dir, "checkpoint_state_latest.bin")
        chunk_dir = os.path.join(checkpoint_dir, "signal_chunks")
        chunk_paths = []
        next_chunk_idx = 0
        chunk_last_idx = 0

        if ENABLE_TIMESTEP_RESUME:
            try:
                os.makedirs(chunk_dir, exist_ok=True)
                # try resume from latest checkpoint
                if os.path.exists(latest_meta_path) and os.path.exists(latest_state_path):
                    try:
                        with open(latest_meta_path, "rb") as f:
                            meta = pickle.load(f)
                        chunk_paths = meta.get("chunks", []) if isinstance(meta, dict) else []
                        next_chunk_idx = int(meta.get("next_chunk_idx", len(chunk_paths))) if isinstance(meta, dict) else len(chunk_paths)
                    except Exception:
                        chunk_paths = []
                        next_chunk_idx = 0
                    if _neuron_savestate_restore(latest_state_path):
                        logging.info(f"[RESUME] Restored NEURON state at t={float(h.t):.3f} ms from latest checkpoint")
            except Exception as e:
                logging.warning(f"[RESUME] Failed to initialize checkpoint dirs: {e}")

        # run to tstop in chunks, periodically save state + signal chunks
        tstop = float(getattr(config, "sim_time", 0.0))
        if tstop <= 0:
            tstop = float(config.sim_time)
        if ENABLE_TIMESTEP_RESUME:
            checkpoint_interval = min(float(SIM_TIME_MS), max(20.0, tstop / 5.0))  # adaptive
            next_ckpt_t = float(h.t) + checkpoint_interval
            _chunk_num = 0
            while float(h.t) < tstop:
                next_time = min(next_ckpt_t, tstop)
                _chunk_num += 1
                print(f"    [simulate_connection] 仿真积分中 t→{next_time:.0f} ms (第 {_chunk_num} 段)...", flush=True)
                # Re-apply maxstep before each chunk to keep event scheduling consistent
                # across continuerun calls when using timestep resume.
                try:
                    if pc is not None and pc_maxstep_for_events is not None:
                        pc.set_maxstep(pc_maxstep_for_events)
                except Exception:
                    pass
                h.continuerun(next_time)
                print(f"    [simulate_connection] 仿真进度 t={float(h.t):.0f}/{tstop:.0f} ms", flush=True)
                # Exit when reached tstop (float comparison: avoid infinite loop when h.t ≈ tstop)
                if float(h.t) >= tstop - 1e-9:
                    break
                if next_time < tstop - 1e-9:
                    try:
                        chunk_path = os.path.join(chunk_dir, f"chunk_{next_chunk_idx:04d}.npz")
                        chunk_last_idx, ok_chunk = _save_signal_chunk_npz(chunk_path, t, v_pre, v_post, axon_vs, chunk_last_idx)
                        if ok_chunk:
                            chunk_paths.append(chunk_path)
                            next_chunk_idx += 1
                        _neuron_savestate_save(latest_state_path)
                        with open(latest_meta_path, "wb") as f:
                            pickle.dump(
                                {
                                    "chunks": chunk_paths,
                                    "next_chunk_idx": next_chunk_idx,
                                    "t": float(h.t),
                                    "tstop": tstop,
                                    "dt": float(getattr(h, "dt", 0.0)),
                                    "timestamp": datetime.now().isoformat(),
                                },
                                f,
                            )
                    except Exception as e:
                        logging.warning(f"[RESUME] Failed to save checkpoint at t={float(h.t):.3f} ms: {e}")
                next_ckpt_t += checkpoint_interval
            # finalize last chunk
            try:
                chunk_path = os.path.join(chunk_dir, f"chunk_{next_chunk_idx:04d}.npz")
                chunk_last_idx, ok_chunk = _save_signal_chunk_npz(chunk_path, t, v_pre, v_post, axon_vs, chunk_last_idx)
                if ok_chunk:
                    chunk_paths.append(chunk_path)
                    next_chunk_idx += 1
                with open(latest_meta_path, "wb") as f:
                    pickle.dump(
                        {
                            "chunks": chunk_paths,
                            "next_chunk_idx": next_chunk_idx,
                            "t": float(h.t),
                            "tstop": tstop,
                            "dt": float(getattr(h, "dt", 0.0)),
                            "timestamp": datetime.now().isoformat(),
                        },
                        f,
                    )
            except Exception as e:
                logging.warning(f"[RESUME] Failed to finalize chunk: {e}")
        else:
            h.continuerun(tstop)
        print(f"    [simulate_connection] NEURON 仿真运行完成", flush=True)

        # convert recorded data to numpy array (prefer chunk reconstruction when available)
        if ENABLE_TIMESTEP_RESUME and chunk_paths:
            t_array, v_pre_raw, v_post_raw, axon_vs_array = _load_signal_chunks_npz(chunk_paths)
        else:
            t_array = np.array(t)
            v_pre_raw = np.array(v_pre)
            v_post_raw = np.array(v_post)
            axon_vs_array = [np.array(v) for v in axon_vs]

        if ENABLE_SIGNAL_NOISE:
            v_pre_array = add_minimal_noise(np.asarray(v_pre_raw))
            v_post_array = add_minimal_noise(np.asarray(v_post_raw))
        else:
            v_pre_array = np.asarray(v_pre_raw)
            v_post_array = np.asarray(v_post_raw)

        # Detect AP first, then align PSP window to real presynaptic spike timing.
        # This avoids "AP exists but PSP not detected" when fixed stimulus anchoring drifts.
        soma_aps = detect_ap_events(t_array, v_pre_array, neuron_type="pre-neuron")
        post_aps = detect_ap_events(t_array, v_post_array, neuron_type="post-neuron")
        if post_aps:
            ap_times = ", ".join(f"{float(ap.get('time', np.nan)):.1f}" for ap in post_aps[:10])
            logging.info(f"Post soma AP detected: count={len(post_aps)}, times(ms)=[{ap_times}]")
        else:
            logging.info("Post soma AP detected: count=0 (sub-threshold or no spike)")

        psp_trigger_start = float(STIM_FIRST_MS)
        next_stim_for_trigger = float(STIM_PAIR_MS[0]) if STIM_PAIR_MS else None
        try:
            if stim_times:
                _pair0 = float(STIM_PAIR_MS[0]) if STIM_PAIR_MS else float('inf')
                valid_pre_ap_times = [
                    float(ap['time']) for ap in (soma_aps or [])
                    if ap is not None and 'time' in ap
                    and float(ap['time']) >= float(STIM_FIRST_MS) - 1.0
                    and float(ap['time']) < _pair0 - 0.5
                ]
                if valid_pre_ap_times:
                    pre_ap_t = min(valid_pre_ap_times)
                    delay_hint = float(synapse_nc_delay_hint) if 'synapse_nc_delay_hint' in locals() else 0.5
                    psp_trigger_start = pre_ap_t + max(0.1, delay_hint)
        except Exception as e:
            logging.debug(f"PSP trigger alignment fallback to STIM_FIRST_MS due to: {e}")

        # Revision: PSP metrics on a uniform 0.025 ms grid (identity for fixed-step runs); AP detection and the
        # conduction velocity above and below keep the native samples (CVode steps finely around spikes).
        t_psp_arr, v_psp_arr = _rev_uniform_trace(t_array, v_post_array)

        psp_metrics = calculate_psp_metrics(
            t_psp_arr, v_psp_arr, pre_type, psp_trigger_start, next_stim_start=next_stim_for_trigger
        )
        psp_metrics['trigger_start'] = float(psp_trigger_start)
        psp_metrics['psp_metrics_stim_ms'] = float(STIM_FIRST_MS)
        psp_metrics['psp_metrics_cutoff_ms'] = float(STIM_PAIR_MS[0]) if STIM_PAIR_MS else np.nan
        psp_metrics['trigger_mode'] = (
            'pre_ap_aligned' if abs(psp_trigger_start - float(STIM_FIRST_MS)) > 0.05 else 'stim_aligned'
        )
        
        # calculate temporal summation PSP metrics
        temporal_sum_metrics = calculate_temporal_summation_metrics(t_psp_arr, v_psp_arr, pre_type)
        psp_metrics.update(temporal_sum_metrics)


        cv_results = None
        conduction_velocity = None
        if soma_aps and axon_vs_array:
            # get recording_points information (if available)
            recording_points_info = None
            recording_points_info = recording_points_cache if recording_points_cache else None
            
            # Try calculating conduction velocity with initial recording points
            cv_results = calculate_conduction_velocity(t_array, v_pre_array, axon_sections,
                                                        soma_aps[0]['time'], axon_vs_array, 
                                                        pre_cell=pre_cell, recording_points=recording_points_info,
                                                        pre_type=pre_type)
            
            if not isinstance(cv_results, dict) or 'velocity' not in cv_results or cv_results['velocity'] is None:
                logging.warning("⚠️ 无法直接计算传导速度，本次结果将标记为缺失")
                cv_results = None
                conduction_velocity = None
            else:
                conduction_velocity = cv_results['velocity']
                logging.info(f"DEBUG simulate_connection: cv_results['velocity'] = {conduction_velocity:.6f} m/s")
                logging.info(f"DEBUG simulate_connection: cv_results keys = {list(cv_results.keys())}")
                if 'conduction_distance' in cv_results:
                    logging.info(f"DEBUG simulate_connection: cv_results['conduction_distance'] = {cv_results['conduction_distance']:.2f} μm")
                if 'conduction_time' in cv_results:
                    logging.info(f"DEBUG simulate_connection: cv_results['conduction_time'] = {cv_results['conduction_time']:.6f} ms")
                if 'method' in cv_results:
                    logging.info(f"DEBUG simulate_connection: cv_results['method'] = {cv_results['method']}")
                
                # debug: ensure conduction velocity is a correct value (unit: m/s), not axon length
                if conduction_velocity is not None and conduction_velocity > 0.0:
                    # check if there is an error assignment: if velocity and axon_length value are close, it may be a bug
                    if 'axon_length' in cv_results:
                        axon_len = cv_results['axon_length']
                        # if velocity and axon_length value are very close (it may be an error assignment)
                        if axon_len > 0 and abs(conduction_velocity - axon_len) < 0.01:
                            logging.error(f"ERROR: conduction_velocity ({conduction_velocity:.6f}) equals axon_length ({axon_len:.6f})!")
                            logging.error("This indicates a bug - velocity should be in m/s, axon_length in μm")
                            conduction_velocity = None  # set to None to indicate invalid
                        elif abs(conduction_velocity - axon_len / 1000.0) < 0.01:
                            # if velocity = axon_length / 1000, it may be a unit conversion error
                            logging.error(f"ERROR: conduction_velocity ({conduction_velocity:.6f}) equals axon_length/1000 ({axon_len/1000.0:.6f})!")
                            logging.error("This indicates a unit conversion bug")
                            conduction_velocity = None
                        else:
                            logging.info(f"Conduction velocity: {conduction_velocity:.6f} m/s, Axon length: {axon_len:.6f} μm")
                    
                    # conduction velocity should be in a reasonable range (0.1-100 m/s)
                    if conduction_velocity is not None:
                        if conduction_velocity > 100.0:
                            logging.warning(f"Conduction velocity ({conduction_velocity:.6f} m/s) exceeds realistic maximum (100 m/s)")
                            logging.warning("This may indicate a calculation error or unit conversion issue")
                        elif conduction_velocity < 0.1:
                            logging.warning(f"Conduction velocity ({conduction_velocity:.6f} m/s) below realistic minimum (0.1 m/s)")
                        else:
                            logging.info(f"Conduction velocity calculated: {conduction_velocity:.6f} m/s (valid)")
        
        # get axon recording point positions
        axon_positions = []
        if axon_sections:
            for sec in axon_sections:
                # get distance from axon segment center to soma
                # here use NEURON's distance function
                h.distance(0, 0.5, sec=pre_cell.soma)  # set distance reference point to soma center
                position = h.distance(0.5, sec=sec)  # get distance from axon segment center to soma
                axon_positions.append(position)
        else:
            # if there is no explicit axon segmentation, use estimated value or fixed value
            # this depends on the model design
            axon_positions = [i * 100 for i in range(len(axon_vs_array))]  # assume each segment is 100μm
        
        # build axon AP conduction metrics, including conduction velocity information
        # ensure conduction velocity value is reasonable (unit: m/s, range: 0.1-100 m/s)
        valid_conduction_velocity = None
        if conduction_velocity is not None and conduction_velocity > 0.0:
            # verify conduction velocity is in a reasonable range
            if 0.1 <= conduction_velocity <= 100.0:
                valid_conduction_velocity = conduction_velocity
            else:
                logging.warning(f"Conduction velocity ({conduction_velocity:.6f} m/s) outside reasonable range (0.1-100 m/s), "
                              f"setting to None. Axon length: {cv_results.get('axon_length', 'N/A') if cv_results else 'N/A'}")
                valid_conduction_velocity = None
        
        probe_cv_used = False
        if valid_conduction_velocity is None and dedicated_probe_result:
            probe_velocity = dedicated_probe_result.get('velocity')
            if probe_velocity is not None:
                valid_conduction_velocity = probe_velocity
                probe_cv_used = True
                logging.info("Using dedicated probe conduction velocity result.")

        # Revision: conduction along the whole presynaptic chain, first stimulus.
        # Velocity = distance between the centres of the first and the last node / difference of
        # their upward crossings of -20 mV; no velocity when the last node does not cross -20 mV.
        # With the chain in place this replaces the value above in the result (the value above
        # is kept as conduction_velocity_legacy).
        _rev_conduction = None
        _rev_legacy_cv = (valid_conduction_velocity,
                          'dedicated_probe' if probe_cv_used else (cv_results.get('method') if isinstance(cv_results, dict) else None))
        if _rev_node_vecs:
            _rev_traces = [np.array(_v.as_numpy(), dtype=float) for _v in _rev_node_vecs]
            _rev_win_end = float(STIM_PAIR_MS[0]) if STIM_PAIR_MS else float(STIM_FIRST_MS) + 50.0
            _rev_conduction = _rev_pair.chain_conduction(
                t_array, _rev_traces, _rev_chain_pre["node_mid_um"],
                t_from=float(STIM_FIRST_MS), t_to=_rev_win_end, level=-20.0,
                release_threshold=float(netcon_release_threshold), soma_trace=v_pre_raw,
            )

            def _rev_count_up(_v, _level=-20.0):
                _v = np.asarray(_v, dtype=float)
                return int(np.count_nonzero((_v[:-1] <= _level) & (_v[1:] > _level))) if _v.size > 1 else 0

            _rev_conduction['n_stimuli'] = int(len(stim_times))
            _rev_conduction['n_spikes_soma'] = _rev_count_up(v_pre_raw)
            _rev_conduction['n_spikes_first_node'] = _rev_count_up(_rev_traces[0])
            _rev_conduction['n_spikes_last_node'] = _rev_count_up(_rev_traces[-1])
            _rev_conduction['release_site'] = (
                'last node' if _rev_flags.pair_output_at_last_node() else 'second node (as copied)')
            _rev_v = _rev_conduction.get('velocity_m_s')
            valid_conduction_velocity = _rev_v if (_rev_v is not None and 0.1 <= _rev_v <= 100.0) else None
            probe_cv_used = False
            del _rev_traces

        # Calculate AP safety factor using analyze_axonal_ap_propagation
        ap_safety_factor = None
        if axon_vs_array and len(axon_vs_array) > 0 and len(axon_positions) > 0:
            try:
                # Get myelin_params for pre-neuron (use pre_myelin if available, otherwise use myelin_params)
                pre_myelin_params = None
                if isinstance(myelin_params, MyelinParameters):
                    # Create a copy with pre_type information
                    pre_myelin_params = MyelinParameters(
                        layers=myelin_params.layers,
                        thickness=myelin_params.thickness,
                        integrity=myelin_params.integrity if myelin_params.integrity is not None else 1.0,
                        cell_type=pre_type,
                        morph_file=pre_morph_file,
                        myelin_index_override=getattr(myelin_params, 'myelin_index_override', None)
                    )
                
                # Call analyze_axonal_ap_propagation to calculate safety_factor
                ap_propagation_result = analyze_axonal_ap_propagation(
                    t_array, 
                    v_pre_array, 
                    axon_vs_array, 
                    axon_positions,
                    myelin_params=pre_myelin_params,
                    axon_sections=axon_sections if axon_sections else None
                )
                
                if ap_propagation_result and ap_propagation_result.get('safety_factor') is not None:
                    ap_safety_factor = ap_propagation_result['safety_factor']
                    logging.info(f"AP safety factor calculated: {ap_safety_factor:.4f}")
                else:
                    logging.debug("AP safety factor calculation returned None (no APs detected or insufficient data)")
            except Exception as e:
                logging.warning(f"Error calculating AP safety factor: {str(e)}")
                ap_safety_factor = None

        axon_ap_metrics = {
            'propagation_success': valid_conduction_velocity is not None,
            'conduction_velocities': [valid_conduction_velocity] if valid_conduction_velocity is not None else [],
            'normalized_velocities': [],
            'axon_length': cv_results.get('axon_length') if cv_results and isinstance(cv_results, dict) else None,
            'ap_amplitude_decay': [],
            'ap_width_changes': [],
            'ap_rise_rate_changes': [],
            'ap_fall_rate_changes': [],
            'inter_node_delays': [],
            'safety_factor': ap_safety_factor,  # Use calculated safety_factor
            'failure_point': None,
            'method': ('dedicated_probe' if probe_cv_used else (cv_results.get('method') if isinstance(cv_results, dict) else None))
        }
        if _rev_conduction is not None:
            axon_ap_metrics['propagation_success'] = bool(_rev_conduction.get('reaches_last_node'))
            axon_ap_metrics['failure_point'] = _rev_conduction.get('first_node_below_level')
            axon_ap_metrics['method'] = 'rev_first_to_last_node'
            axon_ap_metrics['axon_length'] = float(_rev_conduction.get('distance_um') or 0.0)

        # Convert recorded membrane currents to numpy arrays for downstream plots.
        # Shape convention: (n_segments, n_timepoints). If not recorded, keep as None (plots may approximate).
        # NOTE: ported from Section_4_Simulation.py's low-memory conversion. With full morphology
        # reconstructions the segment count can reach >20k, so building a (n_segments,
        # n_timepoints) float64 matrix via "to_python list + np.vstack" keeps two full-size
        # copies alive at once and can require several GiB (observed on Section_3:
        # "Unable to allocate 3.15 GiB ... shape (25208, 16755) float64" under parallel execution,
        # causing pre_imem/post_imem to silently fall back to None and the spatial LFP heatmap
        # panel to fail under STRICT_IMEM_MODE). Pre-allocating a float32 matrix and filling it
        # segment-by-segment (freeing each hoc Vector's buffer as we go) avoids the double-buffer
        # peak and halves the footprint. pre_imem/post_imem are only used for the spatial heatmap
        # visualization and raw .mat export, never for quantitative PSP/CV metrics, so the
        # float32 precision loss is immaterial.
        def _vector_to_np(vec):
            try:
                if hasattr(vec, 'to_python'):
                    return np.asarray(vec.to_python(), dtype=float)
                return np.asarray(vec, dtype=float)
            except Exception:
                return None

        def _imem_vectors_to_matrix_lowmem(vectors, label):
            if not vectors:
                return None
            n_seg = len(vectors)
            mat = None
            filled = 0
            try:
                for i, vv in enumerate(vectors):
                    arr = _vector_to_np(vv)
                    if arr is None or arr.size == 0:
                        continue
                    if mat is None:
                        n_time = arr.size
                        mat = np.empty((n_seg, n_time), dtype=np.float32)
                    if arr.size != mat.shape[1]:
                        logging.warning(
                            f"[imem] {label} segment {i} length mismatch "
                            f"({arr.size} vs {mat.shape[1]}), skipped"
                        )
                        continue
                    mat[filled, :] = arr
                    filled += 1
                    try:
                        vv.resize(0)
                    except Exception:
                        pass
                if mat is None:
                    return None
                return mat[:filled, :] if filled < n_seg else mat
            except Exception as e:
                logging.warning(f"Failed to convert {label}_imem vectors to numpy: {e}")
                return None

        pre_imem = None
        post_imem = None
        _rev_lfp_diag = None
        if _rev_seg_pre is not None:
            pre_imem, _rev_d_pre = _rev_seg_pre.collect()
            post_imem, _rev_d_post = _rev_seg_post.collect()
            _rev_lfp_diag = dict(
                method="one i_membrane_ vector per segment, spread over the 3-D intervals it covers",
                pre=_rev_d_pre, post=_rev_d_post,
            )
            pre_imem_vectors = []
            post_imem_vectors = []
            logging.info(f"[REV] segment currents collected: {_rev_lfp_diag}")
        if 'pre_imem_vectors' in locals() and pre_imem_vectors:
            pre_imem = _imem_vectors_to_matrix_lowmem(pre_imem_vectors, "pre")
            pre_imem_vectors = []
        if 'post_imem_vectors' in locals() and post_imem_vectors:
            post_imem = _imem_vectors_to_matrix_lowmem(post_imem_vectors, "post")
            post_imem_vectors = []
        gc.collect()

        # organize results
        result = {
            't': t_array,
            'v_pre': v_pre_array,
            'v_post': v_post_array,
            'pre_cell': pre_cell,
            'post_cell': post_cell,
            'pre_type': pre_type,
            'post_type': post_type,
            'pre_morph_file': pre_morph_file,
            'post_morph_file': post_morph_file,
            'repeat_index': repeat_index,  # add repeat_index
            'stims': stims,
            'synapse': syn,
            'first_psp_metrics': psp_metrics,
            'ap_count': len(post_aps),
            'axon_vs_array': axon_vs_array,
            'axon_sections': axon_sections,
            'axon_point_types': axon_point_types,  # add recording point type information
            'pre_imem': pre_imem,
            'post_imem': post_imem,
            'soma_aps': soma_aps,
            'post_aps': post_aps,
            'conduction_velocity': valid_conduction_velocity,
            'conduction_velocity_method': axon_ap_metrics.get('method'),
            'axon_ap_propagation': axon_ap_metrics,
            'netcon_source_mode': netcon_source_mode,
        }
        # Revision diagnostics (plain dicts; written to rev_manifest.json of the repeat)
        result['conduction_velocity_legacy'] = _rev_legacy_cv[0]
        result['conduction_velocity_legacy_method'] = _rev_legacy_cv[1]
        if _rev_conduction is not None:
            result['rev_conduction'] = _rev_conduction
        if _rev_lfp_diag is not None:
            result['rev_lfp'] = _rev_lfp_diag
        result['rev_cells'] = dict(
            pre=dict(getattr(pre_cell, 'rev', None) or {}), post=dict(getattr(post_cell, 'rev', None) or {}),
        )
        result['rev_seeds'] = dict(
            pre=((varied_params_dict or {}).get('_variation_info') or {}).get('rev_seed'),
            post=((locals().get('post_varied_params') or {}).get('_variation_info') or {}).get('rev_seed'),
            rng_mode=((varied_params_dict or {}).get('_variation_info') or {}).get('variation_rng_mode'),
        )
        try:
            _rev_tn = np.asarray(t_array, dtype=float)
            _rev_b = (_rev_tn >= STIM_FIRST_MS - 10.0) & (_rev_tn < STIM_FIRST_MS)
            _rev_w = (_rev_tn >= STIM_FIRST_MS) & (_rev_tn < STIM_PAIR_MS[0])

            def _rev_trace_stats(_v):
                _v = np.asarray(_v, dtype=float)
                if _v.size != _rev_tn.size or _v.size == 0:
                    return None
                _base = float(np.mean(_v[_rev_b])) if np.any(_rev_b) else None
                _aps = detect_ap_events(t_array, _v, neuron_type="post-neuron")
                return dict(
                    n_aps=len(_aps or []),
                    baseline_mV=_base,
                    first_stim_extreme_deviation_mV=(
                        float(_v[_rev_w][np.argmax(np.abs(_v[_rev_w] - _base))] - _base)
                        if (_base is not None and np.any(_rev_w)) else None),
                    peak_mV=float(np.max(_v)),
                )

            _rev_other = np.asarray(_rev_v_post_other, dtype=float)
            _rev_main_stats = _rev_trace_stats(np.asarray(v_post_raw, dtype=float))
            _rev_other_stats = _rev_trace_stats(_rev_other)
            result['rev_post'] = dict(
                psp_recorded_at='soma' if _rev_psp_at_soma else 'synapse_site',
                soma=_rev_main_stats if _rev_psp_at_soma else _rev_other_stats,
                synapse_site=_rev_other_stats if _rev_psp_at_soma else _rev_main_stats,
            )
            result['v_post_other_rev'] = _rev_other
            result['v_post_other_rev_place'] = 'synapse_site' if _rev_psp_at_soma else 'soma'
        except Exception as _rev_e:
            logging.warning(f"[REV] postsynaptic diagnostics failed: {_rev_e}")
        result['rev_synapse'] = dict(
            section=str(syn_section.name()) if syn_section is not None else None, x=float(syn_location),
            z_um=get_section_z_at_rel_position(syn_section, syn_location) if syn_section is not None else None,
            e_rev_mV=float(syn.e), tau1_ms=float(syn.tau1), tau2_ms=float(syn.tau2), weight_uS=float(weight),
            netcon_threshold_mV=float(netcon_release_threshold), netcon_delay_ms=float(delay),
            netcon_source=str(pre_sec.name()), netcon_source_x=float(netcon_source_x),
            site_mode=getattr(post_cell, '_rev_syn_site_mode', None),
            site_info=getattr(post_cell, '_rev_syn_site_info', None),
            weight_scale=getattr(post_cell, '_rev_syn_weight_scale', None),
        )

        # ---- True synaptic transmission success (NetCon release criterion) ----
        # Legacy 'propagation_success' is True whenever a valid conduction
        # velocity could be measured between intermediate nodes, even if the AP
        # attenuates below the NetCon release threshold at the distal node that
        # gates the synapse (terminal conduction block). Here we measure the peak
        # voltage at the NetCon source node and compare it to the release
        # threshold to get the physiologically correct release outcome.
        terminal_ap_peak = None
        synaptic_transmission_success = None
        try:
            v_src_arr = _vector_to_np(v_netcon_src) if ('v_netcon_src' in locals() and v_netcon_src is not None) else None
            if v_src_arr is not None and v_src_arr.size > 0 and t_array is not None and len(t_array) > 0:
                t_np = np.asarray(t_array, dtype=float)
                n = min(len(t_np), len(v_src_arr))
                t_np = t_np[:n]
                v_src_arr = v_src_arr[:n]
                first_stim = float(stim_times[0]) if stim_times else 0.0
                post_mask = t_np >= first_stim
                if np.any(post_mask):
                    terminal_ap_peak = float(np.max(v_src_arr[post_mask]))
                else:
                    terminal_ap_peak = float(np.max(v_src_arr))
                source_disabled = 'disabled' in str(netcon_source_mode).lower()
                synaptic_transmission_success = bool(
                    (not source_disabled) and (terminal_ap_peak >= netcon_release_threshold)
                )
                logging.info(
                    f"Synaptic transmission: terminal_ap_peak={terminal_ap_peak:.2f}mV, "
                    f"release_threshold={netcon_release_threshold:.1f}mV, "
                    f"mode={netcon_source_mode}, success={synaptic_transmission_success}"
                )
        except Exception as _e:
            logging.warning(f"Failed to compute synaptic_transmission_success: {_e}")
        result['axon_ap_propagation']['terminal_ap_peak'] = terminal_ap_peak
        result['axon_ap_propagation']['synaptic_transmission_success'] = synaptic_transmission_success
        result['axon_ap_propagation']['netcon_release_threshold'] = netcon_release_threshold

        if result['conduction_velocity'] is not None:
            logging.info(f"DEBUG simulate_connection: result['conduction_velocity'] = {result['conduction_velocity']:.6f} m/s")
        else:
            logging.info("DEBUG simulate_connection: result['conduction_velocity'] = None (no valid measurement)")
        logging.info(f"DEBUG simulate_connection: axon_ap_metrics['conduction_velocities'] = {axon_ap_metrics.get('conduction_velocities', [])}")

        # add actual used Q-D parameters
        if final_cm is not None and final_gi is not None:
            result['myelin_cm_actual'] = final_cm  # actual myelin segment membrane capacitance
            result['myelin_g_pas_actual'] = final_gi  # actual myelin segment ion conductance

        # add myelin parameters and variation parameters
        if isinstance(myelin_params, MyelinParameters):
            # get basic parameters
            base_params = myelin_params.get_all_parameters()
            result.update(base_params)
            result['myelin_layers'] = myelin_params.layers
            # record variation parameters information
            result['original_params'] = original_params

            # if there are variation parameters, also add to results
            if varied_params_dict:
                result['varied_params'] = varied_params_dict

                # record key variation metrics, for subsequent analysis
                result['synapse_weight_variation'] = varied_params_dict.get('synapse_weight_var', 1.0)
                result['axon_diam_variation'] = varied_params_dict.get('axon_diam_var', 1.0)
                result['membrane_cap_variation'] = varied_params_dict.get('membrane_cap_var', 1.0)
                
                # add variation information to results
                if '_variation_info' in varied_params_dict:
                    result['variation_info'] = varied_params_dict['_variation_info']

        return result

    except Exception as e:
        logging.error(f"Error connecting simulation: {str(e)}")
        logging.error(f"Error connecting simulation - 详细错误: {traceback.format_exc()}")
        return None

def add_parameter_variation(params, repeat_index=None, variation_seed_offset=0):
    """add biological variability to parameters - enhanced version, providing greater variability

    parameters:
        params: original parameters dictionary or MyelinParameters object
    returns:
        dictionary with variation parameters"""
    # check if it is a MyelinParameters object
    is_myelin_obj = isinstance(params, MyelinParameters)

    # if it is a MyelinParameters object, get all parameters dictionary
    if is_myelin_obj:
        params_dict = params.get_all_parameters()
    else:
        params_dict = copy.deepcopy(params)

    # deep copy parameters to avoid modifying original values
    varied_params = copy.deepcopy(params_dict)

    # record variation information
    variation_info = {
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'original_params': copy.deepcopy(params_dict),
        'variation_factors': {}
    }

    _rng_mode = 'fixed_seed' if (
        ENABLE_BIOLOGICAL_NOISE and VARIATION_USE_FIXED_SEED and repeat_index is not None
    ) else ('non_reproducible' if ENABLE_BIOLOGICAL_NOISE else 'deterministic_no_noise')
    variation_info['variation_rng_mode'] = _rng_mode

    if ENABLE_BIOLOGICAL_NOISE and _rev_flags.pair_seeded_variation() and repeat_index is not None:
        # Revision: the +-5 % factors of a repeat come from a stream seeded by
        # (network seed of the repeat, stage 6, 0 pre / 1 post).  The same repeat therefore has the
        # same factors at every wrap count and for the four connection types (paired design), and
        # the batch can be reproduced.  NIMG_REV_PAIR_SEEDED_VARIATION=0 restores the lines below.
        _rev_seed = _rev_pair.variation_seed(int(repeat_index), int(variation_seed_offset))
        rng = np.random.default_rng(_rev_seed)
        variation_info['variation_rng_mode'] = 'rev_seeded'
        variation_info['rev_seed'] = list(_rev_seed)
    elif ENABLE_BIOLOGICAL_NOISE and VARIATION_USE_FIXED_SEED and repeat_index is not None:
        unique_seed = (repeat_index * 1000003 + variation_seed_offset * 10007) % (2**31)
        rng = np.random.RandomState(unique_seed)
    elif ENABLE_BIOLOGICAL_NOISE:
        rng = np.random.default_rng()
    elif repeat_index is not None:
        rng = np.random.RandomState(0)
    else:
        rng = np.random

    # decide whether to add parameter variation based on global control factor
    if ENABLE_BIOLOGICAL_NOISE:
        # add biological variability - basic parameter variation
        # node spacing variation: ±5%
        node_spacing_var = 1.0 + rng.normal(0, 0.05) 
        membrane_cap_var = 1.0 + rng.normal(0, 0.05)  # ±5%
        synapse_weight_var = 1.0  # Keep synaptic weights deterministic
        axon_diam_var = 1.0 + rng.normal(0, 0.05)  # ±5%
    else:
        # when biological noise is disabled, all variation factors are set to 1.0 (no variation)
        node_spacing_var = 1.0
        membrane_cap_var = 1.0
        synapse_weight_var = 1.0
        axon_diam_var = 1.0

    # record variation factors
    variation_info['variation_factors'].update({
        'node_spacing_var': node_spacing_var,
        'membrane_cap_var': membrane_cap_var,
        'synapse_weight_var': synapse_weight_var,
        'axon_diam_var': axon_diam_var
    })
    
    # add variation factors directly to the top level of the return dictionary, so that apply_myelin_to_cell and select_axon_recording_points can access them directly
    varied_params['node_spacing_var'] = node_spacing_var
    varied_params['membrane_cap_var'] = membrane_cap_var
    varied_params['synapse_weight_var'] = synapse_weight_var
    varied_params['axon_diam_var'] = axon_diam_var

    # only add parameter variation when biological noise is enabled
    if ENABLE_BIOLOGICAL_NOISE:
        # 1. ion channel density variation: ±5%
        if 'g_na_node' in varied_params:
            g_na_variation = 1 + rng.normal(0, 0.05)  # ±5%
            varied_params['g_na_node'] *= g_na_variation
            variation_info['variation_factors']['g_na_node_var'] = g_na_variation
        
        if 'g_k_node' in varied_params:
            g_k_variation = 1 + rng.normal(0, 0.05)  # ±5%
            varied_params['g_k_node'] *= g_k_variation
            variation_info['variation_factors']['g_k_node_var'] = g_k_variation
        
        if 'g_leak_node' in varied_params:
            g_leak_variation = 1 + rng.normal(0, 0.05)  # ±5%
            varied_params['g_leak_node'] *= g_leak_variation
            variation_info['variation_factors']['g_leak_node_var'] = g_leak_variation

        # 2. geometric parameter variation: ±5%
        if 'node_length' in varied_params:
            node_length_variation = 1 + rng.normal(0, 0.05)  # ±5%
            varied_params['node_length'] *= node_length_variation
            variation_info['variation_factors']['node_length_var'] = node_length_variation

        # 3. membrane property variation: ±5%
        if 'C_m' in varied_params:
            cm_variation = 1 + rng.normal(0, 0.05)  # ±5%
            varied_params['C_m'] *= cm_variation
            variation_info['variation_factors']['C_m_var'] = cm_variation
        if 'g_i' in varied_params:
            gi_variation = 1 + rng.normal(0, 0.05)  # ±5%
            varied_params['g_i'] *= gi_variation
            variation_info['variation_factors']['g_i_var'] = gi_variation

        # 4. axon resistance variation: ±5%
        if 'Ra' in varied_params:
            ra_variation = 1 + rng.normal(0, 0.05)  # ±5%
            varied_params['Ra'] *= ra_variation
            variation_info['variation_factors']['Ra_var'] = ra_variation

        # 5. membrane resistance variation: ±5%
        if 'Rm' in varied_params:
            rm_variation = 1 + rng.normal(0, 0.05)  # ±5%
            varied_params['Rm'] *= rm_variation
            variation_info['variation_factors']['Rm_var'] = rm_variation

        # 6. synaptic time constant variation: ±5%
        # Always calculate tau1 and tau2 variation factors, even if not in varied_params
        # These will be applied in create_synapse function
        tau1_variation = 1 + rng.normal(0, 0.05)  # ±5%
        tau2_variation = 1 + rng.normal(0, 0.05)  # ±5%
        
        if 'tau1' in varied_params:
            varied_params['tau1'] *= tau1_variation
        else:
            # Store variation factor for later use in create_synapse
            varied_params['tau1_variation_factor'] = tau1_variation
        
        if 'tau2' in varied_params:
            varied_params['tau2'] *= tau2_variation
        else:
            # Store variation factor for later use in create_synapse
            varied_params['tau2_variation_factor'] = tau2_variation
        
            variation_info['variation_factors']['tau1_var'] = tau1_variation
            variation_info['variation_factors']['tau2_var'] = tau2_variation

        # 7. axon membrane conductance variation: ±5%
        if 'g_pas_axon' in varied_params:
            g_pas_variation = 1 + rng.normal(0, 0.05)  # ±5%
            varied_params['g_pas_axon'] *= g_pas_variation
            variation_info['variation_factors']['g_pas_axon_var'] = g_pas_variation

        # 8. dendritic property variation: ±5%
        if 'dend_cm' in varied_params:
            dend_cm_variation = 1 + rng.normal(0, 0.05)  # ±5%
            varied_params['dend_cm'] *= dend_cm_variation
            variation_info['variation_factors']['dend_cm_var'] = dend_cm_variation
        
        if 'dend_ra' in varied_params:
            dend_ra_variation = 1 + rng.normal(0, 0.05)  # ±5%
            varied_params['dend_ra'] *= dend_ra_variation
            variation_info['variation_factors']['dend_ra_var'] = dend_ra_variation

        # 9. somatic property variation: ±5%
        if 'soma_cm' in varied_params:
            soma_cm_variation = 1 + rng.normal(0, 0.05)  # ±5%
            varied_params['soma_cm'] *= soma_cm_variation
            variation_info['variation_factors']['soma_cm_var'] = soma_cm_variation
        
        if 'soma_ra' in varied_params:
            soma_ra_variation = 1 + rng.normal(0, 0.05)  # ±5%
            varied_params['soma_ra'] *= soma_ra_variation
            variation_info['variation_factors']['soma_ra_var'] = soma_ra_variation

    # add variation information to the return dictionary
    varied_params['_variation_info'] = variation_info

    return varied_params

def save_parameter_log(pre_type, post_type, myelin_layers, original_params, varied_params, 
                      simulation_time, save_dir, repeat_idx=None, connection_name=None):
    """save parameter record to file
    
        pre_type: previous neuron type
        post_type: post neuron type
        myelin_layers: myelin layers
        original_params: original parameters
        varied_params: varied parameters
        simulation_time: simulation time
        save_dir: save directory
        repeat_idx: repeat index
        connection_name: connection name"""
    try:
        # create parameter record file
        param_log_file = os.path.join(save_dir, 'parameter_log.txt')
        
        # get current timestamp
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # prepare record content
        log_content = []
        log_content.append("=" * 80)
        log_content.append(f"Parameter record - {timestamp}")
        log_content.append("=" * 80)
        
        # basic information
        log_content.append(f"Synaptic connection: {pre_type} -> {post_type}")
        if connection_name:
            log_content.append(f"Connection name: {connection_name}")
        log_content.append(f"Myelin layers: {myelin_layers}")
        log_content.append(f"Simulation time: {simulation_time} ms")
        if repeat_idx is not None:
            log_content.append(f"Repeat次数: {repeat_idx + 1}")
        log_content.append("")
        
        # original parameters
        log_content.append("Original parameters:")
        log_content.append("-" * 40)
        for key, value in original_params.items():
            if isinstance(value, (int, float)):
                log_content.append(f"  {key}: {value}")
            else:
                log_content.append(f"  {key}: {str(value)}")
        log_content.append("")
        
        # variation factors
        if '_variation_info' in varied_params:
            variation_info = varied_params['_variation_info']
            log_content.append("Variation factors:")
            log_content.append("-" * 40)
            for key, value in variation_info['variation_factors'].items():
                log_content.append(f"  {key}: {value:.6f}")
            log_content.append("")
        
        # final parameters (parameters for simulation)
        log_content.append("Final parameters (parameters for simulation):")
        log_content.append("-" * 40)
        
        # basic membrane parameters (basic values for Q-D calculation)
        if 'C_m' in varied_params:
            log_content.append(f"  basic membrane capacitance_C_m: {varied_params['C_m']}")
        if 'g_i' in varied_params:
            log_content.append(f"  basic ion conductance_g_i: {varied_params['g_i']}")
        
        # variation factors
        if 'C_m_var' in varied_params:
            log_content.append(f"  membrane capacitance variation factor: {varied_params['C_m_var']}")
        if 'g_i_var' in varied_params:
            log_content.append(f"  ion conductance variation factor: {varied_params['g_i_var']}")
        if 'synapse_weight_var' in varied_params:
            log_content.append(f"  synapse weight variation factor: {varied_params['synapse_weight_var']}")
        if 'axon_diam_var' in varied_params:
            log_content.append(f"  axon diameter variation factor: {varied_params['axon_diam_var']}")
        if 'node_spacing_var' in varied_params:
            log_content.append(f"  node spacing variation factor: {varied_params['node_spacing_var']}")
        if 'membrane_cap_var' in varied_params:
            log_content.append(f"  membrane capacitance variation factor: {varied_params['membrane_cap_var']}")
        
        # node parameters (node parameters)
        if 'node_cm' in varied_params:
            log_content.append(f"  node capacitance: {varied_params['node_cm']}")
        if 'node_gi' in varied_params:
            log_content.append(f"  node ion conductance: {varied_params['node_gi']}")
        
        # myelin segment parameters (actual application parameters for Q-D model calculation)
        if 'actual_cm' in varied_params:
            log_content.append(f"  myelin segment membrane capacitance_QD calculation: {varied_params['actual_cm']}")
        if 'actual_gi' in varied_params:
            log_content.append(f"  myelin segment ion conductance_QD calculation: {varied_params['actual_gi']}")
        
        # Chinese parameter names (if exist)
        if 'myelin segment membrane capacitance_QD calculation' in varied_params:
            log_content.append(f"  myelin segment membrane capacitance_QD calculation: {varied_params['myelin segment membrane capacitance_QD calculation']}")
        if 'myelin segment ion conductance_QD calculation' in varied_params:
            log_content.append(f"  myelin segment ion conductance_QD calculation: {varied_params['myelin segment ion conductance_QD calculation']}")
        
        # other parameters
        for key, value in varied_params.items():
            if (key not in ['_variation_info', 'C_m', 'g_i', 'C_m_var', 'g_i_var', 
                           'synapse_weight_var', 'axon_diam_var', 'node_spacing_var', 
                           'membrane_cap_var', 'actual_cm', 'actual_gi', 
                           'myelin segment membrane capacitance_QD calculation', 'myelin segment ion conductance_QD calculation', 'node_cm', 'node_gi'] and 
                isinstance(value, (int, float))):
                log_content.append(f"  {key}: {value}")
            elif (key not in ['_variation_info', 'C_m', 'g_i', 'C_m_var', 'g_i_var', 
                             'synapse_weight_var', 'axon_diam_var', 'node_spacing_var', 
                             'membrane_cap_var', 'actual_cm', 'actual_gi',
                             'myelin segment membrane capacitance_QD calculation', 'myelin segment ion conductance_QD calculation', 'node_cm', 'node_gi']):
                log_content.append(f"  {key}: {str(value)}")
        
        log_content.append("")
        log_content.append("=" * 80)
        log_content.append("")
        
        # write to file
        with open(param_log_file, 'a', encoding='utf-8') as f:
            f.write('\n'.join(log_content))
            
        logging.info(f"Parameter record saved to: {param_log_file}")
        
    except Exception as e:
        logging.error(f"Error saving parameter record: {str(e)}")

def log_parameter_variation(pre_type, post_type, myelin_layers, original_params, varied_params, 
                           simulation_time, save_dir, repeat_idx=None, connection_name=None):
    """record parameter variation information
    
    parameters:
        pre_type: previous neuron type
        post_type: post neuron type
        myelin_layers: myelin layers
        original_params: original parameters
        varied_params: varied parameters
        simulation_time: simulation time
        save_dir: save directory
        repeat_idx: repeat index
        connection_name: connection name
    """
    # save detailed parameter record
    save_parameter_log(pre_type, post_type, myelin_layers, original_params, varied_params,
                      simulation_time, save_dir, repeat_idx, connection_name)
    
    # record key information in log
    logging.info(f"Parameter variation record - connection: {pre_type}->{post_type}, myelin layers: {myelin_layers}")
    if repeat_idx is not None:
        logging.info(f"  Repeat {repeat_idx + 1}")
    
    # record key variation factors
    if '_variation_info' in varied_params:
        variation_info = varied_params['_variation_info']
        key_variations = ['synapse_weight_var', 'axon_diam_var', 'membrane_cap_var', 'node_spacing_var', 'C_m_var', 'g_i_var']
        for key in key_variations:
            if key in variation_info['variation_factors']:
                logging.info(f"  {key}: {variation_info['variation_factors'][key]:.6f}")

def analyze_axonal_ap_propagation(t, v_soma, axon_vs_array, axon_locations, myelin_params=None, axon_sections=None):
    """analyze axonal AP propagation characteristics"""
    ap_propagation = {
        'propagation_success': False,
        'conduction_velocities': [],
        'normalized_velocities': [],  # add normalized velocity
        'axon_length': None,  # add axon length
        'ap_amplitude_decay': [],  # AP amplitude decay
        'ap_width_changes': [],  # AP width changes
        'ap_rise_rate_changes': [],  # AP rise rate changes
        'ap_fall_rate_changes': [],  # AP fall rate changes
        'inter_node_delays': [],  # inter-node delays
        'safety_factor': None,  # conduction safety factor
        'failure_point': None  # if conduction fails, record failure position
    }

    # calculate axon total length
    if len(axon_locations) > 1:
        ap_propagation['axon_length'] = axon_locations[-1] - axon_locations[0]

    # detect soma AP
    soma_aps = detect_ap_events(t, v_soma, threshold=-20, neuron_type="前神经元胞体")
    if not soma_aps:
        return ap_propagation

    # get the time of the first soma AP as reference
    soma_ap_time = soma_aps[0]['time']

    # detect AP at each axon position
    axon_aps = []
    for i, v_axon in enumerate(axon_vs_array):
        # search for AP in a time window after soma_ap_time
        search_window = 20  # Search window size (ms), adjusted based on expected conduction velocity
        ap_data = check_ap_propagation(t, v_axon, soma_ap_time, search_window, threshold=-20,
                                       location=f"轴突位置 {axon_locations[i]} μm")
        axon_aps.append(ap_data)

    # analyze conduction success rate
    detected_aps = [ap for ap in axon_aps if ap is not None]
    ap_propagation['propagation_success'] = len(detected_aps) == len(axon_vs_array)

    # if AP cannot reach the end, determine the failure point
    if not ap_propagation['propagation_success']:
        for i, ap in enumerate(axon_aps):
            if ap is None:
                ap_propagation['failure_point'] = axon_locations[i]
                break

    # Calculate segment conduction velocities
    if len(detected_aps) > 1:
        standard_length = 500.0  # standard axon length (μm)
        for i in range(len(detected_aps) - 1):
            if detected_aps[i] is not None and detected_aps[i + 1] is not None:
                distance = axon_locations[i + 1] - axon_locations[i]  # μm
                time_diff = detected_aps[i + 1]['time'] - detected_aps[i]['time']  # ms
                if time_diff > 0:
                    velocity = distance / time_diff  # μm/ms = mm/s
                    ap_propagation['conduction_velocities'].append(velocity)

                    # calculate normalized velocity directly, without depending on config
                    if ap_propagation['axon_length']:
                        norm_velocity = velocity * (standard_length / ap_propagation['axon_length'])
                        ap_propagation['normalized_velocities'].append(norm_velocity)

    # analyze AP characteristic changes
    for i, ap in enumerate(detected_aps):
        if ap is not None:
            # record amplitude changes
            if i > 0 and detected_aps[i - 1] is not None:
                amp_ratio = ap['peak'] / detected_aps[i - 1]['peak']
                ap_propagation['ap_amplitude_decay'].append(amp_ratio)

            # record width changes - check if key exists
            if i > 0 and detected_aps[i - 1] is not None:
                if 'width' in ap and 'width' in detected_aps[i - 1]:
                    width_ratio = ap['width'] / detected_aps[i - 1]['width']
                    ap_propagation['ap_width_changes'].append(width_ratio)

            # record rise rate and fall rate changes - check if key exists
            if i > 0 and detected_aps[i - 1] is not None:
                if 'max_rise_rate' in ap and 'max_rise_rate' in detected_aps[i - 1]:
                    rise_rate_ratio = ap['max_rise_rate'] / detected_aps[i - 1]['max_rise_rate']
                    ap_propagation['ap_rise_rate_changes'].append(rise_rate_ratio)
                if 'max_fall_rate' in ap and 'max_fall_rate' in detected_aps[i - 1]:
                    fall_rate_ratio = ap['max_fall_rate'] / detected_aps[i - 1]['max_fall_rate']
                    ap_propagation['ap_fall_rate_changes'].append(fall_rate_ratio)

    # calculate inter-node conduction delay (if myelinated neuron)
    if myelin_params and len(detected_aps) > 1:
        # check if axon sections have node markers
        has_node_markers = False
        if axon_sections:
            has_node_markers = any(_hh_has(sec) for sec in axon_sections)

        if has_node_markers:
            # use node markers to calculate conduction delay
            node_indices = []
            for i, sec in enumerate(axon_sections):
                # check if it is a node by checking HH mechanism
                if _hh_has(sec):
                    node_indices.append(i)

            # logging.info(f"found {len(node_indices)} node positions: {node_indices}")

            # calculate conduction delay between nodes
            for i in range(len(node_indices) - 1):
                idx1 = node_indices[i]
                idx2 = node_indices[i + 1]

                # find the corresponding AP detection result
                if idx1 < len(detected_aps) and idx2 < len(detected_aps):
                    if detected_aps[idx1] is not None and detected_aps[idx2] is not None:
                        delay = detected_aps[idx2]['time'] - detected_aps[idx1]['time']
                        distance = axon_locations[idx2] - axon_locations[idx1]
                        ap_propagation['inter_node_delays'].append(delay)
                        #   logging.info(f"node {idx1} -> {idx2}: delay={delay:.2f}ms, distance={distance:.1f}μm")
        else:
            # use traditional method to calculate inter-node conduction delay
            node_positions = []
            # calculate node positions based on myelin parameters
            if hasattr(myelin_params, 'internode_length'):
                internode_length = myelin_params.internode_length
            else:
                # Calculate internode_length from diameter
                diameter = None
                if hasattr(myelin_params, 'diameter'):
                    diameter = myelin_params.diameter
                elif hasattr(myelin_params, 'axon_diameter'):
                    diameter = myelin_params.axon_diameter
                
                if diameter is None:
                    diameter = 1.0  # Default diameter
                    logging.warning(f"Cannot get axon diameter from myelin_params, use default: {diameter:.1f}μm")
                
                # Determine cell type to choose coefficient
                cell_type = None
                if hasattr(myelin_params, 'cell_type'):
                    cell_type = myelin_params.cell_type
                
                # Calculate internode_length: 30 * diameter for interneuron, 100 * diameter for pyramidal
                if cell_type == 'interneuron':
                    internode_length = 30.0 * diameter
                else:
                    internode_length = 100.0 * diameter  # Default for pyramidal or unknown
                
                logging.debug(f"Calculate internode_length from diameter: {internode_length:.1f}μm (diameter={diameter:.1f}μm, cell_type={cell_type})")

            for i, pos in enumerate(axon_locations):
                # check if the position is near the node position
                # nodes are usually located at the start of each internode
                relative_pos = pos % internode_length
                if relative_pos < 5.0:  # if the position is near the internode start position (±5μm tolerance)
                    node_positions.append(pos)
                else:
                    # if not a node position, still add to maintain continuity
                    node_positions.append(pos)

            # calculate inter-node conduction delay
            for i in range(len(node_positions) - 1):
                idx1 = axon_locations.index(node_positions[i])
                idx2 = axon_locations.index(node_positions[i + 1])
                if idx1 < len(detected_aps) and idx2 < len(detected_aps):
                    if detected_aps[idx1] is not None and detected_aps[idx2] is not None:
                        delay = detected_aps[idx2]['time'] - detected_aps[idx1]['time']
                        ap_propagation['inter_node_delays'].append(delay)

    # calculate conduction safety factor (simplified version - actual needs a more complex model)
    # conduction safety factor = AP peak voltage / threshold voltage
    if detected_aps:
        thresholds = [-20] * len(detected_aps)
        safety_factors = []
        for i, ap in enumerate(detected_aps):
            if ap is not None:
                # calculate the distance to the threshold
                safety_factor = (ap['peak'] - thresholds[i]) / abs(thresholds[i])
                safety_factors.append(safety_factor)

        if safety_factors:
            ap_propagation['safety_factor'] = min(safety_factors)  # minimum safety factor

    return ap_propagation

def get_soma_z_coordinate(cell):
    """Get soma z coordinate from NEURON cell object
    
    Parameters:
        cell: NEURON cell object
    
    Returns:
        float: Soma z coordinate (μm), or None if not available
    """
    try:
        if cell is None:
            return None
        
        # If simulation assigned an ECS layer (synapse-layer design), use a representative z in that layer.
        # This is used for layer-specific ECS factor lookup in Section_3.
        layer_override = getattr(cell, 'ecs_layer_override', None) or getattr(cell, 'ca1_layer_override', None)
        if layer_override in ('SO', 'SP', 'SR', 'SLM'):
            layer_midpoints = {
                'SO': -187.5,  # mid of (-250, -125)
                'SP': -87.5,   # mid of (-125, -50)
                'SR': 62.5,    # mid of (-50, 175)
                'SLM': 212.5,  # mid of (175, 250)
            }
            return layer_midpoints[layer_override]

        soma = getattr(cell, 'soma', None)
        if soma is None:
            return None
        
        # Get soma z coordinate from first 3D point
        if isinstance(soma, list):
            soma = soma[0]
        
        soma.push()
        n3d = int(h.n3d())
        if n3d > 0:
            z_coord = h.z3d(0)  # Get z coordinate of first point
            h.pop_section()
            return z_coord
        else:
            h.pop_section()
            return None
    except Exception as e:
        logging.warning(f"Error getting soma z coordinate: {e}")
        return None


def determine_ca1_layer(z_position):
    return determine_ca1_layer_short(z_position)


def get_layer_specific_ecs_volume_increase(layer, myelin_layers=None, cell_type=None, repeat_index=None):
    """Get layer-specific ECS volume increase factor for demyelination
    
    When repeat_index is given (0-based): read from Section_1/Simulation_{repeat_index+1}_{layer}_New/ecs_volume_data.json
    only (regenerated outputs). Legacy non-_New per-run folders are not used.
    When repeat_index is None: try legacy Section_1/ecs_volume_data.json for backward compatibility.
    If not available, falls back to empirical formula based on pathological studies.
    
    Legacy helper: reads a single Section 1 run (repeat_index+1). Mechanism 1 now uses
    compute_ecs_volume_factor_for_mech1 (MY+ / MY- paired runs + log interpolation in layer count);
    this function remains for ad-hoc diagnostics only.
    
    Parameters:
        layer (str): CA1 layer name ('SO', 'SP', 'SR', or 'SLM'); 'unknown' raises RuntimeError
        myelin_layers (int, optional): Current myelin layer number (for logging/debugging)
        cell_type (str, optional): Cell type ('pyramidal' or 'interneuron', for logging/debugging)
        repeat_index (int, optional): 0-based repeat index; if not None, load from Simulation_{repeat_index+1}_{layer}_New/
    
    Returns:
        float: Maximum ECS volume increase factor (e.g., 1.35 = 35% increase from 2 layers to 16/8 layers)
    """
    if repeat_index is None:
        repeat_index = globals().get('_ECS_REPEAT_INDEX')
    import os
    import json
    script_dir = _ROOT_S3
    section_1_dir = _SECTION1_DIR_FOR_ECS
    
    # Map layer names: Section 3 uses 'SR', 'SP', etc., Section 1 uses 'stratum_radiatum', etc.
    layer_name_map = {
        'SR': 'stratum_radiatum',
        'SP': 'pyramidal_layer',
        'SO': 'stratum_oriens',
        'SLM': 'stratum_lacunosum',
    }
    
    if layer == 'unknown':
        raise RuntimeError(
            f"[Section 3] Layer could not be determined (layer='unknown'). "
            f"Every neuron must be assigned to a valid CA1 layer (SO/SP/SR/SLM) before "
            f"ECS volume lookup. The simulation must abort."
        )
    
    section_1_layer = layer_name_map.get(layer, 'stratum_radiatum')
    
    if repeat_index is not None:
        sim_i = repeat_index + 1  # 1-based to match Section 1's sim_index
        try:
            ecs_volume_factor = load_ecs_volume_factor_from_new_run(
                section_1_dir, sim_i, section_1_layer, layer_name_map
            )
        except RuntimeError:
            raise
        except (json.JSONDecodeError, OSError, KeyError, TypeError, ValueError) as e:
            raise RuntimeError(
                f"Failed to read ECS volume data from Section 1 run {sim_i} (_New only): {e}"
            ) from e
        layer_info = f" (layer: {section_1_layer}, repeat_index: {repeat_index}, sim: {sim_i}"
        if myelin_layers is not None:
            layer_info += f", myelin_layers: {myelin_layers}"
        if cell_type is not None:
            layer_info += f", cell_type: {cell_type}"
        layer_info += ")"
        logging.info(
            f"Using ECS volume factor from Section 1 run {sim_i} (_New): {ecs_volume_factor:.4f}{layer_info}"
        )
        return float(ecs_volume_factor)

    ecs_data_file = os.path.join(section_1_dir, 'ecs_volume_data.json')
    
    # 2) Legacy: single Section_1/ecs_volume_data.json (or fallback when per-run not found)
    if os.path.exists(ecs_data_file):
        try:
            with open(ecs_data_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if section_1_layer in data:
                ecs_volume_factor = data[section_1_layer].get('ecs_volume_factor', None)
                if ecs_volume_factor is not None:
                    layer_info = f" (layer: {section_1_layer}"
                    if myelin_layers is not None:
                        layer_info += f", myelin_layers: {myelin_layers}"
                    if cell_type is not None:
                        layer_info += f", cell_type: {cell_type}"
                    layer_info += ")"
                    logging.info(f"Using ECS volume factor from Section 1 (legacy): {ecs_volume_factor:.4f}{layer_info}")
                    return float(ecs_volume_factor)
        except (json.JSONDecodeError, IOError, KeyError) as e:
            logging.warning(f"Failed to read ECS volume data from Section 1: {e}, using fallback")
    
    # Fallback to empirical formula (based on pathological studies)
    layer_factors = {
        'SR': 1.35,  # Stratum Radiatum: 35% increase (high myelin density, maximum pathological increase)
        'SP': 1.03,  # Stratum Pyramidale: 3% increase (low myelin density, mostly cell bodies, minimum pathological increase)
        'SO': 1.15,  # Stratum Oriens: 15% increase (medium myelin density)
        'SLM': 1.15, # Stratum Lacunosum-Moleculare: 15% increase (medium myelin density)
    }
    fallback_factor = layer_factors.get(layer, 1.20)
    layer_info = f" (layer: {layer}"
    if myelin_layers is not None:
        layer_info += f", myelin_layers: {myelin_layers}"
    if cell_type is not None:
        layer_info += f", cell_type: {cell_type}"
    layer_info += ")"
    logging.info(f"Using fallback ECS volume factor: {fallback_factor:.4f}{layer_info}")
    return fallback_factor


def get_section_z_at_rel_position(sec, rel_position):
    """
    Estimate global z at a relative location (0..1) along a NEURON section.

    Uses 3D points (arc3d/z3d) if available. Returns None if z cannot be determined.
    """
    try:
        if sec is None:
            return None
        rel_position = float(rel_position)
        if rel_position < 0.0:
            rel_position = 0.0
        if rel_position > 1.0:
            rel_position = 1.0

        sec.push()
        try:
            n3d = int(h.n3d())
            if n3d <= 0:
                return None

            total_arc = float(h.arc3d(n3d - 1)) if n3d > 1 else 0.0
            if total_arc > 0:
                target_arc = rel_position * total_arc
                prev_i = 0
                for i in range(n3d):
                    if float(h.arc3d(i)) >= target_arc:
                        break
                    prev_i = i

                i1 = min(i, n3d - 1)
                i0 = max(prev_i, 0)
                if i1 == i0:
                    return float(h.z3d(i1))

                a0 = float(h.arc3d(i0))
                a1 = float(h.arc3d(i1))
                z0 = float(h.z3d(i0))
                z1 = float(h.z3d(i1))
                if a1 <= a0:
                    return z0

                w = (target_arc - a0) / (a1 - a0)
                return z0 + w * (z1 - z0)

            idx = int(round(rel_position * (n3d - 1)))
            idx = max(0, min(idx, n3d - 1))
            return float(h.z3d(idx))
        finally:
            h.pop_section()
    except Exception:
        try:
            h.pop_section()
        except Exception:
            pass
        return None


def _mech1_ecs_conc_norm(concentration_factor, max_volume_factor):
    """Map ECS dilution to [0, 1] using absolute or legacy relative mode."""
    dilution = max(0.0, float(1.0 - concentration_factor))
    mode = str(MECH1_ECS_NORM_MODE).strip().lower()
    if mode == "relative":
        # Legacy endpoint-normalized mode.
        if max_volume_factor <= 1.0 + 1e-12:
            return 0.0
        denom = 1.0 - 1.0 / max_volume_factor
        if abs(denom) < 1e-15:
            return 0.0
        return max(0.0, min(1.0, dilution / denom))
    # Absolute mode (recommended): preserve run-to-run differences at MY-/MY+ endpoints.
    denom_abs = max(1e-12, float(MECH1_ECS_ABSOLUTE_MAX_DILUTION))
    return max(0.0, min(1.0, dilution / denom_abs))


def _mech1_presynaptic_weight_factor(myelin_layers, pre_type):
    if not ENABLE_MECHANISM1_ECS:
        return 1.0
    if pre_type == 'pyramidal':
        m = float(MECH1_PRESYNAPTIC_WEIGHT_SCALE_MIN_E)
    else:
        m = float(MECH1_PRESYNAPTIC_WEIGHT_SCALE_MIN_I)
    if m >= 1.0 - 1e-15:
        return 1.0
    normal_layers = 16 if pre_type == 'pyramidal' else 8
    L = float(myelin_layers)
    if L >= normal_layers:
        return 1.0
    if L <= 0:
        return m
    exp = max(1.0, float(MECH1_PRESYNAPTIC_WEIGHT_LAYER_EXPONENT))
    frac = (L / float(normal_layers)) ** exp
    return m + (1.0 - m) * frac


def calculate_dynamic_reversal_potential(
    myelin_layers,
    base_e_rev,
    pre_type='pyramidal',
    pre_cell=None,
    post_cell=None,
    syn_section=None,
    syn_location=None,
    syn_z_position=None,
    repeat_index=None,
):
    """Calculate dynamic reversal potential based on myelin layers using Nernst equation approach
    
    Mechanism: Demyelination → increased extracellular space → decreased ion concentration → 
               changed reversal potential → changed PSP amplitude
    
    Now considers layer-specific ECS volume increases:
    - SR layer: Higher myelin density → larger ECS increase (60%)
    - SP layer: Lower myelin density (mostly cell bodies) → smaller ECS increase (30%)
    - SO/SLM layers: Medium ECS increase (45%)
    
    Parameters:
        myelin_layers (int): Number of myelin layers (0 = fully demyelinated, 20 = normal)
        base_e_rev (float): Base reversal potential (mV) for normal myelination
        pre_type (str): Presynaptic neuron type ('pyramidal' or 'interneuron')
        pre_cell: NEURON cell object (optional, legacy fallback for CA1 layer inference)
        post_cell: NEURON cell object (optional, fallback for CA1 layer inference)
        syn_section: NEURON section where synapse is located (preferred for CA1 layer inference)
        syn_location: relative location (0..1) on syn_section (preferred for CA1 layer inference)
        syn_z_position: explicitly provide synapse z coordinate (optional, highest priority)
    
    Returns:
        float: Adjusted reversal potential (mV)
    """
    if not ENABLE_MECHANISM1_ECS:
        return float(base_e_rev)
    # Normal myelin reference: 16 layers for pyramidal, 8 layers for interneuron (aligned with actual simulation range)
    normal_layers = 16 if pre_type == 'pyramidal' else 8

    if myelin_layers > normal_layers:
        myelin_layers = normal_layers
    
    # Determine CA1 layer from synapse position (preferred) with safe fallbacks.
    layer = 'unknown'
    z_coord = None
    if syn_z_position is not None:
        z_coord = syn_z_position
    elif syn_section is not None and syn_location is not None:
        z_coord = get_section_z_at_rel_position(syn_section, syn_location)

    if z_coord is not None:
        layer = determine_ca1_layer(z_coord)
    elif post_cell is not None:
        z_coord = get_soma_z_coordinate(post_cell)
        layer = determine_ca1_layer(z_coord)
    elif pre_cell is not None:
        # Legacy fallback (older behavior)
        z_coord = get_soma_z_coordinate(pre_cell)
        layer = determine_ca1_layer(z_coord)
    
    ri = repeat_index if repeat_index is not None else globals().get('_ECS_REPEAT_INDEX')
    volume_factor, ref_max = compute_ecs_volume_factor_for_mech1(
        _SECTION1_DIR_FOR_ECS,
        layer,
        int(myelin_layers),
        pre_type,
        ri,
        MECH1_LAYER_NAME_MAP,
    )
    concentration_factor = 1.0 / volume_factor
    conc_norm = _mech1_ecs_conc_norm(concentration_factor, ref_max)
    
    # For EPSP (pyramidal → pyramidal/interneuron): Na+ dependent
    # For IPSP (interneuron → pyramidal/interneuron): Cl- dependent
    if pre_type == 'pyramidal':
        # EPSP: Na+ influx, reversal potential becomes less positive (more negative)
        # Reduced Na+ concentration → reduced driving force → less positive reversal potential
        # Typical EPSP reversal: ~0 to -20 mV (Na+ dominated)
        # Demyelination reduces Na+ concentration → reversal potential shifts negative
        e_rev_shift = conc_norm * MECH1_EPSP_EREV_SHIFT_MAX_MV
        adjusted_e_rev = base_e_rev - e_rev_shift
        
        # Log the change for debugging
        if myelin_layers < normal_layers:
            logging.info(f"EPSP reversal potential adjusted: {base_e_rev:.2f} → {adjusted_e_rev:.2f} mV "
                        f"(layers={myelin_layers}, layer={layer}, volume_factor={volume_factor:.2f}, "
                        f"concentration_factor={concentration_factor:.2f})")
    else:  # interneuron
        # IPSP: Cl- influx, reversal potential becomes less negative (more positive)
        # Reduced Cl- concentration → reduced driving force → less negative reversal potential
        # Typical IPSP reversal: ~-70 to -80 mV (Cl- dominated)
        # Demyelination reduces Cl- concentration → reversal potential shifts positive
        #
        if MECH1_IPSP_EREV_LAYER_BASED:
            layer_frac = max(0.0, float(normal_layers - myelin_layers) / float(normal_layers))
            e_rev_shift = layer_frac * MECH1_IPSP_EREV_SHIFT_MAX_MV
        else:
            e_rev_shift = conc_norm * MECH1_IPSP_EREV_SHIFT_MAX_MV
        adjusted_e_rev = base_e_rev + e_rev_shift  # Shift positive (less negative)
        
        # Log the change for debugging
        if myelin_layers < normal_layers:
            logging.info(f"IPSP reversal potential adjusted: {base_e_rev:.2f} → {adjusted_e_rev:.2f} mV "
                        f"(layers={myelin_layers}, layer={layer}, layer_based={MECH1_IPSP_EREV_LAYER_BASED}, "
                        f"volume_factor={volume_factor:.2f}, concentration_factor={concentration_factor:.2f})")
    
    return adjusted_e_rev


def apply_resting_potential_to_cell(cell, v_rest, cell_type='pyramidal', myelin_layers=None, repeat_index=None, base_v_rest=None):
    """Apply resting membrane potential to all soma and dendrite sections of a cell
    
    Parameters:
        cell: NEURON cell object
        v_rest (float): Resting membrane potential (mV)
        cell_type (str): Cell type ('pyramidal' or 'interneuron')
    """
    # Apply to soma and dendrites (not axon, as axon has different mechanisms)
    sections_to_update = []
    
    # Add soma
    if hasattr(cell, 'soma') and cell.soma:
        if isinstance(cell.soma, list):
            sections_to_update.extend(cell.soma)
        else:
            sections_to_update.append(cell.soma)
    
    # Add dendrites
    if hasattr(cell, 'dend') and cell.dend:
        if isinstance(cell.dend, list):
            sections_to_update.extend(cell.dend)
        else:
            sections_to_update.append(cell.dend)
    
    n_sec = len(sections_to_update)
    if n_sec > 0:
        print(f"        [apply_resting_potential_to_cell] 共 {n_sec} 段 (soma+dend)，开始设置 v_rest={v_rest:.2f} mV...", flush=True)
    use_spatial_ecs = (
        ENABLE_MECHANISM1_ECS
        and (myelin_layers is not None)
        and (repeat_index is not None)
        and _rev_flags.pair_vrest_spatial()      # Revision (NIMG_REV_PAIR_VREST_SPATIAL=0: one value per cell, as in Sections 5 and 6)
    )
    if base_v_rest is None:
        base_v_rest = float(v_rest)

    # Apply v_rest to all sections with HH mechanism
    for idx, sec in enumerate(sections_to_update):
        if n_sec > 50 and (idx + 1) % max(1, n_sec // 10) == 0:
            print(f"        [apply_resting_potential_to_cell] 进度 {idx + 1}/{n_sec}...", flush=True)
        sec.push()
        if _hh_has(sec):
            if use_spatial_ecs:
                sec_z = get_section_z_at_rel_position(sec, 0.5)
                sec_layer = determine_ca1_layer(sec_z)
                if sec_layer == 'unknown':
                    sec_layer = determine_ca1_layer(get_soma_z_coordinate(cell))
                sec_v_rest = calculate_dynamic_resting_potential_for_layer(
                    myelin_layers=myelin_layers,
                    layer=sec_layer,
                    base_v_rest=base_v_rest,
                    cell_type=cell_type,
                    repeat_index=repeat_index,
                )
                _hh_set_el(sec, sec_v_rest)
            else:
                # Update leak reversal on active HH-family mechanism
                _hh_set_el(sec, v_rest)
        h.pop_section()
    
    if n_sec > 0:
        print(f"        [apply_resting_potential_to_cell] 完成", flush=True)
    logging.debug(
        f"Applied resting potential to {len(sections_to_update)} sections of {cell_type} cell "
        f"(spatial_ecs={'on' if use_spatial_ecs else 'off'})"
    )


def calculate_dynamic_resting_potential(myelin_layers, base_v_rest=-70.0, cell_type='pyramidal', cell=None, repeat_index=None):
    """Calculate dynamic resting membrane potential based on myelin layers

    Parameters:
        myelin_layers (int): Number of myelin layers (0 = fully demyelinated, 20 = normal)
        base_v_rest (float): Base resting potential (mV) for normal myelination
        cell_type (str): Cell type ('pyramidal' or 'interneuron')
        cell: NEURON cell object (optional, used to determine CA1 layer for layer-specific ECS volume)
    
    Returns:
        float: Adjusted resting potential (mV)"""
    layer = 'unknown'
    if cell is not None:
        z_coord = get_soma_z_coordinate(cell)
        layer = determine_ca1_layer(z_coord)
    return calculate_dynamic_resting_potential_for_layer(
        myelin_layers=myelin_layers,
        layer=layer,
        base_v_rest=base_v_rest,
        cell_type=cell_type,
        repeat_index=repeat_index,
    )


def calculate_dynamic_resting_potential_for_layer(myelin_layers, layer, base_v_rest=-70.0, cell_type='pyramidal', repeat_index=None):
    """Layer-resolved resting potential used by spatial ECS coupling."""
    if not ENABLE_MECHANISM1_ECS:
        return float(base_v_rest)
    normal_layers = 16 if cell_type == 'pyramidal' else 8
    if myelin_layers > normal_layers:
        myelin_layers = normal_layers

    leak_depolarization = MECH1_LEAK_DEPOLARIZATION_MAX_MV * (normal_layers - myelin_layers) / normal_layers
    ri = repeat_index if repeat_index is not None else globals().get('_ECS_REPEAT_INDEX')
    volume_factor, ref_max = compute_ecs_volume_factor_for_mech1(
        _SECTION1_DIR_FOR_ECS,
        layer,
        int(myelin_layers),
        cell_type,
        ri,
        MECH1_LAYER_NAME_MAP,
    )
    concentration_factor = 1.0 / volume_factor
    conc_norm = _mech1_ecs_conc_norm(concentration_factor, ref_max)
    k_hyperpolarization = conc_norm * MECH1_K_HYPERPOLARIZATION_MAX_MV
    net_depolarization = leak_depolarization - k_hyperpolarization
    adjusted_v_rest = float(base_v_rest + net_depolarization)

    logging.info(
        f"Resting potential adjusted for {cell_type}: {base_v_rest:.2f} → {adjusted_v_rest:.2f} mV "
        f"(layers={myelin_layers}, layer={layer}, leak_depol={leak_depolarization:.2f}mV, "
        f"K+_hyperpol={k_hyperpolarization:.2f}mV, net_depol={net_depolarization:.2f}mV, "
        f"volume_factor={volume_factor:.2f}, concentration_factor={concentration_factor:.2f})"
    )
    return adjusted_v_rest


def _cell_dendrite_sections(cell) -> list:
    dend = getattr(cell, "dend", None)
    if dend is None:
        soma = getattr(cell, "soma", None)
        return [soma] if soma is not None else []
    if isinstance(dend, list):
        return dend if dend else ([cell.soma] if getattr(cell, "soma", None) is not None else [])
    return [dend]


def _ca1_ca1_target_dendrites(post_cell) -> list:
    dends = _cell_dendrite_sections(post_cell)
    soma = getattr(post_cell, "soma", None)
    candidates = []
    for sec in dends:
        if soma is not None and sec is soma:
            continue
        z = get_section_z_at_rel_position(sec, 0.5)
        if z is None:
            continue
        layer = determine_ca1_layer(z)
        if layer in ("SO", "SR"):
            candidates.append(sec)
    if candidates:
        return candidates
    non_soma = [s for s in dends if soma is None or s is not soma]
    return non_soma if non_soma else dends


def _ca1_ca1_so_dendrite(post_cell):
    dends = _cell_dendrite_sections(post_cell)
    soma = getattr(post_cell, "soma", None)
    so_dends, other_dends = [], []
    for sec in dends:
        if soma is not None and sec is soma:
            continue
        z = get_section_z_at_rel_position(sec, 0.5)
        if z is None:
            continue
        if determine_ca1_layer(z) == "SO":
            so_dends.append(sec)
        else:
            other_dends.append(sec)
    pool = so_dends if so_dends else other_dends
    if not pool:
        return None
    return sorted(pool, key=lambda s: s.name())[0]


def _section_is_axon(sec, cell) -> bool:
    if sec is None:
        return False
    name = str(sec.name())
    if "axon" in name:
        return True
    ax = getattr(cell, "axon", None)
    if ax is None:
        return False
    if isinstance(ax, list):
        return sec in ax
    return sec is ax


def create_synapse(cell, pre_type, post_type, config, varied_params_dict=None, myelin_params=None, pre_cell=None, repeat_index=None):
    """create synapse, select parameters based on connection type

    parameters:
        cell: post-synaptic neuron object
        pre_type (str): pre-synaptic neuron type ('pyramidal' or 'interneuron')
        post_type (str): post-synaptic neuron type ('pyramidal' or 'interneuron')
        config (SimConfig): configuration object
        varied_params_dict (dict): dictionary containing variation factors for biological variability
        myelin_params (MyelinParameters): Myelin parameters object, used to calculate dynamic reversal potential
        pre_cell: Pre-synaptic neuron object (optional, used to determine CA1 layer for layer-specific ECS volume)
        repeat_index (int, optional): 0-based repeat index for loading Section 1 run-matched ECS volume

    returns:
        syn: synapse object
        weight: synapse weight
        syn_section: section where synapse is located (for voltage recording)
        syn_location: location on section (0-1) where synapse is located
    """
    # get connection type
    connection_key = (pre_type, post_type)

    # get global parameters
    global_params = config.syn_params['global_params']['pyramidal' if pre_type == 'pyramidal' else 'interneuron']

    # get connection specific weights
    weight = config.syn_params['connection_weights'].get(
        connection_key,
        0.0018 if pre_type == 'pyramidal' else 0.025  # default value
    )
    # [REV] peak conductance recalibrated for the site of the synapse (revcore.flags, 'basal' site)
    _rev_wscale = 1.0
    if _rev_flags.fixed_import():
        _rev_wscale = float(_rev_flags.pair_syn_weight_scale(pre_type, post_type))
        weight = float(weight) * _rev_wscale
    try:
        cell._rev_syn_weight_scale = _rev_wscale
    except Exception:
        pass

    # Apply synapse weight variation if available
    if varied_params_dict and 'synapse_weight_var' in varied_params_dict:
        weight *= varied_params_dict['synapse_weight_var']
        logging.debug(f"Applied synapse weight variation: {varied_params_dict['synapse_weight_var']:.4f}, new weight: {weight:.6f}")

    if myelin_params is not None and hasattr(myelin_params, 'layers'):
        w_mech = _mech1_presynaptic_weight_factor(float(myelin_params.layers), pre_type)
        weight = float(weight) * w_mech
        logging.debug(f"MECH1 presynaptic weight scale={w_mech:.4f}, weight={weight:.6f}")

    syn_section = None
    syn_location = 0.5
    dend_section = None
    if post_type == "pyramidal":
        dend_section = _ca1_ca1_so_dendrite(cell)
        if dend_section is None:
            targets = _ca1_ca1_target_dendrites(cell)
            dend_section = targets[0] if targets else None
    else:
        dend = getattr(cell, "dend", None)
        if dend is not None:
            if isinstance(dend, list):
                dend_section = dend[0] if len(dend) > 0 else None
            else:
                dend_section = dend

    # [REV] Synapse site.  In the code as copied the cells stayed in the coordinates of the SWC file
    # (soma at z = 0, which the layer table reads as SR), so no dendrite was "in SO"; the fallback
    # took the first dendrite by name, dend_0 = the one-point section of the first dendritic SWC
    # point drawn through the soma centre (c11471: 20 um long, 12.6 um wide at its middle, input
    # resistance equal to that of the soma).  Every published two-cell run therefore had its
    # synapse at the soma end of the first dendrite of the file, and the weights were set there.
    # With the corrected import the rule above really returns a thin basal branch in SO (c11471:
    # 0.3 um, 99 um from the soma, 222 MOhm), where the same conductance fires the dendrite.
    #   NIMG_REV_PAIR_SYN_SITE=first_dendrite (default)  first segment of the first dendrite of the
    #                                                    file = the published site
    #   NIMG_REV_PAIR_SYN_SITE=rule                      the rule as written (SO branch / middle of dend[0])
    #   NIMG_REV_PAIR_SYN_SITE=basal (default)           middle of the thickest first-order basal dendrite
    #                                                    (revcore.pair_cell.basal_site), weights recalibrated
    _rev_site_mode = "rule"
    _rev_site_info = None
    if _rev_flags.fixed_import():
        _rev_site_mode = _rev_flags.pair_syn_site()
        if _rev_site_mode == "basal":
            _rev_site_info = _rev_pair.basal_site(cell)
            if _rev_site_info is None:
                logging.warning("[REV] no first-order basal dendrite: the synapse goes to the first dendrite")
                _rev_site_mode = "first_dendrite"
            else:
                dend_section = _rev_site_info["section"]
                syn_location = float(_rev_site_info["x"])
        if _rev_site_mode == "first_dendrite":
            _rev_d = getattr(cell, "dend", None)
            if isinstance(_rev_d, list) and len(_rev_d) > 0:
                dend_section = _rev_d[0]
                syn_location = 0.5 / max(1, int(dend_section.nseg))
    try:
        cell._rev_syn_site_mode = _rev_site_mode
        cell._rev_syn_site_info = None if _rev_site_info is None else {k: v for k, v in _rev_site_info.items() if k != "section"}
    except Exception:
        pass

    if dend_section is not None:
        dend_section.push()
        syn = h.Exp2Syn(syn_location)
        syn_section = dend_section
        h.pop_section()
        logging.debug(
            f"Synapse on dendrite (ca1_ca1={post_type == 'pyramidal'}): {dend_section.name()}({syn_location:.4f})"
        )
    else:
        cell.soma.push()
        syn = h.Exp2Syn(0.5)
        syn_section = cell.soma
        syn_location = 0.5
        h.pop_section()
        logging.debug("Synapse created on soma (no dendrite available)")

    # apply global parameters with biological variation if available
    tau1 = global_params['tau1']
    tau2 = global_params['tau2']
    
    # Apply tau1 and tau2 variation if available
    if varied_params_dict:
        # Check for tau1 variation factor or direct tau1 value
        if 'tau1' in varied_params_dict:
            tau1 = varied_params_dict['tau1']
            logging.debug(f"Applied tau1 variation (direct value): {tau1:.4f}")
        elif 'tau1_variation_factor' in varied_params_dict:
            tau1 *= varied_params_dict['tau1_variation_factor']
            logging.debug(f"Applied tau1 variation factor: {varied_params_dict['tau1_variation_factor']:.4f}, new tau1: {tau1:.4f}")
        
        # Check for tau2 variation factor or direct tau2 value
        if 'tau2' in varied_params_dict:
            tau2 = varied_params_dict['tau2']
            logging.debug(f"Applied tau2 variation (direct value): {tau2:.4f}")
        elif 'tau2_variation_factor' in varied_params_dict:
            tau2 *= varied_params_dict['tau2_variation_factor']
            logging.debug(f"Applied tau2 variation factor: {varied_params_dict['tau2_variation_factor']:.4f}, new tau2: {tau2:.4f}")
    
    syn.tau1 = tau1
    syn.tau2 = tau2
    
    # Calculate reversal potential: use dynamic calculation if myelin_params provided
    base_e_rev = global_params['e_rev']
    if myelin_params is not None and hasattr(myelin_params, 'layers'):
        # Use dynamic reversal potential based on myelin layers and layer-specific ECS volume
        e_rev = calculate_dynamic_reversal_potential(
            myelin_layers=myelin_params.layers,
            base_e_rev=base_e_rev,
            pre_type=pre_type,
            pre_cell=pre_cell,  # legacy fallback
            post_cell=cell,
            syn_section=syn_section,
            syn_location=syn_location,
            repeat_index=repeat_index
        )
    else:
        # Use base reversal potential if no myelin parameters provided
        e_rev = base_e_rev
    
    syn.e = e_rev

    # Return synapse, weight, and synapse location information
    return syn, weight, syn_section, syn_location

def create_temp_swc_from_neuron(neuron_cell):
    """create temporary SWC file from NEURON neuron object

    parameters:
        neuron_cell: NEURON neuron object

    returns:
        str: temporary SWC file path
    """
    # logging.info("Creating temporary SWC file from NEURON model...")

    # create temporary directory (if not exists)
    temp_dir = os.path.join(os.getcwd(), 'temp')
    os.makedirs(temp_dir, exist_ok=True)

    # create unique filename
    temp_filename = f"temp_morph_{datetime.now().strftime('%Y%m%d_%H%M%S')}.swc"
    temp_filepath = os.path.join(temp_dir, temp_filename)

    # convert neuron morphology to SWC format
    with open(temp_filepath, 'w') as f:
        # add SWC header information
        f.write("# Temporary SWC file created from NEURON model\n")
        f.write("# index type x y z radius parent\n")

        point_id = 1  # SWC point ID starts from 1
        parent_dict = {}  # track parent point ID for each point

        # process neuron parts
        sections = []

        # add soma
        if hasattr(neuron_cell, 'soma'):
            if isinstance(neuron_cell.soma, list):
                sections.extend(neuron_cell.soma)
            else:
                sections.append(neuron_cell.soma)

        # add dendrites
        if hasattr(neuron_cell, 'dend'):
            if isinstance(neuron_cell.dend, list):
                sections.extend(neuron_cell.dend)
            else:
                sections.append(neuron_cell.dend)

        # add axon
        if hasattr(neuron_cell, 'axon'):
            if isinstance(neuron_cell.axon, list):
                sections.extend(neuron_cell.axon)
            else:
                sections.append(neuron_cell.axon)
        elif hasattr(neuron_cell, 'axons'):
            sections.extend(neuron_cell.axons)

        # collect all 3D points in all sections
        for sec in sections:
            # get section type
            if 'soma' in sec.name():
                sec_type = 1  # soma
            elif 'dend' in sec.name():
                sec_type = 3  # basal dendrite
            elif 'axon' in sec.name():
                sec_type = 2  # axon
            else:
                sec_type = 3  # default to dendrite

            sec.push()
            n3d = int(h.n3d())

            # record the ID of the starting point of this section
            start_id = point_id

            # write all 3D points of the current section
            for i in range(n3d):
                x = h.x3d(i)
                y = h.y3d(i)
                z = h.z3d(i)
                diam = h.diam3d(i)
                radius = diam / 2.0

                # determine parent ID
                parent_id = -1  # default is -1 (no parent point)
                if i > 0:
                    # the previous point in the same section is the parent point
                    parent_id = point_id - 1
                elif start_id > 1:
                    # connect to other sections
                    for child, parent in parent_dict.items():
                        if child == sec:
                            # find the parent section of the current section
                            parent_sec = parent
                            # use the end point of the parent section as the parent point of this section
                            last_id_in_parent = parent_dict.get(parent_sec, 0)
                            if last_id_in_parent > 0:
                                parent_id = last_id_in_parent
                            break

                # write SWC format line: id type x y z radius parent
                f.write(f"{point_id} {sec_type} {x} {y} {z} {radius} {parent_id}\n")

                # update point ID
                point_id += 1

            # save the ID of the last point of this section
            if n3d > 0:
                parent_dict[sec] = point_id - 1

            h.pop_section()

        # process connections between sections
        for child_sec in sections:
            for parent_sec in sections:
                if parent_sec != child_sec:
                    # check if there is a connection
                    if child_sec.parentseg() and child_sec.parentseg().sec == parent_sec:
                        parent_dict[child_sec] = parent_dict.get(parent_sec, 0)

    # logging.info(f"successfully created temporary SWC file: {temp_filepath}")
    return temp_filepath

def create_detailed_cell(morph_file, condition='normal', config=None, section_prefix=''):
    """create detailed neuron model based on SWC file

    parameters:
        morph_file (str): SWC filename or path
        condition (str): 'normal' or 'demyelinated' (keep parameters, but currently not used)
        config (SimConfig): configuration object
        section_prefix (str): optional prefix for NEURON section names (required for multi-cell nets)

    returns:
        ImportedCell: neuron object with morphology and electrophysiological properties
    """
    if config is None:
        raise ValueError("Config object is required")

    pfx = str(section_prefix).strip()
    if pfx and not pfx.endswith("_"):
        pfx = f"{pfx}_"

    # process file path - ensure using full path
    if not os.path.isabs(morph_file) and not os.path.exists(morph_file):
        # if not an absolute path and does not exist, try to find in morphology directory
        full_path = os.path.join(config.morph_dir, morph_file)
        if os.path.exists(full_path):
            morph_file = full_path
        else:
            raise FileNotFoundError(f"morphology file does not exist: {morph_file}, trying {full_path} also failed")

    #   logging.info(f"load morphology file: {morph_file}")

    class ImportedCell:
        def __init__(self):
            self.all_sections = []
            self.soma = None
            self.dend = []
            self.axon = []
            self.is_interneuron = False  # type identifier

        def create_sections(self):
            """create neuron sections based on SWC data"""
            swc_data = []
            with open(morph_file, 'r') as f:
                for line in f:
                    if line.startswith('#') or not line.strip():
                        continue
                    data = line.strip().split()
                    if len(data) == 7:
                        swc_data.append({
                            'index': int(data[0]),
                            'type': int(data[1]),
                            'x': float(data[2]),
                            'y': float(data[3]),
                            'z': float(data[4]),
                            'radius': float(data[5]),
                            'parent': int(data[6])
                        })

            # organize points by parent ID
            points_by_parent = {}
            for point in swc_data:
                parent = point['parent']
                if parent not in points_by_parent:
                    points_by_parent[parent] = []
                points_by_parent[parent].append(point)

            # create sections and add 3D points
            section_dict = {}
            for point in swc_data:
                if point['index'] not in section_dict:
                    # create new section
                    if point['type'] == 1:  # soma
                        if self.soma is None:
                            sec = h.Section(name=f"{pfx}soma" if pfx else "soma")
                            self.soma = sec
                            self.all_sections.append(sec)
                            section_dict[point['index']] = sec
                        sec = self.soma
                    elif point['type'] in [3, 4]:  # dendrite
                        sec = h.Section(name=f"{pfx}dend_{len(self.dend)}" if pfx else f"dend_{len(self.dend)}")
                        self.dend.append(sec)
                        self.all_sections.append(sec)
                        section_dict[point['index']] = sec
                    elif point['type'] == 2:  # axon
                        sec = h.Section(name=f"{pfx}axon_{len(self.axon)}" if pfx else f"axon_{len(self.axon)}")
                        self.axon.append(sec)
                        self.all_sections.append(sec)
                        section_dict[point['index']] = sec

                    # add 3D coordinates of the current point and all its child points
                    sec.push()
                    h.pt3dclear()
                    # add parent point (if exists)
                    if point['parent'] >= 0:
                        parent_point = next((p for p in swc_data if p['index'] == point['parent']), None)
                        if parent_point:
                            h.pt3dadd(parent_point['x'], parent_point['y'], parent_point['z'],
                                      parent_point['radius'] * 2)

                    # add current point
                    h.pt3dadd(point['x'], point['y'], point['z'], point['radius'] * 2)

                    # add child points
                    if point['index'] in points_by_parent:
                        for child in points_by_parent[point['index']]:
                            h.pt3dadd(child['x'], child['y'], child['z'], child['radius'] * 2)
                    h.pop_section()

            # connect sections
            for point in swc_data:
                if point['parent'] >= 0:
                    child_sec = section_dict.get(point['index'])
                    parent_sec = section_dict.get(point['parent'])
                    if child_sec and parent_sec and child_sec != parent_sec:
                        child_sec.connect(parent_sec(1))

    # create neuron
    if _rev_flags.fixed_import():
        # Revision: one section per unbranched run of the reconstruction, lengths and areas as in
        # the file; the axon is the reconstructed initial segment (the node/internode chain is
        # attached to its distal end by apply_myelin_to_cell).  See revcore/pair_cell.py.
        # NIMG_REV_FIXED_IMPORT=0 restores ImportedCell.create_sections (one section per SWC
        # point, each drawn through its parent, itself and all its children).
        cell = _rev_pair.build(morph_file, prefix=pfx, Ra=_rev_flags.pair_ra(), cm=1.0)
        logging.info(f"[REV] imported {os.path.basename(morph_file)}: {cell.rev}")
    else:
        cell = ImportedCell()
        cell.create_sections()

    # set neuron type (based on filename)
    # pyramidal neuron starts with 'c', interneuron starts with 'non-c'
    filename = os.path.basename(morph_file)
    cell.is_interneuron = not filename.startswith('c')

    # save morphology file path (for LFPy and other analysis)
    cell.morph_file = morph_file
    cell._rev_morph_path = morph_file  # resolved path (simulate_connection overwrites morph_file)

    # 🔑 only set basic electrophysiological parameters, not involve myelination
    for sec in cell.all_sections:
        # basic membrane properties (set for all sections uniformly)
        sec.Ra = _rev_flags.pair_ra()  # axial resistance (Ω·cm); 100 as copied, NIMG_REV_PAIR_RA
        sec.cm = 1    # membrane capacitance (μF/cm²) - myelination will override axon cm
        
        # insert HH ion channel mechanism
        # set HH mechanism parameters based on neuron type
        if cell.is_interneuron:
            # interneuron properties
            params = config.ion_channel_params['interneuron']
        else:
            # pyramidal properties
            params = config.ion_channel_params['pyramidal']

        # set HH mechanism parameters
        g_na = float(params['gnabar_hh'])
        if not _section_is_axon(sec, cell):
            g_na *= float(SOMA_DEND_GNABAR_SCALE)
        _hh_set_section_params(
            sec, g_na, params['gkbar_hh'], params['gl_hh'], params['el_hh']
        )

    logging.info(f"successfully created neuron: {len(cell.all_sections)} sections, "
                f"soma: {1 if cell.soma else 0}, "
                f"dendrites: {len(cell.dend)}, "
                f"axon: {len(cell.axon)}, "
                f"type: {'interneuron' if cell.is_interneuron else 'pyramidal'}")
    
    return cell

def create_ball_stick_cell(morph_file, config):
    """Create a lightweight ball-and-stick cell for fast debug iterations."""
    class SimpleCell:
        pass

    cell = SimpleCell()
    cell.all_sections = []
    cell.dend = []
    cell.axon = []
    cell.soma = None

    filename = os.path.basename(morph_file)
    cell.is_interneuron = not filename.startswith('c')
    cell.morph_file = morph_file

    soma = h.Section(name='soma')
    soma.L = 20.0
    soma.diam = 20.0
    soma.nseg = 1
    cell.soma = soma
    cell.all_sections.append(soma)

    axon = h.Section(name='axon_0')
    axon.L = 100.0
    axon.diam = 1.0
    axon.nseg = 5
    axon.connect(soma(1))
    cell.axon.append(axon)
    cell.all_sections.append(axon)

    dend = h.Section(name='dend_0')
    dend.L = 200.0
    dend.diam = 2.0
    dend.nseg = 5
    dend.connect(soma(0))
    cell.dend.append(dend)
    cell.all_sections.append(dend)

    params = (
        config.ion_channel_params['interneuron']
        if cell.is_interneuron
        else config.ion_channel_params['pyramidal']
    )
    for sec in cell.all_sections:
        sec.Ra = _rev_flags.pair_ra()
        sec.cm = 1
        g_na = float(params['gnabar_hh'])
        if 'axon' not in str(sec.name()):
            g_na *= float(SOMA_DEND_GNABAR_SCALE)
        _hh_set_section_params(
            sec, g_na, params['gkbar_hh'], params['gl_hh'], params['el_hh']
        )

    logging.info(
        f"[BALL_STICK] created neuron: soma=1, dendrites={len(cell.dend)}, "
        f"axon={len(cell.axon)}, type={'interneuron' if cell.is_interneuron else 'pyramidal'}"
    )
    return cell

def save_signals(t, v_pre, v_post, save_dir, pre_type, post_type, sim_data=None):
    """save signal data

    parameters:
        t: time vector
        v_pre: pre-synaptic neuron soma voltage
        v_post: post-synaptic neuron soma voltage
        save_dir: save directory
        pre_type: pre-synaptic neuron type
        post_type: post-synaptic neuron type
        sim_data: dictionary containing additional signal data
    """
    try:
        # create save directory
        signal_dir = os.path.join(save_dir, 'signals')
        os.makedirs(signal_dir, exist_ok=True)
        # logging.info(f"create signal save directory: {signal_dir}")

        # generate unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"{pre_type}_to_{post_type}_{timestamp}"

        # save as NumPy format
        np_path = os.path.join(signal_dir, f"{base_name}.npz")
        np.savez(np_path, t=t, v_pre=v_pre, v_post=v_post)
        # logging.info(f"save NumPy data to: {np_path}")

        # save as CSV format
        csv_path = os.path.join(signal_dir, f"{base_name}.csv")
        csv_data = np.column_stack((t, v_pre, v_post))
        np.savetxt(csv_path, csv_data, delimiter=',',
                   header='Time(ms),V_pre(mV),V_post(mV)')
        # logging.info(f"save CSV data to: {csv_path}")

        # save as MAT format, include all signals
        mat_path = os.path.join(signal_dir, f"{base_name}_all_signals.mat")
        mat_data = {
            't': t,
            'v_pre_soma': v_pre,  # pre-synaptic neuron soma voltage
            'v_post_soma': v_post,  # post-synaptic neuron soma voltage
            'pre_type': pre_type,
            'post_type': post_type,
            'timestamp': timestamp
        }

        # if there are additional signal data, add to mat_data
        if sim_data:
            # add membrane current and LFP signal
            for key in ['imem', 'pre_imem', 'post_imem', 'lfp', 'lfp_pre', 'lfp_post']:
                if key in sim_data and sim_data[key] is not None:
                    mat_data[key] = sim_data[key]

            # add dendritic voltage data
            if 'dend_vs_array' in sim_data and sim_data['dend_vs_array']:
                dend_vs = sim_data['dend_vs_array']

                # ensure dend_vs is a list of arrays
                if not isinstance(dend_vs, list):
                    dend_vs = [dend_vs]

                # get location names
                location_names = sim_data.get('location_names', ["proximal", "middle", "distal"])

                # add dendritic voltage data for each location
                for i, v_dend in enumerate(dend_vs):
                    if i < len(dend_vs):
                        location = location_names[i] if i < len(location_names) else f"location{i}"
                        key_name = f'v_dend_{location}'
                        # ensure v_dend is a numpy array
                        v_dend_array = v_dend if isinstance(v_dend, np.ndarray) else np.array(v_dend)
                        mat_data[key_name] = v_dend_array
                        # logging.info(f"add dendritic voltage data: {key_name}, shape: {v_dend_array.shape}")

            # add axon voltage data
            if 'axon_vs_array' in sim_data and sim_data['axon_vs_array']:
                axon_positions = ['axon_initial', 'axon_middle', 'axon_terminal']  # change to English names
                for i, v_axon in enumerate(sim_data['axon_vs_array']):
                    if i < len(axon_positions):
                        mat_data[f'v_{axon_positions[i]}'] = v_axon
                        # logging.info(f"add axon voltage data: v_{axon_positions[i]}, shape: {v_axon.shape}")

        # save MAT file
        savemat(mat_path, mat_data)
        # logging.info(f"save MAT data to: {mat_path}")
        # logging.info(f"saved signals include: {list(mat_data.keys)}")

    except Exception as e:
        logging.error(f"error saving signal data: {str(e)}")
        logging.error(f"error saving signal stack: {traceback.format_exc()}")

def calculate_psp_metrics(t, v, pre_type, stim_start=25, next_stim_start=None):
    # print(f"\n[PSP_METRICS] ===== start calculating PSP metrics =====")
    # print(f"[PSP_METRICS] function called: pre_type={pre_type}, stim_start={stim_start}")
    # print(f"[PSP_METRICS] signal length: len(t)={len(t)}, len(v)={len(v)}")
    
    metrics = get_empty_metrics()

    stim_start = float(stim_start)
    response_duration = 150.0
    baseline_start = max(0.0, stim_start - 5.0)
    baseline_end = stim_start - 1.0
    baseline_window = (baseline_start, baseline_end)
    baseline_mask = (t >= baseline_window[0]) & (t <= baseline_window[1])
    baseline = float(np.mean(v[baseline_mask])) if np.any(baseline_mask) else np.nan
    if (not np.isfinite(baseline)) or (np.any(baseline_mask) and int(np.sum(baseline_mask)) < 2):
        pre_mask = t < stim_start
        baseline = float(np.mean(v[pre_mask])) if np.any(pre_mask) else float(np.mean(v))

    metrics['baseline'] = baseline

    response_start = stim_start
    response_end = stim_start + response_duration
    if next_stim_start is not None:
        try:
            next_stim = float(next_stim_start)
            # Keep analysis strictly before next stimulus.
            if next_stim > stim_start:
                response_end = min(response_end, next_stim - 0.5)
        except Exception:
            pass
    if response_end <= response_start:
        response_end = response_start + min(5.0, response_duration)
    response_window = (response_start, response_end)
    response_mask = (t >= response_start) & (t <= response_end)
    v_response = v[response_mask]
    t_response = t[response_mask]

    if len(v_response) == 0:
        return metrics

    v_shift_r = np.asarray(v_response, dtype=float) - float(baseline)
    is_epsp = (pre_type == 'pyramidal')
    metrics['psp_type'] = 'EPSP' if is_epsp else 'IPSP'
    # Avoid picking the exact stimulation timestamp as a pseudo-peak.
    # This is important for rise-time calculation in fast IPSP cases.
    peak_search_delay_ms = 1.0
    peak_search_mask = np.asarray(t_response, dtype=float) >= (stim_start + peak_search_delay_ms)
    if np.any(peak_search_mask):
        v_for_peak = np.asarray(v_shift_r[peak_search_mask], dtype=float)
        t_for_peak = np.asarray(t_response[peak_search_mask], dtype=float)
        if is_epsp:
            local_peak_idx = int(np.argmax(v_for_peak))
        else:
            local_peak_idx = int(np.argmin(v_for_peak))
        peak_value = float(v_for_peak[local_peak_idx] + baseline)
        peak_time = float(t_for_peak[local_peak_idx])
        peak_idx_candidates = np.where(np.asarray(t_response, dtype=float) == peak_time)[0]
        peak_idx = int(peak_idx_candidates[0]) if len(peak_idx_candidates) > 0 else int(np.argmin(np.abs(np.asarray(t_response, dtype=float) - peak_time)))
    else:
        if is_epsp:
            peak_idx = int(np.argmax(v_shift_r))
        else:
            peak_idx = int(np.argmin(v_shift_r))
        peak_value = float(v_response[peak_idx])
        peak_time = float(t_response[peak_idx])

    if is_epsp:
        amplitude = float(peak_value - baseline)
    else:
        amplitude = float(baseline - peak_value)

    metrics['amplitude'] = float(max(0.0, amplitude))
    amplitude = metrics['amplitude']

    # Debug: if PSP amplitude is zero/NaN, print key quantities.
    # This is crucial because the plots may show a visual deflection, but the PSP
    # detector can still return amplitude=0 depending on window alignment/direction.
    if (not np.isfinite(amplitude)) or abs(float(amplitude)) < 1e-12:
        try:
            print(
                f"[PSP-debug] stim_start={stim_start}, is_epsp={is_epsp}, "
                f"baseline={float(baseline) if np.isfinite(baseline) else baseline}, "
                f"peak_value={float(peak_value) if np.isfinite(peak_value) else peak_value}, "
                f"amplitude={amplitude}, len(v_response)={len(v_response)}, "
                f"response_window={response_window}, baseline_window={baseline_window}, "
                f"peak_time={(float(t_response[peak_idx]) if len(t_response)>0 else None)}",
                flush=True
            )
        except Exception:
            pass
    
    # create interpolation data to improve resolution of all time metrics
    # create interpolation data when amplitude > 0, for all subsequent metrics calculation
    t_interp = None
    v_interp = None
    if amplitude > 0:
        from scipy import interpolate
        
        # --- Robust interpolation guard ---
        # SciPy's cubic spline requires strictly increasing x (no duplicates).
        # Your NEURON traces can contain duplicated timestamps (e.g. exactly at 100 ms),
        # which would trigger: "Expect x to not have duplicates".
        order = np.argsort(t_response)
        t_sorted = np.asarray(t_response)[order]
        v_sorted = np.asarray(v_response)[order]

        # unique timestamps
        t_unique, unique_idx = np.unique(t_sorted, return_index=True)
        v_unique = v_sorted[unique_idx]

        if len(t_unique) < 2:
            metrics['peak_time'] = float(t_unique[0]) if len(t_unique) == 1 else float(t_response[0])
            t_interp = t_unique
            v_interp = v_unique
        else:
            # choose dt based on median diff (after uniquing -> strictly positive diffs)
            dt_original = float(np.median(np.diff(t_unique)))
            if not np.isfinite(dt_original) or dt_original <= 0:
                # fallback to a safe small dt
                dt_original = float(np.max(np.diff(t_unique))) if len(t_unique) > 2 else 1e-3

            interp_factor = 20.0
            dt_interp = dt_original / interp_factor

            # cap interpolation size to avoid enormous allocations
            max_points = 200000  # hard cap
            duration = float(t_unique[-1] - t_unique[0])
            if duration <= 0 or not np.isfinite(duration):
                dt_interp = dt_original
            else:
                # ensure number of points <= max_points
                n_est = duration / dt_interp
                if n_est > max_points:
                    dt_interp = duration / max_points
                    if dt_interp <= 0 or not np.isfinite(dt_interp):
                        dt_interp = dt_original

            t_interp = np.arange(t_unique[0], t_unique[-1] + 0.5 * dt_interp, dt_interp)
        
        # use cubic spline interpolation
        if len(t_unique) >= 4:
            f_interp = interpolate.interp1d(t_unique, v_unique, kind='cubic',
                                           bounds_error=False, fill_value='extrapolate')
            v_interp = f_interp(t_interp)
        else:
            # if data points are too few, use linear interpolation
            f_interp = interpolate.interp1d(t_unique, v_unique, kind='linear',
                                           bounds_error=False, fill_value='extrapolate')
            v_interp = f_interp(t_interp)
        
        # use interpolated data to calculate peak time (more accurate); peak vs pre-stim baseline
        v_interp_arr = np.asarray(v_interp, dtype=float)
        t_interp_arr = np.asarray(t_interp, dtype=float)
        interp_peak_mask = t_interp_arr >= (stim_start + peak_search_delay_ms)
        if np.any(interp_peak_mask):
            valid_idx = np.where(interp_peak_mask)[0]
            if is_epsp:
                local_idx = int(np.argmax((v_interp_arr - float(baseline))[interp_peak_mask]))
            else:
                local_idx = int(np.argmin((v_interp_arr - float(baseline))[interp_peak_mask]))
            peak_idx_interp = int(valid_idx[local_idx])
        else:
            if is_epsp:
                peak_idx_interp = int(np.argmax(v_interp_arr - float(baseline)))
            else:
                peak_idx_interp = int(np.argmin(v_interp_arr - float(baseline)))
        metrics['peak_time'] = float(t_interp[peak_idx_interp])
    else:
        # if amplitude <= 0, use original data
        metrics['peak_time'] = float(t_response[peak_idx])

    # calculate rise time and decay time (considering direction)
    # use interpolation to improve time resolution, avoid quantization error
    if amplitude > 0 and t_interp is not None and v_interp is not None:
        
        # Rise time (10% -> 90%) should be measured only on rising phase (before peak).
        # This avoids mixing rising and decaying crossings, which can incorrectly yield 0 ms.
        v_for_peak = np.asarray(v_interp, dtype=float)
        t_interp_arr = np.asarray(t_interp, dtype=float)
        interp_peak_mask = t_interp_arr >= (stim_start + peak_search_delay_ms)
        if np.any(interp_peak_mask):
            valid_idx = np.where(interp_peak_mask)[0]
            if is_epsp:
                local_idx = int(np.argmax((v_for_peak - float(baseline))[interp_peak_mask]))
            else:
                local_idx = int(np.argmin((v_for_peak - float(baseline))[interp_peak_mask]))
            peak_idx_interp = int(valid_idx[local_idx])
        else:
            peak_idx_interp = int(
                np.argmax(v_for_peak - float(baseline)) if is_epsp else np.argmin(v_for_peak - float(baseline))
            )
        signal_interp = (v_interp - baseline) if is_epsp else (baseline - v_interp)
        signal_interp = np.asarray(signal_interp, dtype=float)
        
        def _first_threshold_crossing_time(signal, t_axis, threshold):
            if signal is None or len(signal) < 2:
                return np.nan
            idxs = np.where(signal >= threshold)[0]
            if len(idxs) == 0:
                return np.nan
            i = int(idxs[0])
            if i == 0:
                return float(t_axis[0])
            s1, s2 = signal[i - 1], signal[i]
            t1, t2 = t_axis[i - 1], t_axis[i]
            if abs(s2 - s1) < 1e-12:
                return float(t2)
            return float(t1 + (threshold - s1) * (t2 - t1) / (s2 - s1))
        
        rise_time_ok = False
        if peak_idx_interp >= 2:
            rise_signal = signal_interp[:peak_idx_interp + 1]
            rise_time_axis = t_interp_arr[:peak_idx_interp + 1]
            t10 = _first_threshold_crossing_time(rise_signal, rise_time_axis, 0.1 * amplitude)
            t90 = _first_threshold_crossing_time(rise_signal, rise_time_axis, 0.9 * amplitude)
            if np.isfinite(t10) and np.isfinite(t90) and t90 > t10:
                metrics['rise_time'] = float(t90 - t10)
                rise_time_ok = True
        
        if not rise_time_ok:
            # Fallback to original-resolution signal with same "pre-peak only" principle.
            signal_orig = (v_response - baseline) if is_epsp else (baseline - v_response)
            signal_orig = np.asarray(signal_orig, dtype=float)
            # signal_orig is already direction-normalized (EPSP/IPSP both positive for deflection),
            # so peak index should always use argmax.
            orig_peak_mask = np.asarray(t_response, dtype=float) >= (stim_start + peak_search_delay_ms)
            if np.any(orig_peak_mask):
                valid_idx_orig = np.where(orig_peak_mask)[0]
                local_idx_orig = int(np.argmax(signal_orig[orig_peak_mask]))
                peak_idx_orig = int(valid_idx_orig[local_idx_orig])
            else:
                peak_idx_orig = int(np.argmax(signal_orig))
            if peak_idx_orig >= 2:
                rise_signal_orig = signal_orig[:peak_idx_orig + 1]
                rise_time_axis_orig = np.asarray(t_response[:peak_idx_orig + 1], dtype=float)
                t10o = _first_threshold_crossing_time(rise_signal_orig, rise_time_axis_orig, 0.1 * amplitude)
                t90o = _first_threshold_crossing_time(rise_signal_orig, rise_time_axis_orig, 0.9 * amplitude)
                if np.isfinite(t10o) and np.isfinite(t90o) and t90o > t10o:
                    metrics['rise_time'] = float(t90o - t10o)
                else:
                    metrics['rise_time'] = np.nan
            else:
                metrics['rise_time'] = np.nan

        if is_epsp:
            decay_levels = [baseline + 0.9 * amplitude, baseline + 0.37 * amplitude]
        else:
            decay_levels = [baseline - 0.9 * amplitude, baseline - 0.37 * amplitude]

        decay_times = []
        for level in decay_levels:
            crossings = np.where(np.diff(np.signbit(v_interp - level)))[0]
            if len(crossings) > 0:
                idx = crossings[-1]
                if idx < len(v_interp) - 1:
                    v1, v2 = v_interp[idx], v_interp[idx + 1]
                    t1, t2 = t_interp[idx], t_interp[idx + 1]
                    if abs(v2 - v1) > 1e-10:
                        t_cross = t1 + (level - v1) * (t2 - t1) / (v2 - v1)
                        decay_times.append(t_cross)
                    else:
                        decay_times.append(t_interp[idx])
                else:
                    decay_times.append(t_interp[idx])

        if len(decay_times) == 2:
            decay_times.sort()
            decay_time = decay_times[1] - decay_times[0]
            if decay_time < 0:
                decay_time = 0
            metrics['decay_time'] = float(decay_time)
        else:
            decay_times_orig = []
            for level in decay_levels:
                crossings = np.where(np.diff(np.signbit(v_response - level)))[0]
                if len(crossings) > 0:
                    decay_times_orig.append(t_response[crossings[-1]])
            if len(decay_times_orig) == 2:
                decay_times_orig.sort()
                decay_time = decay_times_orig[1] - decay_times_orig[0]
                if decay_time < 0:
                    decay_time = 0
                metrics['decay_time'] = float(decay_time)
            else:
                metrics['decay_time'] = np.nan

    if amplitude > 0 and t_interp is not None and v_interp is not None:
        
        if is_epsp:
            threshold = baseline + 0.1 * amplitude
            above_threshold_interp = v_interp > threshold
        else:
            threshold = baseline - 0.1 * amplitude
            above_threshold_interp = v_interp < threshold
        
        if np.any(above_threshold_interp):
            start_idx_interp = np.where(above_threshold_interp)[0][0]
            end_idx_interp = np.where(above_threshold_interp)[0][-1]
            
            if start_idx_interp > 0 and start_idx_interp < len(v_interp) - 1:
                v1, v2 = v_interp[start_idx_interp-1], v_interp[start_idx_interp]
                t1, t2 = t_interp[start_idx_interp-1], t_interp[start_idx_interp]
                if abs(v2 - v1) > 1e-10:
                    start_time = t1 + (threshold - v1) * (t2 - t1) / (v2 - v1)
                else:
                    start_time = t_interp[start_idx_interp]
            else:
                start_time = t_interp[start_idx_interp]
            
            if end_idx_interp > 0 and end_idx_interp < len(v_interp) - 1:
                v1, v2 = v_interp[end_idx_interp-1], v_interp[end_idx_interp]
                t1, t2 = t_interp[end_idx_interp-1], t_interp[end_idx_interp]
                if abs(v2 - v1) > 1e-10:
                    end_time = t1 + (threshold - v1) * (t2 - t1) / (v2 - v1)
                else:
                    end_time = t_interp[end_idx_interp]
            else:
                end_time = t_interp[end_idx_interp]
            
            metrics['start_time'] = float(start_time)
            metrics['end_time'] = float(end_time)
            metrics['duration'] = float(end_time - start_time)
        else:
            if is_epsp:
                above_threshold = v_response > threshold
            else:
                above_threshold = v_response < threshold
            if np.any(above_threshold):
                start_idx = np.where(above_threshold)[0][0]
                end_idx = np.where(above_threshold)[0][-1]
                metrics['start_time'] = float(t_response[start_idx])
                metrics['end_time'] = float(t_response[end_idx])
                metrics['duration'] = float(t_response[end_idx] - t_response[start_idx])
        
        if is_epsp:
            half_level = baseline + 0.5 * amplitude
            above_half_interp = v_interp > half_level
        else:
            half_level = baseline - 0.5 * amplitude
            above_half_interp = v_interp < half_level
        
        if np.any(above_half_interp):
            half_start_interp = np.where(above_half_interp)[0][0]
            half_end_interp = np.where(above_half_interp)[0][-1]
            
            if half_start_interp > 0 and half_start_interp < len(v_interp) - 1:
                v1, v2 = v_interp[half_start_interp-1], v_interp[half_start_interp]
                t1, t2 = t_interp[half_start_interp-1], t_interp[half_start_interp]
                if abs(v2 - v1) > 1e-10:
                    half_start_time = t1 + (half_level - v1) * (t2 - t1) / (v2 - v1)
                else:
                    half_start_time = t_interp[half_start_interp]
            else:
                half_start_time = t_interp[half_start_interp]
            
            if half_end_interp > 0 and half_end_interp < len(v_interp) - 1:
                v1, v2 = v_interp[half_end_interp-1], v_interp[half_end_interp]
                t1, t2 = t_interp[half_end_interp-1], t_interp[half_end_interp]
                if abs(v2 - v1) > 1e-10:
                    half_end_time = t1 + (half_level - v1) * (t2 - t1) / (v2 - v1)
                else:
                    half_end_time = t_interp[half_end_interp]
            else:
                half_end_time = t_interp[half_end_interp]
            
            metrics['half_width'] = float(half_end_time - half_start_time)
        else:
            if is_epsp:
                above_half = v_response > half_level
            else:
                above_half = v_response < half_level
            if np.any(above_half):
                half_start = np.where(above_half)[0][0]
                half_end = np.where(above_half)[0][-1]
                metrics['half_width'] = float(t_response[half_end] - t_response[half_start])
        
        metrics['phase_delay'] = float(metrics['peak_time'] - stim_start)
    else:
        if is_epsp:
            threshold = baseline + 0.1 * amplitude if amplitude > 0 else baseline
            above_threshold = v_response > threshold
        else:
            threshold = baseline - 0.1 * amplitude if amplitude > 0 else baseline
            above_threshold = v_response < threshold
        
        if np.any(above_threshold):
            start_idx = np.where(above_threshold)[0][0]
            end_idx = np.where(above_threshold)[0][-1]
            metrics['start_time'] = float(t_response[start_idx])
            metrics['end_time'] = float(t_response[end_idx])
            metrics['duration'] = float(t_response[end_idx] - t_response[start_idx])
        
        # Calculate half-width
        if amplitude > 0:
            if is_epsp:
                half_level = baseline + 0.5 * amplitude
                above_half = v_response > half_level
            else:
                half_level = baseline - 0.5 * amplitude
                above_half = v_response < half_level
            
            if np.any(above_half):
                half_start = np.where(above_half)[0][0]
                half_end = np.where(above_half)[0][-1]
                metrics['half_width'] = float(t_response[half_end] - t_response[half_start])
        
        metrics['phase_delay'] = float(t_response[peak_idx] - stim_start)
    
    if amplitude > 0 and t_interp is not None and v_interp is not None:
        dv_dt_interp = np.diff(v_interp) / np.diff(t_interp)
        if is_epsp:
            metrics['max_dv_dt'] = float(np.max(dv_dt_interp))
        else:
            metrics['max_dv_dt'] = float(np.min(dv_dt_interp))
    else:
        dv_dt = np.diff(v_response) / np.diff(t_response)
        if is_epsp:
            metrics['max_dv_dt'] = float(np.max(dv_dt))
        else:
            metrics['max_dv_dt'] = float(np.min(dv_dt))

    if len(v_response) > peak_idx + 1:
        post_peak = v_response[peak_idx:]
        try:
            from scipy.signal import find_peaks
            peaks, _ = find_peaks(post_peak if is_epsp else -post_peak)
            if len(peaks) > 1:
                period = np.mean(np.diff(t_response[peaks]))
                metrics['oscillation_freq'] = 1000 / period
        except:
            pass

        v_baseline = v_response - baseline
        dt = t_response[1] - t_response[0] if len(t_response) > 1 else 0.05
        

        if len(v_baseline) > 0:
            try:
                metrics['total_energy'] = float(np.sum(v_baseline ** 2) * dt)
                
                metrics['relative_energy'] = float(metrics['total_energy'] / len(v_baseline))
                
                if len(v_baseline) == len(t_response):
                    metrics['area_under_curve'] = float(np.trapezoid(np.abs(v_baseline), t_response))
                else:
                    metrics['area_under_curve'] = np.nan
                
            except Exception as e:
                metrics['total_energy'] = np.nan
                metrics['relative_energy'] = np.nan
                metrics['area_under_curve'] = np.nan
        else:
            pass

        # print(f"[PSP_METRICS] len(v_baseline)={len(v_baseline)}, amplitude={amplitude:.6f}, peak_idx={peak_idx}")
        # print(f"[PSP_METRICS] is_epsp={is_epsp}, pre_type={pre_type}")
        
        if len(v_baseline) > 5 and amplitude > 0.001:
            try:
                if peak_idx < len(v_baseline) - 5:
                    decay_signal = v_baseline[peak_idx:]
                    decay_time = t_response[peak_idx:]
                    
                    if len(decay_signal) == 0:
                        metrics['psp_decay_tau'] = np.nan
                        metrics['psp_characteristic_freq'] = np.nan
                    else:
                        peak_amplitude = abs(decay_signal[0])
                        
                        decay_threshold = peak_amplitude * 0.37
                        
                        if is_epsp:
                            decay_indices = np.where(decay_signal < decay_threshold)[0]
                        else:
                            decay_indices = np.where(decay_signal > -decay_threshold)[0]

                        
                        if len(decay_indices) > 0:
                            tau_idx = decay_indices[0]
                            tau_time = decay_time[tau_idx] - decay_time[0]
                            
                            if tau_time > 0:
                                metrics['psp_decay_tau'] = float(tau_time)  # ms
                                metrics['psp_characteristic_freq'] = float(1000.0 / (2 * np.pi * tau_time))  # Hz
                            else:
                                metrics['psp_decay_tau'] = np.nan
                                metrics['psp_characteristic_freq'] = np.nan
                        else:
                            metrics['psp_decay_tau'] = np.nan
                            metrics['psp_characteristic_freq'] = np.nan

                if peak_idx > 2:
                    rise_signal = v_baseline[:peak_idx + 1]
                    rise_time_array = t_response[:peak_idx + 1]

                    if is_epsp:
                        rise_10_threshold = amplitude * 0.1
                        rise_90_threshold = amplitude * 0.9
                        rise_10_idx = np.where(rise_signal >= rise_10_threshold)[0]
                        rise_90_idx = np.where(rise_signal >= rise_90_threshold)[0]
                    else:
                        rise_10_threshold = -amplitude * 0.1
                        rise_90_threshold = -amplitude * 0.9
                        rise_10_idx = np.where(rise_signal <= rise_10_threshold)[0]
                        rise_90_idx = np.where(rise_signal <= rise_90_threshold)[0]


                    if len(rise_10_idx) > 0 and len(rise_90_idx) > 0:
                        from scipy import interpolate
                        
                        dt_rise = rise_time_array[1] - rise_time_array[0] if len(rise_time_array) > 1 else 0.05
                        dt_interp_rise = dt_rise / 20.0
                        t_rise_interp = np.arange(rise_time_array[0], rise_time_array[-1] + dt_interp_rise, dt_interp_rise)
                        
                        if len(rise_time_array) >= 4:
                            f_rise_interp = interpolate.interp1d(rise_time_array, rise_signal, kind='cubic',
                                                                bounds_error=False, fill_value='extrapolate')
                            rise_signal_interp = f_rise_interp(t_rise_interp)
                        else:
                            f_rise_interp = interpolate.interp1d(rise_time_array, rise_signal, kind='linear',
                                                                bounds_error=False, fill_value='extrapolate')
                            rise_signal_interp = f_rise_interp(t_rise_interp)
                        
                        rise_10_idx_interp = np.where(rise_signal_interp >= rise_10_threshold)[0] if is_epsp else np.where(rise_signal_interp <= rise_10_threshold)[0]
                        rise_90_idx_interp = np.where(rise_signal_interp >= rise_90_threshold)[0] if is_epsp else np.where(rise_signal_interp <= rise_90_threshold)[0]
                        
                        if len(rise_10_idx_interp) > 0 and len(rise_90_idx_interp) > 0:
                            idx_10 = rise_10_idx_interp[0]
                            idx_90 = rise_90_idx_interp[0]
                            
                            if idx_10 < len(rise_signal_interp) - 1:
                                v1, v2 = rise_signal_interp[idx_10], rise_signal_interp[idx_10 + 1]
                                t1, t2 = t_rise_interp[idx_10], t_rise_interp[idx_10 + 1]
                                if abs(v2 - v1) > 1e-10:
                                    rise_10_time = t1 + (rise_10_threshold - v1) * (t2 - t1) / (v2 - v1)
                                else:
                                    rise_10_time = t_rise_interp[idx_10]
                            else:
                                rise_10_time = t_rise_interp[idx_10]
                            
                            if idx_90 < len(rise_signal_interp) - 1:
                                v1, v2 = rise_signal_interp[idx_90], rise_signal_interp[idx_90 + 1]
                                t1, t2 = t_rise_interp[idx_90], t_rise_interp[idx_90 + 1]
                                if abs(v2 - v1) > 1e-10:
                                    rise_90_time = t1 + (rise_90_threshold - v1) * (t2 - t1) / (v2 - v1)
                                else:
                                    rise_90_time = t_rise_interp[idx_90]
                            else:
                                rise_90_time = t_rise_interp[idx_90]
                            
                            rise_time_10_90 = rise_90_time - rise_10_time
                            
                            if rise_time_10_90 < 0:
                                rise_time_10_90 = 0

                            metrics['psp_rise_time_10_90'] = float(rise_time_10_90)  # ms
                            metrics['psp_rise_freq'] = float(
                                1000.0 / (4 * rise_time_10_90)) if rise_time_10_90 > 0 else np.nan  # Hz
                        else:
                            rise_10_time = rise_time_array[rise_10_idx[0]]
                            rise_90_time = rise_time_array[rise_90_idx[0]]
                            rise_time_10_90 = rise_90_time - rise_10_time
                            if rise_time_10_90 < 0:
                                rise_time_10_90 = 0
                            metrics['psp_rise_time_10_90'] = float(rise_time_10_90)  # ms
                            metrics['psp_rise_freq'] = float(
                                1000.0 / (4 * rise_time_10_90)) if rise_time_10_90 > 0 else np.nan  # Hz
                    else:
                        metrics['psp_rise_time_10_90'] = np.nan
                        metrics['psp_rise_freq'] = np.nan

                if len(v_baseline) > 20:
                    from scipy import signal
                    fs = 1.0 / dt

                    target_df = 0.5
                    nperseg_target = int(fs / target_df)
                    
                    nperseg_min = 64
                    nperseg_max = 1024
                    nperseg_base = max(len(v_baseline) // 2, nperseg_min)
                    nperseg = min(nperseg_base, nperseg_target, nperseg_max)
                    
                    nperseg_power2 = 2 ** int(np.log2(nperseg))
                    if nperseg_power2 < nperseg_min:
                        nperseg_power2 = nperseg_min
                    elif nperseg_power2 > nperseg_max:
                        nperseg_power2 = nperseg_max
                    nperseg = nperseg_power2
                    
                    
                    if nperseg >= nperseg_min:
                        try:
                            freqs, psd = signal.welch(v_baseline, fs, nperseg=nperseg, 
                                                     noverlap=nperseg // 2, 
                                                     window='hann',
                                                     scaling='density')

                            if len(psd) > 0 and np.sum(psd) > 0:
                                spectral_centroid = np.sum(freqs * psd) / np.sum(psd)
                                metrics['psp_spectral_centroid'] = float(spectral_centroid)  # Hz

                                total_power = np.sum(psd)
                                cumulative_power = np.cumsum(psd) / total_power

                                f_low_idx = np.where(cumulative_power >= 0.05)[0]
                                f_high_idx = np.where(cumulative_power >= 0.95)[0]

                                if len(f_low_idx) > 0 and len(f_high_idx) > 0:
                                    if f_low_idx[0] > 0:
                                        idx_low = f_low_idx[0]
                                        if idx_low > 0:
                                            p1, p2 = cumulative_power[idx_low-1], cumulative_power[idx_low]
                                            f1, f2 = freqs[idx_low-1], freqs[idx_low]
                                            if abs(p2 - p1) > 1e-10:
                                                f_low = f1 + (0.05 - p1) * (f2 - f1) / (p2 - p1)
                                            else:
                                                f_low = freqs[idx_low]
                                        else:
                                            f_low = freqs[idx_low]
                                    else:
                                        f_low = freqs[f_low_idx[0]]
                                    
                                    if f_high_idx[0] > 0:
                                        idx_high = f_high_idx[0]
                                        if idx_high > 0:
                                            p1, p2 = cumulative_power[idx_high-1], cumulative_power[idx_high]
                                            f1, f2 = freqs[idx_high-1], freqs[idx_high]
                                            if abs(p2 - p1) > 1e-10:
                                                f_high = f1 + (0.95 - p1) * (f2 - f1) / (p2 - p1)
                                            else:
                                                f_high = freqs[idx_high]
                                        else:
                                            f_high = freqs[idx_high]
                                    else:
                                        f_high = freqs[f_high_idx[0]]
                                    
                                    bandwidth = f_high - f_low

                                    metrics['psp_bandwidth_90'] = float(bandwidth)  # Hz
                                    metrics['psp_freq_low'] = float(f_low)  # Hz
                                    metrics['psp_freq_high'] = float(f_high)  # Hz
                                else:
                                    metrics['psp_bandwidth_90'] = np.nan
                                    metrics['psp_freq_low'] = np.nan
                                    metrics['psp_freq_high'] = np.nan
                            else:
                                metrics['psp_spectral_centroid'] = np.nan
                                metrics['psp_bandwidth_90'] = np.nan
                                metrics['psp_freq_low'] = np.nan
                                metrics['psp_freq_high'] = np.nan
                        except Exception as e:
                            import traceback
                            metrics['psp_spectral_centroid'] = np.nan
                            metrics['psp_bandwidth_90'] = np.nan
                            metrics['psp_freq_low'] = np.nan
                            metrics['psp_freq_high'] = np.nan
                    else:
                        metrics['psp_spectral_centroid'] = np.nan
                        metrics['psp_bandwidth_90'] = np.nan
                        metrics['psp_freq_low'] = np.nan
                        metrics['psp_freq_high'] = np.nan
                else:
                    metrics['psp_spectral_centroid'] = np.nan
                    metrics['psp_bandwidth_90'] = np.nan
                    metrics['psp_freq_low'] = np.nan
                    metrics['psp_freq_high'] = np.nan

            except Exception as e:
                for key in ['psp_decay_tau', 'psp_characteristic_freq', 'psp_rise_time_10_90',
                            'psp_rise_freq', 'psp_spectral_centroid', 'psp_bandwidth_90',
                            'psp_freq_low', 'psp_freq_high']:
                    metrics[key] = np.nan
        else:
            pass

        if len(v_baseline) > 1:
            try:
                from scipy import stats
                metrics['skewness'] = float(stats.skew(v_baseline))
                metrics['kurtosis'] = float(stats.kurtosis(v_baseline))
            except Exception as e:
                logging.warning(f"统计指标计算失败: {e}")

        if len(v_baseline) > 2 and peak_idx > 0 and peak_idx < len(v_baseline) - 1:
            try:
                left_side = v_baseline[:peak_idx]
                right_side = v_baseline[peak_idx:]

                if len(left_side) > 0 and len(right_side) > 0:
                    min_len = min(len(left_side), len(right_side))
                    if min_len > 1:
                        left_segment = left_side[-min_len:]
                        right_segment = right_side[:min_len]

                        left_flipped = left_segment[::-1]
                        correlation = np.corrcoef(left_flipped, right_segment)[0, 1]
                        metrics['symmetry_index'] = float(correlation if not np.isnan(correlation) else 0.0)
            except Exception as e:
                logging.warning(f"对称性指标计算失败: {e}")

        if len(t_response) > 0:
            metrics['time_to_peak'] = float(t_response[peak_idx] - stim_start)

        if amplitude > 0 and peak_idx < len(v_baseline) - 1:
            try:
                recovery_threshold = 0.37 * amplitude
                post_peak_signal = np.abs(v_baseline[peak_idx:])
                post_peak_time = t_response[peak_idx:]

                recovery_indices = np.where(post_peak_signal < recovery_threshold)[0]
                if len(recovery_indices) > 0:
                    recovery_time = post_peak_time[recovery_indices[0]]
                    recovery_duration = recovery_time - t_response[peak_idx]
                    if recovery_duration > 0:
                        metrics['recovery_rate'] = float(amplitude / recovery_duration)  # mV/ms
            except Exception as e:
                logging.warning(f"恢复率计算失败: {e}")

        if len(v_baseline) > 5:
            try:
                initial_points = min(10, len(v_baseline) // 4)
                if initial_points >= 3:
                    t_initial = t_response[:initial_points]
                    v_initial = v_baseline[:initial_points]

                    slope, _ = np.polyfit(t_initial, v_initial, 1)
                    metrics['initial_slope'] = float(slope)  # mV/ms
            except Exception as e:
                logging.warning(f"初始斜率计算失败: {e}")

        if len(v_baseline) > 5:
            try:
                window_size = max(3, len(v_baseline) // 10)
                local_stds = []

                for i in range(len(v_baseline) - window_size + 1):
                    window_data = v_baseline[i:i + window_size]
                    local_stds.append(np.std(window_data))

                if len(local_stds) > 1:
                    std_of_stds = np.std(local_stds)
                    mean_of_stds = np.mean(local_stds)
                    if mean_of_stds > 0:
                        metrics['complexity_index'] = float(std_of_stds / mean_of_stds)
                    else:
                        metrics['complexity_index'] = float(std_of_stds)
            except Exception as e:
                logging.warning(f"复杂度指标计算失败: {e}")

        if len(v_baseline) > 1:
            try:
                signal_std = np.std(v_baseline)
                signal_mean = np.abs(np.mean(v_baseline))

                if signal_mean > 3e-3:
                    metrics['variability_index'] = float(signal_std / signal_mean)
                else:
                    metrics['variability_index'] = float(signal_std)
            except Exception as e:
                logging.warning(f"变异性指标计算失败: {e}")

    # Prefer robust 10-90 rise estimate when primary rise_time is invalid/non-positive.
    if (not np.isfinite(metrics.get('rise_time', np.nan))) or metrics.get('rise_time', 0.0) <= 0:
        rt1090 = metrics.get('psp_rise_time_10_90', np.nan)
        if np.isfinite(rt1090) and rt1090 > 0:
            metrics['rise_time'] = float(rt1090)
    # For very fast IPSP/EPSP onset where start_time ~= peak_time, fall back to phase delay.
    if (not np.isfinite(metrics.get('rise_time', np.nan))) or metrics.get('rise_time', 0.0) <= 0:
        pt = metrics.get('peak_time', np.nan)
        if np.isfinite(pt):
            rt_from_stim = float(pt - float(stim_start))
            if rt_from_stim > 0:
                metrics['rise_time'] = rt_from_stim
    # Prevent numerical-noise pseudo-zero (e.g., 1e-14 ms) shown in trend plots.
    rt = metrics.get('rise_time', np.nan)
    if np.isfinite(rt) and rt < 1e-3:
        st = metrics.get('start_time', np.nan)
        pt = metrics.get('peak_time', np.nan)
        if np.isfinite(st) and np.isfinite(pt) and pt > st:
            metrics['rise_time'] = float(pt - st)
        else:
            rt_from_stim = float(pt - float(stim_start)) if np.isfinite(pt) else np.nan
            metrics['rise_time'] = rt_from_stim if np.isfinite(rt_from_stim) and rt_from_stim > 0 else np.nan

    
    return metrics

def calculate_temporal_summation_metrics(t, v, pre_type):
    
    is_epsp = (pre_type == 'pyramidal')
    if len(STIM_PAIR_MS) < 2:
        return {}
    stim2_start = float(STIM_PAIR_MS[0])
    stim3_start = float(STIM_PAIR_MS[1])
    temporal_sum_metrics = analyze_temporal_summation_psp(
        t, v, stim2_start, stim3_start, is_epsp
    )
    
    return temporal_sum_metrics

def analyze_single_stimulus_psp(t, v, stim_start, is_epsp, stim_name):
    
    baseline_window = (stim_start - 5, stim_start - 1)
    baseline_mask = (t >= baseline_window[0]) & (t <= baseline_window[1])
    baseline = np.mean(v[baseline_mask])
    
    if is_epsp:
        response_window = (stim_start, stim_start + 150)
    else:
        response_window = (stim_start, stim_start + 150)
    
    response_mask = (t >= response_window[0]) & (t <= response_window[1])
    v_response = v[response_mask]
    t_response = t[response_mask]
    
    if len(v_response) == 0:
        return {}

    v_shift_r = np.asarray(v_response, dtype=float) - float(baseline)
    if is_epsp:
        peak_idx = int(np.argmax(v_shift_r))
        peak_value = float(v_response[peak_idx])
        amplitude = float(peak_value - baseline)
    else:
        peak_idx = int(np.argmin(v_shift_r))
        peak_value = float(v_response[peak_idx])
        amplitude = float(baseline - peak_value)
    amplitude = max(0.0, amplitude)
    
    v_baseline = v_response - baseline
    dt = t_response[1] - t_response[0] if len(t_response) > 1 else 0.05
    
    energy = float(np.sum(v_baseline ** 2) * dt)
    area_under_curve = float(np.trapezoid(np.abs(v_baseline), t_response))
    
    # print(f"[PSP_METRICS] {stim_name}: amplitude={amplitude:.3f}mV, energy={energy:.3f}, area={area_under_curve:.3f}")
    
    return {
        f'{stim_name.lower().replace("刺激", "")}_amplitude': amplitude,
        f'{stim_name.lower().replace("刺激", "")}_energy': energy,
        f'{stim_name.lower().replace("刺激", "")}_area': area_under_curve,
        f'{stim_name.lower().replace("刺激", "")}_peak_time': t_response[peak_idx]
    }

def analyze_temporal_summation_psp(t, v, stim2_start, stim3_start, is_epsp):
    
    baseline_window = (float(stim2_start) - 5.0, float(stim2_start) - 1.0)
    baseline_start_ts = max(0.0, baseline_window[0])
    baseline_mask = (t >= baseline_start_ts) & (t <= baseline_window[1])
    baseline = float(np.mean(v[baseline_mask])) if np.any(baseline_mask) else np.nan
    if not np.isfinite(baseline):
        baseline = float(np.mean(v[t < stim2_start])) if np.any(t < stim2_start) else float(np.mean(v))
    
    analysis_start = stim2_start
    analysis_end = stim3_start + (150 if not is_epsp else 100)
    # Revision: the 8-pulse train starts at STIM_BURST_START_MS (250 ms); the window of the PAIR must end before it
    # (the copied window of an IPSP, [150, 302] ms, contained the whole train).
    analysis_end = min(analysis_end, float(STIM_BURST_START_MS) - 0.5)
    analysis_window = (analysis_start, analysis_end)
    
    analysis_mask = (t >= analysis_window[0]) & (t <= analysis_window[1])
    v_analysis = v[analysis_mask]
    t_analysis = t[analysis_mask]
    
    if len(v_analysis) == 0:
        return {}
    
    if is_epsp:
        peak_value = np.max(v_analysis)
        peak_idx = np.argmax(v_analysis)
    else:
        peak_value = np.min(v_analysis)
        peak_idx = np.argmin(v_analysis)
    
    temporal_sum_amplitude = abs(peak_value - baseline)
    
    v_baseline = v_analysis - baseline
    dt = t_analysis[1] - t_analysis[0] if len(t_analysis) > 1 else 0.05
    
    temporal_sum_energy = float(np.sum(v_baseline ** 2) * dt)
    temporal_sum_area = float(np.trapezoid(np.abs(v_baseline), t_analysis))
    
    temporal_sum_tau = calculate_temporal_sum_tau(t_analysis, v_baseline, peak_idx, is_epsp)
    
    temporal_sum_duration = calculate_temporal_sum_duration(t_analysis, v_baseline, baseline, temporal_sum_amplitude, is_epsp)
    
    duration_str = f"{temporal_sum_duration:.3f}" if not np.isnan(temporal_sum_duration) else "NaN"
    tau_str = f"{temporal_sum_tau:.3f}" if not np.isnan(temporal_sum_tau) else "NaN"
    
    return {
        'temporal_sum_amplitude': temporal_sum_amplitude,
        'temporal_sum_energy': temporal_sum_energy,
        'temporal_sum_area': temporal_sum_area,
        'temporal_sum_tau': temporal_sum_tau,
        'temporal_sum_duration': temporal_sum_duration,
        'temporal_sum_peak_time': t_analysis[peak_idx],
        'temporal_sum_baseline': baseline
    }

def calculate_temporal_sum_tau(t, v_baseline, peak_idx, is_epsp):
    if peak_idx >= len(v_baseline) - 5:
        return np.nan
    
    decay_signal = v_baseline[peak_idx:]
    decay_time = t[peak_idx:]
    
    if len(decay_signal) == 0:
        return np.nan
    
    peak_amplitude = abs(decay_signal[0])
    decay_threshold = peak_amplitude * 0.37
    
    if is_epsp:
        decay_indices = np.where(decay_signal < decay_threshold)[0]
    else:
        decay_indices = np.where(decay_signal > -decay_threshold)[0]
    
    if len(decay_indices) > 0:
        tau_idx = decay_indices[0]
        tau_time = decay_time[tau_idx] - decay_time[0]
        return float(tau_time) if tau_time > 0 else np.nan
    else:
        return np.nan

def calculate_temporal_sum_duration(t, v_baseline, baseline, amplitude, is_epsp):
    try:
        # v_baseline already subtracts baseline, so threshold is relative to 0.
        threshold = (0.05 * amplitude if is_epsp else -0.05 * amplitude)

        if is_epsp:
            above_threshold = v_baseline > threshold
        else:
            above_threshold = v_baseline < threshold

        if np.any(above_threshold):
            start_idx = np.where(above_threshold)[0][0]
            end_idx = np.where(above_threshold)[0][-1]
            duration = float(t[end_idx] - t[start_idx])

            if duration < 1.0:
                return np.nan

            return duration
        else:
            threshold_loose = (0.02 * amplitude if is_epsp else -0.02 * amplitude)

            if is_epsp:
                above_threshold_loose = v_baseline > threshold_loose
            else:
                above_threshold_loose = v_baseline < threshold_loose

            if np.any(above_threshold_loose):
                start_idx = np.where(above_threshold_loose)[0][0]
                end_idx = np.where(above_threshold_loose)[0][-1]
                duration = float(t[end_idx] - t[start_idx])

                if duration >= 1.0:
                    return duration

            return np.nan

    except Exception as e:
        logging.warning(f"计算时间总和PSP持续时间时出错: {str(e)}")
        return np.nan

def get_empty_metrics():
    return {
        'psp_type': '',
        'baseline': np.nan,
        'amplitude': np.nan,
        'peak_time': np.nan,
        'start_time': np.nan,
        'end_time': np.nan,
        'duration': np.nan,
        'rise_time': np.nan,
        'decay_time': np.nan,
        'half_width': np.nan,
        'max_dv_dt': np.nan,
        'phase_delay': np.nan,
        'oscillation_freq': np.nan,
        'total_energy': np.nan,
        'relative_energy': np.nan,
        'psp_decay_tau': np.nan,
        'psp_characteristic_freq': np.nan,
        'psp_rise_time_10_90': np.nan,
        'psp_rise_freq': np.nan,
        'psp_spectral_centroid': np.nan,
        'psp_bandwidth_90': np.nan,
        'psp_freq_low': np.nan,
        'psp_freq_high': np.nan,
        'skewness': np.nan,
        'kurtosis': np.nan,
        'symmetry_index': np.nan,
        'area_under_curve': np.nan,
        'time_to_peak': np.nan,
        'recovery_rate': np.nan,
        'initial_slope': np.nan,
        'complexity_index': np.nan,
        'variability_index': np.nan
    }

def detect_ap_events(t, v, threshold=-40, neuron_type="", chunk_size=10000):
    try:
        import gc

        t = np.array(t, dtype=np.float32)
        v = np.array(v, dtype=np.float32)

        if np.isscalar(v) or len(v) <= 1:
            return []

        ap_events = []
        total_rising_points = 0

        for i in range(0, len(v), chunk_size):
            chunk_end = min(i + chunk_size, len(v))
            v_chunk = v[i:chunk_end].view()
            t_chunk = t[i:chunk_end].view()

            above_threshold = v_chunk > threshold
            crossings = np.diff(above_threshold.astype(np.int8))
            rising_indices = np.where(crossings > 0)[0]

            total_rising_points += len(rising_indices)

            for idx in rising_indices:
                if idx + i + 1 >= len(v):
                    continue

                actual_idx = idx + i

                search_end = min(actual_idx + 200, len(v))
                peak_idx = actual_idx + np.argmax(v[actual_idx:search_end])

                if peak_idx >= len(v):
                    continue

                peak_time = t[peak_idx]
                peak_value = v[peak_idx]

                if 0 < peak_idx < len(v) - 1:
                    v_prev = v[peak_idx - 1]
                    v_peak = v[peak_idx]
                    v_next = v[peak_idx + 1]
                    
                    denominator = 2 * (v_prev - 2 * v_peak + v_next)
                    if abs(denominator) > 1e-9:
                        offset = (v_prev - v_next) / denominator
                        offset = max(-0.5, min(0.5, offset))
                        
                        dt = t[1] - t[0] if len(t) > 1 else 0.05
                        peak_time = peak_time + offset * dt

                try:
                    start_idx = max(0, int(peak_idx - 10))
                    end_idx = min(len(v), int(peak_idx + 10))

                    rise_v = v[start_idx:peak_idx + 1].view()
                    rise_t = t[start_idx:peak_idx + 1].view()

                    if len(rise_v) > 1:
                        dv_rise = np.diff(rise_v)
                        dt_rise = np.diff(rise_t)
                        with np.errstate(divide='ignore', invalid='ignore'):
                            denom_mask = np.abs(dt_rise) > 1e-12
                            if np.any(denom_mask):
                                max_rise_rate = np.max(dv_rise[denom_mask] / dt_rise[denom_mask])
                            else:
                                max_rise_rate = 0.0
                    else:
                        max_rise_rate = 0

                    fall_v = v[peak_idx:end_idx].view()
                    fall_t = t[peak_idx:end_idx].view()

                    if len(fall_v) > 1:
                        dv_fall = np.diff(fall_v)
                        dt_fall = np.diff(fall_t)
                        with np.errstate(divide='ignore', invalid='ignore'):
                            denom_mask = np.abs(dt_fall) > 1e-12
                            if np.any(denom_mask):
                                max_fall_rate = np.min(dv_fall[denom_mask] / dt_fall[denom_mask])
                            else:
                                max_fall_rate = 0.0
                    else:
                        max_fall_rate = 0

                except Exception as err:
                    max_rise_rate = max_fall_rate = 0

                ap_event = {
                    'time': float(peak_time),
                    'peak': float(peak_value),
                    'width': float(
                        t[min(end_idx, len(t) - 1)] - t[start_idx]
                    ),
                    'max_rise_rate': float(max_rise_rate),
                    'max_fall_rate': float(max_fall_rate)
                }
                ap_events.append(ap_event)

            del v_chunk, t_chunk
            gc.collect()

        if ap_events:
            avg_peak = np.mean([ap['peak'] for ap in ap_events])
            avg_width = np.mean([ap['width'] for ap in ap_events])

        return ap_events

    except Exception as e:
        logging.error(f"{neuron_type}AP检测过程中出错: {str(e)}")
        return []

def add_minimal_noise(v, noise_level=0.0025):
    white_noise = np.random.normal(0, noise_level * 1.0, len(v))

    f = np.fft.fftfreq(len(v))
    f[0] = np.inf
    pink_noise = np.random.normal(0, noise_level * 1.0, len(v)) / np.abs(f)
    pink_noise = np.real(np.fft.ifft(pink_noise))

    t = np.linspace(0, len(v) / 10000, len(v))
    slow_oscillation = noise_level * 0.2 * np.sin(2 * np.pi * 0.1 * t + np.random.rand() * 2 * np.pi)

    hf_oscillation = noise_level * 0.2 * np.sin(2 * np.pi * 5 * t + np.random.rand() * 2 * np.pi)

    return v + white_noise + pink_noise * 0.2 + slow_oscillation + hf_oscillation

def plot_morphology(pre_cell, post_cell, pre_type, post_type, fig, condition, subplot_spec=None):
    if subplot_spec:
        ax_morph = fig.add_subplot(subplot_spec)
    else:
        ax_morph = fig.add_subplot(111)

    ax_morph.yaxis.set_ticks_position('left')

    if subplot_spec is None:
        fig.set_size_inches(8, 6)

    PRE_MYELIN_COLOR = '#FFD8A8'
    POST_MYELIN_COLOR = 'lavender'

    def plot_section(sec, offset=0, color='b', style='-', label=None, alpha=1.0):
        if isinstance(sec, list):
            for i, s in enumerate(sec):
                s.push()
                n3d = int(h.n3d())
                if n3d > 0:
                    x = [h.x3d(j) + offset for j in range(n3d)]
                    y = [h.y3d(j) for j in range(n3d)]
                    ax_morph.plot(x, y,
                                  color=color,
                                  linestyle=style,
                                  linewidth=NATURE_STYLE['major_line']['linewidth'] if style == '-' else
                                  NATURE_STYLE['minor_line']['linewidth'],
                                  label=label if i == 0 else None,
                                  alpha=alpha)
                h.pop_section()
        else:
            sec.push()
            n3d = int(h.n3d())
            if n3d > 0:
                x = [h.x3d(i) + offset for i in range(n3d)]
                y = [h.y3d(i) for i in range(n3d)]
                ax_morph.plot(x, y,
                              color=color,
                              linestyle=style,
                              linewidth=NATURE_STYLE['major_line']['linewidth'] if style == '-' else
                              NATURE_STYLE['minor_line']['linewidth'],
                              label=label,
                              alpha=alpha)
            h.pop_section()

    def plot_myelinated_axon(axons, offset=0, is_pre=True):
        base_color = NATURE_COLORS['blue'] if is_pre else NATURE_COLORS['red']
        cell_type = 'Pre' if is_pre else 'Post'
        myelin_color = PRE_MYELIN_COLOR if is_pre else POST_MYELIN_COLOR

        if hasattr(axons, '__iter__'):
            for i, sec in enumerate(axons):
                if i % 2 == 1:
                    plot_section(sec, offset=offset, color=myelin_color, style='-', alpha=0.6,
                                 label=f'{cell_type} - Myelin' if i == 1 else None)
                else:
                    plot_section(sec, offset=offset, color=base_color, style=':', alpha=0.8,
                                 label=f'{cell_type} - Node' if i == 0 else None)
        else:
            node_labeled = False
            myelin_labeled = False
            for sec in axons:
                if sec.name().startswith('axon_node'):
                    plot_section(sec, offset=offset, color=base_color, style=':', alpha=0.8,
                                 label=f'{cell_type} - Node' if not node_labeled else None)
                    node_labeled = True
                else:
                    plot_section(sec, offset=offset, color=myelin_color, style='-', alpha=0.6,
                                 label=f'{cell_type} - Myelin' if not myelin_labeled else None)
                    myelin_labeled = True

    plot_section(pre_cell.soma, color=NATURE_COLORS['blue'], style='-',
                 label=f'Pre ({pre_type}) - Soma')
    plot_section(pre_cell.dend, color=NATURE_COLORS['blue'], style='--',
                 label=f'Pre ({pre_type}) - Dendrite')

    if hasattr(pre_cell, 'axons'):
        plot_myelinated_axon(pre_cell.axons, is_pre=True)
    elif hasattr(pre_cell, 'axon'):
        plot_myelinated_axon(pre_cell.axon, is_pre=True)

    offset = 50
    plot_section(post_cell.soma, offset=offset, color=NATURE_COLORS['red'], style='-',
                 label=f'Post ({post_type}) - Soma')
    plot_section(post_cell.dend, offset=offset, color=NATURE_COLORS['red'], style='--',
                 label=f'Post ({post_type}) - Dendrite')

    if hasattr(post_cell, 'axons'):
        plot_myelinated_axon(post_cell.axons, offset=offset, is_pre=False)
    elif hasattr(post_cell, 'axon'):
        plot_myelinated_axon(post_cell.axon, offset=offset, is_pre=False)

    # Calculate actual data range and adjust X-axis to reduce width
    all_x_coords = []
    all_y_coords = []
    
    # Collect all coordinates from both neurons
    for cell, cell_offset in [(pre_cell, 0), (post_cell, offset)]:
        for sec_list in [getattr(cell, 'soma', []), getattr(cell, 'dend', []), 
                         getattr(cell, 'axons', []), getattr(cell, 'axon', [])]:
            if sec_list:
                if isinstance(sec_list, list):
                    for sec in sec_list:
                        try:
                            sec.push()
                            n3d = int(h.n3d())
                            if n3d > 0:
                                all_x_coords.extend([h.x3d(j) + cell_offset for j in range(n3d)])
                                all_y_coords.extend([h.y3d(j) for j in range(n3d)])
                            h.pop_section()
                        except:
                            pass
                else:
                    try:
                        sec_list.push()
                        n3d = int(h.n3d())
                        if n3d > 0:
                            all_x_coords.extend([h.x3d(i) + cell_offset for i in range(n3d)])
                            all_y_coords.extend([h.y3d(i) for i in range(n3d)])
                        h.pop_section()
                    except:
                        pass
    
    # Set axis limits with better aspect ratio (reduce X width)
    if all_x_coords and all_y_coords:
        x_min, x_max = np.min(all_x_coords), np.max(all_x_coords)
        y_min, y_max = np.min(all_y_coords), np.max(all_y_coords)
        
        # Add padding (10% of range)
        x_padding = (x_max - x_min) * 0.1
        y_padding = (y_max - y_min) * 0.1
        
        x_range = x_max - x_min + 2 * x_padding
        y_range = y_max - y_min + 2 * y_padding
        
        # Adjust X range to match Y range better (reduce X width)
        # Target aspect ratio: make X range similar to Y range (not wider)
        if x_range > y_range * 1.2:  # If X is more than 20% wider than Y
            # Center X range but make it narrower
            x_center = (x_min + x_max) / 2.0
            x_range_adjusted = y_range * 1.1  # Make X only 10% wider than Y
            x_min_adjusted = x_center - x_range_adjusted / 2.0
            x_max_adjusted = x_center + x_range_adjusted / 2.0
            ax_morph.set_xlim(x_min_adjusted, x_max_adjusted)
        else:
            ax_morph.set_xlim(x_min - x_padding, x_max + x_padding)
        
        ax_morph.set_ylim(y_min - y_padding, y_max + y_padding)
    
    ax_morph.set_xlabel('X (μm)', **NATURE_STYLE['axis_label'])
    ax_morph.set_ylabel('Y (μm)', **NATURE_STYLE['axis_label'])
    ax_morph.set_title(f'Neuron Morphology ({condition})', **NATURE_STYLE['subtitle'])
    # Place legend on the right side while keeping it inside the figure canvas.
    ax_morph.legend(bbox_to_anchor=(1.00, 1.00), loc='upper left', **NATURE_STYLE['legend'])
    ax_morph.grid(False)  # Remove grid lines
    ax_morph.set_aspect('equal', adjustable='box')
    ax_morph.tick_params(labelsize=NATURE_STYLE['tick_label']['size'], width=NATURE_STYLE['axes_linewidth'])
    
    # Ensure all text elements use Arial font
    ax_morph.xaxis.label.set_fontfamily('Arial')
    ax_morph.yaxis.label.set_fontfamily('Arial')
    ax_morph.title.set_fontfamily('Arial')
    for label in ax_morph.get_xticklabels():
        label.set_fontfamily('Arial')
        label.set_fontweight('bold')
    for label in ax_morph.get_yticklabels():
        label.set_fontfamily('Arial')
        label.set_fontweight('bold')
    # Ensure legend uses Arial font
    legend = ax_morph.get_legend()
    if legend:
        for text in legend.get_texts():
            text.set_fontfamily('Arial')
            text.set_fontweight('bold')

    return ax_morph

def plot_psp_metrics_dual_axis(ax, psp_metrics):
    amp = abs(psp_metrics.get('amplitude', np.nan))
    rise = abs(psp_metrics.get('rise_time', np.nan))
    decay = abs(psp_metrics.get('decay_time', np.nan))
    duration = abs(psp_metrics.get('duration', np.nan))
    if np.isfinite(rise) and rise <= 0:
        rise = np.nan

    labels = ['Amplitude', 'Rise 10-90', 'Decay Time', 'Duration']
    x = np.arange(len(labels))
    bar_width = 0.72

    # left y: amplitude only at x=0
    amp_color = NATURE_COLORS['blue']
    amp_plot = 0.0 if not np.isfinite(amp) else float(amp)
    bars_amp = ax.bar([x[0]], [amp_plot], width=bar_width,
                      color=amp_color, alpha=0.9, edgecolor='black', linewidth=0.6)

    ax.set_ylabel('Amplitude (mV)', color=amp_color, **NATURE_STYLE['axis_label'])
    ax.tick_params(axis='y', labelcolor=amp_color)

    # right y: time metrics only at x=1,2,3
    ax2 = ax.twinx()
    time_vals = [rise, decay, duration]
    time_color = NATURE_COLORS['red']
    bars_time = ax2.bar(x[1:], np.nan_to_num(time_vals, nan=0.0), width=bar_width,
                        color=time_color, alpha=0.6, edgecolor='black', linewidth=0.6)
    for i, v in enumerate(time_vals):
        if not np.isfinite(v):
            bars_time[i].set_alpha(0.0)

    ax2.set_ylabel('Time (ms)', color=time_color, **NATURE_STYLE['axis_label'])
    ax2.tick_params(axis='y', labelcolor=time_color)

    # value labels: only annotate valid bars; "N/A" only for rise-time when invalid
    if np.isfinite(amp):
        ax.text(
            bars_amp[0].get_x() + bars_amp[0].get_width() / 2.0,
            bars_amp[0].get_height(),
            f"{amp:.3f}",
            ha='center',
            va='bottom',
            **NATURE_STYLE['annotation']
        )
    else:
        ax.text(x[0], 0, "N/A", ha='center', va='bottom', **NATURE_STYLE['annotation'])

    for bar, val in zip(bars_time, time_vals):
        if np.isfinite(val):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                f"{val:.3f}",
                ha='center',
                va='bottom',
                **NATURE_STYLE['annotation']
            )
    if not np.isfinite(rise):
        ax2.text(x[1], 0, "N/A", ha='center', va='bottom', **NATURE_STYLE['annotation'])

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_title('PSP Metrics (Rise 10-90)', **NATURE_STYLE['subtitle'])
    ax.grid(True, axis='y', **NATURE_STYLE['grid_line'])
    ax2.grid(False)
    apply_prism_style(ax)
    apply_prism_style(ax2)

def plot_results(
        t, v_pre, v_post, pre_type, post_type, save_dir, pre_cell, post_cell, condition,
        psp_metrics, axon_vs_array=None, axon_point_types=None, pre_imem=None, post_imem=None,
        post_aps=None, soma_aps=None,
):
    """Plot and save all result figures

    Parameters:
        t: Time array (ms)
        v_pre: Presynaptic neuron potential (mV)
        v_post: Postsynaptic neuron potential (mV)
        pre_type: Presynaptic neuron type ('pyramidal' or 'interneuron')
        post_type: Postsynaptic neuron type ('pyramidal' or 'interneuron')
        save_dir: Directory to save figures
        pre_cell: Presynaptic neuron object
        post_cell: Postsynaptic neuron object
        condition: Simulation condition description
        psp_metrics: Dictionary containing PSP calculation metrics
        axon_vs_array: List of axon potential arrays (optional)

    Returns:
        bool: Whether figures were successfully plotted and saved
    """
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plt.rcParams['axes.edgecolor'] = 'black'
        plt.rcParams['axes.linewidth'] = 1.0

        # Further reduced figure size for better font-to-content ratio (keeping 7pt font)
        fig_combined = plt.figure(figsize=(10.2, 15.2))
        # Adjust height ratios: make morphology subplot smaller (row 2, col 1)
        # Row 0: membrane potential (large)
        # Row 1: PSP analysis (medium)
        # Row 2: PSP metrics (small) and morphology (smaller)
        # Row 3: heatmaps (medium)
        # Increase spacing to prevent overlap
        gs = gridspec.GridSpec(4, 2, height_ratios=[1.2, 1.0, 0.9, 1.0], width_ratios=[1, 1],
                              hspace=0.58, wspace=0.40)

        # Ensure psp_metrics is a valid dictionary or use default values
        if psp_metrics is None or not isinstance(psp_metrics, dict):
            logging.warning("psp_metrics is empty or invalid, using default values for plotting.")
            psp_metrics = get_empty_metrics()
            if 'baseline' not in psp_metrics:
                psp_metrics['baseline'] = np.mean(v_post[:max(1, len(v_post) // 10)])

        # Ensure psp_metrics contains all necessary keys, provide default values
        defaults = {
            'baseline': np.mean(v_post[:max(1, len(v_post) // 10)]),
            'amplitude': np.nan,
            'rise_time': np.nan,
            'decay_time': np.nan,
            'duration': np.nan,
            'start_time': np.nan,
            'end_time': np.nan,
            'peak_time': np.nan
        }
        for key, default_val in defaults.items():
            if key not in psp_metrics or psp_metrics[key] is None or np.isnan(psp_metrics[key]):
                psp_metrics[key] = default_val
                logging.debug(f"PSP metric '{key}' missing or invalid, set to default value: {default_val}")

        # Ensure save directory exists
        try:
            os.makedirs(save_dir, exist_ok=True)
            subplots_dir = os.path.join(save_dir, 'subplots')
            os.makedirs(subplots_dir, exist_ok=True)
            fig_data_dir = os.path.join(save_dir, 'fig_data')
            os.makedirs(fig_data_dir, exist_ok=True)
        except OSError as e:
            logging.error(f"Failed to create save directory: {e}")
            return False

        # --- 1. Presynaptic neuron soma potential ---
        ax1 = fig_combined.add_subplot(gs[0, 0])
        ax1.plot(t, v_pre, color=NATURE_COLORS['blue'], linewidth=NATURE_STYLE['major_line']['linewidth'])
        for _st in STIM_TIMES_MS:
            ax1.axvline(x=float(_st), color='gray', linestyle=':', alpha=0.35, linewidth=0.8)
        ax1.set_title(f'Presynaptic Soma ({pre_type})', **NATURE_STYLE['subtitle'])
        ax1.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
        ax1.set_ylabel('Membrane Potential (mV)', **NATURE_STYLE['axis_label'])
        ax1.set_ylim(-80, 60)
        ax1.set_xlim(PLOT_TIME_XMIN_MS, PLOT_TIME_XMAX_MS)
        ax1.grid(True, **NATURE_STYLE['grid_line'])
        ax1.tick_params(labelsize=NATURE_STYLE['tick_label']['size'], width=NATURE_STYLE['axes_linewidth'])

        ax2 = fig_combined.add_subplot(gs[0, 1])
        
        if axon_vs_array and len(axon_vs_array) > 0:
            v_axon = axon_vs_array[0]
            try:
                if hasattr(v_axon, 'to_python'):
                    v_axon_array = np.array(v_axon.to_python())
                elif isinstance(v_axon, np.ndarray):
                    v_axon_array = v_axon
                else:
                    v_axon_array = np.array(v_axon)

                if v_axon_array.shape == t.shape:
                    ax2.plot(t, v_axon_array, color=NATURE_COLORS['blue'], 
                            linewidth=NATURE_STYLE['major_line']['linewidth'], label="Axon potential")
                    ax2.legend(loc='best', **NATURE_STYLE['legend'])
            except Exception as e:
                logging.error(f"Error plotting axon potential: {str(e)}")
                ax2.text(0.5, 0.5, "Error plotting axon data", ha='center', va='center',
                        transform=ax2.transAxes, **NATURE_STYLE['annotation'])
        else:
            ax2.text(0.5, 0.5, "No axon data available", ha='center', va='center',
                     transform=ax2.transAxes, **NATURE_STYLE['annotation'])
                        
        ax2.set_title('Presynaptic Axonal Potential', **NATURE_STYLE['subtitle'])
        ax2.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
        ax2.set_ylabel('Membrane Potential (mV)', **NATURE_STYLE['axis_label'])
        ax2.set_ylim(-80, 60)
        ax2.set_xlim(PLOT_TIME_XMIN_MS, PLOT_TIME_XMAX_MS)
        ax2.grid(True, **NATURE_STYLE['grid_line'])
        ax2.tick_params(labelsize=NATURE_STYLE['tick_label']['size'], width=NATURE_STYLE['axes_linewidth'])
        # GraphPad Prism: remove top and right spines
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        style_axes(ax2)

        # --- 3. Postsynaptic neuron membrane potential ---
        ax3 = fig_combined.add_subplot(gs[1, 0])
        is_epsp = (pre_type == 'pyramidal')
        post_aps = post_aps or []
        for ap in post_aps:
            try:
                t_ap = float(ap.get('time', np.nan))
                if np.isfinite(t_ap):
                    ax3.axvline(x=t_ap, color='darkorange', linestyle='-', alpha=0.55, linewidth=1.0, zorder=1)
            except (TypeError, ValueError):
                pass
        ax3.axhline(y=psp_metrics['baseline'], color='gray', linestyle=':', alpha=0.5, label='Baseline', zorder=1)
        ax3.plot(t, v_post, color=NATURE_COLORS['red'], linewidth=NATURE_STYLE['major_line']['linewidth'], zorder=5)

        # Mark PSP duration
        if psp_metrics['duration'] > 0 and not np.isnan(psp_metrics['start_time']) and not np.isnan(
                psp_metrics['end_time']):
            stim_start = float(STIM_FIRST_MS)
            # Do not include pre-stim resting state in duration shading.
            duration_start = max(psp_metrics['start_time'], stim_start)
            duration_end = psp_metrics['end_time']
            if duration_end > duration_start:
                fill_color = 'lightgreen' if is_epsp else 'lightblue'
                edge_color = 'green' if is_epsp else 'blue'
                ax3.axvspan(duration_start, duration_end, alpha=0.4, facecolor=fill_color, edgecolor=edge_color,
                            linewidth=0.5, label='PSP Duration', zorder=0)

        # Display PSP metrics text
        def _fmt_metric(v, unit, prec=3):
            return f"{float(v):.{prec}f} {unit}" if np.isfinite(v) else f"N/A {unit}"
        metrics_text = (
            f"Amplitude: {_fmt_metric(psp_metrics['amplitude'], 'mV', 3)}\n"
            f"Rise 10-90: {_fmt_metric(psp_metrics['rise_time'], 'ms', 3)}\n"
            f"Time-to-peak: {_fmt_metric(psp_metrics.get('time_to_peak', psp_metrics.get('phase_delay', np.nan)), 'ms', 3)}\n"
            f"Decay time: {_fmt_metric(psp_metrics['decay_time'], 'ms', 3)}\n"
            f"Duration: {_fmt_metric(psp_metrics['duration'], 'ms', 3)}"
        )
        _post_ap_times = [
            float(ap.get('time', np.nan)) for ap in post_aps if np.isfinite(float(ap.get('time', np.nan)))
        ]
        if _post_ap_times:
            _ap_summary = f"Post soma AP: {len(_post_ap_times)} @ " + ", ".join(f"{x:.1f}" for x in _post_ap_times[:5])
            if len(_post_ap_times) > 5:
                _ap_summary += ", ..."
        else:
            _ap_summary = "Post soma AP: 0 (none detected, threshold crossing)"
        metrics_text = metrics_text + "\n" + _ap_summary
        ax3.text(0.02, 0.98, metrics_text, transform=ax3.transAxes, va='top',
                 bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'), **NATURE_STYLE['annotation'])

        ax3.set_title(f'Postsynaptic Neuron ({post_type})', **NATURE_STYLE['subtitle'])
        ax3.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
        ax3.set_ylabel('Membrane Potential (mV)', **NATURE_STYLE['axis_label'])
        ax3.set_ylim(-80, 60)
        ax3.set_xlim(PLOT_TIME_XMIN_MS, PLOT_TIME_XMAX_MS)
        ax3.grid(True, **NATURE_STYLE['grid_line'])
        ax3.tick_params(labelsize=NATURE_STYLE['tick_label']['size'], width=NATURE_STYLE['axes_linewidth'])
        ax3.legend(loc='upper right', **NATURE_STYLE['legend'])
        # Apply GraphPad Prism style
        apply_prism_style(ax3)

        # --- 4. PSP magnification ---
        ax4 = fig_combined.add_subplot(gs[1, 1])
        if not np.isnan(psp_metrics['start_time']) and not np.isnan(psp_metrics['end_time']):
            _second_stim_ms = float(STIM_PAIR_MS[0])
            window_start = max(psp_metrics['start_time'] - 10, t[0])
            window_end = min(psp_metrics['end_time'] + 10, t[-1])
            # First PSP zoom must stop before 2nd stimulus, to avoid mixing responses.
            window_end = min(window_end, _second_stim_ms - 1.0)

            # Ensure window is within valid range
            window_start = max(window_start, t[0])
            window_end = min(window_end, t[-1])

            mask = (t >= window_start) & (t <= window_end)
            t_psp = t[mask]
            v_psp = v_post[mask]

            if len(t_psp) > 0:
                ax4.plot(t_psp, v_psp, color=NATURE_COLORS['red'], linewidth=2)
                ax4.axhline(y=psp_metrics['baseline'], color='gray', linestyle=':', label='Baseline')
                peak_time = psp_metrics['peak_time']
                amp = abs(psp_metrics['amplitude'])
                rise_t = abs(psp_metrics['rise_time']) if np.isfinite(psp_metrics['rise_time']) else np.nan
                decay_t = abs(psp_metrics['decay_time']) if np.isfinite(psp_metrics['decay_time']) else np.nan

                # Add amplitude annotation
                if is_epsp:
                    ax4.hlines([psp_metrics['baseline'], psp_metrics['baseline'] + amp],
                                                              peak_time - 2, peak_time + 2, colors='green', linestyles='--', label='Amplitude')
                    ax4.annotate(f'{amp:.3f} mV', xy=(peak_time + 2.5, psp_metrics['baseline'] + amp / 2),
                                 va='center', fontsize=9)
                else:
                    ax4.hlines([psp_metrics['baseline'], psp_metrics['baseline'] - amp],
                               peak_time - 2, peak_time + 2, colors='green', linestyles='--', label='Amplitude')
                    ax4.annotate(f'{amp:.3f} mV', xy=(peak_time + 2.5, psp_metrics['baseline'] - amp / 2),
                                 va='center', fontsize=9)

                # Remove rise time annotations - as requested
                # Just add text with metrics in the corner instead
                metrics_text = (
                    f"Rise 10-90: {_fmt_metric(rise_t, 'ms', 3)}\n"
                    f"Time-to-peak: {_fmt_metric(psp_metrics.get('time_to_peak', psp_metrics.get('phase_delay', np.nan)), 'ms', 3)}\n"
                    f"Decay time: {_fmt_metric(decay_t, 'ms', 3)}"
                )
                ax4.text(0.02, 0.02, metrics_text, transform=ax4.transAxes, va='bottom',
                         bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'), **NATURE_STYLE['annotation'])

                ax4.legend(loc='best', **NATURE_STYLE['legend'])
                ax4.set_xlim(window_start, window_end)
            else:
                ax4.text(0.5, 0.5, "No data within PSP window", ha='center', va='center', transform=ax4.transAxes, **NATURE_STYLE['annotation'])
        else:
            ax4.text(0.5, 0.5, "No valid PSP time range", ha='center', va='center', transform=ax4.transAxes, **NATURE_STYLE['annotation'])

        ax4.set_title('PSP Analysis', **NATURE_STYLE['subtitle'])
        ax4.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
        ax4.set_ylabel('Membrane Potential (mV)', **NATURE_STYLE['axis_label'])
        ax4.set_ylim(PSP_ANALYSIS_YLIM_MV[0], PSP_ANALYSIS_YLIM_MV[1])
        ax4.grid(True, **NATURE_STYLE['grid_line'])
        ax4.tick_params(labelsize=NATURE_STYLE['tick_label']['size'], width=NATURE_STYLE['axes_linewidth'])
        # Apply GraphPad Prism style
        apply_prism_style(ax4)

        # --- 5. PSP metrics bar chart ---
        ax5 = fig_combined.add_subplot(gs[2, 0])
        plot_psp_metrics_dual_axis(ax5, psp_metrics)
        ax5.set_title('PSP Quantitative Metrics', **NATURE_STYLE['subtitle'])
        # Apply GraphPad Prism style
        apply_prism_style(ax5)

        # --- 6. 2D morphology (LFP position changed to 2D morphology) ---
        try:
            ax6 = plot_morphology(pre_cell, post_cell, pre_type, post_type, fig_combined, condition,
                                  subplot_spec=gs[2, 1])
            # Ensure only left y-axis is visible
            ax6.spines['right'].set_visible(False)
            ax6.yaxis.set_ticks_position('left')
            ax6.tick_params(right=False, labelright=False)
            ax6.set_title('Neuron Morphology (2D)', **NATURE_STYLE['subtitle'])
        except Exception as e:
            logging.error(f"Error plotting 2D morphology: {e}")
            ax6 = fig_combined.add_subplot(gs[2, 1])
            ax6.text(0.5, 0.5, "2D morphology plotting error", ha='center', va='center', transform=ax6.transAxes, **NATURE_STYLE['annotation'])
            ax6.set_title('Neuron Morphology (2D) - Error', **NATURE_STYLE['subtitle'])

        # --- 7. Presynaptic neuron membrane potential heatmap ---
        ax7 = fig_combined.add_subplot(gs[3, 0])
        try:
            _plot_single_neuron_heatmap(
                ax7,
                t,
                v_pre,
                pre_cell,
                f'Presynaptic ({pre_type})',
                imem=pre_imem,
                data_save_dir=fig_data_dir,
                data_filename_prefix=f"{pre_type}_to_{post_type}_{condition}_pre_spatial_lfp_{timestamp}",
            )
            # Apply GraphPad Prism style (if not already applied in _plot_single_neuron_heatmap)
            apply_prism_style(ax7)
        except Exception as e:
            logging.error(f"Error plotting presynaptic heatmap: {e}")
            import traceback
            logging.error(f"Traceback: {traceback.format_exc()}")
            ax7.text(0.5, 0.5, f"Heatmap error: {str(e)}", ha='center', va='center', transform=ax7.transAxes,
                    fontsize=10, color='red', weight='bold', **NATURE_STYLE['annotation'])
            ax7.set_title('Presynaptic LFP Heatmap - Error', **NATURE_STYLE['subtitle'])
            apply_prism_style(ax7)

        # --- 8. Postsynaptic neuron membrane potential heatmap ---
        ax8 = fig_combined.add_subplot(gs[3, 1])
        try:
            _plot_single_neuron_heatmap(
                ax8,
                t,
                v_post,
                post_cell,
                f'Postsynaptic ({post_type})',
                imem=post_imem,
                data_save_dir=fig_data_dir,
                data_filename_prefix=f"{pre_type}_to_{post_type}_{condition}_post_spatial_lfp_{timestamp}",
            )
            # Apply GraphPad Prism style (if not already applied in _plot_single_neuron_heatmap)
            apply_prism_style(ax8)
        except Exception as e:
            logging.error(f"Error plotting postsynaptic heatmap: {e}")
            import traceback
            logging.error(f"Traceback: {traceback.format_exc()}")
            ax8.text(0.5, 0.5, f"Heatmap error: {str(e)}", ha='center', va='center', transform=ax8.transAxes,
                    fontsize=10, color='red', weight='bold', **NATURE_STYLE['annotation'])
            ax8.set_title('Postsynaptic LFP Heatmap - Error', **NATURE_STYLE['subtitle'])
            apply_prism_style(ax8)

        # --- Finalize and save combined figure ---
        try:
            for ax in fig_combined.get_axes():
                style_axes(ax)
            
            fig_combined.suptitle(f'Neuronal Communication: {pre_type} to {post_type} ({condition})',
                                  **NATURE_STYLE['main_title'], y=0.98)  # Arial already in NATURE_STYLE
            # Adjust layout with more padding to prevent overlap
            fig_combined.tight_layout(rect=[0, 0, 1, 0.96], pad=2.0)  # Increased padding and adjusted top margin
            fig_combined_path = os.path.join(save_dir,
                                             f"{pre_type}_to_{post_type}_{condition}_combined_{timestamp}")
            save_figure(fig_combined, fig_combined_path)
            plt.close(fig_combined)

            # Save individual subplots
            save_individual_plot(ax1, subplots_dir, f"{pre_type}_to_{post_type}_{condition}_pre_soma_{timestamp}.png")
            
            save_individual_plot(ax2, subplots_dir, 
                               f"{pre_type}_to_{post_type}_{condition}_pre_axon_{timestamp}.png")
            
            save_individual_plot(ax3, subplots_dir, f"{pre_type}_to_{post_type}_{condition}_post_{timestamp}.png")
            save_individual_plot(ax4, subplots_dir, f"{pre_type}_to_{post_type}_{condition}_psp_zoom_{timestamp}.png")
            save_individual_plot(ax5, subplots_dir,
                                 f"{pre_type}_to_{post_type}_{condition}_psp_metrics_{timestamp}.png")
            save_individual_plot(ax6, subplots_dir,
                                 f"{pre_type}_to_{post_type}_{condition}_morphology_2d_{timestamp}.png")
            
            # Save spatial LFP heatmap subplots
            save_individual_plot(ax7, subplots_dir,
                                 f"{pre_type}_to_{post_type}_{condition}_pre_spatial_lfp_{timestamp}.png")
            save_individual_plot(ax8, subplots_dir,
                                 f"{pre_type}_to_{post_type}_{condition}_post_spatial_lfp_{timestamp}.png")

            logging.info(f"Saved complete visualization: {fig_combined_path}")
        except Exception as e:
            logging.error(f"Error saving combined figure: {e}")
            logging.error(f"Error stack: {traceback.format_exc()}")
            try:
                plt.close(fig_combined)
            except:
                pass
            return False

        return True

    except Exception as e:
        logging.error(f"Error in plot_results function: {str(e)}")
        logging.error(f"Error stack: {traceback.format_exc()}")
        return False

def _decimate_heatmap_for_display(tvec, data_2d, target_cols=2000):
    """Envelope-preserving time-axis decimation, used ONLY for pcolormesh rendering.

    pcolormesh with far more time columns than output pixels (e.g. ~1e5 native-dt
    samples squeezed into a ~1000px-wide PNG) makes Matplotlib/Agg's rasterizer
    alias narrow (few-ms) synaptic-current transients into sharp, blocky vertical
    bands that look like a sampling-rate artifact even though the underlying
    imem/LFP arrays are at full native dt resolution. Binning by max-|value|
    (rather than naive stride subsampling) preserves the visibility of narrow
    spikes while giving pcolormesh a sane column count to rasterize smoothly.
    This only changes what gets rendered into the heatmap panels; it does not
    touch any saved raw data, .mat exports, or quantitative metrics.
    """
    n_time = data_2d.shape[-1]
    if n_time <= target_cols:
        return tvec, data_2d
    bin_size = int(np.ceil(n_time / target_cols))
    n_bins = int(np.ceil(n_time / bin_size))
    pad = n_bins * bin_size - n_time
    if pad > 0:
        tvec_p = np.pad(np.asarray(tvec), (0, pad), mode='edge')
        data_p = np.pad(np.asarray(data_2d), ((0, 0), (0, pad)), mode='edge')
    else:
        tvec_p = np.asarray(tvec)
        data_p = np.asarray(data_2d)
    tvec_bins = tvec_p.reshape(n_bins, bin_size).mean(axis=1)
    data_bins3 = data_p.reshape(data_2d.shape[0], n_bins, bin_size)
    idx = np.argmax(np.abs(data_bins3), axis=2)
    data_bins = np.take_along_axis(data_bins3, idx[:, :, None], axis=2)[:, :, 0]
    return tvec_bins, data_bins


def _plot_single_neuron_heatmap(ax, t, v, cell, title, imem=None, data_save_dir=None, data_filename_prefix=None):
    """
    Plot single neuron membrane potential heatmap in a given axes
    Using LFPy RecExtElectrode method (no simplified models)

    Parameters:
        ax: Matplotlib axes object
        t: Time array (ms)
        v: Voltage array (mV)
        cell: NEURON cell object (for getting transmembrane currents)
        title: Title for the heatmap
        imem: Pre-recorded transmembrane current array (n_segments, n_timepoints), optional
    """
    try:
        print(f"DEBUG [_plot_single_neuron_heatmap]: Starting for {title}")
        print(f"DEBUG [_plot_single_neuron_heatmap]: cell is None: {cell is None}")
        
        if not LFPY_AVAILABLE:
            ax.text(0.5, 0.5, "LFPy not available", ha='center', va='center', transform=ax.transAxes, **NATURE_STYLE['annotation'])
            ax.set_title(title, **NATURE_STYLE['subtitle'])
            return

        # Convert to numpy arrays
        tvec = np.array(t)
        v_soma = np.array(v)

        print(f"DEBUG [_plot_single_neuron_heatmap]: tvec length={len(tvec)}, v_soma length={len(v_soma)}")

        if len(tvec) == 0 or len(v_soma) == 0:
            ax.text(0.5, 0.5, "No data available", ha='center', va='center', transform=ax.transAxes, **NATURE_STYLE['annotation'])
            ax.set_title(title, **NATURE_STYLE['subtitle'])
            return
        
        if cell is None:
            print(f"DEBUG [_plot_single_neuron_heatmap]: cell is None, cannot create heatmap")
            ax.text(0.5, 0.5, "Cell object not available", ha='center', va='center', transform=ax.transAxes, **NATURE_STYLE['annotation'])
            ax.set_title(title, **NATURE_STYLE['subtitle'])
            return

        # Initialize default colorbar range (will be updated if data is available)
        lfp_vmin = -8.0
        lfp_vmax = 8.0

        # Calculate electrode ranges based on actual neuron morphology
        electrode_ranges = calculate_electrode_ranges_from_cell(cell, buffer_factor=1.2, min_range=160, max_range=900)
        z_min, z_max = electrode_ranges['z_range']
        x_center = (electrode_ranges['x_range'][0] + electrode_ranges['x_range'][1]) / 2.0
        y_center = (electrode_ranges['y_range'][0] + electrode_ranges['y_range'][1]) / 2.0
        
        # Create electrode parameters
        n_electrodes = 16
        electrodeParameters = {
            'sigma': 0.3,              # Extracellular conductivity (S/m)
            'x': np.zeros(n_electrodes) + x_center,      # X coordinates (fixed at neuron center)
            'y': np.zeros(n_electrodes) + y_center,      # Y coordinates (fixed at neuron center)
            'z': np.linspace(z_min, z_max, n_electrodes),  # Z coordinates (based on neuron extent)
            'n': 20,                   # Number of point sources per electrode
            'r': 10,                   # Electrode radius
            'N': np.tile([1, 0, 0], (n_electrodes, 1)),  # Normal vectors
        }

        z_positions = electrodeParameters['z']
        z_center = float(np.mean(z_positions))
        z_positions_rel = z_positions - z_center

        # Get transmembrane currents from NEURON cell
        # First try to use pre-recorded imem if provided (from simulation)
        if imem is not None:
            print(f"DEBUG [_plot_single_neuron_heatmap]: Using provided imem from simulation, shape={imem.shape}")
            # Ensure correct shape: (n_segments, n_timepoints)
            if imem.ndim == 1:
                imem = imem.reshape(1, -1)
            print(f"DEBUG [_plot_single_neuron_heatmap]: Provided imem range=[{np.nanmin(imem):.6f}, {np.nanmax(imem):.6f}]")
        else:
            # Try to get imem from cell object if it was stored there
            if cell is not None:
                try:
                    # Check if cell has imem recorded
                    if hasattr(cell, 'imem') and cell.imem is not None:
                        if hasattr(cell.imem, 'to_python'):
                            imem = np.array(cell.imem.to_python())
                        elif isinstance(cell.imem, np.ndarray):
                            imem = cell.imem
                        else:
                            imem = np.array(cell.imem)
                        print(f"DEBUG [_plot_single_neuron_heatmap]: Got imem from cell.imem, shape={imem.shape}")
                except Exception as e:
                    logging.warning(f"Could not extract imem from cell: {e}")

            # If imem is still not available:
            if imem is None:
                if STRICT_IMEM_MODE:
                    raise RuntimeError(
                        "STRICT_IMEM_MODE enabled but imem is None in _plot_single_neuron_heatmap. "
                        "Refusing voltage-based imem approximation."
                    )
                print("[imem] plot阶段：imem None -> 使用由电压近似的 fallback（不是 segment-wise imem）")
                logging.warning("Transmembrane current not recorded, approximating from voltage (fallback)")
                dt = tvec[1] - tvec[0] if len(tvec) > 1 else 0.05
                dv_dt = np.gradient(v_soma, dt)
                C_m = 1.0  # Membrane capacitance (μF/cm²)
                imem_approx = dv_dt * C_m * 1e-4
                imem = imem_approx.reshape(1, -1)  # Shape: (n_segments, n_timepoints)
                print(f"DEBUG [_plot_single_neuron_heatmap]: Created imem from voltage (fallback), shape={imem.shape}, range=[{np.min(imem):.6f}, {np.max(imem):.6f}]")

            # Ensure imem has correct shape
            if imem.ndim == 1:
                imem = imem.reshape(1, -1)
        
        print(f"DEBUG [_plot_single_neuron_heatmap]: Final imem shape={imem.shape}, range=[{np.nanmin(imem):.6f}, {np.nanmax(imem):.6f}]")

        # Create LFPy RecExtElectrode
        # We need to create a CellGeometry object from NEURON cell
        try:
            # Get cell geometry from NEURON cell
            # Extract segment positions (each segment has start and end points)
            # ImportedCell uses all_sections instead of all
            sections = getattr(cell, 'all_sections', None) or getattr(cell, 'all', [])
            
            print(f"DEBUG [_plot_single_neuron_heatmap]: Found {len(sections)} sections")
            
            if len(sections) == 0:
                print(f"DEBUG [_plot_single_neuron_heatmap]: No sections found, trying alternative methods")
                # Try alternative methods to get sections
                if hasattr(cell, 'soma'):
                    sections = [cell.soma]
                elif hasattr(cell, 'dend'):
                    sections = cell.dend if isinstance(cell.dend, list) else [cell.dend]
                elif hasattr(cell, 'axon'):
                    sections = cell.axon if isinstance(cell.axon, list) else [cell.axon]
                else:
                    sections = []
            
            # Extract segments: each segment has start and end points
            x_segments = []
            y_segments = []
            z_segments = []
            diameters_segments = []
            
            for sec in sections:
                try:
                    n3d = int(h.n3d(sec=sec))  # Convert to int in case it's a float
                    if n3d < 2:
                        continue  # Need at least 2 points to form a segment
                    
                    # Extract 3D points for this section
                    sec_x = [h.x3d(i, sec=sec) for i in range(n3d)]
                    sec_y = [h.y3d(i, sec=sec) for i in range(n3d)]
                    sec_z = [h.z3d(i, sec=sec) for i in range(n3d)]
                    sec_diams = [h.diam3d(i, sec=sec) for i in range(n3d)]
                    
                    # Create segments: pair consecutive points
                    for i in range(n3d - 1):
                        x_segments.append([sec_x[i], sec_x[i+1]])
                        y_segments.append([sec_y[i], sec_y[i+1]])
                        z_segments.append([sec_z[i], sec_z[i+1]])
                        # Use average diameter for the segment
                        diameters_segments.append((sec_diams[i] + sec_diams[i+1]) / 2.0)
                except Exception as e:
                    print(f"DEBUG [_plot_single_neuron_heatmap]: Error processing section: {e}")
                    continue

            print(f"DEBUG [_plot_single_neuron_heatmap]: Created {len(x_segments)} segments")

            if len(x_segments) == 0:
                if REQUIRE_GEOMETRY_SEGMENTS or STRICT_IMEM_MODE:
                    raise RuntimeError("STRICT_IMEM_MODE enabled and extracted geometry segments = 0; refusing geometry fallback.")
                print("[geometry] plot阶段：提取几何 segments=0 -> 使用 fallback 几何（用于能画图，不是精确分段LFP）")
                print(f"DEBUG [_plot_single_neuron_heatmap]: No segments found, using fallback geometry")
                x_segments = [[0, 0]]
                y_segments = [[0, 0]]
                z_segments = [[0, 10]]
                diameters_segments = [10]

            # Create CellGeometry object - expects (n_seg x 2) shape
            # Ensure arrays are 2D: (n_seg, 2)
            x_arr = np.array(x_segments)
            y_arr = np.array(y_segments)
            z_arr = np.array(z_segments)
            d_arr = np.array(diameters_segments)
            
            # Debug: print shapes
            print(f"DEBUG [_plot_single_neuron_heatmap]: x_arr.shape={x_arr.shape}, y_arr.shape={y_arr.shape}, z_arr.shape={z_arr.shape}")
            print(f"DEBUG [_plot_single_neuron_heatmap]: x_segments length={len(x_segments)}, first element={x_segments[0] if len(x_segments) > 0 else 'N/A'}")
            
            # Ensure 2D shape: if 1D, reshape to (1, 2)
            if x_arr.ndim == 1:
                x_arr = x_arr.reshape(-1, 2)
            if y_arr.ndim == 1:
                y_arr = y_arr.reshape(-1, 2)
            if z_arr.ndim == 1:
                z_arr = z_arr.reshape(-1, 2)
            
            # Ensure shape is (n_seg, 2)
            if x_arr.shape[1] != 2:
                raise ValueError(f"Expected x_arr.shape[1] == 2, got {x_arr.shape}")
            
            cell_geometry = CellGeometry(x=x_arr, y=y_arr, z=z_arr, d=d_arr)

            # Create RecExtElectrode
            electrode = RecExtElectrode(cell_geometry, **electrodeParameters)

            # Get transformation matrix
            M = electrode.get_transformation_matrix()

            # Calculate extracellular potential: V_ex = M @ imem
            # M shape: (n_electrodes, n_segments)
            # imem shape: (n_segments, n_timepoints)
            # Result shape: (n_electrodes, n_timepoints)
            print(f"DEBUG [_plot_single_neuron_heatmap]: M shape={M.shape}, imem shape={imem.shape}")
            
            if imem.shape[0] != M.shape[1]:
                raise RuntimeError(
                    f"imem/M shape mismatch in _plot_single_neuron_heatmap: imem.shape={imem.shape}, "
                    f"M.shape={M.shape}. Refusing any approximation."
                )
            # Perfect match: direct multiplication
            V_ex = M @ imem
            print(f"DEBUG [_plot_single_neuron_heatmap]: Direct multiplication: V_ex shape={V_ex.shape}")

            # LFPy/lfpykit returns V_ex in mV (per official docs: Potential unit = mV).
            # Convert mV -> uV: multiply by 1e3, NOT 1e6.
            lfp_data = V_ex * 1e3  # Convert mV to uV
            
            print(f"DEBUG [_plot_single_neuron_heatmap]: lfp_data shape={lfp_data.shape}, min={np.nanmin(lfp_data):.6f}, max={np.nanmax(lfp_data):.6f}")
            print(f"DEBUG [_plot_single_neuron_heatmap]: lfp_data finite count: {np.sum(np.isfinite(lfp_data))}/{lfp_data.size}")
            print(f"DEBUG [_plot_single_neuron_heatmap]: lfp_data non-zero count: {np.sum(np.abs(lfp_data) > 1e-10)}/{lfp_data.size}")
            
            if np.all(np.isnan(lfp_data)) or np.all(np.abs(lfp_data) < 1e-10):
                ax.text(
                    0.5, 0.5,
                    "No valid spatial LFP\n(all-zero or NaN imem projection)",
                    ha='center', va='center', transform=ax.transAxes,
                    fontsize=10, color='black', weight='bold', **NATURE_STYLE['annotation']
                )
                ax.set_title(title, **NATURE_STYLE['subtitle'])
                apply_prism_style(ax)
                return
            
            # Calculate normalized colorbar range based on data percentiles
            lfp_data_flat = lfp_data.flatten()
            lfp_data_flat = lfp_data_flat[np.isfinite(lfp_data_flat)]
            
            if len(lfp_data_flat) > 0:
                # Get actual data range
                actual_min = np.nanmin(lfp_data_flat)
                actual_max = np.nanmax(lfp_data_flat)
                actual_range = actual_max - actual_min
                
                # Use percentiles to get robust range (remove outliers)
                vmin_percentile = np.nanpercentile(lfp_data_flat, LFP_COLORBAR_PERCENTILE_LOW)
                vmax_percentile = np.nanpercentile(lfp_data_flat, LFP_COLORBAR_PERCENTILE_HIGH)
                percentile_range = vmax_percentile - vmin_percentile
                
                # Always use percentile range for better visualization (removes outliers)
                # Add padding to percentile range
                padding = percentile_range * 0.1  # 10% padding
                lfp_vmin = vmin_percentile - padding
                lfp_vmax = vmax_percentile + padding
                
                # Guard against near-constant signals producing blank/degenerate heatmaps.
                if (not np.isfinite(percentile_range)) or percentile_range < 1e-6:
                    center_val = float(np.nanmean(lfp_data_flat)) if len(lfp_data_flat) > 0 else 0.0
                    min_half_span = 0.5  # μV
                    lfp_vmin = center_val - min_half_span
                    lfp_vmax = center_val + min_half_span
                
                # Ensure the range is reasonable (not too large compared to percentile range)
                # If the range is still too large, clamp it to a reasonable multiple of percentile range
                max_allowed_range = percentile_range * 5  # Maximum 5x the percentile range
                if (lfp_vmax - lfp_vmin) > max_allowed_range:
                    center = (vmin_percentile + vmax_percentile) / 2
                    lfp_vmin = center - max_allowed_range / 2
                    lfp_vmax = center + max_allowed_range / 2
                    print(f"DEBUG [_plot_single_neuron_heatmap]: Clamped colorbar range to {max_allowed_range:.3f} μV")
                # Hard cap for visualization readability
                lfp_vmin = max(lfp_vmin, -LFP_ABS_MAX_UV)
                lfp_vmax = min(lfp_vmax, LFP_ABS_MAX_UV)
                
                print(f"DEBUG [_plot_single_neuron_heatmap]: Using percentile range ({LFP_COLORBAR_PERCENTILE_LOW}-{LFP_COLORBAR_PERCENTILE_HIGH}%)")
                
                print(f"DEBUG [_plot_single_neuron_heatmap]: Actual range - min={actual_min:.3f}, max={actual_max:.3f} μV")
                print(f"DEBUG [_plot_single_neuron_heatmap]: Percentile range - min={vmin_percentile:.3f}, max={vmax_percentile:.3f} μV")
                print(f"DEBUG [_plot_single_neuron_heatmap]: Final colorbar range - vmin={lfp_vmin:.3f}, vmax={lfp_vmax:.3f} μV")
            else:
                # Fallback: use actual data range
                lfp_vmin = np.nanmin(lfp_data)
                lfp_vmax = np.nanmax(lfp_data)
                print(f"DEBUG [_plot_single_neuron_heatmap]: Using actual data range - vmin={lfp_vmin:.3f}, vmax={lfp_vmax:.3f} μV")

            # Optional: persist computed heatmap arrays for later debugging/reproducibility
            if data_save_dir and data_filename_prefix:
                try:
                    os.makedirs(data_save_dir, exist_ok=True)
                    data_path = os.path.join(data_save_dir, f"{data_filename_prefix}_lfp_heatmap_data.npz")
                    np.savez_compressed(
                        data_path,
                        title=str(title),
                        t=tvec.astype(np.float32),
                        z_positions=np.asarray(z_positions_rel, dtype=np.float32),
                        lfp_data=np.asarray(lfp_data, dtype=np.float32),
                        lfp_vmin=np.float32(lfp_vmin),
                        lfp_vmax=np.float32(lfp_vmax),
                        electrode_sigma=np.float32(electrodeParameters['sigma']),
                        electrode_x=np.asarray(electrodeParameters['x'], dtype=np.float32),
                        electrode_y=np.asarray(electrodeParameters['y'], dtype=np.float32),
                        electrode_z=np.asarray(electrodeParameters['z'], dtype=np.float32),
                        electrode_n=np.int32(electrodeParameters['n']),
                        electrode_r=np.float32(electrodeParameters['r']),
                        electrode_N=np.asarray(electrodeParameters['N'], dtype=np.float32),
                        cell_geometry_x=np.asarray(x_arr, dtype=np.float32),
                        cell_geometry_y=np.asarray(y_arr, dtype=np.float32),
                        cell_geometry_z=np.asarray(z_arr, dtype=np.float32),
                        cell_geometry_d=np.asarray(d_arr, dtype=np.float32),
                        electrode_ranges_x_min=np.float32(electrode_ranges['x_range'][0]),
                        electrode_ranges_x_max=np.float32(electrode_ranges['x_range'][1]),
                        electrode_ranges_y_min=np.float32(electrode_ranges['y_range'][0]),
                        electrode_ranges_y_max=np.float32(electrode_ranges['y_range'][1]),
                        electrode_ranges_z_min=np.float32(electrode_ranges['z_range'][0]),
                        electrode_ranges_z_max=np.float32(electrode_ranges['z_range'][1]),
                    )
                    logging.info(f"Saved heatmap data: {data_path}")
                except Exception as save_e:
                    logging.warning(f"Failed to save heatmap data for '{title}': {save_e}")

        except Exception as e:
            logging.error(f"Error using LFPy RecExtElectrode: {str(e)}")
            import traceback
            error_msg = f"LFPy error: {str(e)}"
            print(f"DEBUG [_plot_single_neuron_heatmap]: Exception traceback:\n{traceback.format_exc()}")
            print(f"DEBUG [_plot_single_neuron_heatmap]: Displaying error message: {error_msg}")
            ax.text(0.5, 0.5, error_msg, ha='center', va='center', transform=ax.transAxes, 
                   fontsize=10, color='red', weight='bold', **NATURE_STYLE['annotation'])
            ax.set_title(title, **NATURE_STYLE['subtitle'])
            apply_prism_style(ax)
            return

        # Validate lfp_data before plotting
        if 'lfp_data' not in locals() or lfp_data is None:
            error_msg = "LFP data not calculated"
            print(f"DEBUG [_plot_single_neuron_heatmap]: {error_msg}")
            ax.text(0.5, 0.5, error_msg, ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, color='red', weight='bold', **NATURE_STYLE['annotation'])
            ax.set_title(title, **NATURE_STYLE['subtitle'])
            apply_prism_style(ax)
            return

        # Check if lfp_data is valid
        if np.all(np.isnan(lfp_data)) or np.all(lfp_data == 0):
            error_msg = f"LFP data invalid: all NaN or zero (shape={lfp_data.shape})"
            print(f"DEBUG [_plot_single_neuron_heatmap]: {error_msg}")
            ax.text(0.5, 0.5, error_msg, ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, color='red', weight='bold', **NATURE_STYLE['annotation'])
            ax.set_title(title, **NATURE_STYLE['subtitle'])
            apply_prism_style(ax)
            return

        # Plot heatmap using pcolormesh (following LFPy example)
        # Ensure correct dimensions: meshgrid should produce (n_electrodes, n_timepoints)
        # Decimate (envelope-preserving) BEFORE meshing/pcolormesh -- avoids rasterizer
        # aliasing when time columns >> output pixels. See
        # _decimate_heatmap_for_display docstring for details.
        tvec_disp, lfp_data_disp = _decimate_heatmap_for_display(tvec, lfp_data)
        T, Z = np.meshgrid(tvec_disp, z_positions_rel)
        print(f"DEBUG [_plot_single_neuron_heatmap]: Plotting heatmap with T shape={T.shape}, Z shape={Z.shape}, lfp_data shape={lfp_data_disp.shape}")
        print(f"DEBUG [_plot_single_neuron_heatmap]: tvec length={len(tvec)}, z_positions length={len(z_positions)}")
        print(f"DEBUG [_plot_single_neuron_heatmap]: lfp_data range: min={np.nanmin(lfp_data):.3f}, max={np.nanmax(lfp_data):.3f} μV")
        print(f"DEBUG [_plot_single_neuron_heatmap]: colorbar range: vmin={lfp_vmin:.3f}, vmax={lfp_vmax:.3f} μV")
        
        # Verify dimensions match
        if T.shape != lfp_data_disp.shape or Z.shape != lfp_data_disp.shape:
            error_msg = f"Dimension mismatch! T.shape={T.shape}, Z.shape={Z.shape}, lfp_data.shape={lfp_data_disp.shape}"
            print(f"DEBUG [_plot_single_neuron_heatmap]: ERROR - {error_msg}")
            ax.text(0.5, 0.5, error_msg, ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, color='red', weight='bold', **NATURE_STYLE['annotation'])
            ax.set_title(title, **NATURE_STYLE['subtitle'])
            apply_prism_style(ax)
            return
        
        # Use normalized colorbar range based on data percentiles
        # Note: pcolormesh with shading='auto' handles edge coordinates automatically
        im = ax.pcolormesh(T, Z, lfp_data_disp, shading='auto', cmap='RdBu_r',
                          vmin=lfp_vmin, vmax=lfp_vmax)
        
        print(f"DEBUG [_plot_single_neuron_heatmap]: pcolormesh created successfully, im type={type(im)}")
        
        # Verify that the plot was created
        if im is None:
            error_msg = "Failed to create pcolormesh plot"
            print(f"DEBUG [_plot_single_neuron_heatmap]: {error_msg}")
            ax.text(0.5, 0.5, error_msg, ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, color='red', weight='bold', **NATURE_STYLE['annotation'])
            ax.set_title(title, **NATURE_STYLE['subtitle'])
            apply_prism_style(ax)
            return

        ax.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
        ax.set_ylabel('Z Position relative to center (μm)', **NATURE_STYLE['axis_label'])
        ax.set_title(title, **NATURE_STYLE['subtitle'])
        ax.grid(True, **NATURE_STYLE['grid_line'])
        ax.tick_params(labelsize=NATURE_STYLE['tick_label']['size'], width=NATURE_STYLE['axes_linewidth'])
        # Apply GraphPad Prism style
        apply_prism_style(ax)

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('LFP Amplitude (μV)', **NATURE_STYLE['annotation'])
        cbar.ax.tick_params(labelsize=NATURE_STYLE['tick_label']['size'])
        # Ensure Arial font for colorbar
        for label in cbar.ax.get_yticklabels():
            label.set_fontfamily('Arial')
            label.set_fontweight('bold')
        cbar.ax.yaxis.label.set_fontfamily('Arial')
        cbar.ax.yaxis.label.set_fontweight('bold')

        # Highlight stimulation period
        stim_start = float(STIM_TIMES_MS[0])
        ax.axvline(x=stim_start, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
        ax.set_xlim(PLOT_TIME_XMIN_MS, PLOT_TIME_XMAX_MS)

    except Exception as e:
        logging.error(f"Error in _plot_single_neuron_heatmap: {str(e)}")
        import traceback
        error_traceback = traceback.format_exc()
        logging.error(f"Traceback: {error_traceback}")
        error_msg = f"Heatmap error: {str(e)}"
        print(f"DEBUG [_plot_single_neuron_heatmap]: Top-level exception: {error_msg}")
        print(f"DEBUG [_plot_single_neuron_heatmap]: Full traceback:\n{error_traceback}")
        ax.text(0.5, 0.5, error_msg, ha='center', va='center', transform=ax.transAxes,
               fontsize=10, color='red', weight='bold', **NATURE_STYLE['annotation'])
        ax.set_title(title, **NATURE_STYLE['subtitle'])
        apply_prism_style(ax)

def calculate_electrode_ranges_from_cell(cell, buffer_factor=1.5, min_range=400, max_range=2000):
    """
    Calculate appropriate electrode position ranges based on actual neuron morphology
    
    Principles:
    1. LFP decays as 1/r (r = distance), significant signal within 100-500 μm
    2. Electrodes should cover neuron's spatial extent plus buffer zone
    3. All directions should use consistent ranges for comparison
    
    Parameters:
        cell: NEURON cell object
        buffer_factor: Multiplier for neuron extent to add buffer zone (default 1.5)
        min_range: Minimum electrode range (μm) to ensure adequate coverage
        max_range: Maximum electrode range (μm) to avoid excessive computation
    
    Returns:
        dict: {'x_range': (min, max), 'y_range': (min, max), 'z_range': (min, max)}
    """
    try:
        if cell is None:
            # Fallback to default ranges
            default_range = 500  # ±500 μm
            return {
                'x_range': (-default_range, default_range),
                'y_range': (-default_range, default_range),
                'z_range': (-default_range, default_range)
            }
        
        # Extract all 3D coordinates from cell
        all_x = []
        all_y = []
        all_z = []
        
        sections = getattr(cell, 'all_sections', None) or getattr(cell, 'all', [])
        for sec in sections:
            try:
                n3d = int(h.n3d(sec=sec))
                if n3d < 1:
                    continue
                for i in range(n3d):
                    all_x.append(h.x3d(i, sec=sec))
                    all_y.append(h.y3d(i, sec=sec))
                    all_z.append(h.z3d(i, sec=sec))
            except Exception as e:
                logging.warning(f"Error extracting coordinates from section: {e}")
                continue
        
        if len(all_x) == 0:
            # Fallback to default ranges
            default_range = 500
            return {
                'x_range': (-default_range, default_range),
                'y_range': (-default_range, default_range),
                'z_range': (-default_range, default_range)
            }
        
        # Calculate neuron extent (min to max)
        x_min, x_max = np.min(all_x), np.max(all_x)
        y_min, y_max = np.min(all_y), np.max(all_y)
        z_min, z_max = np.min(all_z), np.max(all_z)
        
        # Calculate center and extent for each dimension
        x_center = (x_min + x_max) / 2.0
        y_center = (y_min + y_max) / 2.0
        z_center = (z_min + z_max) / 2.0
        
        x_extent = x_max - x_min
        y_extent = y_max - y_min
        z_extent = z_max - z_min
        
        # Use the maximum extent across all dimensions for consistency
        max_extent = max(x_extent, y_extent, z_extent)
        
        # Calculate range: neuron extent * buffer_factor, but ensure minimum and maximum bounds
        half_range = max(max_extent * buffer_factor / 2.0, min_range / 2.0)
        half_range = min(half_range, max_range / 2.0)
        
        # Apply consistent range centered on neuron
        x_range = (x_center - half_range, x_center + half_range)
        y_range = (y_center - half_range, y_center + half_range)
        z_range = (z_center - half_range, z_center + half_range)
        
        print(f"DEBUG: Neuron extent - X: {x_extent:.1f} μm, Y: {y_extent:.1f} μm, Z: {z_extent:.1f} μm")
        print(f"DEBUG: Neuron center - X: {x_center:.1f} μm, Y: {y_center:.1f} μm, Z: {z_center:.1f} μm")
        print(f"DEBUG: Electrode ranges - X: {x_range[0]:.1f} to {x_range[1]:.1f} μm, "
              f"Y: {y_range[0]:.1f} to {y_range[1]:.1f} μm, "
              f"Z: {z_range[0]:.1f} to {z_range[1]:.1f} μm")
        
        return {
            'x_range': x_range,
            'y_range': y_range,
            'z_range': z_range
        }
        
    except Exception as e:
        logging.warning(f"Error calculating electrode ranges from cell: {e}, using defaults")
        default_range = 500
        return {
            'x_range': (-default_range, default_range),
            'y_range': (-default_range, default_range),
            'z_range': (-default_range, default_range)
        }

def plot_spatial_membrane_potential_heatmap(result, save_dir, title_suffix=""):
    """
    Create spatial membrane potential heatmap for a single simulation result
    Using LFPy RecExtElectrode method (no simplified models)

    Parameters:
        result: Single simulation result dictionary (must contain 'post_cell' for LFPy calculation)
        save_dir: Directory to save the figure
        title_suffix: Suffix for the title/filename
    """
    try:
        print(f"DEBUG: plot_spatial_membrane_potential_heatmap called with title_suffix: {title_suffix}")

        if not LFPY_AVAILABLE:
            logging.warning("LFPy not available, cannot create spatial heatmap")
            return False

        if not result or not isinstance(result, dict):
            print("DEBUG: Invalid result data for spatial heatmap - not a dict or None")
            logging.warning("Invalid result data for spatial heatmap")
            return False

        # Extract data from result
        t = result.get('t', [])
        v_post = result.get('v_post', [])
        post_cell = result.get('post_cell', None)
        pre_type = result.get('pre_type', 'unknown')
        post_type = result.get('post_type', 'unknown')

        print(f"DEBUG: Extracted data - t length: {len(t) if hasattr(t, '__len__') else 'N/A'}, v_post length: {len(v_post) if hasattr(v_post, '__len__') else 'N/A'}")
        print(f"DEBUG: Connection: {pre_type} -> {post_type}")
        print(f"DEBUG: post_cell available: {post_cell is not None}")

        # Convert to numpy arrays first
        tvec = np.array(t)
        v_soma = np.array(v_post)

        # Check if arrays are empty
        if len(tvec) == 0 or len(v_soma) == 0:
            print("DEBUG: No time or voltage data available for spatial heatmap")
            logging.warning("No time or voltage data available for spatial heatmap")
            return False

        if post_cell is None:
            logging.warning("post_cell not available in result, cannot use LFPy RecExtElectrode")
            return False

        print("DEBUG: Data validation passed, proceeding with LFPy RecExtElectrode calculation")

        # Calculate electrode ranges based on actual neuron morphology
        electrode_ranges = calculate_electrode_ranges_from_cell(post_cell, buffer_factor=1.2, min_range=160, max_range=900)
        
        # Create electrode parameters for three spatial directions
        n_electrodes = 16
        
        # Use calculated ranges for consistent coverage
        x_min, x_max = electrode_ranges['x_range']
        y_min, y_max = electrode_ranges['y_range']
        z_min, z_max = electrode_ranges['z_range']
        
        # Calculate centers for fixed coordinates
        x_center = (x_min + x_max) / 2.0
        y_center = (y_min + y_max) / 2.0
        z_center = (z_min + z_max) / 2.0
        
        # Z-direction electrodes (vertical, perpendicular to XY plane)
        electrodeParameters_z = {
            'sigma': 0.3,              # Extracellular conductivity (S/m)
            'x': np.zeros(n_electrodes) + x_center,      # X coordinates (fixed at center)
            'y': np.zeros(n_electrodes) + y_center,      # Y coordinates (fixed at center)
            'z': np.linspace(z_min, z_max, n_electrodes),  # Z coordinates (varying, based on neuron extent)
            'n': 20,                   # Number of point sources per electrode
            'r': 10,                   # Electrode radius
            'N': np.tile([1, 0, 0], (n_electrodes, 1)),  # Normal vectors
        }
        
        # X-direction electrodes (horizontal plane)
        electrodeParameters_x = {
            'sigma': 0.3,
            'x': np.linspace(x_min, x_max, n_electrodes),  # X coordinates (varying, based on neuron extent)
            'y': np.zeros(n_electrodes) + y_center,       # Y coordinates (fixed at center)
            'z': np.zeros(n_electrodes) + z_center,       # Z coordinates (fixed at center)
            'n': 20,
            'r': 10,
            'N': np.tile([0, 1, 0], (n_electrodes, 1)),  # Normal vectors
        }
        
        # Y-direction electrodes (horizontal plane)
        electrodeParameters_y = {
            'sigma': 0.3,
            'x': np.zeros(n_electrodes) + x_center,       # X coordinates (fixed at center)
            'y': np.linspace(y_min, y_max, n_electrodes),  # Y coordinates (varying, based on neuron extent)
            'z': np.zeros(n_electrodes) + z_center,       # Z coordinates (fixed at center)
            'n': 20,
            'r': 10,
            'N': np.tile([0, 0, 1], (n_electrodes, 1)),  # Normal vectors
        }
        
        z_positions = electrodeParameters_z['z']
        x_positions_elec = electrodeParameters_x['x']
        y_positions_elec = electrodeParameters_y['y']
        # Use relative coordinates to avoid oversized absolute-position y-axis.
        z_positions_rel = z_positions - np.mean(z_positions)
        x_positions_rel = x_positions_elec - np.mean(x_positions_elec)
        y_positions_rel = y_positions_elec - np.mean(y_positions_elec)

        # Get transmembrane currents from result dictionary (recorded during simulation)
        imem = result.get('post_imem', None)
        
        if imem is not None:
            print(f"DEBUG [plot_spatial_membrane_potential_heatmap]: Using recorded post_imem from simulation, shape={imem.shape}")
            # Ensure correct shape: (n_segments, n_timepoints)
            if imem.ndim == 1:
                imem = imem.reshape(1, -1)
        else:
            # Try to get imem from cell object if it was stored there
            if post_cell is not None:
                try:
                    # Check if cell has imem recorded
                    if hasattr(post_cell, 'imem') and post_cell.imem is not None:
                        if hasattr(post_cell.imem, 'to_python'):
                            imem = np.array(post_cell.imem.to_python())
                        elif isinstance(post_cell.imem, np.ndarray):
                            imem = post_cell.imem
                        else:
                            imem = np.array(post_cell.imem)
                        print(f"DEBUG [plot_spatial_membrane_potential_heatmap]: Got imem from post_cell.imem, shape={imem.shape}")
                except Exception as e:
                    logging.warning(f"Could not extract imem from cell: {e}")

            # If imem is still not available:
            if imem is None:
                if STRICT_IMEM_MODE:
                    raise RuntimeError(
                        "STRICT_IMEM_MODE enabled but post_imem is None in plot_spatial_membrane_potential_heatmap. "
                        "Refusing voltage-based imem approximation."
                    )
                logging.warning("Transmembrane current not recorded, approximating from voltage (fallback)")
                dt = tvec[1] - tvec[0] if len(tvec) > 1 else 0.05
                dv_dt = np.gradient(v_soma, dt)
                C_m = 1.0  # Membrane capacitance (μF/cm²)
                imem_approx = dv_dt * C_m * 1e-4  # Use same scale factor as _plot_single_neuron_heatmap
                imem = imem_approx.reshape(1, -1)

            # Ensure imem has correct shape
            if imem.ndim == 1:
                imem = imem.reshape(1, -1)
        
        print(f"DEBUG [plot_spatial_membrane_potential_heatmap]: Final imem shape={imem.shape}, range=[{np.nanmin(imem):.6f}, {np.nanmax(imem):.6f}]")

        # Get cell geometry from NEURON cell
        # Extract segment positions (each segment has start and end points)
        x_segments = []
        y_segments = []
        z_segments = []
        diameters_segments = []
        
        if post_cell is not None:
            # ImportedCell uses all_sections instead of all
            sections = getattr(post_cell, 'all_sections', None) or getattr(post_cell, 'all', [])
            # Extract segments: each segment has start and end points
            
            for sec in sections:
                n3d = int(h.n3d(sec=sec))  # Convert to int in case it's a float
                if n3d < 2:
                    continue  # Need at least 2 points to form a segment
                
                # Extract 3D points for this section
                sec_x = [h.x3d(i, sec=sec) for i in range(n3d)]
                sec_y = [h.y3d(i, sec=sec) for i in range(n3d)]
                sec_z = [h.z3d(i, sec=sec) for i in range(n3d)]
                sec_diams = [h.diam3d(i, sec=sec) for i in range(n3d)]
                
                # Create segments: pair consecutive points
                for i in range(n3d - 1):
                    x_segments.append([sec_x[i], sec_x[i+1]])
                    y_segments.append([sec_y[i], sec_y[i+1]])
                    z_segments.append([sec_z[i], sec_z[i+1]])
                    # Use average diameter for the segment
                    diameters_segments.append((sec_diams[i] + sec_diams[i+1]) / 2.0)

        if len(x_segments) == 0:
            if REQUIRE_GEOMETRY_SEGMENTS or STRICT_IMEM_MODE:
                raise RuntimeError("STRICT_IMEM_MODE enabled and extracted geometry segments = 0; refusing geometry fallback.")
            logging.warning("Could not extract cell geometry, using fallback")
            x_segments = [[0, 0]]
            y_segments = [[0, 0]]
            z_segments = [[0, 10]]
            diameters_segments = [10]

        # Create CellGeometry object - expects (n_seg x 2) shape
        # Ensure arrays are 2D: (n_seg, 2)
        x_arr = np.array(x_segments)
        y_arr = np.array(y_segments)
        z_arr = np.array(z_segments)
        d_arr = np.array(diameters_segments)
        
        # Debug: print shapes
        print(f"DEBUG: x_arr.shape={x_arr.shape}, y_arr.shape={y_arr.shape}, z_arr.shape={z_arr.shape}")
        print(f"DEBUG: x_segments length={len(x_segments)}, first element={x_segments[0] if len(x_segments) > 0 else 'N/A'}")
        
        # Ensure 2D shape: if 1D, reshape to (1, 2)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(-1, 2)
        if y_arr.ndim == 1:
            y_arr = y_arr.reshape(-1, 2)
        if z_arr.ndim == 1:
            z_arr = z_arr.reshape(-1, 2)
        
        # Ensure shape is (n_seg, 2)
        if x_arr.shape[1] != 2:
            raise ValueError(f"Expected x_arr.shape[1] == 2, got {x_arr.shape}")
        
        cell_geometry = CellGeometry(x=x_arr, y=y_arr, z=z_arr, d=d_arr)

        # Create RecExtElectrode for each direction and calculate LFP
        # Z-direction (vertical)
        electrode_z = RecExtElectrode(cell_geometry, **electrodeParameters_z)
        M_z = electrode_z.get_transformation_matrix()
        if imem.shape[0] != M_z.shape[1]:
            raise RuntimeError(
                f"imem/M_z shape mismatch in plot_spatial_membrane_potential_heatmap: "
                f"imem.shape={imem.shape}, M_z.shape={M_z.shape}. Refusing any approximation."
            )
        V_ex_z = M_z @ imem
        lfp_data_z = V_ex_z * 1e3  # LFPy V_ex is in mV; convert mV -> uV
        
        # X-direction (horizontal)
        electrode_x = RecExtElectrode(cell_geometry, **electrodeParameters_x)
        M_x = electrode_x.get_transformation_matrix()
        if imem.shape[0] != M_x.shape[1]:
            raise RuntimeError(
                f"imem/M_x shape mismatch in plot_spatial_membrane_potential_heatmap: "
                f"imem.shape={imem.shape}, M_x.shape={M_x.shape}. Refusing any approximation."
            )
        V_ex_x = M_x @ imem
        lfp_data_x = V_ex_x * 1e3  # LFPy V_ex is in mV; convert mV -> uV
        
        # Y-direction (horizontal)
        electrode_y = RecExtElectrode(cell_geometry, **electrodeParameters_y)
        M_y = electrode_y.get_transformation_matrix()
        if imem.shape[0] != M_y.shape[1]:
            raise RuntimeError(
                f"imem/M_y shape mismatch in plot_spatial_membrane_potential_heatmap: "
                f"imem.shape={imem.shape}, M_y.shape={M_y.shape}. Refusing any approximation."
            )
        V_ex_y = M_y @ imem
        lfp_data_y = V_ex_y * 1e3  # LFPy V_ex is in mV; convert mV -> uV
        
        # Calculate normalized colorbar range based on data percentiles
        # Combine all LFP data to get global range
        all_lfp_data = np.concatenate([
            lfp_data_z.flatten(),
            lfp_data_x.flatten(),
            lfp_data_y.flatten()
        ])
        # Remove NaN and infinite values
        all_lfp_data = all_lfp_data[np.isfinite(all_lfp_data)]
        
        if len(all_lfp_data) > 0:
            # Calculate percentiles
            vmin_percentile = np.nanpercentile(all_lfp_data, LFP_COLORBAR_PERCENTILE_LOW)
            vmax_percentile = np.nanpercentile(all_lfp_data, LFP_COLORBAR_PERCENTILE_HIGH)
            
            # Use symmetric range centered on zero for better visualization
            # Take the maximum absolute value and create symmetric range
            max_abs = max(abs(vmin_percentile), abs(vmax_percentile))
            # Add small padding (5%) to avoid clipping
            padding = max_abs * 0.05
            lfp_vmin = -max_abs - padding
            lfp_vmax = max_abs + padding
            # Hard cap for display comparability/readability
            lfp_vmin = max(lfp_vmin, -LFP_ABS_MAX_UV)
            lfp_vmax = min(lfp_vmax, LFP_ABS_MAX_UV)
            
            print(f"DEBUG: LFP data range - min={np.nanmin(all_lfp_data):.3f}, max={np.nanmax(all_lfp_data):.3f} μV")
            print(f"DEBUG: Percentile range ({LFP_COLORBAR_PERCENTILE_LOW}-{LFP_COLORBAR_PERCENTILE_HIGH}%) - min={vmin_percentile:.3f}, max={vmax_percentile:.3f} μV")
            print(f"DEBUG: Normalized colorbar range - vmin={lfp_vmin:.3f}, vmax={lfp_vmax:.3f} μV")
        else:
            # Fallback to default symmetric range
            lfp_vmin = -8.0
            lfp_vmax = 8.0
            print(f"DEBUG: No valid LFP data, using default range: {lfp_vmin} to {lfp_vmax} μV")

        # Create figure with GridSpec for precise layout control
        fig = plt.figure(figsize=(12, 9))
        
        # Create GridSpec with space for colorbars on the right
        # 5 rows for subplots, 2 columns (main plot + colorbar space)
        gs = gridspec.GridSpec(5, 2, figure=fig,
                              width_ratios=[0.98, 0.02],  # Main plot area : colorbar area (narrower colorbar)
                              hspace=0.50, wspace=0.03)
        
        fig.suptitle(f'Spatial Membrane Potential Heatmap: {pre_type} → {post_type} ({title_suffix})',
                    **NATURE_STYLE['main_title'], y=0.98)
        
        # Create subplots - all in first column, sharing x-axis
        axes = []
        for i in range(5):
            if i == 0:
                ax = fig.add_subplot(gs[i, 0])
            else:
                ax = fig.add_subplot(gs[i, 0], sharex=axes[0])
            axes.append(ax)

        # Note: Z axis is perpendicular to XY plane in standard neuronal coordinate system
        # Z typically represents depth/height, while XY represents the horizontal plane

        # Subplot 1: Somatic membrane potential
        axes[0].plot(tvec, v_soma, color=NATURE_COLORS['blue'], 
                    linewidth=NATURE_STYLE['major_line']['linewidth'])
        axes[0].set_ylabel('V_soma (mV)', **NATURE_STYLE['axis_label'])
        axes[0].grid(True, **NATURE_STYLE['grid_line'])
        axes[0].set_title('Somatic Membrane Potential', **NATURE_STYLE['subtitle'])
        axes[0].tick_params(labelsize=NATURE_STYLE['tick_label']['size'], 
                           width=NATURE_STYLE['axes_linewidth'])
        apply_prism_style(axes[0])

        # Subplot 2: Single electrode LFP trace (from Z-direction)
        center_electrode_idx = n_electrodes // 2
        axes[1].plot(tvec, lfp_data_z[center_electrode_idx, :], color=NATURE_COLORS['red'],
                    linewidth=NATURE_STYLE['major_line']['linewidth'])
        axes[1].set_ylabel('LFP (μV)', **NATURE_STYLE['axis_label'])
        # Clamp line-plot range for readability and consistency with heatmaps.
        axes[1].set_ylim(-LFP_ABS_MAX_UV, LFP_ABS_MAX_UV)
        axes[1].grid(True, **NATURE_STYLE['grid_line'])
        axes[1].set_title(f'LFP at z = {z_positions_rel[center_electrode_idx]:.0f} μm (relative)', 
                         **NATURE_STYLE['subtitle'])
        axes[1].tick_params(labelsize=NATURE_STYLE['tick_label']['size'], 
                           width=NATURE_STYLE['axes_linewidth'])
        apply_prism_style(axes[1])

        # Subplot 3: Spatial LFP heatmap - Z direction (vertical, perpendicular to XY plane)
        # Decimate (envelope-preserving) before meshing/pcolormesh -- see
        # _decimate_heatmap_for_display docstring for why this is needed.
        tvec_disp_z, lfp_data_z_disp = _decimate_heatmap_for_display(tvec, lfp_data_z)
        T_z, Z = np.meshgrid(tvec_disp_z, z_positions_rel)
        # Use normalized colorbar range based on data percentiles
        im_z = axes[2].pcolormesh(T_z, Z, lfp_data_z_disp, shading='auto', cmap='plasma',
                                  vmin=lfp_vmin, vmax=lfp_vmax)

        axes[2].set_ylabel('Rel Z (μm)', **NATURE_STYLE['axis_label'])
        axes[2].set_title('Spatial LFP Heatmap - Z', pad=10, **NATURE_STYLE['subtitle'])
        axes[2].grid(True, **NATURE_STYLE['grid_line'])
        axes[2].tick_params(labelsize=NATURE_STYLE['tick_label']['size'], 
                           width=NATURE_STYLE['axes_linewidth'])
        apply_prism_style(axes[2])

        # Add colorbar for Z heatmap in the second column
        cbar_ax_z = fig.add_subplot(gs[2, 1])
        im_z.set_clim(lfp_vmin, lfp_vmax)  # Use normalized range
        cbar_z = plt.colorbar(im_z, cax=cbar_ax_z)
        cbar_z.set_label('LFP (μV)', **NATURE_STYLE['annotation'])
        cbar_z.ax.tick_params(labelsize=NATURE_STYLE['tick_label']['size'])
        # Ensure Arial font for colorbar
        for label in cbar_z.ax.get_yticklabels():
            label.set_fontfamily('Arial')
            label.set_fontweight('bold')
        cbar_z.ax.yaxis.label.set_fontfamily('Arial')
        cbar_z.ax.yaxis.label.set_fontweight('bold')

        # Subplot 4: Spatial LFP heatmap - X direction (horizontal plane)
        tvec_disp_x, lfp_data_x_disp = _decimate_heatmap_for_display(tvec, lfp_data_x)
        T_x, X = np.meshgrid(tvec_disp_x, x_positions_rel)
        # Use normalized colorbar range based on data percentiles
        im_x = axes[3].pcolormesh(T_x, X, lfp_data_x_disp, shading='auto', cmap='plasma',
                                  vmin=lfp_vmin, vmax=lfp_vmax)

        axes[3].set_ylabel('Rel X (μm)', **NATURE_STYLE['axis_label'])
        axes[3].set_title('Spatial LFP Heatmap - X', pad=10, **NATURE_STYLE['subtitle'])
        axes[3].grid(True, **NATURE_STYLE['grid_line'])
        axes[3].tick_params(labelsize=NATURE_STYLE['tick_label']['size'], 
                           width=NATURE_STYLE['axes_linewidth'])
        apply_prism_style(axes[3])

        # Add colorbar for X heatmap in the second column
        cbar_ax_x = fig.add_subplot(gs[3, 1])
        im_x.set_clim(lfp_vmin, lfp_vmax)  # Use normalized range
        cbar_x = plt.colorbar(im_x, cax=cbar_ax_x)
        cbar_x.set_label('LFP (μV)', **NATURE_STYLE['annotation'])
        cbar_x.ax.tick_params(labelsize=NATURE_STYLE['tick_label']['size'])
        # Ensure Arial font for colorbar
        for label in cbar_x.ax.get_yticklabels():
            label.set_fontfamily('Arial')
            label.set_fontweight('bold')
        cbar_x.ax.yaxis.label.set_fontfamily('Arial')
        cbar_x.ax.yaxis.label.set_fontweight('bold')

        # Subplot 5: Spatial LFP heatmap - Y direction (horizontal plane)
        tvec_disp_y, lfp_data_y_disp = _decimate_heatmap_for_display(tvec, lfp_data_y)
        T_y, Y = np.meshgrid(tvec_disp_y, y_positions_rel)
        # Use normalized colorbar range based on data percentiles
        im_y = axes[4].pcolormesh(T_y, Y, lfp_data_y_disp, shading='auto', cmap='plasma',
                                  vmin=lfp_vmin, vmax=lfp_vmax)

        axes[4].set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
        axes[4].set_ylabel('Rel Y (μm)', **NATURE_STYLE['axis_label'])
        axes[4].set_title('Spatial LFP Heatmap - Y', pad=10, **NATURE_STYLE['subtitle'])
        axes[4].grid(True, **NATURE_STYLE['grid_line'])
        axes[4].tick_params(labelsize=NATURE_STYLE['tick_label']['size'], 
                           width=NATURE_STYLE['axes_linewidth'])
        apply_prism_style(axes[4])

        # Add colorbar for Y heatmap in the second column
        cbar_ax_y = fig.add_subplot(gs[4, 1])
        im_y.set_clim(lfp_vmin, lfp_vmax)  # Use normalized range
        cbar_y = plt.colorbar(im_y, cax=cbar_ax_y)
        cbar_y.set_label('LFP (μV)', **NATURE_STYLE['annotation'])
        cbar_y.ax.tick_params(labelsize=NATURE_STYLE['tick_label']['size'])
        # Ensure Arial font for colorbar
        for label in cbar_y.ax.get_yticklabels():
            label.set_fontfamily('Arial')
            label.set_fontweight('bold')
        cbar_y.ax.yaxis.label.set_fontfamily('Arial')
        cbar_y.ax.yaxis.label.set_fontweight('bold')

        # Show x tick labels only on the bottom subplot to reduce overlaps.
        for _ax in axes[:-1]:
            _ax.tick_params(labelbottom=False)

        stim_start = float(STIM_TIMES_MS[0])
        stim_onset_times = sorted({float(STIM_FIRST_MS), float(STIM_PAIR_MS[0]), float(STIM_BURST_START_MS)})
        for ax in axes:
            for _t_idx, _t_onset in enumerate(stim_onset_times):
                ax.axvline(x=_t_onset, color='red', linestyle='--', alpha=0.7,
                          linewidth=NATURE_STYLE['minor_line']['linewidth'])
            ax.set_xlim(PLOT_TIME_XMIN_MS, PLOT_TIME_XMAX_MS)

        # Add legend to first subplot
        axes[0].legend(['Stimulation'], loc='upper right', **NATURE_STYLE['legend'])

        # Fine-tune margins to avoid overlap while keeping subplots compact
        fig.tight_layout(rect=[0.02, 0.03, 0.98, 0.95], h_pad=1.65)

        # Save figure
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"spatial_lfp_heatmap_{title_suffix}_{timestamp}.png"
        filepath = os.path.join(save_dir, filename)

        # Persist computed spatial LFP arrays for later debugging/visualization reproducibility
        try:
            fig_data_dir = os.path.join(save_dir, 'fig_data')
            os.makedirs(fig_data_dir, exist_ok=True)
            data_path = os.path.join(fig_data_dir, f"spatial_lfp_heatmap_{title_suffix}_{timestamp}_data.npz")
            np.savez_compressed(
                data_path,
                tvec=np.asarray(tvec, dtype=np.float32),
                v_soma=np.asarray(v_soma, dtype=np.float32),
                z_positions=np.asarray(z_positions, dtype=np.float32),
                x_positions_elec=np.asarray(x_positions_elec, dtype=np.float32),
                y_positions_elec=np.asarray(y_positions_elec, dtype=np.float32),
                lfp_data_z=np.asarray(lfp_data_z, dtype=np.float32),
                lfp_data_x=np.asarray(lfp_data_x, dtype=np.float32),
                lfp_data_y=np.asarray(lfp_data_y, dtype=np.float32),
                lfp_vmin=np.float32(lfp_vmin),
                lfp_vmax=np.float32(lfp_vmax),
                cell_geometry_x=np.asarray(x_arr, dtype=np.float32),
                cell_geometry_y=np.asarray(y_arr, dtype=np.float32),
                cell_geometry_z=np.asarray(z_arr, dtype=np.float32),
                cell_geometry_d=np.asarray(d_arr, dtype=np.float32),
                stim_start=np.int32(int(STIM_TIMES_MS[0])),
                title_suffix=str(title_suffix),
            )
            logging.info(f"Saved spatial heatmap data: {data_path}")
        except Exception as save_e:
            logging.warning(f"Failed to save spatial heatmap data: {save_e}")

        print(f"DEBUG: Saving heatmap to: {filepath}")
        print(f"DEBUG: Save directory exists: {os.path.exists(save_dir)}")
        
        try:
            os.makedirs(save_dir, exist_ok=True)
            print(f"DEBUG: Ensured save directory exists: {save_dir}")
        except OSError as e:
            logging.error(f"Failed to create save directory {save_dir}: {e}")
            return False

        plt.savefig(filepath, dpi=PNG_DPI, bbox_inches='tight')
        print(f"DEBUG: Spatial LFP heatmap saved successfully: {filepath}")
        print(f"Spatial LFP heatmap saved: {filepath}")

        # Also save split subplot panels for this 5-row figure.
        try:
            spatial_subplots_dir = os.path.join(save_dir, 'subplots')
            os.makedirs(spatial_subplots_dir, exist_ok=True)
            split_names = [
                f"spatial_lfp_{title_suffix}_{timestamp}_soma_trace.png",
                f"spatial_lfp_{title_suffix}_{timestamp}_lfp_trace.png",
                f"spatial_lfp_{title_suffix}_{timestamp}_heatmap_z.png",
                f"spatial_lfp_{title_suffix}_{timestamp}_heatmap_x.png",
                f"spatial_lfp_{title_suffix}_{timestamp}_heatmap_y.png",
            ]
            for _ax, _name in zip(axes, split_names):
                save_individual_plot(_ax, spatial_subplots_dir, _name)
            logging.info(f"Saved split spatial heatmap panels to: {spatial_subplots_dir}")
        except Exception as split_e:
            logging.warning(f"Failed to save split spatial heatmap panels: {split_e}")

        # Close figure to free memory
        plt.close(fig)

        return True

    except Exception as e:
        print(f"DEBUG: Exception in plot_spatial_membrane_potential_heatmap: {str(e)}")
        import traceback
        print(f"DEBUG: Traceback: {traceback.format_exc()}")
        logging.error(f"Error creating spatial LFP heatmap: {str(e)}")
        return False

def plot_membrane_potential_heatmap(all_results, save_dir):
    """
    Create membrane potential heatmap showing voltage activity over time and space
    Similar to LFPy example figure 3, using pcolormesh to display spatiotemporal patterns

    Parameters:
        all_results: List of simulation result dictionaries
        save_dir: Directory to save the figure
    """
    try:
        if not all_results:
            logging.warning("No results available for membrane potential heatmap")
            return False

        def _try_load_signals_minimal_from_disk(result_dict):
            try:
                if not isinstance(result_dict, dict):
                    return None, None

                conn_abbrev = result_dict.get('conn_abbrev', None)
                layer_val = (
                    result_dict.get('pre_myelin_layers', None)
                    or result_dict.get('myelin_layers', None)
                    or result_dict.get('post_myelin_layers', None)
                )
                repeat_val = result_dict.get('repeat', None)

                if conn_abbrev is None or layer_val is None:
                    return None, None

                if repeat_val is None or (isinstance(repeat_val, float) and np.isnan(repeat_val)):
                    repeat_val = 1

                layer_int = int(layer_val)
                repeat_int = int(repeat_val)

                npz_path = os.path.join(
                    save_dir,
                    f"layer_{layer_int}_{conn_abbrev}",
                    f"repeat_{repeat_int}",
                    "signals_minimal.npz"
                )
                if not os.path.exists(npz_path):
                    return None, None

                data = np.load(npz_path)
                t = np.asarray(data.get('t', []), dtype=float)
                v_post = np.asarray(data.get('v_post', []), dtype=float)
                data.close()

                if t.size == 0 or v_post.size == 0:
                    return None, None
                return t, v_post
            except Exception:
                return None, None

        # Collect voltage data from different conditions
        voltage_data = []
        time_data = []
        condition_labels = []

        for i, result in enumerate(all_results):
            if isinstance(result, dict):
                # Extract voltage and time data
                v_post = result.get('v_post', [])
                t = result.get('t', [])

                if (v_post is None or len(v_post) == 0) or (t is None or len(t) == 0):
                    t_loaded, v_post_loaded = _try_load_signals_minimal_from_disk(result)
                    if t_loaded is not None and v_post_loaded is not None:
                        t = t_loaded
                        v_post = v_post_loaded

                if v_post is not None and t is not None and len(v_post) > 0 and len(t) > 0:
                    # Normalize voltage to baseline
                    v_post_arr = np.asarray(v_post, dtype=float)
                    t_arr = np.asarray(t, dtype=float)
                    baseline_len = max(1, int(v_post_arr.size // 10))
                    v_baseline = float(np.mean(v_post_arr[:baseline_len]))  # First 10% as baseline
                    v_normalized = v_post_arr - v_baseline

                    voltage_data.append(v_normalized)
                    time_data.append(t_arr)

                    # Create condition label
                    pre_type = result.get('pre_type', 'unknown')
                    post_type = result.get('post_type', 'unknown')
                    myelin_layers = result.get('myelin_layers', result.get('pre_myelin_layers', 0))
                    condition_labels.append(f"{str(pre_type)[:3]}-{str(post_type)[:3]}_M{myelin_layers}")

        if not voltage_data:
            logging.warning("No voltage data found for heatmap")
            return False

        # Create spatial dimension (simulate electrode positions like LFPy example)
        n_conditions = len(voltage_data)
        n_time_points = len(time_data[0]) if time_data else 1000

        # Create position array (simulating z-coordinates like in LFPy)
        positions = np.linspace(0, 100, n_conditions)  # 0-100 μm range

        # Create time array (use first time array as reference)
        t_ref = time_data[0] if time_data else np.linspace(0, 100, n_time_points)

        # Create 2D data matrix: positions × time
        data_matrix = np.zeros((n_conditions, len(t_ref)))

        for i, v_data in enumerate(voltage_data):
            if len(v_data) == len(t_ref):
                data_matrix[i, :] = v_data
            else:
                # Interpolate if lengths don't match
                data_matrix[i, :] = np.interp(t_ref, time_data[i] if i < len(time_data) else t_ref, v_data)

        # Create figure similar to LFPy example
        fig, ax = plt.subplots(figsize=(12, 8))

        # Use pcolormesh like in LFPy example
        t_ref_disp, data_matrix_disp = _decimate_heatmap_for_display(t_ref, data_matrix)
        im = ax.pcolormesh(t_ref_disp, positions, data_matrix_disp,
                          shading='auto', cmap='RdYlBu_r')

        # Set labels and title
        ax.set_xlabel('Time (ms)', fontsize=14, fontweight='bold')
        ax.set_ylabel('Condition / Position (μm)', fontsize=14, fontweight='bold')
        ax.set_title('Membrane Potential Heatmap\n(Voltage Activity Over Time and Conditions)',
                    fontsize=16, fontweight='bold', pad=20)

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Membrane Potential Deviation (mV)', fontsize=12, fontweight='bold')

        # Set colorbar ticks
        v_min, v_max = np.min(data_matrix), np.max(data_matrix)
        cbar_ticks = np.linspace(v_min, v_max, 7)
        cbar.set_ticks(cbar_ticks)
        cbar.set_ticklabels([f'{tick:.1f}' for tick in cbar_ticks])

        # Add condition labels on y-axis
        ax.set_yticks(positions)
        ax.set_yticklabels(condition_labels, fontsize=8)

        # Highlight stimulation periods (if available)
        # This would be enhanced if we had exact stimulation timing
        stim_start = float(STIM_TIMES_MS[0])
        ax.axvline(x=stim_start, color='red', linestyle='--', alpha=0.7, linewidth=2,
                  label=f'Stimulation start ({stim_start}ms)')
        ax.legend()

        # Add grid for better readability
        ax.grid(True, alpha=0.3)

        # Tight layout
        plt.tight_layout()

        # Save figure
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"membrane_potential_heatmap_{timestamp}.png"
        filepath = os.path.join(save_dir, filename)

        # Persist computed membrane heatmap matrix for later debugging/visualization reproducibility
        try:
            data_path = os.path.join(save_dir, f"membrane_potential_heatmap_{timestamp}_data.npz")
            np.savez_compressed(
                data_path,
                t_ref=np.asarray(t_ref, dtype=np.float32),
                positions=np.asarray(positions, dtype=np.float32),
                condition_labels=np.asarray(condition_labels, dtype=object),
                data_matrix=np.asarray(data_matrix, dtype=np.float32),
                vmin=np.float32(np.min(data_matrix)),
                vmax=np.float32(np.max(data_matrix)),
            )
            logging.info(f"Saved membrane heatmap matrix: {data_path}")
        except Exception as save_e:
            logging.warning(f"Failed to save membrane heatmap matrix: {save_e}")
        
        try:
            os.makedirs(save_dir, exist_ok=True)
        except OSError as e:
            logging.error(f"Failed to create save directory {save_dir}: {e}")
            return False
        
        plt.savefig(filepath, dpi=PNG_DPI, bbox_inches='tight')
        print(f"Membrane potential heatmap saved: {filepath}")

        # Close figure to free memory
        plt.close(fig)

        return True

    except Exception as e:
        logging.error(f"Error creating membrane potential heatmap: {str(e)}")
        return False

def save_individual_plot(ax, save_dir, filename):
    """Save individual subplot by cropping from the original figure (no redraw)."""
    try:
        os.makedirs(save_dir, exist_ok=True)
        src_fig = ax.figure
        src_fig.canvas.draw()
        renderer = src_fig.canvas.get_renderer()
        target_path = os.path.join(save_dir, filename)
        
        # Collect axes that belong to the same subplot panel (e.g., twinx partner).
        # This preserves right-side labels and avoids clipping.
        pos_ref = ax.get_position().bounds
        panel_axes = []
        for a in src_fig.axes:
            try:
                b = a.get_position().bounds
                if all(abs(b[i] - pos_ref[i]) < 1e-6 for i in range(4)):
                    panel_axes.append(a)
            except Exception:
                continue
        # Include likely colorbar axes attached to this panel.
        # Heuristic: narrow axis right next to current panel with strong vertical overlap.
        x0_ref, y0_ref, w_ref, h_ref = pos_ref
        x1_ref = x0_ref + w_ref
        y1_ref = y0_ref + h_ref
        for a in src_fig.axes:
            if a in panel_axes:
                continue
            try:
                x0, y0, w_ax, h_ax = a.get_position().bounds
                x1 = x0 + w_ax
                y1 = y0 + h_ax
                overlap = max(0.0, min(y1_ref, y1) - max(y0_ref, y0))
                overlap_ratio = overlap / max(1e-9, min(h_ref, h_ax))
                near_right = (x0 >= x1_ref - 1e-4) and ((x0 - x1_ref) <= 0.08)
                is_narrow = w_ax <= 0.05
                if near_right and is_narrow and overlap_ratio > 0.65:
                    panel_axes.append(a)
            except Exception:
                continue
        if not panel_axes:
            panel_axes = [ax]

        # Union bbox from this panel only; avoid pulling text from adjacent subplots.
        bboxes = [a.get_tightbbox(renderer) for a in panel_axes if a.get_tightbbox(renderer) is not None]
        # Explicitly include legends (especially morphology legend placed at right side).
        for a in panel_axes:
            try:
                lg = a.get_legend()
                if lg is not None:
                    bb_lg = lg.get_window_extent(renderer=renderer)
                    if bb_lg is not None:
                        bboxes.append(bb_lg)
            except Exception:
                pass
        if not bboxes:
            bboxes = [ax.get_window_extent(renderer)]
        x0 = min(bb.x0 for bb in bboxes)
        y0 = min(bb.y0 for bb in bboxes)
        x1 = max(bb.x1 for bb in bboxes)
        y1 = max(bb.y1 for bb in bboxes)
        # Small padding in pixels
        pad_px = 6.0
        extra_right_px = 0.0
        fn = filename.lower()
        if "morphology_2d" in fn:
            # Morphology legend is typically on the right and needs extra space.
            extra_right_px = 280.0
        x0 -= pad_px
        y0 -= pad_px
        x1 += pad_px + extra_right_px
        y1 += pad_px

        # Crop from already-rendered RGBA buffer to avoid repeated full-figure rendering
        # (prevents "bad allocation" during many subplot exports).
        buf = np.asarray(src_fig.canvas.buffer_rgba())
        h, w, _ = buf.shape

        x0 = max(0, int(np.floor(x0)))
        y0 = max(0, int(np.floor(y0)))
        x1 = min(w, int(np.ceil(x1)))
        y1 = min(h, int(np.ceil(y1)))

        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"Invalid crop bbox for subplot: {(x0, y0, x1, y1)}")

        # Matplotlib buffer origin is top-left for array indexing.
        # bbox y is from bottom-left display coordinates, so convert.
        y0_img = h - y1
        y1_img = h - y0
        crop = buf[y0_img:y1_img, x0:x1, :]

        # Save exact cropped pixels (no re-layout/re-draw).
        plt.imsave(target_path, crop)
        logging.info(f"Saved subplot by pixel crop: {target_path}")

        # Save per-subplot plotdata explicitly (imsave does not trigger figure save hooks).
        try:
            payload = {"axes_count": np.int32(len(panel_axes))}
            for ai, a in enumerate(panel_axes):
                payload[f"ax_{ai}_title"] = np.array([a.get_title()])
                payload[f"ax_{ai}_xlabel"] = np.array([a.get_xlabel()])
                payload[f"ax_{ai}_ylabel"] = np.array([a.get_ylabel()])
                for li, line in enumerate(a.lines):
                    try:
                        payload[f"ax_{ai}_line_{li}_x"] = np.asarray(line.get_xdata(), dtype=np.float32)
                        payload[f"ax_{ai}_line_{li}_y"] = np.asarray(line.get_ydata(), dtype=np.float32)
                        payload[f"ax_{ai}_line_{li}_label"] = np.array([str(line.get_label())])
                    except Exception:
                        continue
                for ii, im in enumerate(a.images):
                    try:
                        payload[f"ax_{ai}_image_{ii}"] = np.asarray(im.get_array(), dtype=np.float32)
                    except Exception:
                        continue
                for ci, coll in enumerate(a.collections):
                    try:
                        offs = coll.get_offsets()
                        if offs is not None:
                            payload[f"ax_{ai}_collection_{ci}_offsets"] = np.asarray(offs, dtype=np.float32)
                    except Exception:
                        continue
            base_no_ext = os.path.splitext(target_path)[0]
            np.savez_compressed(f"{base_no_ext}_plotdata.npz", **payload)
        except Exception as e_plotdata:
            logging.warning(f"Failed to save subplot plotdata for {filename}: {e_plotdata}")
    except Exception as e:
        logging.error(f"Error saving individual figure {filename}: {e}")
        logging.debug(f"Image saving error stack: {traceback.format_exc()}")

def analyze_all_connections(config, save_dir):
    """Batch simulate all connection types and summarize results"""
    # Ensure save directory exists
    os.makedirs(save_dir, exist_ok=True)

    results = []
    all_connections = [
        ('pyramidal', 'pyramidal'),
        ('pyramidal', 'interneuron'),
        ('interneuron', 'interneuron'),
        ('interneuron', 'pyramidal')
    ]
    
    connection_map = {
        'P-P': ('pyramidal', 'pyramidal'),
        'P-I': ('pyramidal', 'interneuron'),
        'I-I': ('interneuron', 'interneuron'),
        'I-P': ('interneuron', 'pyramidal')
    }
    
    if DEBUG_CONNECTION == 'ALL':
        connections = all_connections
        logging.info("[analyze_all_connections] 运行全部连接类型")
    elif isinstance(DEBUG_CONNECTION, list):
        connections = []
        for conn_abbrev in DEBUG_CONNECTION:
            if conn_abbrev.upper() in connection_map:
                connections.append(connection_map[conn_abbrev.upper()])
        if not connections:
            connections = all_connections
            logging.warning("[analyze_all_connections] 无有效连接类型，运行全部")
        else:
            logging.info(f"[analyze_all_connections] 仅运行指定连接类型: {DEBUG_CONNECTION}")
    elif isinstance(DEBUG_CONNECTION, str) and DEBUG_CONNECTION.upper() in connection_map:
        connections = [connection_map[DEBUG_CONNECTION.upper()]]
        logging.info(f"[analyze_all_connections] 仅运行单一连接类型: {DEBUG_CONNECTION}")
    else:
        connections = all_connections
        logging.warning(f"[analyze_all_connections] 无效DEBUG_CONNECTION设置，运行全部")

    # Use specific myelin layers instead of fuzzy conditions
    myelin_conditions = {
        'myelin_20': MyelinParameters(layers=18, integrity=1.0),  # Fully myelinated
        'myelin_0': MyelinParameters(layers=0, integrity=1.0)  # Fully demyelinated
    }

    for condition_name, myelin_params in myelin_conditions.items():
        for pre_type, post_type in connections:
            # Update myelin layers
            config.update_myelination(myelin_params.layers, pre_type=pre_type, post_type=post_type)
            try:
                # Run simulation, pass MyelinParameters object instead of string
                sim_data = simulate_connection(pre_type, post_type, config, myelin_params, repeat_index=0)

                # Save signals and images (only showing features of the first PSP)
                save_signals(
                    sim_data['t'],
                    sim_data['v_pre'],
                    sim_data['v_post'],
                    save_dir,
                    pre_type,
                    post_type,
                    sim_data  # Add sim_data parameter
                )

                plot_results(
                    sim_data['t'],
                    sim_data['v_pre'],
                    sim_data['v_post'],
                    pre_type,
                    post_type,
                    save_dir,
                    sim_data['pre_cell'],
                    sim_data['post_cell'],
                    condition_name,
                    sim_data['first_psp_metrics'],  # Only pass the first PSP metrics for display
                    sim_data.get('axon_vs_array', []),  # Use axon_vs_array instead of axon_vs
                    sim_data.get('axon_point_types', []),  # Pass record point types
                    pre_imem=sim_data.get('pre_imem', None),
                    post_imem=sim_data.get('post_imem', None),
                    post_aps=sim_data.get('post_aps', []),
                    soma_aps=sim_data.get('soma_aps', []),
                )

                # Record all metrics
                row = {
                    'pre_type': pre_type,
                    'post_type': post_type,
                    'condition': condition_name,
                    # First PSP metrics
                    'psp_type': sim_data['first_psp_metrics']['psp_type'],
                    'baseline': sim_data['first_psp_metrics']['baseline'],
                    'single_psp_amplitude': sim_data['first_psp_metrics']['amplitude'],
                    'rise_time': sim_data['first_psp_metrics']['rise_time'],
                    'decay_time': sim_data['first_psp_metrics']['decay_time'],
                    'duration': sim_data['first_psp_metrics']['duration'],
                    'half_width': sim_data['first_psp_metrics']['half_width'],
                    'max_dv_dt': sim_data['first_psp_metrics']['max_dv_dt'],
                    'phase_delay': sim_data['first_psp_metrics']['phase_delay'],
                    'oscillation_freq': sim_data['first_psp_metrics']['oscillation_freq'],
                    'integration_max_amplitude': sim_data.get('integration_metrics', {}).get('max_amplitude', 0.0),
                    'integration_time_to_peak': sim_data.get('integration_metrics', {}).get('time_to_peak', 0.0),
                    'temporal_summation': (sim_data.get('integration_metrics', {}).get('max_amplitude', 0.0) /
                                           sim_data['first_psp_metrics']['amplitude']
                                           if sim_data['first_psp_metrics']['amplitude'] != 0 else 0.0),
                    # AP count
                    'ap_count': sim_data['ap_count'],
                    # Conduction velocity
                    'conduction_velocity': (
                        sim_data['conduction_velocity']
                        if sim_data.get('conduction_velocity') is not None
                        else 0.0
                    )
                }
                results.append(row)

            except Exception as e:
                logging.error(f"Error in {pre_type}->{post_type} ({condition_name}): {str(e)}")

    # Save as CSV
    df = pd.DataFrame(results)
    required_columns = [
        'psp_type', 'baseline', 'single_psp_amplitude', 'rise_time', 'decay_time', 'duration',
        'half_width', 'max_dv_dt', 'phase_delay', 'oscillation_freq',
        'integration_max_amplitude', 'integration_time_to_peak', 'temporal_summation', 'ap_count',
        'conduction_velocity'
    ]
    for col in required_columns:
        if col not in df.columns:
            df[col] = np.nan if 'psp' in col or 'integration' in col or 'time' in col else 0
    logging.info(f"Analysis DataFrame columns: {list(df.columns)}")
    logging.info(f"Analysis DataFrame head:\n{df.head()}\n")
    csv_path = os.path.join(save_dir, 'analysis_summary.csv')
    df.to_csv(csv_path, index=False, na_rep='NaN')
    logging.info(f"Analysis results saved to: {csv_path}")

    # log_path = os.path.join(save_dir, 'results.log')
    # with open(log_path, 'w', encoding='utf-8') as f:
    #     f.write(f"Analysis DataFrame columns: {list(df.columns)}\n")
    #     f.write(f"Analysis DataFrame head:\n{df.head}\n\n")

    return df

def calculate_conduction_velocity(t, v_soma, axon_sections, stim_time, v_axon, pre_cell=None, recording_points=None, pre_type=None):
    """Calculate the conduction velocity along the axon for detailed neuron models

    Parameters:
        t: time array (ms)
        v_soma: somatic membrane potential array (mV)
        axon_sections: list of axon sections from detailed model
        stim_time: stimulation time (ms)
        v_axon: axon terminal membrane potential array (mV) or list of arrays
        pre_cell: presynaptic cell object (optional, for distance calculation)
        recording_points: list of (section_idx, point_type) tuples (optional, for matching v_axon to sections)
        pre_type: presynaptic neuron type ('pyramidal' or 'interneuron'), used to determine default internode length

    Returns:
        dict: detailed conduction velocity results
    """
    # Check input data validity
    if axon_sections is None or len(axon_sections) == 0:
        logging.warning("Cannot calculate conduction velocity: no axon sections")
        return None

    parsed_recording_points = [_parse_recording_point(p) for p in recording_points] if recording_points else []

    # Calculate total axon length for detailed model
    total_axon_length = 0.0

    # For detailed models, calculate path length using 3D coordinates
    for sec in axon_sections:
        sec.push()
        try:
            n3d = int(h.n3d())

            if n3d > 1:
                # Calculate 3D path length
                path_length = 0.0
                for i in range(1, n3d):
                    x1, y1, z1 = h.x3d(i - 1), h.y3d(i - 1), h.z3d(i - 1)
                    x2, y2, z2 = h.x3d(i), h.y3d(i), h.z3d(i)

                    # Calculate 3D distance between consecutive points
                    segment_length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2)
                    path_length += segment_length

                total_axon_length += path_length
            else:
                # Fallback to section length if no 3D data
                total_axon_length += sec.L
        finally:
            h.pop_section()

    # If still zero, use alternative calculation
    if total_axon_length <= 0:
        total_axon_length = sum(sec.L for sec in axon_sections)

    logging.info(f"Total axon path length: {total_axon_length:.2f} μm")

    # Use consistent AP detection logic
    soma_aps = detect_ap_events(t, v_soma, threshold=-40, neuron_type="conduction_velocity_calculation-pre_neuron")

    if not soma_aps:
        logging.warning("Cannot calculate conduction velocity: no soma AP detected")
        return None

    # Use first AP time as reference
    soma_ap_time = soma_aps[0]['time']

    # Calculate search window based on axon length and expected velocity range
    # Expected velocity range: 0.1-100 m/s = 100-100000 μm/ms
    min_velocity = 100.0  # μm/ms (0.1 m/s)
    max_velocity = 100000.0  # μm/ms (100 m/s)

    min_delay = total_axon_length / max_velocity  # Minimum expected delay
    max_delay = total_axon_length / min_velocity  # Maximum expected delay

    # Use a search window that covers the expected range
    search_window = min(max_delay * 1.5, 100.0)  # Cap at 100ms
    search_window = max(search_window, 5.0)  # Minimum 5ms

    # Ensure window doesn't exceed data range
    max_time = t[-1] if len(t) > 0 else 0
    available_time = max_time - soma_ap_time
    if search_window > available_time - 1:
        search_window = available_time - 1

    if search_window <= 0:
        logging.warning(f"Cannot set search window: soma AP at {soma_ap_time:.2f}ms too close to end")
        return {'velocity': 0.0, 'axon_length': total_axon_length, 'conduction_time': 0.0}

    logging.info(f"Using search window: {search_window:.2f} ms for axon length {total_axon_length:.1f} μm")

    # Determine default internode length based on neuron type and axon diameter
    
    actual_internode_length = None
    if parsed_recording_points:
        import re
        first_pos = None
        second_pos = None
        for section_idx, point_type, rel_pos, abs_pos in parsed_recording_points:
            if 'Node-1' in point_type or 'node-1' in point_type.lower():
                if abs_pos is not None:
                    first_pos = abs_pos
                else:
                    match = re.search(r'pos=([\d.]+)', point_type)
                    if match:
                        first_pos = float(match.group(1))
            elif 'Node-2' in point_type or 'node-2' in point_type.lower():
                if abs_pos is not None:
                    second_pos = abs_pos
                else:
                    match = re.search(r'pos=([\d.]+)', point_type)
                    if match:
                        second_pos = float(match.group(1))
        
        if first_pos is not None and second_pos is not None:
            actual_internode_length = abs(second_pos - first_pos)
            logging.info(f"从recording_points提取实际节点间距离: {actual_internode_length:.2f}μm (first_pos={first_pos:.1f}μm, second_pos={second_pos:.1f}μm)")
    
    if actual_internode_length is None or actual_internode_length <= 0:
        axon_diameter = 1.0  # Default diameter (μm)
        if pre_cell is not None and hasattr(pre_cell, 'morph_file'):
            try:
                morph_file = pre_cell.morph_file
                if axon_sections and len(axon_sections) > 0:
                    axon_diameter = axon_sections[0].diam
            except:
                pass
        
        # Determine coefficient based on neuron type
        internode_coefficient = 80.0  # Default for pyramidal neurons (was 100)
        if pre_type == 'interneuron':
            internode_coefficient = 30.0  # Interneuron: 30 * diameter
        elif pre_cell is not None and hasattr(pre_cell, 'morph_file'):
            # Try to infer from morphology file name
            morph_file = pre_cell.morph_file
            filename = os.path.basename(morph_file) if morph_file else ''
            if not filename.startswith('c'):  # Interneuron files don't start with 'c'
                internode_coefficient = 30.0
        
        # Calculate default internode length: coefficient * diameter
        default_internode_length = internode_coefficient * axon_diameter
        logging.info(f"使用计算的默认节点间距离: {internode_coefficient} * {axon_diameter:.2f}μm = {default_internode_length:.2f}μm (pre_type={pre_type})")
    else:
        default_internode_length = actual_internode_length
        logging.info(f"使用从recording_points提取的节点间距离: {default_internode_length:.2f}μm")

    if isinstance(v_axon, list) and len(v_axon) >= 2:
        
        all_section_distances = []
        for i, sec in enumerate(axon_sections):
            sec.push()
            try:
                if pre_cell is not None and hasattr(pre_cell, 'soma'):
                    h.distance(0, 0.5, sec=pre_cell.soma)
                    dist = h.distance(0.5, sec=sec)
                else:
                    dist = sum(sec.L for sec in axon_sections[:i+1])
                all_section_distances.append(dist)
            except Exception as e:
                dist = sum(sec.L for sec in axon_sections[:i+1])
                all_section_distances.append(dist)
                logging.debug(f"Could not calculate distance for section {i}, using estimated distance: {dist:.2f} μm")
            finally:
                h.pop_section()
        
        
        first_node_idx = None
        second_node_idx = None
        
        if parsed_recording_points:
            for v_idx, point_info in enumerate(parsed_recording_points):
                section_idx, point_type, rel_pos, abs_pos = point_info
                if 'Node-1' in point_type or 'node-1' in point_type.lower():
                    first_node_idx = v_idx
                elif 'Node-2' in point_type or 'node-2' in point_type.lower():
                    second_node_idx = v_idx
            
            if first_node_idx is None or second_node_idx is None:
                for v_idx, point_info in enumerate(parsed_recording_points):
                    section_idx, point_type, rel_pos, abs_pos = point_info
                    if section_idx == 1 and first_node_idx is None:
                        first_node_idx = v_idx
                    elif section_idx == 2 and second_node_idx is None:
                        second_node_idx = v_idx
                    elif (len(axon_sections) > 0 and section_idx == len(axon_sections) - 1) and second_node_idx is None:
                        second_node_idx = v_idx
        
        if first_node_idx is not None and second_node_idx is not None:
            v_first = v_axon[first_node_idx]
            v_second = v_axon[second_node_idx]
            
            first_section_idx = parsed_recording_points[first_node_idx][0] if parsed_recording_points else None
            second_section_idx = parsed_recording_points[second_node_idx][0] if parsed_recording_points else None
            
            first_aps = detect_ap_events(t, v_first, threshold=-40, neuron_type="第一个郎飞氏结")
            if first_aps and len(first_aps) > 0:
                ap_first = {'time': first_aps[0]['time'], 'peak': first_aps[0]['peak']}
                logging.info(f"第一个郎飞氏结检测到AP: 时间={ap_first['time']:.6f}ms, 峰值={ap_first['peak']:.2f}mV")
            else:
                ap_first = None
                logging.warning(f"第一个郎飞氏结未检测到AP")
            
            second_aps = detect_ap_events(t, v_second, threshold=-40, neuron_type="第二个郎飞氏结")
            if second_aps and len(second_aps) > 0:
                ap_second = {'time': second_aps[0]['time'], 'peak': second_aps[0]['peak']}
                logging.info(f"第二个郎飞氏结检测到AP: 时间={ap_second['time']:.6f}ms, 峰值={ap_second['peak']:.2f}mV")
            else:
                ap_second = None
                logging.warning(f"第二个郎飞氏结未检测到AP")
            
            if ap_first is not None and ap_second is not None:
                time_diff = ap_second['time'] - ap_first['time']
                
                if time_diff <= 0:
                    logging.warning(f"AP时间顺序异常: 第二个节点时间({ap_second['time']:.6f}ms) <= 第一个节点时间({ap_first['time']:.6f}ms)")
                    logging.warning("  这是时间逆序/同点误检，回退到后备方法")
                    ap_first = None
                    ap_second = None
                
                temp_segment_distance = default_internode_length if 'default_internode_length' in locals() else 30.0
                expected_min_time = temp_segment_distance / 5000.0
                expected_max_time = temp_segment_distance / 100.0
                
                if ap_first is not None and ap_second is not None and time_diff < expected_min_time:
                    logging.warning(f"传导时间异常短: {time_diff:.6f}ms < {expected_min_time:.6f}ms (速度>{temp_segment_distance/expected_min_time/1000:.1f} m/s)")
                    logging.warning(f"  第一个节点AP: {ap_first['time']:.6f}ms, 第二个节点AP: {ap_second['time']:.6f}ms")
                    logging.warning(f"  可能检测到了同一个AP或检测错误，跳过此次计算")
                    ap_first = None
                    ap_second = None
                elif ap_first is not None and ap_second is not None and time_diff > expected_max_time:
                    logging.warning(f"传导时间异常长: {time_diff:.6f}ms > {expected_max_time:.6f}ms (速度<{temp_segment_distance/expected_max_time/1000:.1f} m/s)")
                    logging.warning(f"  第一个节点AP: {ap_first['time']:.6f}ms, 第二个节点AP: {ap_second['time']:.6f}ms")
                    logging.warning(f"  可能检测到了不同的AP事件，跳过此次计算")
                    ap_first = None
                    ap_second = None
            
            if ap_first is not None and ap_second is not None:
                segment_distance = None
                first_pos = None
                second_pos = None
                if parsed_recording_points:
                    import re
                    for section_idx, point_type, rel_pos, abs_pos in parsed_recording_points:
                        if 'Node-1' in point_type or 'node-1' in point_type.lower():
                            if abs_pos is not None:
                                first_pos = abs_pos
                            else:
                                match = re.search(r'pos=([\d.]+)', point_type)
                                if match:
                                    first_pos = float(match.group(1))
                        elif 'Node-2' in point_type or 'node-2' in point_type.lower():
                            if abs_pos is not None:
                                second_pos = abs_pos
                            else:
                                match = re.search(r'pos=([\d.]+)', point_type)
                                if match:
                                    second_pos = float(match.group(1))
                    
                    if first_pos is not None and second_pos is not None:
                        segment_distance = abs(second_pos - first_pos)
                        logging.debug(f"从point_type提取位置: 第一个节点={first_pos:.2f}μm, 第二个节点={second_pos:.2f}μm, 距离={segment_distance:.2f}μm")
                
                if segment_distance is None or segment_distance <= 0:
                    if first_pos is not None and second_pos is not None:
                        segment_distance = abs(second_pos - first_pos)
                        logging.info(f"使用从point_type提取的位置差（重新计算）: {segment_distance:.2f}μm")
                    elif first_section_idx is not None and second_section_idx is not None:
                        if first_section_idx < len(all_section_distances) and second_section_idx < len(all_section_distances):
                            if first_section_idx == second_section_idx:
                                if segment_distance is None or segment_distance <= 0:
                                    segment_distance = default_internode_length
                                    logging.warning(f"两个郎飞氏结在同一个段内，且无法从point_type提取位置，使用默认节间距: {segment_distance:.2f}μm (pre_type={pre_type})")
                                else:
                                    logging.info(f"两个郎飞氏结在同一个段内，使用从point_type提取的位置差: {segment_distance:.2f}μm")
                            else:
                                if first_pos is not None and second_pos is not None:
                                    segment_distance = abs(second_pos - first_pos)
                                    logging.info(f"两个郎飞氏结不在同一个段内，使用从point_type提取的位置差: {segment_distance:.2f}μm")
                                else:
                                    segment_distance = default_internode_length
                                    logging.warning(f"两个郎飞氏结不在同一个段内，且无法从point_type提取位置，使用默认节间距: {segment_distance:.2f}μm (pre_type={pre_type})")
                            logging.debug(f"计算郎飞氏结间距离: 段{second_section_idx}({all_section_distances[second_section_idx]:.2f}μm) - 段{first_section_idx}({all_section_distances[first_section_idx]:.2f}μm), 使用距离={segment_distance:.2f}μm")
                        else:
                            if segment_distance is None or segment_distance <= 0:
                                segment_distance = default_internode_length
                                logging.debug(f"使用默认节间距估计: {segment_distance:.2f}μm (pre_type={pre_type})")
                    else:
                        if segment_distance is None or segment_distance <= 0:
                            segment_distance = default_internode_length
                            logging.warning(f"无法确定郎飞氏结间距离，使用默认节间距: {segment_distance:.2f}μm (pre_type={pre_type})")
                
                if segment_distance is None or segment_distance <= 0:
                    logging.error(f"无法计算有效的郎飞氏结间距离！first_section_idx={first_section_idx}, second_section_idx={second_section_idx}")
                    logging.error(f"  第一个节点位置: {first_pos if 'first_pos' in locals() else 'N/A'}")
                    logging.error(f"  第二个节点位置: {second_pos if 'second_pos' in locals() else 'N/A'}")
                    segment_distance = default_internode_length
                    logging.warning(f"使用默认节间距: {segment_distance:.2f}μm (pre_type={pre_type})")
                
                conduction_time = ap_second['time'] - ap_first['time']
                
                expected_min_time = segment_distance / 3000.0
                expected_max_time = segment_distance / 30.0
                
                logging.info(f"传导时间验证: segment_distance={segment_distance:.2f}μm, conduction_time={conduction_time:.6f}ms")
                logging.info(f"  预期范围: {expected_min_time:.6f}ms - {expected_max_time:.6f}ms (速度0.03-3.0 m/s)")
                logging.info(f"  第一个节点AP: 时间={ap_first['time']:.6f}ms, 峰值={ap_first.get('peak', 'N/A')}mV")
                logging.info(f"  第二个节点AP: 时间={ap_second['time']:.6f}ms, 峰值={ap_second.get('peak', 'N/A')}mV")
                
                if conduction_time <= 0:
                    logging.warning(f"传导时间为负或零 ({conduction_time:.6f}ms)，可能检测到了同一个AP")
                    logging.warning(f"  第一段AP时间: {ap_first['time']:.6f}ms, 第二段AP时间: {ap_second['time']:.6f}ms")
                    logging.warning(f"  这可能表示两个段检测到了同一个AP，或者AP传播顺序错误")
                elif conduction_time > expected_max_time:
                    logging.warning(f"传导时间异常长 ({conduction_time:.6f}ms > {expected_max_time:.6f}ms)，可能检测到了错误的AP")
                    logging.warning(f"  第一个节点AP时间: {ap_first['time']:.6f}ms, 峰值={ap_first.get('peak', 'N/A')}mV")
                    logging.warning(f"  第二个节点AP时间: {ap_second['time']:.6f}ms, 峰值={ap_second.get('peak', 'N/A')}mV")
                    logging.warning(f"  这可能表示第二个节点检测到了soma的AP反射，而不是真正的轴突AP")
                else:
                    logging.info(f"使用第一个和第二个郎飞氏结计算传导速度:")
                    logging.info(f"  第一个郎飞氏结 (段{first_section_idx}) AP时间: {ap_first['time']:.6f}ms, 峰值: {ap_first.get('peak', 'N/A')}mV")
                    logging.info(f"  第二个郎飞氏结 (段{second_section_idx}) AP时间: {ap_second['time']:.6f}ms, 峰值: {ap_second.get('peak', 'N/A')}mV")
                    if first_section_idx is not None and second_section_idx is not None:
                        if first_section_idx < len(all_section_distances) and second_section_idx < len(all_section_distances):
                            logging.info(f"  第一个郎飞氏结到soma距离: {all_section_distances[first_section_idx]:.2f}μm")
                            logging.info(f"  第二个郎飞氏结到soma距离: {all_section_distances[second_section_idx]:.2f}μm")
                        if first_section_idx < len(axon_sections) and second_section_idx < len(axon_sections):
                            logging.info(f"  第一个郎飞氏结所在段长度: {axon_sections[first_section_idx].L:.2f}μm")
                            logging.info(f"  第二个郎飞氏结所在段长度: {axon_sections[second_section_idx].L:.2f}μm")
                    logging.info(f"  郎飞氏结间距离: {segment_distance:.2f}μm, 传导时间: {conduction_time:.6f}ms")
                    logging.info(f"  DEBUG: first_pos={first_pos}, second_pos={second_pos}, first_section_idx={first_section_idx}, second_section_idx={second_section_idx}")
                    logging.info(f"  DEBUG: default_internode_length={default_internode_length:.2f}μm, pre_type={pre_type}")
                
                if conduction_time > 0.01:
                    velocity_ms = segment_distance / conduction_time  # μm/ms
                    velocity = velocity_ms / 1000.0  # Convert to m/s
                    
                    logging.info(f"  传导速度: {velocity:.6f} m/s ({velocity_ms:.2f} μm/ms)")
                    logging.info(f"  DEBUG计算详情: segment_distance={segment_distance:.2f}μm, conduction_time={conduction_time:.6f}ms, velocity_ms={velocity_ms:.2f}μm/ms")
                    
                    return {
                        'velocity': velocity,
                        'axon_length': total_axon_length,
                        'conduction_time': conduction_time,
                        'soma_ap_time': soma_ap_time,
                        'terminal_ap_time': ap_second['time'],
                        'conduction_distance': segment_distance,
                        'method': 'node-to-node',
                        'first_ap_time': ap_first['time'],
                        'second_ap_time': ap_second['time']
                    }
                else:
                    logging.warning(f"AIS之后第一和第二段之间的传导时间过短 ({conduction_time:.6f}ms)，可能检测错误")
                    logging.warning(f"  第一段AP时间: {ap_first['time']:.6f}ms, 第二段AP时间: {ap_second['time']:.6f}ms")
                    logging.warning(f"  这可能表示两个段检测到了同一个AP，或者AP传播太快")
        
        logging.info("AIS之后第一和第二段方法失败，回退到单点检测方法")
        
        axon_distances = []
        if parsed_recording_points and len(parsed_recording_points) == len(v_axon):
            for section_idx, point_type, rel_pos, abs_pos in parsed_recording_points:
                if section_idx < len(all_section_distances):
                    axon_distances.append(all_section_distances[section_idx])
                else:
                    axon_distances.append(all_section_distances[-1] if all_section_distances else 0.0)
        else:
            for i in range(len(v_axon)):
                if i < len(all_section_distances):
                    axon_distances.append(all_section_distances[i])
                else:
                    axon_distances.append(all_section_distances[-1] if all_section_distances else 0.0)
        
        sorted_indices = sorted(range(len(v_axon)), key=lambda i: axon_distances[i] if i < len(axon_distances) else 0.0, reverse=True)
        
        axon_ap = None
        used_axon_idx = None
        used_distance = None
        
        for idx in sorted_indices:
            if idx >= len(v_axon):
                continue
            test_v_axon = v_axon[idx]
            location_name = f"轴突记录点{idx}"
            
            test_ap = check_ap_propagation(t, test_v_axon, soma_ap_time,
                                          search_window=search_window, threshold=-30,
                                          location=location_name)
            
            if test_ap is None:
                test_ap = check_ap_propagation(t, test_v_axon, soma_ap_time,
                                             search_window=search_window, threshold=-20,
                                             location=f"{location_name}(宽松阈值)")
            
            if test_ap is not None:
                axon_ap = test_ap
                used_axon_idx = idx
                used_distance = axon_distances[idx] if idx < len(axon_distances) else None
                logging.info(f"在轴突记录点{idx}（距离soma约{used_distance:.1f}μm）检测到AP")
                break
        
        if axon_ap is None:
            logging.warning(f"No axon AP detected at any recording point within {search_window:.1f}ms window")
            return None
        
        is_terminal = False
        if parsed_recording_points and used_axon_idx is not None and used_axon_idx < len(parsed_recording_points):
            point_type = parsed_recording_points[used_axon_idx][1]
            if 'Terminal' in point_type or 'terminal' in point_type.lower():
                is_terminal = True
            if used_axon_idx < len(parsed_recording_points):
                section_idx = parsed_recording_points[used_axon_idx][0]
                if section_idx == len(axon_sections) - 1:
                    is_terminal = True
        
        if is_terminal or used_distance is None:
            conduction_distance = total_axon_length
            logging.info(f"回退方法：检测到轴突末端，使用总轴突长度作为传导距离: {conduction_distance:.2f}μm")
        else:
            conduction_distance = used_distance
            logging.info(f"回退方法：检测到中间节点，使用节点到soma距离作为传导距离: {conduction_distance:.2f}μm")
    else:
        terminal_v_axon = v_axon
        axon_ap = check_ap_propagation(t, terminal_v_axon, soma_ap_time,
                                      search_window=search_window, threshold=-30,
                                      location="轴突记录点")

        if axon_ap is None:
            axon_ap = check_ap_propagation(t, terminal_v_axon, soma_ap_time,
                                          search_window=search_window, threshold=-20,
                                          location="轴突记录点(宽松阈值)")

        if axon_ap is None:
            logging.warning(f"No axon AP detected within {search_window:.1f}ms window")
            return None
        
        conduction_distance = total_axon_length
        used_axon_idx = None

    # Calculate conduction time
    conduction_time = axon_ap['conduction_delay']

    # Check if conduction time is too short (unrealistic or detection error)
    # Minimum realistic conduction time: ~0.01ms for very short axons (<10μm) at high velocity
    # For normal axons, conduction time should be >0.1ms
    if conduction_time <= 0.01:  # Less than 10μs - likely detection error
        logging.warning(f"Conduction time unrealistically short ({conduction_time:.6f}ms), likely detection error")
        logging.warning(f"This may indicate AP detection failed or axon AP occurred too close to soma AP")
        return None

    # Calculate velocity in m/s using the actual conduction distance
    # velocity = distance(μm) / time(ms) / 1000 = m/s
    velocity_ms = conduction_distance / conduction_time  # μm/ms
    velocity = velocity_ms / 1000.0  # Convert to m/s
    
    logging.info(f"Conduction distance: {conduction_distance:.2f} μm (from soma to recording point {used_axon_idx if used_axon_idx is not None else 'single'})")

    # Validate velocity is within realistic range (0.1-100 m/s)
    if velocity > 100.0:
        logging.warning(f"Calculated velocity ({velocity:.2f} m/s) exceeds realistic maximum (100 m/s)")
        logging.warning(f"This may indicate measurement error. Axon length: {total_axon_length:.2f} μm, Conduction time: {conduction_time:.6f} ms")
    elif velocity < 0.1:
        logging.warning(f"Calculated velocity ({velocity:.2f} m/s) below realistic minimum (0.1 m/s)")

    logging.info(f"Soma AP: {soma_ap_time:.2f}ms, Terminal AP: {axon_ap['time']:.2f}ms")
    logging.info(f"Conduction time: {conduction_time:.6f}ms, Velocity: {velocity:.6f} m/s")
    logging.info(f"DEBUG: total_axon_length={total_axon_length:.6f} μm, conduction_distance={conduction_distance:.6f} μm, velocity_ms={velocity_ms:.6f} μm/ms, velocity={velocity:.6f} m/s")
    if 'used_axon_idx' in locals() and used_axon_idx is not None:
        logging.info(f"DEBUG回退方法: used_axon_idx={used_axon_idx}, used_distance={used_distance if 'used_distance' in locals() else 'N/A'}, is_terminal={is_terminal if 'is_terminal' in locals() else 'N/A'}")

    result_dict = {
        'velocity': velocity,  # m/s
        'axon_length': total_axon_length,  # μm
        'conduction_time': conduction_time,  # ms
        'soma_ap_time': soma_ap_time,
        'terminal_ap_time': axon_ap['time']
    }
    
    if abs(result_dict['velocity'] - result_dict['axon_length']) < 0.01:
        logging.error(f"ERROR: velocity ({result_dict['velocity']:.6f}) equals axon_length ({result_dict['axon_length']:.6f})!")
        logging.error("This indicates a bug - velocity should be in m/s, axon_length in μm")
        return None
    
    return result_dict


def plot_myelin_trend(df, save_dir, include_repeats=False):
    """Plot trend graphs of the relationship between myelin layers and PSP parameters, including error bands"""
    # Ensure save directory exists
    os.makedirs(save_dir, exist_ok=True)

    # Set figure style
    plt.style.use('default')
    connection_colors = {
        ('pyramidal', 'pyramidal'): NATURE_COLORS['blue'],
        ('pyramidal', 'interneuron'): NATURE_COLORS['orange'],
        ('interneuron', 'pyramidal'): NATURE_COLORS['purple'],
        ('interneuron', 'interneuron'): NATURE_COLORS['red']
    }

    metrics = {
        'single_psp_amplitude': {'title': 'PSP Amplitude', 'unit': 'mV'},
        'rise_time': {'title': 'Rise Time', 'unit': 'ms'},
        'decay_time': {'title': 'Decay Time', 'unit': 'ms'},
        'conduction_velocity': {'title': 'Conduction Velocity', 'unit': 'm/s'},
        'temporal_summation': {'title': 'Temporal Summation Ratio', 'unit': 'x'},
        'temporal_sum_amplitude': {'title': 'Temporal Summation Amplitude', 'unit': 'mV'},
        'ap_count': {'title': 'AP Count', 'unit': ''}
    }

    if 'psp_type' not in df.columns:
        logging.warning("psp_type列不存在，根据pre_type推断PSP类型")
        df['psp_type'] = df['pre_type'].apply(lambda x: 'EPSP' if x == 'pyramidal' else 'IPSP')

    # To avoid matplotlib/pandas treating metric columns as object dtype (e.g. None/'N/A'),
    # force numeric conversion for each metric column before plotting.
    df = df.copy()

    psp_types = ['EPSP', 'IPSP']

    for metric_name, metric_info in metrics.items():
        if metric_name not in df.columns:
            logging.warning(f"指标列 {metric_name} 不存在，跳过该指标")
            continue

        try:
            df[metric_name] = pd.to_numeric(df[metric_name], errors='coerce')
        except Exception as e:
            logging.warning(f"Could not coerce column {metric_name} to numeric: {e}")
            
        fig, ax = create_figure_with_style(figsize=(8, 6), name=f'{metric_name}_trend')

        for psp_type in psp_types:
            for (pre, post), color in connection_colors.items():
                mask = (df['pre_type'] == pre) & (df['post_type'] == post) & (df['psp_type'] == psp_type)
                data = df[mask]

                if len(data) > 0:
                    if include_repeats:
                        grouped = data.groupby('pre_myelin_layers')[metric_name]
                        mean = grouped.mean()
                        std = grouped.std()

                        ax.plot(mean.index, mean.values,
                                 color=color,
                                 label=f'{pre}->{post} ({psp_type})',
                                 linewidth=NATURE_STYLE['major_line']['linewidth'])

                        ax.fill_between(mean.index,
                                         mean.values - std.values,
                                         mean.values + std.values,
                                         color=color,
                                         alpha=0.2)

                        ax.scatter(data['pre_myelin_layers'], data[metric_name],
                                    color=color,
                                    alpha=0.3,
                                    s=20)
                    else:
                        grouped = data.groupby('pre_myelin_layers')[metric_name]
                        mean = grouped.mean()
                        
                        ax.scatter(data['pre_myelin_layers'], data[metric_name],
                                   color=color,
                                   alpha=0.8,
                                   s=30,
                                   zorder=1)
                        
                        ax.plot(mean.index, mean.values,
                                 '-o',
                                 color=color,
                                 label=f'{pre}->{post} ({psp_type})',
                                 linewidth=NATURE_STYLE['major_line']['linewidth'],
                                 markersize=6,
                                 zorder=2)

        ax.set_xlabel('Myelin Layers', **NATURE_STYLE['axis_label'])
        ax.set_ylabel(f'{metric_info["title"]} ({metric_info["unit"]})', **NATURE_STYLE['axis_label'])
        ax.grid(True, **NATURE_STYLE['grid_line'])
        ax.set_title(metric_info['title'], **NATURE_STYLE['subtitle'])
        ax.tick_params(labelsize=NATURE_STYLE['tick_label']['size'], width=NATURE_STYLE['axes_linewidth'])
        # Disable y-axis offset notation (e.g., "+1.332") so values are shown directly.
        try:
            ax.ticklabel_format(axis='y', style='plain', useOffset=False)
            ax.yaxis.get_offset_text().set_visible(False)
        except Exception:
            pass

        # Robust integer x-ticks: avoid float ticks like 1.900~2.100 when only one layer exists.
        x_unique = np.sort(pd.to_numeric(df.get('pre_myelin_layers', pd.Series([], dtype=float)), errors='coerce').dropna().unique())
        if len(x_unique) > 0:
            x_unique_int = [int(round(v)) for v in x_unique]
            if len(x_unique_int) == 1:
                xv = x_unique_int[0]
                ax.set_xlim(xv - 0.5, xv + 0.5)
                ax.set_xticks([xv])
                ax.set_xticklabels([str(xv)])
            else:
                ax.set_xticks(x_unique_int)
                ax.set_xticklabels([str(v) for v in x_unique_int])
        
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', **NATURE_STYLE['legend'])

        # Save figure
        fig.tight_layout()
        base_path = os.path.join(save_dir, f'{metric_name}_trend')
        save_figure(fig, base_path)
        plt.close(fig)

    if {'pre_type', 'post_type', 'pre_myelin_layers'}.issubset(df.columns):
        df_tmp = df.copy()
        if 'synaptic_transmission_success' in df_tmp.columns and df_tmp['synaptic_transmission_success'].notna().any():
            df_tmp['transmission_success'] = df_tmp['synaptic_transmission_success'].fillna(False).astype(bool)
        elif 'ap_propagation_success' in df_tmp.columns:
            df_tmp['transmission_success'] = df_tmp['ap_propagation_success'].fillna(False).astype(bool)
        else:
            df_tmp['transmission_success'] = pd.to_numeric(
                df_tmp.get('conduction_velocity', 0.0), errors='coerce'
            ).fillna(0.0) > 0.0

        amp_col = 'single_psp_amplitude' if 'single_psp_amplitude' in df_tmp.columns else 'amplitude'
        df_tmp[amp_col] = pd.to_numeric(df_tmp.get(amp_col, 0.0), errors='coerce').fillna(0.0)
        df_tmp['has_psp'] = np.abs(df_tmp[amp_col]) > 0.05
        df_tmp['propagation_state'] = np.where(
            df_tmp['transmission_success'],
            'full_success',
            np.where(df_tmp['has_psp'], 'partial_success_psp_only', 'fail_no_psp')
        )

        summary = (
            df_tmp.groupby(['pre_type', 'post_type', 'pre_myelin_layers', 'propagation_state'])
            .size()
            .reset_index(name='count')
        )
        if not summary.empty:
            total = summary.groupby(['pre_type', 'post_type', 'pre_myelin_layers'])['count'].transform('sum')
            summary['ratio'] = summary['count'] / total
            order = ['full_success', 'partial_success_psp_only', 'fail_no_psp']
            pivot = summary.pivot_table(
                index=['pre_type', 'post_type', 'pre_myelin_layers'],
                columns='propagation_state',
                values='ratio',
                fill_value=0.0
            ).reindex(columns=order, fill_value=0.0).reset_index()

            for pre, post in itertools.product(['pyramidal', 'interneuron'], repeat=2):
                sub = pivot[(pivot['pre_type'] == pre) & (pivot['post_type'] == post)].sort_values('pre_myelin_layers')
                if sub.empty:
                    continue
                fig, ax = create_figure_with_style(figsize=(8, 6), name=f'propagation_state_{pre}_{post}')
                x = sub['pre_myelin_layers'].values
                b1 = sub['full_success'].values
                b2 = sub['partial_success_psp_only'].values
                b3 = sub['fail_no_psp'].values
                labels_state = ['Full success', 'Partial success (PSP only)', 'Fail (no PSP)']
                colors_state = [NATURE_COLORS['green'], NATURE_COLORS['orange'], NATURE_COLORS['red']]

                if len(x) <= 1:
                    # Single-layer case: use stacked bar (clearer than stackplot with float x-range).
                    xv = int(round(float(x[0]))) if len(x) == 1 else 0
                    ax.bar([xv], [float(b1[0]) if len(b1) else 0.0], width=0.8, color=colors_state[0], alpha=0.8, label=labels_state[0])
                    ax.bar([xv], [float(b2[0]) if len(b2) else 0.0], width=0.8, bottom=[float(b1[0]) if len(b1) else 0.0], color=colors_state[1], alpha=0.8, label=labels_state[1])
                    ax.bar([xv], [float(b3[0]) if len(b3) else 0.0], width=0.8,
                           bottom=[(float(b1[0]) if len(b1) else 0.0) + (float(b2[0]) if len(b2) else 0.0)],
                           color=colors_state[2], alpha=0.8, label=labels_state[2])
                    ax.set_xlim(xv - 0.8, xv + 0.8)
                    ax.set_xticks([xv])
                    ax.set_xticklabels([str(xv)])
                    ax.text(0.02, 0.03, f"Single-layer view (layer={xv})", transform=ax.transAxes, **NATURE_STYLE['annotation'])
                else:
                    ax.stackplot(
                        x, b1, b2, b3,
                        labels=labels_state,
                        colors=colors_state,
                        alpha=0.75
                    )
                    x_int = [int(round(v)) for v in x]
                    ax.set_xticks(x_int)
                    ax.set_xticklabels([str(v) for v in x_int])
                ax.set_ylim(0, 1.0)
                ax.set_xlabel('Myelin Layers', **NATURE_STYLE['axis_label'])
                ax.set_ylabel('Proportion', **NATURE_STYLE['axis_label'])
                ax.set_title(f'Propagation State Ratio ({pre}->{post})', **NATURE_STYLE['subtitle'])
                ax.grid(True, **NATURE_STYLE['grid_line'])
                ax.legend(loc='upper right', **NATURE_STYLE['legend'])
                save_figure(fig, os.path.join(save_dir, f'propagation_state_ratio_{pre}_to_{post}'))
                plt.close(fig)

def simulate_myelin_gradient(config, myelin_range=None):
    logging.info("开始神经元类型特异性髓鞘梯度仿真...")

    all_connection_pairs = [
        ('pyramidal', 'pyramidal'),
        ('pyramidal', 'interneuron'),
        ('interneuron', 'pyramidal'),
        ('interneuron', 'interneuron')
    ]
    
    connection_map = {
        'P-P': ('pyramidal', 'pyramidal'),
        'P-I': ('pyramidal', 'interneuron'),
        'I-P': ('interneuron', 'pyramidal'),
        'I-I': ('interneuron', 'interneuron')
    }
    
    if DEBUG_CONNECTION == 'ALL':
        connection_pairs = all_connection_pairs
        logging.info("运行模式: 全部连接类型 (P-P, P-I, I-P, I-I)")
    elif isinstance(DEBUG_CONNECTION, list):
        connection_pairs = []
        for conn_abbrev in DEBUG_CONNECTION:
            if conn_abbrev.upper() in connection_map:
                connection_pairs.append(connection_map[conn_abbrev.upper()])
                logging.info(f"添加连接类型: {conn_abbrev.upper()}")
            else:
                logging.warning(f"未知连接类型: {conn_abbrev}，已跳过")
        if not connection_pairs:
            logging.error("没有有效的连接类型被选择，将运行全部连接类型")
            connection_pairs = all_connection_pairs
        logging.info(f"运行模式: 部分连接类型 {DEBUG_CONNECTION}")
    elif isinstance(DEBUG_CONNECTION, str) and DEBUG_CONNECTION.upper() in connection_map:
        connection_pairs = [connection_map[DEBUG_CONNECTION.upper()]]
        logging.info(f"运行模式: 单一连接类型 ({DEBUG_CONNECTION.upper()})")
    else:
        logging.warning(f"无效的DEBUG_CONNECTION设置: {DEBUG_CONNECTION}，将运行全部连接类型")
        connection_pairs = all_connection_pairs
        logging.info("运行模式: 全部连接类型（因设置无效而默认）")

    # Sweep setup: either legacy layer sweep or electrophysiology-priority index sweep.
    if USE_EPHYS_PRIORITY_MYELIN_INDEX:
        if MYELIN_INDEX_CUSTOM is None:
            auto_idx = build_myelin_index_series(
                idx_min=0.125,
                idx_max=1.0,
                num_points=MYELIN_INDEX_SAMPLING_POINTS,
                mode=MYELIN_INDEX_SAMPLING_MODE,
            )
            auto_idx_i = build_myelin_index_series(
                idx_min=0.0625,
                idx_max=1.0,
                num_points=MYELIN_INDEX_SAMPLING_POINTS,
                mode=MYELIN_INDEX_SAMPLING_MODE,
            )
            myelin_index_ranges = {
                'pyramidal': list(auto_idx),
                'interneuron': list(auto_idx_i),
            }
            logging.info(
                f"使用自动髓鞘index范围（电生理优先）: mode={MYELIN_INDEX_SAMPLING_MODE}, "
                f"n={MYELIN_INDEX_SAMPLING_POINTS}, pyr={auto_idx}, int={auto_idx_i}"
            )
        else:
            myelin_index_ranges = MYELIN_INDEX_CUSTOM
            logging.info(f"使用自定义髓鞘index范围（电生理优先）: {myelin_index_ranges}")
    else:
        if MYELIN_LAYERS_CUSTOM is None:
            myelin_ranges = {
                'pyramidal': list(range(2, 17, 2)),  # [2, 4, 6, 8, 10, 12, 14, 16]
                'interneuron': list(range(2, 9, 2))  # [2, 4, 6, 8]
            }
            logging.info("使用默认髓鞘层数范围")
        else:
            myelin_ranges = MYELIN_LAYERS_CUSTOM
            logging.info(f"使用自定义髓鞘层数范围: {myelin_ranges}")

    connection_abbrev = {
        'pyramidal_to_pyramidal': 'p_p',
        'pyramidal_to_interneuron': 'p_i',
        'interneuron_to_pyramidal': 'i_p',
        'interneuron_to_interneuron': 'i_i'
    }

    logging.info("=== 髓鞘指数调试信息 ===")
    if USE_EPHYS_PRIORITY_MYELIN_INDEX:
        for cell_type, idx_range in myelin_index_ranges.items():
            for idx in idx_range:
                layers = quandt_davis_myelin_index_to_layers(idx, cell_type)
                logging.info(f"  {cell_type} - myelin_index={float(idx):.6f}: structural_layers={layers}")
    else:
        for cell_type, layer_range in myelin_ranges.items():
            for layers in layer_range:
                myelin_index = MyelinParameters(layers=layers, thickness=None, integrity=1.0).calculate_static_myelin_index(cell_type)
                logging.info(f"  {cell_type} - 层数{layers}: myelin_index = {myelin_index:.6f}")
    logging.info("========================")

    save_dir = getattr(config, 'save_dir', 'results')
    os.makedirs(save_dir, exist_ok=True)

    myelin_gradient_dir = os.path.join(save_dir, 'myelin_wraps_gradient')
    os.makedirs(myelin_gradient_dir, exist_ok=True)

    num_repeat = GLOBAL_NUM_REPEATS

    final_summary_file = os.path.join(myelin_gradient_dir, 'neuron_specific_myelin_complete_summary.csv')
    final_summary_exists = False
    all_results = []

    for pre_type, post_type in connection_pairs:
        connection_name = f"{pre_type}_to_{post_type}"
        conn_abbrev = connection_abbrev[connection_name]

        # Build sweep items as (layers, myelin_index_override).
        if USE_EPHYS_PRIORITY_MYELIN_INDEX:
            myelin_sweep_items = []
            for idx in myelin_index_ranges[pre_type]:
                idx_f = float(idx)
                layers = quandt_davis_myelin_index_to_layers(idx_f, pre_type)
                myelin_sweep_items.append((layers, idx_f))
        else:
            myelin_sweep_items = [(int(layers), None) for layers in myelin_ranges[pre_type]]

        print(f"DEBUG: 开始处理连接类型: {connection_name}")
        logging.info(f"处理连接类型: {connection_name}")
        logging.info(f"前神经元({pre_type})扫描点: {myelin_sweep_items}")
        
        if pre_type == 'interneuron' and post_type == 'pyramidal':
            logging.info("*** 这是I-P连接（interneuron_to_pyramidal）***")
            logging.info(f"*** I-P连接将测试扫描点: {myelin_sweep_items} ***")
            debug_i_p = True
        else:
            debug_i_p = False
            
        if pre_type == 'interneuron' and post_type == 'interneuron':
            logging.info("*** 这是I-I连接 ***")
            logging.info(f"*** I-I连接将测试扫描点: {myelin_sweep_items} ***")
        
        for layers, myelin_index_override in myelin_sweep_items:
            if myelin_index_override is None:
                logging.info(f"  测试髓鞘层数: {layers}")
            else:
                logging.info(f"  测试髓鞘index: {myelin_index_override:.6f} (structural_layers={layers})")

            config.update_myelination(layers, pre_type=pre_type, post_type=post_type)
            logging.info(f"  已更新config中的髓鞘层数为: {layers}")

            layer_dir = os.path.join(myelin_gradient_dir, f"layer_{layers}_{conn_abbrev}")
            os.makedirs(layer_dir, exist_ok=True)

            layer_results = []

            repeat_indices = range(num_repeat) if SECTION_ONLY_REPEAT_INDICES is None else [
                i for i in SECTION_ONLY_REPEAT_INDICES if i < num_repeat
            ]
            for repeat_idx in repeat_indices:
                globals()['_ECS_REPEAT_INDEX'] = repeat_idx
                print(
                    f"DEBUG: 开始重复 {repeat_idx + 1}/{num_repeat} for {connection_name} "
                    f"(repeat_index={repeat_idx} → Section_1 Simulation_{repeat_idx + 1})"
                )
                logging.info(
                    f"    重复 {repeat_idx + 1}/{num_repeat} "
                    f"(ECS: Simulation_{repeat_idx + 1}_*_New)"
                )

                repeat_dir = os.path.join(layer_dir, f"repeat_{repeat_idx + 1}")
                os.makedirs(repeat_dir, exist_ok=True)
                print(f"DEBUG: 创建重复目录: {repeat_dir}")

                repeat_done_path = os.path.join(repeat_dir, "run_done.json")
                repeat_metrics_path = os.path.join(repeat_dir, "metrics.pkl")
                if ENABLE_TASK_RESUME and os.path.exists(repeat_done_path) and os.path.exists(repeat_metrics_path):
                    try:
                        with open(repeat_metrics_path, "rb") as f:
                            cached_metrics = pickle.load(f)
                        if isinstance(cached_metrics, dict) and cached_metrics:
                            layer_results.append(cached_metrics)
                            all_results.append(cached_metrics)
                            logging.info(f"    [RESUME] 检测到已完成重复 {repeat_idx + 1}，跳过仿真计算")
                            continue
                    except Exception as e:
                        logging.warning(f"    [RESUME] 读取缓存metrics失败，将重新运行该重复: {e}")

                try:
                    myelin_params = MyelinParameters(
                        layers=layers,
                        thickness=None,
                        integrity=1.0,
                        myelin_index_override=myelin_index_override
                    )

                    if debug_i_p:
                        logging.info(f"    [I-P DEBUG] 调用simulate_connection前 - 髓鞘层数: {layers}")
                        logging.info(f"    [I-P DEBUG] MyelinParameters对象 - layers: {myelin_params.layers}")
                        if hasattr(config, 'myelin_layers'):
                            logging.info(f"    [I-P DEBUG] config.myelin_layers: {config.myelin_layers}")
                    else:
                        logging.info(f"    调用simulate_connection前 - 髓鞘层数: {layers}")
                        logging.info(f"    MyelinParameters对象 - layers: {myelin_params.layers}")
                        if hasattr(config, 'myelin_layers'):
                            logging.info(f"    config.myelin_layers: {config.myelin_layers}")

                    print(f"    [DEBUG] 准备调用simulate_connection...")
                    _orig_save_dir = getattr(config, "save_dir", None)
                    config.save_dir = repeat_dir
                    result = simulate_connection(pre_type, post_type, config, myelin_params, repeat_idx)
                    if _orig_save_dir is not None:
                        config.save_dir = _orig_save_dir
                    print(f"    [DEBUG] simulate_connection完成，result类型: {type(result)}, result是否为None: {result is None}")

                    if result is None:
                        warn_msg = (
                            f"[simulate_connection] result is None; "
                            f"repeat={repeat_idx + 1}/{num_repeat}, layers={layers}, {pre_type}->{post_type}, "
                            f"repeat_dir={repeat_dir}"
                        )
                        if FAIL_FAST_ON_NONE_RESULT:
                            # Fail-fast: stop immediately for debugging.
                            raise RuntimeError(warn_msg)
                        if not SUPPRESS_NONE_RESULT_WARNING:
                            print(f"    [WARNING] {warn_msg}")
                            logging.warning(warn_msg)
                        continue
                    
                    print(f"    [DEBUG] result不为None，继续处理...")
                    
                    if result and 'varied_params' in result:
                        connection_name = f"{pre_type}_to_{post_type}"
                        log_parameter_variation(pre_type, post_type, layers, 
                                              result.get('original_params', {}), 
                                              result['varied_params'], 
                                              config.sim_time, repeat_dir, 
                                              repeat_idx, connection_name)

                    try:
                        metrics = extract_metrics(result)
                        
                        if metrics is None:
                            logging.error(f"    extract_metrics返回None，跳过此结果")
                            continue
                        
                        if isinstance(metrics, dict) and len(metrics) == 0:
                            logging.error(f"    extract_metrics返回空字典，跳过此结果")
                            continue
                        
                        try:
                            metrics.update({
                                'repeat': repeat_idx + 1,
                                'pre_myelin_layers': layers,
                                'post_myelin_layers': layers,
                                'connection_type': connection_name,
                                'pre_type': pre_type,
                                'post_type': post_type,
                                'conn_abbrev': conn_abbrev
                            })
                            try:
                                metrics = enrich_metrics_with_psp_params_audit(result, metrics)
                                save_repeat_parameter_audit_json(
                                    result, metrics, repeat_dir, layers, connection_name, repeat_idx
                                )
                            except Exception as _e_audit:
                                logging.warning(f"    参数审计 enrich/save 失败: {_e_audit}")
                        except Exception as e:
                            logging.error(f"    metrics.update失败: {str(e)}")
                            logging.error(f"    错误详情: {traceback.format_exc()}")
                            continue

                        # if 'single_psp_amplitude' in metrics:
                        #     if debug_i_p:
                        #     else:

                        layer_results.append(metrics)
                        all_results.append(metrics)

                        try:
                            with open(repeat_metrics_path, "wb") as f:
                                pickle.dump(metrics, f)
                            if isinstance(result, dict) and ('t' in result) and ('v_pre' in result) and ('v_post' in result):
                                try:
                                    np.savez(
                                        os.path.join(repeat_dir, "signals_minimal.npz"),
                                        t=np.asarray(result.get("t", [])),
                                        v_pre=np.asarray(result.get("v_pre", [])),
                                        v_post=np.asarray(result.get("v_post", [])),
                                    )
                                except Exception as _e_npz:
                                    logging.warning(f"    [RESUME] 保存最小信号NPZ失败: {_e_npz}")
                            with open(repeat_done_path, "w", encoding="utf-8") as f:
                                json.dump(
                                    {
                                        "status": "completed",
                                        "timestamp": datetime.now().isoformat(),
                                        "connection_type": connection_name,
                                        "pre_type": pre_type,
                                        "post_type": post_type,
                                        "myelin_layers": layers,
                                        "repeat": repeat_idx + 1,
                                    },
                                    f,
                                    ensure_ascii=False,
                                    indent=2,
                                )
                            # Revision: manifest of the repeat (code version, switches, seeds, the
                            # two cells as built, conduction along the chain, current bookkeeping).
                            try:
                                _rev_prop = result.get('axon_ap_propagation') or {}
                                _rev_vp = result.get('varied_params') or {}
                                _rev_psp = result.get('first_psp_metrics') or {}
                                _rev_manifest.write(
                                    os.path.join(repeat_dir, "rev_manifest.json"), _REPO_ROOT_FOR_REV,
                                    status="completed", section="Section_3",
                                    connection_type=connection_name, myelin_layers=int(layers),
                                    repeat=int(repeat_idx + 1),
                                    ecs_source=f"Section_1 Simulation_{repeat_idx + 1}_*_New",
                                    biological_noise=bool(ENABLE_BIOLOGICAL_NOISE),
                                    tstop_ms=float(getattr(config, "sim_time", SIM_TIME_MS)),
                                    n_samples=int(len(result.get('t', []))),
                                    seeds=result.get('rev_seeds'),
                                    variation={
                                        _k: float(_rev_vp[_k]) for _k in (
                                            'node_spacing_var', 'membrane_cap_var', 'axon_diam_var',
                                            'synapse_weight_var', 'tau1_variation_factor', 'tau2_variation_factor')
                                        if isinstance(_rev_vp.get(_k), (int, float))
                                    },
                                    cells=result.get('rev_cells'),
                                    synapse=result.get('rev_synapse'),
                                    post=result.get('rev_post'),
                                    conduction=result.get('rev_conduction'),
                                    segment_currents=result.get('rev_lfp'),
                                    netcon_source_mode=result.get('netcon_source_mode'),
                                    terminal_ap_peak_mV=_rev_prop.get('terminal_ap_peak'),
                                    netcon_release_threshold_mV=_rev_prop.get('netcon_release_threshold'),
                                    synaptic_transmission_success=_rev_prop.get('synaptic_transmission_success'),
                                    conduction_velocity_m_s=result.get('conduction_velocity'),
                                    conduction_velocity_method=result.get('conduction_velocity_method'),
                                    conduction_velocity_legacy_m_s=result.get('conduction_velocity_legacy'),
                                    conduction_velocity_legacy_method=result.get('conduction_velocity_legacy_method'),
                                    n_pre_soma_aps=int(len(result.get('soma_aps') or [])),
                                    n_post_aps=int(result.get('ap_count') or 0),
                                    psp={
                                        _k: (float(_rev_psp[_k]) if isinstance(_rev_psp.get(_k), (int, float)) else None)
                                        for _k in ('amplitude', 'baseline', 'peak', 'rise_time', 'decay_tau',
                                                   'half_width', 'latency', 'trigger_start')
                                    },
                                )
                            except Exception as _e_rev:
                                logging.warning(f"    [REV] rev_manifest.json not written: {_e_rev}")
                        except Exception as _e_cache:
                            logging.warning(f"    [RESUME] 写入metrics缓存/完成标记失败: {_e_cache}")
                    except Exception as e:
                        logging.error(f"    提取指标失败: {str(e)}")
                        logging.error(f"    错误详情: {traceback.format_exc()}")
                        continue

                    try:
                        # print(f"DEBUG: result keys: {list(result.keys) if isinstance(result, dict) else 'Not a dict'}")
                        # print(f"DEBUG: result has 't': {'t' in result if isinstance(result, dict) else False}")
                        # print(f"DEBUG: result has 'v_post': {'v_post' in result if isinstance(result, dict) else False}")

                        logging.info(f"    正在生成重复 {repeat_idx + 1} 的膜电位空间热图...")
                        success = plot_spatial_membrane_potential_heatmap(result, repeat_dir,
                                                              f"{pre_type}_{post_type}_M{layers}_repeat_{repeat_idx + 1}")

                        if success:
                            logging.info(f"    重复 {repeat_idx + 1} 膜电位空间热图已生成")
                        else:
                            logging.warning(f"    重复 {repeat_idx + 1} 膜电位空间热图生成失败")

                    except Exception as e:
                        logging.warning(f"    生成重复 {repeat_idx + 1} 膜电位空间热图失败: {str(e)}")

                    if (hasattr(config, 'save_signals') and config.save_signals and
                            result and 't' in result and 'v_pre' in result and 'v_post' in result):
                        try:
                            if len(result['t']) > 0 and len(result['v_pre']) > 0 and len(result['v_post']) > 0:
                                save_signals(result['t'], result['v_pre'], result['v_post'],
                                             repeat_dir, pre_type, post_type, result)
                                logging.info(f"    重复 {repeat_idx + 1} 信号数据已保存到: {repeat_dir}")
                            else:
                                logging.warning(f"    重复 {repeat_idx + 1} 信号数据为空，跳过保存")
                        except Exception as e:
                            logging.error(f"    重复 {repeat_idx + 1} 信号保存失败: {str(e)}")

                    if all(key in result for key in ['t', 'v_pre', 'v_post', 'pre_cell', 'post_cell']):
                        try:
                            plot_results(
                                result['t'], result['v_pre'], result['v_post'],
                                pre_type, post_type, repeat_dir,
                                result['pre_cell'], result['post_cell'],
                                f"layer_{layers}_repeat_{repeat_idx + 1}",
                                result.get('first_psp_metrics', {}),
                                result.get('axon_vs_array', None),
                                result.get('axon_point_types', []),
                                pre_imem=result.get('pre_imem', None),
                                post_imem=result.get('post_imem', None),
                                post_aps=result.get('post_aps', []),
                                soma_aps=result.get('soma_aps', []),
                            )
                            logging.info(f"    重复 {repeat_idx + 1} 可视化已保存")
                        except Exception as e:
                            logging.warning(f"    重复 {repeat_idx + 1} 可视化失败: {str(e)}")

                    try:
                        with open(os.path.join(repeat_dir, 'morphology_usage.log'), 'w', encoding='utf-8') as f:
                            f.write(f"重复 {repeat_idx + 1}:\n")
                            f.write(f"连接: {connection_name}\n")
                            f.write(f"髓鞘层数: {layers}\n")
                            f.write(f"前神经元形态: {result.get('pre_morph_file', 'N/A')}\n")
                            f.write(f"后神经元形态: {result.get('post_morph_file', 'N/A')}\n")
                            psp_amplitude = 'N/A'
                            if 'metrics' in locals() and isinstance(metrics, dict):
                                psp_amplitude = metrics.get('single_psp_amplitude', 'N/A')
                            elif result and 'first_psp_metrics' in result:
                                psp_amplitude = result['first_psp_metrics'].get('amplitude', 'N/A')
                            f.write(f"实际PSP幅度: {psp_amplitude} mV\n")
                    except Exception as e:
                        logging.warning(f"    记录形态学信息失败: {str(e)}")

                    logging.info(f"    重复 {repeat_idx + 1} 完成")

                except Exception as e:
                    logging.error(f"    重复 {repeat_idx + 1} 失败: {str(e)}")
                    import traceback as _tb
                    logging.error(f"    错误详情: {_tb.format_exc()}")
                    continue

            if layer_results:
                try:
                    layer_df = pd.DataFrame(layer_results)

                    layer_csv_path = os.path.join(layer_dir, f'{conn_abbrev}_layer_{layers}_summary.csv')
                    layer_df.to_csv(layer_csv_path, index=False, encoding='utf-8-sig', na_rep='NaN')
                    logging.info(f"  层数 {layers} 连接 {connection_name} 汇总已保存: {layer_csv_path}")

                    if 'single_psp_amplitude' in layer_df.columns:
                        avg_psp = layer_df['single_psp_amplitude'].mean()
                        std_psp = layer_df['single_psp_amplitude'].std()
                        logging.info(f"  层数 {layers} 平均PSP幅度: {avg_psp:.2f} ± {std_psp:.2f} mV")

                    try:
                        plot_myelin_trend(layer_df, layer_dir, include_repeats=True)
                        logging.info(f"  层数 {layers} 连接 {connection_name} 趋势图已生成")
                    except Exception as e:
                        logging.error(f"  生成层数 {layers} 连接 {connection_name} 趋势图失败: {str(e)}")

                    try:
                        excel_path = os.path.join(layer_dir, f'{conn_abbrev}_layer_{layers}_summary.xlsx')
                        create_summary_excel(layer_df, excel_path)
                        logging.info(f"  层数 {layers} 连接 {connection_name} Excel汇总已生成")
                    except Exception as e:
                        logging.warning(f"  生成Excel汇总失败: {str(e)}")

                except Exception as e:
                    logging.error(f"  保存层数 {layers} 连接 {connection_name} 结果失败: {str(e)}")
            else:
                logging.warning(f"  层数 {layers} 连接 {connection_name} 无成功结果")

    logging.info(f"准备生成最终汇总: all_results长度={len(all_results)}")
    if all_results:
        try:
            logging.info(f"开始创建最终汇总DataFrame，包含{len(all_results)}条记录")
            final_df = pd.DataFrame(all_results)
            logging.info(f"DataFrame创建成功，形状: {final_df.shape}, 列数: {len(final_df.columns)}")

            logging.info(f"准备保存CSV到: {final_summary_file}")
            final_df.to_csv(final_summary_file, index=False, encoding='utf-8-sig', na_rep='NaN')
            final_summary_exists = True
            logging.info(f"✅ 最终汇总文件已保存: {final_summary_file}")

            try:
                plot_psp_presence_by_layer(final_df, myelin_gradient_dir)
                plot_transmission_success_by_layer(final_df, myelin_gradient_dir)
                audit_xlsx = os.path.join(myelin_gradient_dir, "psp_parameter_boolean_audit.xlsx")
                key_cols = [
                    c
                    for c in final_df.columns
                    if c.startswith("vp_")
                    or c in (
                        "psp_present",
                        "psp_detect_threshold_mv",
                        "cv_measured_ok",
                        "single_psp_amplitude",
                        "conduction_velocity",
                        "connection_type",
                        "pre_myelin_layers",
                        "post_myelin_layers",
                        "repeat",
                        "pre_type",
                        "post_type",
                        "conn_abbrev",
                        "vf_json",
                    )
                ]
                key_cols = [c for c in key_cols if c in final_df.columns]
                if not key_cols and "psp_present" in final_df.columns:
                    key_cols = ["psp_present", "single_psp_amplitude", "pre_myelin_layers", "connection_type", "repeat"]
                    key_cols = [c for c in key_cols if c in final_df.columns]
                if key_cols:
                    try:
                        final_df[key_cols].to_excel(audit_xlsx, index=False, engine="openpyxl")
                        logging.info(f"✅ 参数-PSP 布尔审计表已保存: {audit_xlsx}")
                    except Exception:
                        audit_csv = os.path.join(myelin_gradient_dir, "psp_parameter_boolean_audit.csv")
                        final_df[key_cols].to_csv(audit_csv, index=False, encoding="utf-8-sig", na_rep="NaN")
                        logging.info(f"✅ 参数-PSP 布尔审计表已保存(CSV): {audit_csv}")
            except Exception as _e_audit2:
                logging.warning(f"PSP 参数审计导出失败: {_e_audit2}")

            logging.info("\n=== PSP幅度汇总 ===")
            if 'single_psp_amplitude' in final_df.columns:
                summary = final_df.groupby(['connection_type', 'pre_myelin_layers'])['single_psp_amplitude'].agg(['mean', 'std'])
                logging.info(summary)
            logging.info("==================\n")

            try:
                plot_myelin_trend(final_df, myelin_gradient_dir, include_repeats=False)
                logging.info("最终趋势分析图已生成")
            except Exception as e:
                logging.error(f"生成最终趋势图失败: {str(e)}")

            try:
                excel_path = os.path.join(myelin_gradient_dir, 'neuron_specific_myelin_complete_summary.xlsx')
                create_summary_excel(final_df, excel_path)
                logging.info(f"最终Excel汇总文件已保存: {excel_path}")
            except Exception as e:
                logging.error(f"创建最终Excel汇总失败: {str(e)}")

            try:
                logging.info("正在生成膜电位热图...")
                plot_membrane_potential_heatmap(all_results, myelin_gradient_dir)
                logging.info("膜电位热图已生成")
            except Exception as e:
                logging.warning(f"生成膜电位热图失败: {str(e)}")

            try:
                report_path = os.path.join(myelin_gradient_dir, 'final_analysis_report.log')
                create_final_report(all_results, report_path)
                logging.info(f"最终分析报告已生成: {report_path}")
            except Exception as e:
                logging.warning(f"生成最终报告失败: {str(e)}")

        except Exception as e:
            logging.error(f"生成最终分析失败: {str(e)}")
            import traceback
            logging.error(f"异常详情: {traceback.format_exc()}")
            if all_results:
                try:
                    final_df = pd.DataFrame(all_results)
                    final_df.to_csv(final_summary_file, index=False, encoding='utf-8-sig', na_rep='NaN')
                    logging.info(f"✅ 异常后仍成功保存基本汇总文件: {final_summary_file}")
                except Exception as e2:
                    logging.error(f"保存基本汇总也失败: {str(e2)}")
    else:
        logging.warning(f"无任何成功的仿真结果，all_results长度: {len(all_results)}")

    logging.info("神经元特异性髓鞘梯度仿真完成")
    logging.info(f"总共处理了 {len(all_results)} 个成功的仿真")

    return final_summary_file if final_summary_exists else None


def create_summary_excel(df, save_path):
    """Create summary Excel file with data analysis and visualization

    Args:
        df (DataFrame): DataFrame containing all results
        save_path (str): Save path
    """
    try:
        with pd.ExcelWriter(save_path) as writer:
            # Check if DataFrame is empty
            if df.empty:
                # Create an empty sheet to avoid error
                empty_df = pd.DataFrame({'No Data': ['All simulations failed']})
                empty_df.to_excel(writer, sheet_name='No_Data', index=False)
                logging.warning("No valid simulation data, created an empty sheet")
                return

            # Write raw data
            df.to_excel(writer, sheet_name='Raw_Data', index=False)

            # Check which myelin parameter column is used
            if 'myelin_layers' in df.columns:
                myelin_param = 'myelin_layers'
                myelin_values = sorted(df['myelin_layers'].unique())
            elif 'thickness' in df.columns:
                myelin_param = 'thickness'
                myelin_values = sorted(df['thickness'].unique())
            elif 'integrity' in df.columns:
                myelin_param = 'integrity'
                myelin_values = sorted(df['integrity'].unique())
            else:
                logging.error("DataFrame is missing myelin parameter column (myelin_layers/thickness/integrity)")
                # Create an empty sheet to avoid error
                empty_df = pd.DataFrame({'Error': ['Missing myelin parameter column']})
                empty_df.to_excel(writer, sheet_name='Error', index=False)
                return

            # Create separate analysis sheets for each connection type
            for pre_type in ['pyramidal', 'interneuron']:
                for post_type in ['pyramidal', 'interneuron']:
                    sheet_name = f'{pre_type}_to_{post_type}'[:31]  # Excel limits sheet name to 31 characters

                    # Filter data for specific connection type
                    conn_data = df[
                        (df['pre_type'] == pre_type) &
                        (df['post_type'] == post_type)
                        ]

                    if not conn_data.empty:
                        # Calculate mean and standard deviation for each myelin parameter value
                        summary_data = []
                        for value in myelin_values:
                            layer_data = conn_data[conn_data[myelin_param] == value]
                            if not layer_data.empty:
                                row = {myelin_param: value}

                                # Calculate statistics for numeric columns
                                numeric_cols = layer_data.select_dtypes(include=[np.number]).columns
                                for col in numeric_cols:
                                    if col != myelin_param:
                                        row[f'{col}_mean'] = layer_data[col].mean()
                                        row[f'{col}_std'] = layer_data[col].std()

                                summary_data.append(row)

                        # Create summary DataFrame and write to Excel
                        if summary_data:
                            summary_df = pd.DataFrame(summary_data)
                            summary_df.to_excel(writer, sheet_name=sheet_name, index=False)

    except Exception as e:
        logging.error(f"Error creating Excel file: {str(e)}")
        logging.error(f"Stack trace: {traceback.format_exc()}")


def _flatten_varied_params_columns(varied_params, prefix="vp_"):
    out = {}
    if not isinstance(varied_params, dict):
        return out
    skip = {"_variation_info"}
    for k, v in varied_params.items():
        if k in skip:
            continue
        col = f"{prefix}{k}"
        if isinstance(v, dict):
            for sk, sv in v.items():
                sub = f"{col}_{sk}"
                if isinstance(sv, (int, float, bool, str)) or sv is None:
                    out[sub] = sv
                elif hasattr(sv, "item"):
                    try:
                        out[sub] = float(sv.item())
                    except Exception:
                        pass
        elif isinstance(v, (int, float, bool, str)) or v is None:
            out[col] = v
        elif hasattr(v, "item"):
            try:
                out[col] = float(v.item())
            except Exception:
                pass
    vi = varied_params.get("_variation_info")
    if isinstance(vi, dict):
        vf = vi.get("variation_factors")
        if isinstance(vf, dict) and vf:
            try:
                out["vf_json"] = json.dumps(vf, ensure_ascii=False)
            except Exception:
                pass
    return out


def enrich_metrics_with_psp_params_audit(result, metrics):
    amp = metrics.get("single_psp_amplitude")
    try:
        if amp is None or (isinstance(amp, float) and math.isnan(amp)):
            psp_present = False
        else:
            psp_present = float(amp) > float(PSP_DETECT_AMPLITUDE_MV)
    except Exception:
        psp_present = False
    metrics["psp_present"] = bool(psp_present)
    metrics["psp_detect_threshold_mv"] = float(PSP_DETECT_AMPLITUDE_MV)

    cv = metrics.get("conduction_velocity", np.nan)
    try:
        metrics["cv_measured_ok"] = bool(
            cv is not None and isinstance(cv, (int, float)) and np.isfinite(float(cv)) and float(cv) > 0.0
        )
    except Exception:
        metrics["cv_measured_ok"] = False

    vp = result.get("varied_params") if isinstance(result, dict) else None
    for k, v in _flatten_varied_params_columns(vp).items():
        metrics[k] = v
    return metrics


def _varied_params_to_json_safe(varied_params):
    if not isinstance(varied_params, dict):
        return None
    safe = {}
    for k, v in varied_params.items():
        if k == "_variation_info" and isinstance(v, dict):
            vi = {
                "timestamp": v.get("timestamp"),
                "variation_factors": v.get("variation_factors"),
            }
            op = v.get("original_params")
            if isinstance(op, dict):
                vi["original_params"] = {}
                for ok, ov in op.items():
                    try:
                        json.dumps(ov, default=str)
                        vi["original_params"][ok] = ov
                    except Exception:
                        vi["original_params"][ok] = str(ov)[:300]
            safe[k] = vi
        else:
            try:
                json.dumps(v, default=str)
                safe[k] = v
            except Exception:
                safe[k] = str(v)[:300]
    return safe


def save_repeat_parameter_audit_json(result, metrics, repeat_dir, layers, connection_name, repeat_idx):
    if not SAVE_PER_REPEAT_PARAMETER_AUDIT_JSON:
        return
    try:
        payload = {
            "timestamp": datetime.now().isoformat(),
            "myelin_layers": int(layers) if layers is not None else None,
            "connection_type": connection_name,
            "repeat": int(repeat_idx) + 1,
            "psp_present": metrics.get("psp_present"),
            "psp_detect_threshold_mv": float(PSP_DETECT_AMPLITUDE_MV),
            "single_psp_amplitude": metrics.get("single_psp_amplitude"),
            "conduction_velocity": metrics.get("conduction_velocity"),
            "cv_measured_ok": metrics.get("cv_measured_ok"),
            "pre_type": metrics.get("pre_type"),
            "post_type": metrics.get("post_type"),
        }
        vp = result.get("varied_params") if isinstance(result, dict) else None
        payload["varied_params"] = _varied_params_to_json_safe(vp) if vp else None
        audit_path = os.path.join(repeat_dir, "parameter_audit.json")
        with open(audit_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
        logging.info(f"    parameter_audit.json 已写入: {audit_path}")
    except Exception as e:
        logging.warning(f"    写入 parameter_audit.json 失败: {e}")


def plot_psp_presence_by_layer(df, out_dir):
    if df is None or df.empty or "psp_present" not in df.columns:
        return
    layer_col = "pre_myelin_layers" if "pre_myelin_layers" in df.columns else (
        "myelin_layers" if "myelin_layers" in df.columns else None
    )
    if not layer_col or "connection_type" not in df.columns:
        return
    try:
        g = (
            df.groupby(["connection_type", layer_col], dropna=False)["psp_present"]
            .agg(["mean", "count"])
            .reset_index()
        )
        g.rename(columns={"mean": "psp_success_rate", "count": "n_runs"}, inplace=True)
        g.to_csv(os.path.join(out_dir, "psp_presence_summary_by_layer.csv"), index=False, encoding="utf-8-sig")

        fig, ax = plt.subplots(figsize=(8, 4.5))
        for conn, sub in g.groupby("connection_type"):
            sub = sub.sort_values(layer_col)
            ax.plot(
                sub[layer_col].astype(float),
                sub["psp_success_rate"].astype(float),
                marker="o",
                label=str(conn),
            )
        ax.set_xlabel("Myelin layers (pre)")
        ax.set_ylabel("PSP present rate")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        outp = os.path.join(out_dir, "psp_presence_rate_by_layer.png")
        fig.savefig(outp, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logging.info(f"PSP 检出率汇总图已保存: {outp}")
    except Exception as e:
        logging.warning(f"plot_psp_presence_by_layer 失败: {e}")


def plot_transmission_success_by_layer(df, out_dir):
    if df is None or df.empty:
        return
    layer_col = "pre_myelin_layers" if "pre_myelin_layers" in df.columns else (
        "myelin_layers" if "myelin_layers" in df.columns else None
    )
    if not layer_col or "connection_type" not in df.columns:
        return
    try:
        d = df.copy()
        if "synaptic_transmission_success" in d.columns and d["synaptic_transmission_success"].notna().any():
            d["transmission_success"] = d["synaptic_transmission_success"].fillna(False).astype(bool)
        elif "ap_propagation_success" in d.columns:
            d["transmission_success"] = d["ap_propagation_success"].fillna(False).astype(bool)
        else:
            cv_col = "conduction_velocity" if "conduction_velocity" in d.columns else None
            if cv_col is None:
                return
            d[cv_col] = pd.to_numeric(d[cv_col], errors="coerce").fillna(0.0)
            d["transmission_success"] = d[cv_col] > 0.0

        g = (
            d.groupby(["connection_type", layer_col], dropna=False)["transmission_success"]
            .agg(["mean", "count", "sum"])
            .reset_index()
        )
        g.rename(columns={"mean": "transmission_success_rate", "count": "n_runs", "sum": "n_success"}, inplace=True)
        csv_path = os.path.join(out_dir, "transmission_success_summary_by_layer.csv")
        g.to_csv(csv_path, index=False, encoding="utf-8-sig")

        fig, ax = plt.subplots(figsize=(8, 4.5))
        for conn, sub in g.groupby("connection_type"):
            sub = sub.sort_values(layer_col)
            ax.plot(
                sub[layer_col].astype(float),
                sub["transmission_success_rate"].astype(float),
                marker="o",
                label=str(conn),
            )
        ax.set_xlabel("Myelin layers (pre)")
        ax.set_ylabel("Transmission success rate")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        outp = os.path.join(out_dir, "transmission_success_rate_by_layer.png")
        fig.savefig(outp, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logging.info(f"传递成功率汇总已保存: {csv_path}, {outp}")
    except Exception as e:
        logging.warning(f"plot_transmission_success_by_layer 失败: {e}")


def extract_metrics(result):
    try:
        metrics = {}

        def safe_get(dictionary, key, default=None):
            if dictionary is None:
                return default
            value = dictionary.get(key, default)
            if hasattr(value, 'item'):
                try:
                    value = value.item()
                except (ValueError, AttributeError):
                    pass
            if isinstance(value, (float, int)) and math.isnan(value):
                return None
            return value

        metrics['pre_type'] = safe_get(result, 'pre_type')
        metrics['post_type'] = safe_get(result, 'post_type')
        metrics['pre_morph_file'] = safe_get(result, 'pre_morph_file')
        metrics['post_morph_file'] = safe_get(result, 'post_morph_file')

        metrics['repeat_index'] = safe_get(result, 'repeat_index')
        metrics['myelin_layers'] = safe_get(result, 'myelin_layers')
        metrics['myelin_thickness'] = safe_get(result, 'myelin_thickness')
        metrics['integrity'] = safe_get(result, 'integrity')

        metrics['g_ratio'] = safe_get(result, 'g_ratio')
        metrics['total_diameter'] = safe_get(result, 'total_diameter')
        metrics['cross_section_area'] = safe_get(result, 'cross_section_area')
        metrics['surface_area_ratio'] = safe_get(result, 'surface_area_ratio')

        cv = safe_get(result, 'conduction_velocity')
        logging.debug(f"DEBUG extract_metrics: result['conduction_velocity'] = {cv}, type = {type(cv)}")
        if isinstance(cv, (list, tuple)):
            cv = cv[0] if len(cv) > 0 else None
        if cv is None or (isinstance(cv, (int, float)) and (np.isnan(cv) or cv <= 0.0)):
            metrics['conduction_velocity'] = 0.0
            logging.debug("DEBUG extract_metrics: cv missing or invalid, set to 0.0")
        else:
            metrics['conduction_velocity'] = cv
            logging.debug(f"DEBUG extract_metrics: cv is valid ({cv}), set metrics['conduction_velocity'] = {cv}")

        psp_metrics = safe_get(result, 'first_psp_metrics', {})

        core_psp_metrics = ['amplitude', 'rise_time', 'decay_time', 'duration', 'half_width',
                            'max_dv_dt', 'baseline', 'peak_time', 'start_time', 'end_time',
                            'psp_type', 'phase_delay']

        advanced_psp_metrics = ['total_energy', 'relative_energy', 'dominant_frequency',
                                'spectral_entropy', 'skewness', 'kurtosis', 'symmetry_index',
                                'area_under_curve', 'time_to_peak', 'recovery_rate',
                                'initial_slope', 'complexity_index', 'variability_index',
                                'oscillation_freq']

        for key in psp_metrics:
            value = safe_get(psp_metrics, key)

            if key in core_psp_metrics:
                if value is None or (isinstance(value, (int, float)) and math.isnan(value)):
                    value = None
                
                if key == 'amplitude':
                    metrics['single_psp_amplitude'] = value
                elif key == 'rise_time':
                    metrics['rise_time'] = value
                elif key == 'decay_time':
                    metrics['decay_time'] = value
                elif key == 'duration':
                    metrics['duration'] = value
                elif key == 'half_width':
                    metrics['half_width'] = value
                elif key == 'max_dv_dt':
                    metrics['max_dv_dt'] = value
                elif key == 'baseline':
                    metrics['baseline'] = value
                elif key == 'peak_time':
                    metrics['peak_time'] = value
                elif key == 'start_time':
                    metrics['start_time'] = value
                elif key == 'end_time':
                    metrics['end_time'] = value
                elif key == 'psp_type':
                    metrics['psp_type'] = value
                elif key == 'phase_delay':
                    metrics['phase_delay'] = value
                else:
                    metrics[f'psp_{key}'] = value

            elif key in advanced_psp_metrics:
                if value == 0 or value is None or (isinstance(value, (int, float)) and math.isnan(value)):
                    metrics[f'psp_{key}'] = np.nan
                else:
                    metrics[f'psp_{key}'] = value

            elif key.startswith('temporal_sum_'):
                if value is None or (isinstance(value, (int, float)) and math.isnan(value)):
                    metrics[key] = np.nan
                else:
                    metrics[key] = value

            else:
                metrics[f'psp_{key}'] = value

        soma_aps = safe_get(result, 'soma_aps', [])
        post_aps = safe_get(result, 'post_aps', [])
        metrics['pre_soma_ap_count'] = len(soma_aps)
        metrics['post_soma_ap_count'] = len(post_aps)
        
        metrics['ap_count'] = len(post_aps)
        
        single_amplitude = safe_get(psp_metrics, 'amplitude', 0.0)
        ts_amp = safe_get(psp_metrics, 'temporal_sum_amplitude', np.nan)
        integration_metrics = safe_get(result, 'integration_metrics', {})
        if (isinstance(ts_amp, (int, float)) and not np.isnan(ts_amp) and single_amplitude != 0):
            metrics['temporal_summation'] = ts_amp / single_amplitude
        elif integration_metrics and 'max_amplitude' in integration_metrics and single_amplitude != 0:
            max_amplitude = safe_get(integration_metrics, 'max_amplitude', 0.0)
            metrics['temporal_summation'] = max_amplitude / single_amplitude
        else:
            metrics['temporal_summation'] = 0.0

        if soma_aps and len(soma_aps) > 0:
            for i, ap in enumerate(soma_aps[:3]):
                prefix = f'pre_ap_{i + 1}'
                metrics[f'{prefix}_time'] = safe_get(ap, 'time')
                metrics[f'{prefix}_peak'] = safe_get(ap, 'peak')
                metrics[f'{prefix}_width'] = safe_get(ap, 'width')
                metrics[f'{prefix}_rise_rate'] = safe_get(ap, 'max_rise_rate')
                metrics[f'{prefix}_fall_rate'] = safe_get(ap, 'max_fall_rate')

        if post_aps and len(post_aps) > 0:
            for i, ap in enumerate(post_aps[:3]):
                prefix = f'post_ap_{i + 1}'
                metrics[f'{prefix}_time'] = safe_get(ap, 'time')
                metrics[f'{prefix}_peak'] = safe_get(ap, 'peak')
                metrics[f'{prefix}_width'] = safe_get(ap, 'width')
                metrics[f'{prefix}_rise_rate'] = safe_get(ap, 'max_rise_rate')
                metrics[f'{prefix}_fall_rate'] = safe_get(ap, 'max_fall_rate')

        axon_vs = safe_get(result, 'axon_vs_array')
        if axon_vs is not None:
            metrics['has_axon_recordings'] = True
            if isinstance(axon_vs, list):
                metrics['axon_recording_points'] = len(axon_vs)
        else:
            metrics['has_axon_recordings'] = False
            metrics['axon_recording_points'] = 0

        synapse = safe_get(result, 'synapse')
        if synapse is not None:
            metrics['has_synapse'] = True
            if isinstance(synapse, str):
                syn_type = synapse.split('[')[0] if '[' in synapse else synapse
                metrics['synapse_type'] = syn_type
            else:
                metrics['synapse_type'] = type(synapse).__name__ if hasattr(synapse, '__class__') else 'Unknown'
        else:
            metrics['has_synapse'] = False
            metrics['synapse_type'] = None

        axon_ap_prop = safe_get(result, 'axon_ap_propagation', {})
        metrics['ap_propagation_success'] = safe_get(axon_ap_prop, 'propagation_success')
        metrics['ap_failure_point'] = safe_get(axon_ap_prop, 'failure_point')
        metrics['ap_safety_factor'] = safe_get(axon_ap_prop, 'safety_factor')
        metrics['terminal_ap_peak'] = safe_get(axon_ap_prop, 'terminal_ap_peak')
        metrics['synaptic_transmission_success'] = safe_get(axon_ap_prop, 'synaptic_transmission_success')
        metrics['netcon_release_threshold'] = safe_get(axon_ap_prop, 'netcon_release_threshold')

        # Calculate average conduction velocity
        cv_list = safe_get(axon_ap_prop, 'conduction_velocities', [])
        logging.debug(f"DEBUG extract_metrics: axon_ap_prop['conduction_velocities'] = {cv_list}")
        if cv_list and len(cv_list) > 0:
            valid_cv_list = [v for v in cv_list if v is not None and isinstance(v, (int, float)) and not np.isnan(v) and v > 0.0]
            if valid_cv_list:
                metrics['mean_conduction_velocity'] = np.mean(valid_cv_list)
                metrics['min_conduction_velocity'] = np.min(valid_cv_list)
                metrics['max_conduction_velocity'] = np.max(valid_cv_list)
                logging.debug(f"DEBUG extract_metrics: calculated mean/min/max from cv_list: {metrics['mean_conduction_velocity']:.6f}/{metrics['min_conduction_velocity']:.6f}/{metrics['max_conduction_velocity']:.6f}")
                single_cv = metrics.get('conduction_velocity')
                if single_cv is not None and not np.isnan(single_cv):
                    if abs(single_cv - metrics['mean_conduction_velocity']) > 0.01:
                        logging.warning(f"WARNING: conduction_velocity ({single_cv:.6f}) != mean_conduction_velocity ({metrics['mean_conduction_velocity']:.6f})!")
                        logging.warning("  This may indicate a mismatch between single value and list-based calculation")
            else:
                metrics['mean_conduction_velocity'] = np.nan
                metrics['min_conduction_velocity'] = np.nan
                metrics['max_conduction_velocity'] = np.nan
        else:
            metrics['mean_conduction_velocity'] = np.nan
            metrics['min_conduction_velocity'] = np.nan
            metrics['max_conduction_velocity'] = np.nan

        return metrics
    except Exception as e:
        logging.error(f"extract_metrics函数内部出错: {str(e)}")
        logging.error(f"错误详情: {traceback.format_exc()}")
        return {
            'pre_type': None,
            'post_type': None,
            'conduction_velocity': np.nan,
            'single_psp_amplitude': np.nan,
            'error': str(e)
        }


def create_final_report(all_results, save_path):

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)

    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, "Myelin Simulation Results Report", ln=True, align='C')
    pdf.ln(10)

    pdf.set_font("Arial", size=12)
    pdf.multi_cell(0, 10, "This report summarizes the results of neuron simulations with different myelin parameters.")
    pdf.ln(5)

    if isinstance(all_results, list):
        combined_df = pd.DataFrame(all_results)
        if combined_df.empty:
            pdf.set_font("Arial", size=10)
            pdf.multi_cell(0, 10, "No valid metric data available.")
            pdf.output(save_path)
            return

        amp_col = 'single_psp_amplitude' if 'single_psp_amplitude' in combined_df.columns else ('amplitude' if 'amplitude' in combined_df.columns else None)
        rise_col = 'rise_time' if 'rise_time' in combined_df.columns else None
        decay_col = 'decay_time' if 'decay_time' in combined_df.columns else None
        dur_col = 'duration' if 'duration' in combined_df.columns else None
        layer_col = None
        for cand in ['myelin_layers', 'pre_myelin_layers', 'post_myelin_layers']:
            if cand in combined_df.columns:
                layer_col = cand
                break

        pdf.set_font("Arial", 'B', 14)
        pdf.cell(200, 10, "Summary (metrics list)", ln=True)
        pdf.set_font("Arial", size=10)

        if 'pre_type' in combined_df.columns and 'post_type' in combined_df.columns and layer_col is not None:
            for pre_type, post_type in itertools.product(['pyramidal', 'interneuron'], repeat=2):
                subset = combined_df[(combined_df['pre_type'] == pre_type) & (combined_df['post_type'] == post_type)]
                if subset.empty:
                    continue
                pdf.set_font("Arial", 'I', 12)
                pdf.cell(200, 10, f"{pre_type} -> {post_type}", ln=True)
                pdf.set_font("Arial", size=10)
                for layer_val, layer_subset in subset.groupby(layer_col):
                    amp_mean = float(layer_subset[amp_col].mean(skipna=True)) if amp_col else float('nan')
                    rise_mean = float(layer_subset[rise_col].mean(skipna=True)) if rise_col else float('nan')
                    decay_mean = float(layer_subset[decay_col].mean(skipna=True)) if decay_col else float('nan')
                    dur_mean = float(layer_subset[dur_col].mean(skipna=True)) if dur_col else float('nan')
                    pdf.multi_cell(
                        0,
                        7,
                        f"  Myelin layers={layer_val}: amplitude={amp_mean:.2f} mV, rise={rise_mean:.2f} ms, decay={decay_mean:.2f} ms, duration={dur_mean:.2f} ms"
                    )
                pdf.ln(1)
        else:
            amp_mean = float(combined_df[amp_col].mean(skipna=True)) if amp_col else float('nan')
            rise_mean = float(combined_df[rise_col].mean(skipna=True)) if rise_col else float('nan')
            decay_mean = float(combined_df[decay_col].mean(skipna=True)) if decay_col else float('nan')
            dur_mean = float(combined_df[dur_col].mean(skipna=True)) if dur_col else float('nan')
            pdf.multi_cell(0, 7, f"Overall: amplitude={amp_mean:.2f} mV, rise={rise_mean:.2f} ms, decay={decay_mean:.2f} ms, duration={dur_mean:.2f} ms")

        pdf.output(save_path)
        return

    for scan_type in ['layers', 'thickness', 'integrity']:
        if not all_results[scan_type]:
            continue

        pdf.set_font("Arial", 'B', 14)
        pdf.cell(200, 10, f"{scan_type.capitalize()} Analysis", ln=True)

        combined_df = pd.concat(all_results[scan_type], ignore_index=True)

        for pre_type, post_type in itertools.product(['pyramidal', 'interneuron'], repeat=2):
            subset = combined_df[(combined_df['pre_type'] == pre_type) &
                                 (combined_df['post_type'] == post_type)]

            if subset.empty:
                continue

            pdf.set_font("Arial", 'I', 12)
            pdf.cell(200, 10, f"{pre_type} -> {post_type}", ln=True)

            pdf.set_font("Arial", size=10)
            pdf.multi_cell(0, 10, f"Mean amplitude: {subset['amplitude'].mean():.2f} mV")
            pdf.multi_cell(0, 10, f"Mean rise time: {subset['rise_time'].mean():.2f} ms")
            pdf.multi_cell(0, 10, f"Mean decay time: {subset['decay_time'].mean():.2f} ms")

            pdf.ln(5)

    pdf.set_font("Arial", 'B', 14)
    pdf.cell(200, 10, "Conclusions", ln=True)
    pdf.set_font("Arial", size=12)
    pdf.multi_cell(0, 10,
                   "The simulation results show significant changes in PSP amplitude and temporal characteristics with varying myelin parameters.")

    pdf.output(save_path)

def main(num_repeat=GLOBAL_NUM_REPEATS):
    """Main function to execute all simulation analyses

    Parameters:
        num_repeat (int): Number of repetitions for each parameter combination
    """
    # Record start time
    start_time = datetime.now()
    
    # Create results directory in Section_3 folder (package root, not monolith_body path)
    script_dir = _ROOT_S3
    _resume_dir_env = os.environ.get('S3_RESUME_RESULTS_DIR', '').strip()
    if _resume_dir_env:
        results_dir = _resume_dir_env if os.path.isabs(_resume_dir_env) else os.path.join(script_dir, _resume_dir_env)
        os.makedirs(results_dir, exist_ok=True)
    else:
        timestamp = start_time.strftime("%Y%m%d_%H%M%S")
        results_dir = os.path.join(script_dir, f"results_myelin_{timestamp}")
        os.makedirs(results_dir, exist_ok=True)
    
    # Configure logging to write to the results directory
    log_file_path = os.path.join(results_dir, 'simulation_log.log')
    # Configure logging with UTF-8 encoding to avoid mojibake on Windows.
    # Use an explicit FileHandler because basicConfig encoding behavior varies by Python version.
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    for hdl in list(root_logger.handlers):
        root_logger.removeHandler(hdl)
    file_handler = logging.FileHandler(log_file_path, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    root_logger.addHandler(file_handler)
    
    logging.info(f"Starting simulation analysis, time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logging.info(f"Results will be saved in directory: {results_dir}")

    # Set simulation configuration
    config = SimConfig(model_type='detailed', save_dir=results_dir)  # Switch to detailed model

    # Enable LFP calculation
    config.save_lfp = True

    # Add command line argument parsing (optional)
    try:
        import argparse
        parser = argparse.ArgumentParser(description='Simulate the effect of myelination on neural communication')
        parser.add_argument('--model_type', type=str, default='detailed',
                            choices=['ball_stick', 'detailed'],
                            help='Model type: ball_stick or detailed')
        parser.add_argument('--save_lfp', action='store_true',
                            help='Whether to calculate and save LFP')
        parser.add_argument('--repeats', type=int, default=num_repeat,
                            help='Number of repetitions for each parameter combination')

        # Parse command line arguments
        args, unknown = parser.parse_known_args()

        # Update configuration
        config.model_type = args.model_type
        config.save_lfp = True  # Force set to True, ignore command line parameter
        num_repeat = args.repeats

        logging.info(
            f"Using command line parameters: model_type={config.model_type}, save_lfp={config.save_lfp}, repeats={num_repeat}")

    except ImportError:
        logging.warning("Failed to import argparse module, using default parameters")
    except Exception as e:
        logging.error(f"Error processing command line arguments: {str(e)}")

    save_initial_parameter_snapshot(results_dir, config=config)

    # Check if morphology files exist (load_morphology_files already does this check)
    if not config.morphology_data or not config.morphology_data.get('pyramidal') or not config.morphology_data.get('interneuron'):
        logging.error("Morphology files not loaded! Please ensure SWC files are available.")
        raise FileNotFoundError("Required morphology files are missing. Cannot proceed with detailed model simulation.")

    # Myelin parameter gradient simulation - more comprehensive myelin layer scan
    # From 0 to 20 layers, step 2, providing more dense sampling
    simulate_myelin_gradient(config)

    # analyze_all_connections(config, results_dir)
    logging.info("已跳过analyze_all_connections：不生成主目录的combined图像")

    # Record end time and total duration
    end_time = datetime.now()
    total_time = end_time - start_time
    logging.info(f"Simulation analysis completed, time: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logging.info(f"Total duration: {total_time}")

    # Create final report
    try:
        report_file = os.path.join(results_dir, "final_report.pdf")
        logging.info(f"Final report generated: {report_file}")
    except Exception as e:
        logging.error(f"Error generating final report: {str(e)}")

    logging.info("All simulations and analyses completed")

def check_ap_propagation(t, v, reference_time, search_window=100, threshold=-50, location="Unknown"):

    if reference_time is None:
        logging.warning(f"参考时间为空，无法在{location}搜索AP")
        return None

    start_idx = np.searchsorted(t, reference_time)
    end_idx = np.searchsorted(t, reference_time + search_window)

    if start_idx >= len(v) or end_idx >= len(v):
        logging.warning(f"搜索窗口超出数据范围: [{reference_time}, {reference_time + search_window}] ms")
        return None

    window_v = v[start_idx:end_idx]
    max_v = np.max(window_v)
    min_v = np.min(window_v)
    mean_v = np.mean(window_v)

    logging.info(f"{location} AP检测详情:")
    logging.info(f"  - 搜索窗口: [{t[start_idx]:.2f}, {t[end_idx]:.2f}] ms")
    logging.info(f"  - 电压范围: {min_v:.2f} 到 {max_v:.2f} mV")
    logging.info(f"  - 平均电压: {mean_v:.2f} mV")
    logging.info(f"  - 阈值: {threshold} mV")

    if max_v > threshold:
        above_threshold_indices = np.where(window_v > threshold)[0]
        if len(above_threshold_indices) > 0:
            first_above_idx = above_threshold_indices[0]
            search_end_idx = min(first_above_idx + int(5.0 / (t[1] - t[0]) if len(t) > 1 else len(window_v)), len(window_v))
            peak_search_window = window_v[first_above_idx:search_end_idx]
            if len(peak_search_window) > 0:
                peak_in_window_idx = np.argmax(peak_search_window)
                peak_idx = start_idx + first_above_idx + peak_in_window_idx
            else:
                peak_idx = start_idx + first_above_idx
            
            peak_time = t[peak_idx]
            peak_value = v[peak_idx]

            conduction_delay = peak_time - reference_time

            logging.info(
                f"  - 检测到AP! 峰值: {peak_value:.2f} mV, 时间: {peak_time:.2f} ms, 延迟: {conduction_delay:.2f} ms")

            return {
                'time': peak_time,
                'peak': peak_value,
                'conduction_delay': conduction_delay
            }
        else:
            logging.warning(f"  - 警告: max_v > threshold但未找到超过阈值的点")
            return None
    else:
        logging.info(f"  - 未检测到AP: 最大电压 {max_v:.2f} mV 未超过阈值 {threshold} mV")
        return None

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"程序运行出错: {str(e)}")
        import traceback as _tb
        print(f"错误详情: {_tb.format_exc()}")
        with open('error_log.txt', 'w') as f:
            f.write(f"程序运行出错: {str(e)}\n")
            f.write(f"错误详情: {_tb.format_exc()}")
        exit(1)
