# ======================= Simulation Information ========================
# Hippocampus CA1 Area Single Synaptic Connection (Dynamic Myelin)
# =======================================================================
import traceback
import gc
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pandas as pd
import json
import pickle
import math
import os
import sys
import logging
import time
from datetime import datetime
from scipy.io import savemat
from scipy.stats import pearsonr
from matplotlib.gridspec import GridSpec
from neuron import h
import builtins as _builtins

_ORIGINAL_PRINT = _builtins.print


def _safe_print(*args, **kwargs):
    try:
        _ORIGINAL_PRINT(*args, **kwargs)
    except OSError:
        pass


print = _safe_print
_builtins.print = _safe_print

# Import LFPy for extracellular potential calculations
try:
    import LFPy
    from lfpykit import CellGeometry, RecExtElectrode
    LFPY_AVAILABLE = True
    print("LFPy successfully imported - will use proper extracellular potential calculations")
except ImportError:
    LFPY_AVAILABLE = False
    print("LFPy not available - using simplified LFP simulation")

# ======================= Global number of repeats control ========================
GLOBAL_NUM_REPEATS = 8
_s4_num_repeats_raw = os.environ.get('S4_NUM_REPEATS_OVERRIDE', '').strip()
if _s4_num_repeats_raw:
    try:
        GLOBAL_NUM_REPEATS = int(_s4_num_repeats_raw)
    except ValueError:
        pass
USE_BALL_STICK_MODEL = False
SECTION_ONLY_REPEAT_INDICES = None
# =================================================================================

# Section_4 package root (stable after move to s4/l2_pipeline/monolith_body.py)
_HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.basename(_HERE) == "l2_pipeline":
    _ROOT_S4 = os.path.dirname(os.path.dirname(_HERE))  # .../Section_4
else:
    _ROOT_S4 = _HERE
_SECTION_4_DIR = _ROOT_S4
DEBUG_LOG_PATH = os.path.join(_SECTION_4_DIR, 'debug.log')
# [REV] every run appends to this file inside the code tree; S4_DEBUG_LOG_PATH puts it with the
# results of the run instead (parallel jobs then do not write into one file).  Unset = as copied.
if os.environ.get('S4_DEBUG_LOG_PATH', '').strip():
    DEBUG_LOG_PATH = os.environ['S4_DEBUG_LOG_PATH'].strip()

_SECTION1_DIR_FOR_ECS = os.path.join(os.path.dirname(_ROOT_S4), 'Section_1')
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
_REPO_ROOT_FOR_REV = os.path.dirname(_ROOT_S4)
if _REPO_ROOT_FOR_REV not in sys.path:
    sys.path.insert(0, _REPO_ROOT_FOR_REV)
from revcore import flags as _rev_flags          # noqa: E402
from revcore import pair_cell as _rev_pair       # noqa: E402
from revcore import manifest as _rev_manifest    # noqa: E402
# Revision (NIMG_REV_ECS_DATA_DIR): the ECS volume data may come from another set of Section 1 geometries; the s1 package stays
# imported from Section_1 (sys.path above), only the data lookups below use this directory.
_SECTION1_DIR_FOR_ECS = _rev_flags.ecs_data_dir(_SECTION1_DIR_FOR_ECS)

# Revision: release threshold of the NetCon at the output node by presynaptic class, as in Section_3
# (the copied Section_4 used -20 mV for both classes although Methods and comments say "aligned with Section_3").
NETCON_RELEASE_THRESHOLD_MV_PYR = -34.0
NETCON_RELEASE_THRESHOLD_MV_INT = -28.0
_rev_rt = _rev_flags.pair_release_threshold()     # Revision (NIMG_REV_PAIR_RELEASE_THRESHOLD_MV="pyr,int"; unset = as copied)
if _rev_rt is not None:
    NETCON_RELEASE_THRESHOLD_MV_PYR, NETCON_RELEASE_THRESHOLD_MV_INT = _rev_rt


def _netcon_release_threshold_for(pre_type):
    if str(pre_type).lower() == 'interneuron':
        return float(NETCON_RELEASE_THRESHOLD_MV_INT)
    return float(NETCON_RELEASE_THRESHOLD_MV_PYR)


MECH1_LAYER_NAME_MAP = {
    'SR': 'stratum_radiatum',
    'SP': 'pyramidal_layer',
    'SO': 'stratum_oriens',
    'SLM': 'stratum_lacunosum',
}

_ECS_REPEAT_INDEX = None

# ======================== Resume / Checkpoint Control =========================
ENABLE_TASK_RESUME = True
ENABLE_TIMESTEP_RESUME = False
# ==============================================================================

AUTO_SAVE_PLOTDATA = True

def _serialize_figure_to_plotdata(fig):
    payload = {"axes_count": np.int32(len(fig.axes))}
    for ai, ax in enumerate(fig.axes):
        payload[f"ax_{ai}_title"] = np.array([ax.get_title()])
        payload[f"ax_{ai}_xlabel"] = np.array([ax.get_xlabel()])
        payload[f"ax_{ai}_ylabel"] = np.array([ax.get_ylabel()])
        for li, line in enumerate(ax.lines):
            try:
                payload[f"ax_{ai}_line_{li}_x"] = np.asarray(line.get_xdata(), dtype=np.float32)
                payload[f"ax_{ai}_line_{li}_y"] = np.asarray(line.get_ydata(), dtype=np.float32)
                payload[f"ax_{ai}_line_{li}_label"] = np.array([str(line.get_label())])
            except Exception:
                continue
        for ii, im in enumerate(ax.images):
            try:
                payload[f"ax_{ai}_image_{ii}"] = np.asarray(im.get_array(), dtype=np.float32)
            except Exception:
                continue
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


def save_initial_parameter_snapshot(save_dir, config=None):
    """Write static initial parameter snapshot into simulation folder."""
    try:
        import copy
        os.makedirs(save_dir, exist_ok=True)
        tracked_keys = [
            "GLOBAL_NUM_REPEATS",
            "SIMULATION_STATE",
            "ENABLE_TASK_RESUME",
            "ENABLE_TIMESTEP_RESUME",
            "ENABLE_BIOLOGICAL_NOISE",
            "VARIATION_USE_FIXED_SEED",
            "ENABLE_SIGNAL_NOISE",
            "ENABLE_CVODE_FAST_IMEM_FOR_IMEM_RECORDING",
            "REQUIRE_SEGMENT_WISE_IMEM",
            "NON_SOMA_NA_SCALE_PYRAMIDAL",
            "NON_SOMA_NA_SCALE_INTERNEURON",
            "STIM_DUR_PYRAMIDAL",
            "STIM_AMP_PYRAMIDAL",
            "STIM_DUR_INTERNEURON",
            "STIM_AMP_INTERNEURON",
            "DEBUG_CONNECTION",
        ]
        config_snapshot = {}
        if config is not None:
            for attr in ["sim_time", "stim_start", "stim_dur", "stim_amp", "v_init", "dt", "save_dir", "model_type"]:
                if hasattr(config, attr):
                    config_snapshot[attr] = copy.deepcopy(getattr(config, attr))
            if hasattr(config, "syn_params"):
                config_snapshot["syn_params"] = copy.deepcopy(getattr(config, "syn_params"))

        snapshot = {
            "section": "Section_4",
            "recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "static_globals": {k: copy.deepcopy(globals().get(k)) for k in tracked_keys if k in globals()},
            "config": config_snapshot,
        }

        def _json_key(k):
            if isinstance(k, (str, int, float, bool)) or k is None:
                return k
            if isinstance(k, tuple):
                return "_".join(str(x) for x in k)
            return str(k)

        def _json_sanitize(obj):
            if isinstance(obj, dict):
                return {_json_key(k): _json_sanitize(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_json_sanitize(x) for x in obj]
            return obj

        safe_snapshot = _json_sanitize(snapshot)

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
    axon_all = None
    last_t = None
    for p in chunk_paths:
        try:
            d = np.load(p, allow_pickle=False)
            t = d["t"]
            vpre = d["v_pre"]
            vpost = d["v_post"]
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

# ======================== Stimulation Parameters Control ======================
"""
Stimulation Parameters Control:
--------------
Control stimulation parameters for different neuron types
- STIM_DUR_PYRAMIDAL: Stimulation duration (ms) for pyramidal neurons
- STIM_AMP_PYRAMIDAL: Stimulation amplitude (nA) for pyramidal neurons
- STIM_DUR_INTERNEURON: Stimulation duration (ms) for interneuron neurons
- STIM_AMP_INTERNEURON: Stimulation amplitude (nA) for interneuron neurons
"""
STIM_DUR_PYRAMIDAL = 0.3  # Stimulation duration (ms) for pyramidal neurons
STIM_AMP_PYRAMIDAL = 6.0
STIM_DUR_INTERNEURON = 0.3  # Stimulation duration (ms) for interneuron neurons
STIM_AMP_INTERNEURON = 3.0
# ==============================================================================

# ===================== Connection Type Debug Control ==========================
DEBUG_CONNECTION = 'ALL'
# ==============================================================================

_s4_conn_override = os.environ.get('S4_DEBUG_CONNECTION_OVERRIDE', '').strip()
if _s4_conn_override:
    if _s4_conn_override.upper() == 'ALL':
        DEBUG_CONNECTION = 'ALL'
    else:
        DEBUG_CONNECTION = [c.strip() for c in _s4_conn_override.split(',') if c.strip()]

_s4_repeats_override = os.environ.get('S4_ONLY_REPEAT_INDICES_OVERRIDE', '').strip()
if _s4_repeats_override:
    SECTION_ONLY_REPEAT_INDICES = [int(x.strip()) for x in _s4_repeats_override.split(',') if x.strip() != '']

# ==============================================================================
def _s4_env_float(name, default):
    v = os.environ.get(name, '').strip()
    if v == '':
        return default
    try:
        return float(v)
    except ValueError:
        return default


S4_SYN_WEIGHT_SCALE_OVERRIDE = _s4_env_float('S4_SYN_WEIGHT_SCALE_OVERRIDE', 1.0)
S4_GNABAR_SCALE_OVERRIDE = _s4_env_float('S4_GNABAR_SCALE_OVERRIDE', 1.0)
S4_GKBAR_SCALE_OVERRIDE = _s4_env_float('S4_GKBAR_SCALE_OVERRIDE', 1.0)
S4_AXON_GEOM_SCALE_OVERRIDE = _s4_env_float('S4_AXON_GEOM_SCALE_OVERRIDE', 1.0)
_s4_netcon_delay_raw = os.environ.get('S4_NETCON_DELAY_MS_OVERRIDE', '').strip()
S4_NETCON_DELAY_MS_OVERRIDE = float(_s4_netcon_delay_raw) if _s4_netcon_delay_raw != '' else None
_s4_ra_raw = os.environ.get('S4_RA_OVERRIDE', '').strip()
S4_RA_OVERRIDE = float(_s4_ra_raw) if _s4_ra_raw != '' else None


def _s4_ra():
    """Axial resistivity of every section of the two-cell models: S4_RA_OVERRIDE (sensitivity sweep), else NIMG_REV_PAIR_RA
    (100 as copied; 35.4 since).  The copied code applied the override to the cell sections only; the axon chain kept
    100 - it is applied everywhere now."""
    return float(S4_RA_OVERRIDE) if S4_RA_OVERRIDE is not None else float(_rev_flags.pair_ra())
_s4_noise_raw = os.environ.get('S4_NOISE_SIGMA_OVERRIDE', '').strip()
S4_NOISE_SIGMA_OVERRIDE = float(_s4_noise_raw) if _s4_noise_raw != '' else None
_s4_isi_raw = os.environ.get('S4_STIM_ISI_MS_OVERRIDE', '').strip()
S4_STIM_ISI_MS_OVERRIDE = float(_s4_isi_raw) if _s4_isi_raw != '' else None
S4_LIGHTWEIGHT_SWEEP = os.environ.get('S4_LIGHTWEIGHT_SWEEP', '0').strip() in ('1', 'true', 'True')
_s4_phase_raw = os.environ.get('S4_PHASE_DURATION_OVERRIDE', '').strip()
S4_PHASE_DURATION_OVERRIDE = None
if _s4_phase_raw:
    try:
        _parts = [float(x.strip()) for x in _s4_phase_raw.split(',') if x.strip() != '']
        if len(_parts) == 5 and sum(_parts) > 0:
            _tot = sum(_parts)
            S4_PHASE_DURATION_OVERRIDE = [p / _tot for p in _parts]
    except ValueError:
        S4_PHASE_DURATION_OVERRIDE = None
# ==============================================================================

# ===================== Biological Noise Control ================================
ENABLE_BIOLOGICAL_NOISE = True
VARIATION_USE_FIXED_SEED = False
# ==============================================================================

# ===================== Signal Noise Control ===================================
ENABLE_SIGNAL_NOISE = False
# ==============================================================================

# ===================== LFP / imem recording (aligned with Section_3) =====================
ENABLE_CVODE_FAST_IMEM_FOR_IMEM_RECORDING = True
REQUIRE_SEGMENT_WISE_IMEM = True
# ==============================================================================

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')

# Directories are created as needed in the simulation functions
# Add missing constants
SIMULATION_STATE = 'csds'  #  'normal' or 'csds'

# ---------------------- Parameter definition ----------------------
# Unified myelin dynamic parameter configuration
MYELIN_DYNAMICS = {
    'normal': {
        'myelin_index': 1.0,
        'thickness_mean': 0.1,
        'thickness_std': 0.02,
        'num_layers': 12,
        'g_ratio_mean': 0.7,
        'g_ratio_std': 0.05
    },
    'csds': {
        'myelin_index_start': 1.0,
        'myelin_index_min': 0.125,
        'myelin_index_min_by_cell_type': {
            'pyramidal': 0.125,
            'interneuron': 0.0625,
        },
        'myelin_index_recovery': 1.0,
        'thickness_mean': 0.1,
        'thickness_std': 0.02,
        'num_layers': 12,
        'initial_phase': 0.2,
        'degradation_phase': 0.2,
        'minimum_phase': 0.2,
        'recovery_phase': 0.2,
        'final_phase': 0.2,
        'g_ratio_mean': 0.7,
        'g_ratio_std': 0.05
    }
}

if S4_PHASE_DURATION_OVERRIDE is not None:
    _phase_keys = ('initial_phase', 'degradation_phase', 'minimum_phase',
                   'recovery_phase', 'final_phase')
    for _pk, _pv in zip(_phase_keys, S4_PHASE_DURATION_OVERRIDE):
        MYELIN_DYNAMICS['csds'][_pk] = _pv


def get_myelin_index_min(params, cell_type='pyramidal'):
    by_type = params.get('myelin_index_min_by_cell_type')
    if isinstance(by_type, dict):
        if cell_type == 'interneuron':
            return float(by_type.get('interneuron', 0.0625))
        return float(by_type.get('pyramidal', 0.125))
    if cell_type == 'interneuron':
        return 0.0625
    return float(params.get('myelin_index_min', 0.125))

# Unified myelin parameter configuration (updated to match Section_3)
MYELIN_PARAMETERS = {
    'normal': {
        'node_length': 1.0,  # μm (from Section_3)
        'internode_length': 120.0,  # Will be calculated dynamically based on axon diameter (from Section_3)
        'g_leak_node': 0.0003,  # S/cm² (from Section_3)
        'g_na_node': 2.0,
        'g_k_node': 0.3,
        'myelin_gnabar': 0.0,
        'myelin_gkbar': 0.0,
        'myelin_gl': 3e-3,  # S/cm² - pyramidal default low leak conductance (from Section_3)
        'base_cm': 1.0,     # μF/cm² basic membrane capacitance (from Section_3)
        'base_gi': 3e-3,    # S/cm² basic ion conductance (from Section_3)
        'delta_a': 0.5
    },
    'csds': {
        'node_length': 1.0,  # μm (from Section_3)
        'internode_length': 120.0,  # Will be calculated dynamically based on axon diameter (from Section_3)
        'g_leak_node': 0.0003,  # S/cm² (from Section_3)
        'g_na_node': 2.0,
        'g_k_node': 0.3,
        'myelin_gnabar': 0.0,
        'myelin_gkbar': 0.0,
        'myelin_gl': 3e-3,  # S/cm² - pyramidal default low leak conductance (from Section_3)
        'base_cm': 1.0,     # μF/cm² basic membrane capacitance (from Section_3)
        'base_gi': 3e-3,    # S/cm² basic ion conductance (from Section_3)
        'delta_a': 0.5
    }
}

# Ion channel parameters (from Section_3)
ION_CHANNEL_PARAMS = {
    'pyramidal': {
        'gnabar_hh': 1.2,
        'gkbar_hh': 0.35,
        'gl_hh': 0.001,  # Leak conductance
        'el_hh': -60  # Resting potential
    },
    'interneuron': {
        'gnabar_hh': 0.75,
        'gkbar_hh': 0.3,
        'gl_hh': 0.001,
        'el_hh': -60
    }
}

NON_SOMA_NA_SCALE_PYRAMIDAL = 2.5
NON_SOMA_NA_SCALE_INTERNEURON = 1.3
NON_SOMA_NA_SCALE = NON_SOMA_NA_SCALE_PYRAMIDAL

PYRAMIDAL_RANVIER_GNABAR_BOOST_MIN_LAYERS = 10
PYRAMIDAL_RANVIER_GNABAR_BOOST_FACTOR = 1.22
AXON_NODE_GNABAR_PYRAMIDAL = 0.12
AXON_NODE_GNABAR_INTERNEURON = 0.75
AXON_NODE_GKBAR = 0.3
AXON_NODE_GL = 0.001

# Revision: optional overrides (same names and meaning as in Section_3/5/6), used by explicitly
# labelled runs of the full-length-axon option.  Unset = the values above (the published
# parameter set).  Any value set here is in the run manifest.
#   NIMG_REV_PYR_NODE_GNABAR_BASE   pyramidal nodal gNa before the axonal factor 2.5 (S/cm2)
#   NIMG_REV_PYR_NODE_BOOST         factor applied for N >= 10 (published 1.22; 1 = none)
_rev_v = os.environ.get("NIMG_REV_PYR_NODE_GNABAR_BASE", "").strip()
if _rev_v:
    AXON_NODE_GNABAR_PYRAMIDAL = float(_rev_v)
_rev_v = os.environ.get("NIMG_REV_PYR_NODE_BOOST", "").strip()
if _rev_v:
    PYRAMIDAL_RANVIER_GNABAR_BOOST_FACTOR = float(_rev_v)
del _rev_v


def _effective_pyramidal_ranvier_gnabar(myelin_layers):
    gnabar = float(AXON_NODE_GNABAR_PYRAMIDAL)
    if myelin_layers is not None:
        ml = int(myelin_layers)
        if ml >= int(PYRAMIDAL_RANVIER_GNABAR_BOOST_MIN_LAYERS):
            gnabar *= float(PYRAMIDAL_RANVIER_GNABAR_BOOST_FACTOR)
    return gnabar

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

SYN_PARAMS = {
    'global_params': {
        'pyramidal': {
            'e_rev': 0,
            'tau1': 5.0,
            'tau2': 12.5
        },
        'interneuron': {
            'e_rev': -80,  # mV
            'tau1': 5.0,  # ms
            'tau2': 35.0
        }
    },
    'connection_weights': {
        ('pyramidal', 'pyramidal'): 0.02,
        ('pyramidal', 'interneuron'): 0.002,
        ('interneuron', 'interneuron'): 0.2,
        ('interneuron', 'pyramidal'): 0.2
    }
}

if S4_SYN_WEIGHT_SCALE_OVERRIDE != 1.0:
    SYN_PARAMS['connection_weights'] = {
        k: v * S4_SYN_WEIGHT_SCALE_OVERRIDE
        for k, v in SYN_PARAMS['connection_weights'].items()
    }

# Simulation parameters (aligned with Section_3, except time parameters)
# Note: Section_4 uses 2500ms total_time for 5-phase dynamic myelin evolution
# Extended time to allow membrane potential to equilibrate between stimulations
SIMULATION_PARAMS = {
    'total_time': 2500,  # ms (5 phases × 500ms each)
    'dt': 0.025,  # ms (40 kHz) - unified with Section_5/6
    'v_init': -70,  # mV - aligned with Section_3
}

# Nature-style base settings supplement
NATURE_STYLE = {
    # Font settings
    'main_title': {'size': 7, 'weight': 'bold', 'family': 'Arial'},
    'subtitle': {'size': 7, 'weight': 'bold', 'family': 'Arial'},
    'axis_label': {'size': 7, 'weight': 'bold', 'family': 'Arial'},
    'tick_label': {'size': 7, 'family': 'Arial', 'weight': 'bold'},
    'legend': {'prop': {'family': 'Arial', 'weight': 'bold', 'size': 7}, 'frameon': True, 'edgecolor': 'black', 'framealpha': 0.8},
    'annotation': {'size': 7, 'family': 'Arial', 'weight': 'bold'},

    # Line settings
    'major_line': {'linewidth': 2.0},
    'minor_line': {'linewidth': 1.0},
    'grid_line': {'linewidth': 0.5, 'alpha': 0.3},

    # Color settings (extend existing NATURE_COLORS)
    'sequential_colors': ['#FFA07A', '#FFB896', '#FFD0B3', '#FFE8DC'],
    'diverging_colors': ['#E64B35', '#F5B0A5', '#F7F7F7', '#A6CEE3', '#FFA07A']
}

LFP_COLORBAR_PERCENTILE_LOW = 2.5
LFP_COLORBAR_PERCENTILE_HIGH = 97.5

# Set plot style (Nature-style)
plt.rcParams.update({
    # Font settings -- unified Arial/7pt/Bold publication style
    'font.family': 'Arial',
    'font.size': 7,
    'font.weight': 'bold',

    # Axis label settings
    'axes.titlesize': 7,
    'axes.titleweight': 'bold',
    'axes.labelsize': 7,
    'axes.labelweight': 'bold',
    'axes.linewidth': 0.8,

    # Tick settings
    'xtick.labelsize': 7,
    'ytick.labelsize': 7,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'xtick.major.size': 3,
    'ytick.major.size': 3,

    # Legend settings
    'legend.fontsize': 7,
    'legend.frameon': True,
    'legend.edgecolor': 'black',
    'legend.framealpha': 0.8,

    # Figure settings
    'figure.figsize': (8, 6),
    'figure.dpi': 600,
    'figure.titlesize': 7,
    'figure.titleweight': 'bold',

    # Grid settings
    'grid.linewidth': 0.5,
    'grid.alpha': 0.3,

    # Save settings
    'savefig.dpi': 600,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'svg.fonttype': 'none'
})

# High-resolution DPI for publication-quality figures
PNG_DPI = 600

NATURE_COLORS = {
    'blue': '#FFA07A',  # pyramidal 255,160,122
    'orange': '#FFFFE0',  # interneuron 255,255,224
    'purple': '#8A7197',  # astrocyte 138,113,151
    'grey': '#B0C4DE',  # oligodendrocyte 176,196,222
    'red': '#E64B35',  # Highlight/warning
    'green': '#4DBBD5'  # Supplementary data
}

# Set color scheme
colors = ['#FFA07A', '#FFFFE0', '#8A7197', '#B0C4DE']

UNIFIED_CELL_COLORS = {
    'pyramidal': '#FFA07A',
    'interneuron': '#FFFFE0',
    'astrocyte': '#8A7197',
    'oligodendrocyte': '#B0C4DE',
    'microglia': '#FF8C8C',
}
# Define color scheme
colors_psp = {
    'pyramidal_to_pyramidal': '#1f77b4',  # Blue
    'pyramidal_to_interneuron': '#ff7f0e',  # Orange
    'interneuron_to_pyramidal': '#2ca02c',  # Green
    'interneuron_to_interneuron': '#d62728'  # Red
}

# Myelin dynamic related phase colors
PHASE_COLORS = {
    'initial': NATURE_COLORS['blue'],
    'degradation': NATURE_COLORS['orange'],
    'minimum': NATURE_COLORS['red'],
    'recovery': NATURE_COLORS['green'],
    'final': NATURE_COLORS['purple']
}

# Allow different noise levels for different phases
noise_levels = {
    'initial': 0.05,
    'degradation': 0.05,  # Degradation phase may have more noise
    'minimum': 0.05,       # Myelin is at its lowest signal quality
    'recovery': 0.05,
    'final': 0.05
}

# ---------------------- Myelin dynamic class ----------------------
class MyelinDynamics:
    def __init__(self, state='csds'):
        self.state = state
        self.params = MYELIN_DYNAMICS[state]
        self.simulation_params = SIMULATION_PARAMS
        self.phase_times = self.get_phase_times(SIMULATION_PARAMS['total_time'])
        
        # Initialize tracking data
        self.tracked_neuron_data = {
            'pyramidal': {
                'thickness': [],
                'num_layers': [],
                'g_ratio': [],
                'myelin_index': [],
                'time': []
            },
            'interneuron': {
                'thickness': [],
                'num_layers': [],
                'g_ratio': [],
                'myelin_index': [],
                'time': []
            }
        }
        
        # Initialize statistical data
        self.statistics = {
            'pyramidal': {
                'thickness': [],
                'num_layers': [],
                'g_ratio': [],
                'time': []
            },
            'interneuron': {
                'thickness': [],
                'num_layers': [],
                'g_ratio': [],
                'time': []
            }
        }
        
        # Initialize other attributes
        self.current_time = 0
        self.update_counter = 0
        self.record_counter = 0
        self.update_interval = 10
        self.record_interval = 2
        
        # Initialize myelin index
        if state == 'csds':
            self.current_index = self.params.get('myelin_index_start', 1.0)
        else:
            self.current_index = self.params.get('myelin_index', 1.0)
            
        # Set stimulation patterns for each phase
        self.stim_patterns = self._setup_stimulation_pattern()
        
        print("Initialized MyelinDynamics with tracking enabled")

    def _setup_stimulation_pattern(self):
        """Set stimulation patterns for each phase
        
        Returns:
            dict: Dictionary with phase names as keys, each containing:
                - 'single': dict with 'start' and 'duration' for single stimulation
                - 'paired': dict with 'start' and 'duration' for paired stimulation
        """
        patterns = {}
        phases = ['initial', 'degradation', 'minimum', 'recovery', 'final']
        for phase in phases:
            patterns[phase] = {
                'single': {  # single stimulation
                    'start': 20,
                    'duration': 1
                },
                'paired': {  # paired stimulation
                    'start': 60,
                    'duration': 1
                }
            }
        return patterns

    def get_phase_times(self, total_time):
        """Dynamically generate phase times to avoid KeyError"""
        return {
            'initial_phase': self.params.get('initial_phase', 0.2) * total_time,
            'degradation_phase': self.params.get('degradation_phase', 0.2) * total_time,
            'minimum_phase': self.params.get('minimum_phase', 0.2) * total_time,
            'recovery_phase': self.params.get('recovery_phase', 0.2) * total_time,
            'final_phase': self.params.get('final_phase', 0.2) * total_time
        }

    def get_statistics(self):
        """Get statistical data of myelin dynamics"""
        # Build statistical data with myelin_index and time_points
        myelin_index_data = []
        time_points_data = []
        
        if self.tracked_neuron_data['pyramidal']['myelin_index']:
            myelin_index_data = self.tracked_neuron_data['pyramidal']['myelin_index']
            time_points_data = self.tracked_neuron_data['pyramidal']['time']
        elif self.tracked_neuron_data['interneuron']['myelin_index']:
            myelin_index_data = self.tracked_neuron_data['interneuron']['myelin_index']
            time_points_data = self.tracked_neuron_data['interneuron']['time']
        
        if not myelin_index_data and self.phase_times:
            total_time = sum(self.phase_times.values())
            time_points_data = np.linspace(0, total_time, 100)
            for t in time_points_data:
                myelin_index_data.append(self.get_myelin_index(t))
        
        return {
            'pyramidal': {
                'thickness': self.statistics['pyramidal']['thickness'],
                'num_layers': self.statistics['pyramidal']['num_layers'],
                'g_ratio': self.statistics['pyramidal']['g_ratio'],
                'time': self.statistics['pyramidal']['time']
            },
            'interneuron': {
                'thickness': self.statistics['interneuron']['thickness'],
                'num_layers': self.statistics['interneuron']['num_layers'],
                'g_ratio': self.statistics['interneuron']['g_ratio'],
                'time': self.statistics['interneuron']['time']
            },
            'myelin_index': myelin_index_data,
            'time_points': time_points_data
        }
    
    def calculate_myelin_parameters(self, time_point, cell_type=None, is_tracked_neuron=False):
        """Calculate myelin parameters at a specific time point"""
        self.current_time = time_point

        if self.state == 'csds':
            phase_times = self.phase_times
            initial_end = phase_times['initial_phase']
            degradation_end = initial_end + phase_times['degradation_phase']
            minimum_end = degradation_end + phase_times['minimum_phase']
            recovery_end = minimum_end + phase_times['recovery_phase']

            # Determine current phase and calculate myelin index
            if time_point < initial_end:
                current_phase = 'initial'
                base_index = self.params.get('myelin_index_start', 1.0)
                # Disable jitter in initial phase to ensure 16 layers (aligned with Section_3)
                # Section_3 uses fixed layers (e.g., 16 layers for pyramidal, 8 layers for interneuron) without jitter
                # Fixed adjusted_index = 1.0 to ensure consistent initial state
                adjusted_index = 1.0  # Fixed to 1.0, no jitter in initial phase
            elif time_point < degradation_end:
                current_phase = 'degradation'
                progress = (time_point - initial_end) / phase_times['degradation_phase']
                idx_min = get_myelin_index_min(self.params, cell_type if cell_type else 'pyramidal')
                decay_rate = -np.log(idx_min)
                base_index = self.params.get('myelin_index_start', 1.0) * np.exp(-decay_rate * progress)
                # FIX: Disable jitter for deterministic simulation (aligned with Section_3)
                # jitter_std = 0.05
                # jitter_factor = 1 + np.random.normal(0, jitter_std)
                # adjusted_index = base_index * jitter_factor
                adjusted_index = base_index  # No jitter
                adjusted_index = np.clip(adjusted_index, idx_min, 1.0)
            elif time_point < minimum_end:
                current_phase = 'minimum'
                idx_min = get_myelin_index_min(self.params, cell_type if cell_type else 'pyramidal')
                base_index = idx_min
                # FIX: Disable jitter for deterministic simulation (aligned with Section_3)
                # jitter_std = 0.02
                # jitter_factor = 1 + np.random.normal(0, jitter_std)
                # adjusted_index = base_index * jitter_factor
                adjusted_index = base_index  # No jitter
                adjusted_index = np.clip(adjusted_index, idx_min, 1.0)
            elif time_point < recovery_end:
                current_phase = 'recovery'
                progress = (time_point - minimum_end) / phase_times['recovery_phase']
                min_index = get_myelin_index_min(self.params, cell_type if cell_type else 'pyramidal')
                max_index = self.params.get('myelin_index_recovery', 1.0)
                a = 5
                base_index = min_index + (max_index - min_index) * np.log(1 + a * progress) / np.log(1 + a)
                # FIX: Disable jitter for deterministic simulation (aligned with Section_3)
                # jitter_std = 0.03
                # jitter_factor = 1 + np.random.normal(0, jitter_std)
                # adjusted_index = base_index * jitter_factor
                adjusted_index = base_index  # No jitter
                adjusted_index = np.clip(adjusted_index, min_index, 1.0)
            else:
                current_phase = 'final'
                idx_min = get_myelin_index_min(self.params, cell_type if cell_type else 'pyramidal')
                base_index = self.params.get('myelin_index_recovery', 1.0)
                # FIX: Disable jitter for deterministic simulation (aligned with Section_3)
                # jitter_std = 0.05
                # jitter_factor = 1 + np.random.normal(0, jitter_std)
                # adjusted_index = base_index * jitter_factor
                adjusted_index = base_index  # No jitter
                adjusted_index = np.clip(adjusted_index, idx_min, 1.0)

            # Electrophysiology-priority: index drives layers (inverse mapping).
            num_layers = quandt_davis_myelin_index_to_layers(
                adjusted_index, cell_type if cell_type else 'pyramidal'
            )

            # 2. Calculate thickness based on the number of layers
            # Clamp myelin layer counts to the required study bounds:
            # pyramidal: [2, 16], interneuron: [2, 8]
            max_layers = 8 if cell_type == 'interneuron' else 16
            num_layers = int(np.clip(num_layers, 2, max_layers))

            layer_thickness = 0.015  # ~15nm per layer (unified with Section_1)
            thickness = num_layers * layer_thickness

            # 3. Calculate g-ratio
            axon_diameter = 1.0
            myelin_diameter = axon_diameter + 2 * thickness
            g_ratio = axon_diameter / myelin_diameter

        else:
            # normal state
            base_oscillation = np.exp(-0.5 * np.random.normal(0, 0.1))
            fast_osc = 0.02 * np.sin(2 * np.pi * time_point / 100)
            medium_osc = 0.03 * np.sin(2 * np.pi * time_point / 500)
            slow_osc = 0.04 * np.sin(2 * np.pi * time_point / 1000)
            jitter_std = 0.03
            jitter_factor = 1 + np.random.normal(0, jitter_std)
            adjusted_index = self.params.get('myelin_index', 1.0) * base_oscillation * jitter_factor
            adjusted_index = np.clip(adjusted_index, 0.8, 1.2)
            
            # Electrophysiology-priority: index drives layers (inverse mapping).
            num_layers = quandt_davis_myelin_index_to_layers(
                adjusted_index, cell_type if cell_type else 'pyramidal'
            )

            # 2. Calculate thickness based on the number of layers
            # Clamp myelin layer counts to the required study bounds:
            # pyramidal: [2, 16], interneuron: [2, 8]
            max_layers = 8 if cell_type == 'interneuron' else 16
            num_layers = int(np.clip(num_layers, 2, max_layers))

            layer_thickness = 0.015  # ~15nm per layer (unified with Section_1)
            thickness = num_layers * layer_thickness

            # 3. Calculate g-ratio
            axon_diameter = 1.0
            myelin_diameter = axon_diameter + 2 * thickness
            g_ratio = axon_diameter / myelin_diameter

        # Keep electrophysiological index as primary variable; no forced back-mapping from layers.

        # Recalculate the adjusted thickness and g-ratio
        thickness = num_layers * layer_thickness
        myelin_diameter = axon_diameter + 2 * thickness
        g_ratio = axon_diameter / myelin_diameter

        # Record tracking data - prevent duplicate time points
        if is_tracked_neuron and cell_type in ['pyramidal', 'interneuron']:
            # Check if it is a duplicate time point (precision 0.1ms)
            existing_times = self.tracked_neuron_data[cell_type]['time']
            rounded_time = round(time_point, 1)
            
            # If the time point list is empty, or the new time point is different from the last recorded time point, record
            if not existing_times or abs(existing_times[-1] - rounded_time) > 0.05:
                self.tracked_neuron_data[cell_type]['thickness'].append(thickness)
                self.tracked_neuron_data[cell_type]['num_layers'].append(num_layers)
                self.tracked_neuron_data[cell_type]['g_ratio'].append(g_ratio)
                self.tracked_neuron_data[cell_type]['myelin_index'].append(adjusted_index)
                self.tracked_neuron_data[cell_type]['time'].append(rounded_time)

        return thickness, num_layers, g_ratio, adjusted_index

    def get_myelin_index(self, time_point=None):
        """Get myelin index at specific time point"""
        if time_point is None:
            time_point = self.current_time
        
        if self.state == 'csds':
            thickness, num_layers, g_ratio, myelin_index = self.calculate_myelin_parameters(time_point)
            return myelin_index
        else:
            return self.params.get('myelin_index', 1.0)

    def get_tracked_neuron_data(self, cell_type=None):
        """Get tracking data for specific cell type or all"""
        if cell_type:
            return self.tracked_neuron_data.get(cell_type, {})
        return self.tracked_neuron_data

    def get_current_phase(self, time_point):
        """Get the phase of the current time point"""
        phase_times = self.phase_times
        initial_end = phase_times['initial_phase']
        degradation_end = initial_end + phase_times['degradation_phase']
        minimum_end = degradation_end + phase_times['minimum_phase']
        recovery_end = minimum_end + phase_times['recovery_phase']

        # Add debug information
        if not hasattr(self, '_debug_logged'):
            logging.info(f"Phase time debug information:")
            logging.info(f"  Initial phase: 0 - {initial_end}")
            logging.info(f"  Degradation phase: {initial_end} - {degradation_end}")
            logging.info(f"  Minimum phase: {degradation_end} - {minimum_end}")
            logging.info(f"  恢复阶段: {minimum_end} - {recovery_end}")
            logging.info(f"  Final phase: {recovery_end} - Total duration")
            self._debug_logged = True

        if time_point < initial_end:
            return 'initial'
        elif time_point < degradation_end:
            return 'degradation'
        elif time_point < minimum_end:
            return 'minimum'
        elif time_point < recovery_end:
            return 'recovery'
        else:
            return 'final'

# ---------------------- Myelin axon class ----------------------
class MyelinatedAxon:
    """Myelinated axon class, managing axon's myelin parameters and history"""

    def __init__(self, section, num_layers, thickness, g_ratio):
        """Initialize myelinated axon"""
        self.section = section
        self.num_layers = num_layers
        self.thickness = thickness
        self.g_ratio = g_ratio
        
        # Initialize parameter history record
        self.parameters_history = {
            'time': [],
            'thickness': [],
            'num_layers': [],
            'g_ratio': []
        }
        
        # Nature/Science style
        self.style = {
            'colors': {
                'node': '#E64B35',
                'paranode': '#4DBBD5',
                'juxtaparanode': '#00A087',
                'internode': '#3C5488',
                'background': '#F0F0F0'
            },
            'noise_levels': {
                'node': {'mean': 1.0, 'std': 0.15, 'temporal_std': 0.08},
                'paranode': {'mean': 1.0, 'std': 0.12, 'temporal_std': 0.06},
                'juxtaparanode': {'mean': 1.0, 'std': 0.10, 'temporal_std': 0.05},
                'internode': {'mean': 1.0, 'std': 0.08, 'temporal_std': 0.04}
            }
        }
        
        # Initialize random number generator
        self.rng = np.random.RandomState(42)
        
        # Record initial parameters
        self.update_parameters(0, thickness, num_layers, g_ratio)

    def update_parameters(self, time_point, thickness, num_layers, g_ratio):
        """Update axon parameters and record history"""
        if (len(self.parameters_history['time']) == 0 or 
            abs(thickness - self.thickness) > 0.001 or
            num_layers != self.num_layers or
            abs(g_ratio - self.g_ratio) > 0.001):
            
            # Update current parameters
            self.thickness = thickness
            self.num_layers = num_layers
            self.g_ratio = g_ratio
            
            # Record to history
            self.parameters_history['time'].append(time_point)
            self.parameters_history['thickness'].append(thickness)
            self.parameters_history['num_layers'].append(num_layers)
            self.parameters_history['g_ratio'].append(g_ratio)

    def get_style(self):
        """Get style settings"""
        return self.style

# ---------------------- Myelin parameter update function ----------------------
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
                file_path = os.path.join('Section_4', 'neuron_morphologies', 'pyramidal_neuron', file)
                if os.path.exists(file_path):
                    morphology_data['pyramidal'].append(file_path)
                    print(f"Successfully loaded pyramidal morphology: {file_path}")
                else:
                    # Try alternative paths
                    alt_paths = [
                        os.path.join('Section_4', file),
                        os.path.join('.', file),
                        file
                    ]
                    for alt_path in alt_paths:
                        if os.path.exists(alt_path):
                            morphology_data['pyramidal'].append(alt_path)
                            print(f"Successfully loaded pyramidal morphology: {alt_path}")
                            break
            except Exception as e:
                print(f"Error loading pyramidal morphology {file}: {e}")
                
        # Interneuron morphology (choose 1 of 2) - same as Section_6
        interneuron_files = ['TF35-Axo-axonic-cell.CNG.swc', 'DL43j_LK.CNG.swc']
        for file in interneuron_files:
            try:
                file_path = os.path.join('Section_4', 'neuron_morphologies', 'interneuron', file)
                if os.path.exists(file_path):
                    morphology_data['interneuron'].append(file_path)
                    print(f"Successfully loaded interneuron morphology: {file_path}")
                else:
                    # Try alternative paths
                    alt_paths = [
                        os.path.join('Section_4', file),
                        os.path.join('.', file),
                        file
                    ]
                    for alt_path in alt_paths:
                        if os.path.exists(alt_path):
                            morphology_data['interneuron'].append(alt_path)
                            print(f"Successfully loaded interneuron morphology: {alt_path}")
                            break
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
    """Find morphology file, check multiple possible locations - adapted from Section_6"""
    possible_locations = [
        filename,  # Current directory
        os.path.join('.', filename),
        os.path.join('Section_4', filename),  # Section_4 directory
        os.path.join('Section_4', 'neuron_morphologies', 'pyramidal_neuron', filename),
        os.path.join('Section_4', 'neuron_morphologies', 'interneuron', filename),
        os.path.join('..', filename),
        'BC1_1.CNG.swc'  # Backup file
    ]
    
    for path in possible_locations:
        if os.path.exists(path):
            print(f"Found morphology file: {path}")
            return path
    
    print(f"Warning: Morphology file {filename} not found")
    return None

def extract_axon_diameter_from_morph(morph_file):
    """Extract axon diameter from morphology file (from Section_3)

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
            return avg_diameter
        else:
            logging.warning(f"No axon data found in morphology file {morph_file}, using default diameter 1.0μm")
            return 1.0

    except Exception as e:
        logging.error(f"Error extracting axon diameter: {str(e)}, using default diameter 1.0μm")
        return 1.0

def calculate_qd_parameters(internode_length, layers, myelin_index, cell_type='pyramidal'):
    """Unified Q-D model parameter calculation function (updated to match Section_3)"""
    delta_a = 0.5  # Axon surface area coefficient
    
    # Q-D base parameters (different cell types) - from Section_3
    if cell_type == 'interneuron':
        C_m = 1.0  # μF/cm², interneuron
        g_i = 3e-4  # S/cm² - pyramidal default low leak conductance (from Section_3)
    else:  # pyramidal
        C_m = 1.0  # μF/cm², pyramidal
        g_i = 3e-4  # S/cm² - pyramidal default low leak conductance (from Section_3)
    
    # Q-D model formula - equivalent per-area density (remove area terms)
    denominator = myelin_index * layers + 1
    cm = C_m / denominator
    g_pas = g_i / denominator
    
    return cm, g_pas


def layers_to_quandt_davis_myelin_index(num_layers, cell_type='pyramidal'):
    """Layer-index one-to-one mapping (aligned with Section_5_test)."""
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


def safe_mechanism_switch(section, target_mechanism):
    """Safely switch the ion channel mechanism of section, avoid NEURON's tree_changed error
    
    Aligned with Section_3's implementation.
    
    Parameters:
        section: NEURON section object
        target_mechanism: Target mechanism name ('hh' or 'pas')
    """
    try:
        section.push()
        
        # Check current mechanism
        has_hh = hasattr(section(0.5), 'hh')
        has_pas = hasattr(section(0.5), 'pas')
        
        if target_mechanism == 'hh':
            if not has_hh:
                if has_pas:
                    section.uninsert('pas')
                section.insert('hh')
                
        elif target_mechanism == 'pas':
            if not has_pas:
                if has_hh:
                    section.uninsert('hh')
                section.insert('pas')
        
        h.pop_section()
        return True
        
    except Exception as e:
        logging.error(f"Mechanism switch failed: {section.name()}, error: {e}")
        h.pop_section()
        return False


def _sync_cell_axon_from_myelinated_axon(cell, myelinated_axon, label='pre'):
    if cell is None or myelinated_axon is None:
        return
    secs = getattr(myelinated_axon, 'all_axon_sections', None)
    if not secs:
        return
    if not (ENABLE_SECTIONAL_NODE_INTERNODE_CHAIN and getattr(myelinated_axon, 'is_artificial', False)):
        return
    chain = list(secs)
    cell.axon = chain
    if hasattr(cell, 'axons'):
        cell.axons = chain
    try:
        node_idx = _list_ranvier_node_section_indices(chain)
        cell.node_positions = [
            _section_arc_midpoint_um(chain, i) for i in node_idx
        ]
    except Exception:
        pass
    logging.info(
        f"[CV axon sync] {label}: cell.axon -> {len(chain)} sectional segments "
        f"({len(getattr(cell, 'node_positions', []) or [])} HH node positions)"
    )


def _disconnect_morph_axon_from_soma(morphology_sections, chain_sections):
    if not morphology_sections or not chain_sections:
        return
    chain_set = set(chain_sections)
    for sec in morphology_sections:
        try:
            name = sec.name().lower()
        except Exception:
            continue
        if 'axon' not in name or sec in chain_set:
            continue
        try:
            h.disconnect(sec=sec)
        except Exception as exc:
            logging.debug(f"[CV axon sync] disconnect {sec.name()}: {exc}")


def add_myelin(soma, cell_type, myelin_manager, is_tracked=False, morphology_sections=None, cell=None,
                varied_params_dict=None):
    """Improved myelinated axon addition function, respecting original morphology"""
    if cell_type not in ['pyramidal', 'interneuron']:
        return None

    # Calculate initial parameters
    thickness, num_layers, g_ratio, myelin_index = myelin_manager.calculate_myelin_parameters(
        0, cell_type=cell_type, is_tracked_neuron=is_tracked)
    
    # 
    # Check layers returned by calculate_myelin_parameters in add_myelin
    import json
    with open(DEBUG_LOG_PATH, 'a') as f:
        f.write(json.dumps({"hypothesisId": "A", "location": "Section_4_Simulation.py:add_myelin_entry", "message": "Layers from calculate_myelin_parameters in add_myelin", "data": {"num_layers": num_layers, "thickness": thickness, "myelin_index": myelin_index, "cell_type": cell_type}, "timestamp": __import__('time').time()}) + '\n')
    # #endregion

    params = MYELIN_PARAMETERS[SIMULATION_STATE]

    # Find axon sections
    axon_sections = []
    if morphology_sections:
        for sec in morphology_sections:
            if 'axon' in sec.name():
                axon_sections.append(sec)

    # If no axon found, create a default axon
    if not axon_sections:
        axon = h.Section(name=f'axon_{soma.name()}')
        axon.L = 100
        axon.diam = 1
        axon.nseg = num_layers * int(axon.L / params['node_length'])
        axon.connect(soma(1))
        axon_sections = [axon]
        main_axon = axon
        is_artificial_axon = True
    else:
        # Select best axon segment
        sorted_axons = sorted(axon_sections, key=lambda sec: sec.L, reverse=True)
        main_axon = None
        for sec in sorted_axons:
            if sec.L >= 20 and sec.diam <= 3 and sec.L / sec.diam >= 5:
                main_axon = sec
                break
        if main_axon is None:
            main_axon = sorted_axons[0]
        is_artificial_axon = False

    if cell_type == 'interneuron':
        C_m = 1.0
        g_i = 3e-5
    else:
        C_m = 1.0
        g_i = 3e-4

    morph_axon_sections = list(axon_sections)
    # Revision: with the corrected import the axon handed in is the reconstructed initial segment
    # and the chain is laid along the reconstructed main axon from its distal end
    # (revcore.pair_cell.attach_chain): soma -> initial segment -> node/internode chain.
    # In the copied layout the chain starts at soma(1), is as long as the summed length of all
    # SWC axon sections, and every SWC axon section (the initial segment included) is cut off.
    _rev_chain_mode = bool(cell is not None and _rev_pair.has_chain_anchor(cell))
    _rev_diam_source = 'section handed in (as copied)'
    if ENABLE_SECTIONAL_NODE_INTERNODE_CHAIN and main_axon is not None:
        try:
            axon_diameter = float(max(getattr(main_axon, 'diam', 1.0), 0.1))
            if _rev_chain_mode and _rev_flags.pair_myelin_from_morph():
                # calibre of the chain = mean diameter of the reconstructed axon, as in Section_3
                # (the copied code takes the diameter of whichever SWC axon section is longest)
                axon_diameter = float(max(extract_axon_diameter_from_morph(
                    getattr(cell, '_rev_morph_path', None) or getattr(cell, 'morph_file', None)), 0.1))
                _rev_diam_source = 'mean reconstructed axon diameter'
            _rev_diam_before_variation = float(axon_diameter)
            axon_diameter *= S4_AXON_GEOM_SCALE_OVERRIDE
            if varied_params_dict and 'axon_diam_var' in varied_params_dict:
                axon_diameter *= float(varied_params_dict.get('axon_diam_var', 1.0))
                axon_diameter = max(axon_diameter, 0.1)
            if morph_axon_sections:
                total_len = float(max(sum(float(sec.L) for sec in morph_axon_sections), 1.0))
            else:
                total_len = float(max(main_axon.L, params['node_length'] + params['internode_length']))
            internode_len_nominal = _estimate_internode_length_for_cv(
                cell_type, 0, axon_diameter)
            if _rev_chain_mode and _rev_flags.pair_geometry() == 'initial':
                # Revision (NIMG_REV_PAIR_GEOMETRY, default 'initial'): the internode length of the fully myelinated axon, by the
                # rule of the Methods and of Sections 3, 5 and 6 (fibre-diameter factor and optimal cap at 16 / 8 wraps); fixed over
                # the five phases.  'legacy' = the nominal 80 d (30 d) of the copied code, without the fibre-diameter factor.
                internode_len_nominal = _rev_flags.pair_reference_internode_um(cell_type, axon_diameter)
            if varied_params_dict and 'node_spacing_var' in varied_params_dict:
                internode_len_nominal *= float(varied_params_dict.get('node_spacing_var', 1.0))
                internode_len_nominal = max(internode_len_nominal, 1.0)
            node_len_nominal = float(params['node_length'])
            diam = axon_diameter
            chain_secs = []
            cursor = 0.0
            idx = 0
            prev_sec = soma
            if _rev_chain_mode:
                # Length and fit of the chain: NIMG_REV_CHAIN_LENGTH_UM / NIMG_REV_CHAIN_FIT.
                # The geometry is built once; the wrap count acts through cm and g_pas of the
                # internodes (update_myelin_parameters), as in the copied code.
                _rev_tag = str(soma.name())   # pre_soma / post_soma: the same names in every run
                _rev_ch = _rev_pair.attach_chain(
                    cell, node_len=node_len_nominal, internode_len=internode_len_nominal, diam=diam,
                    node_name=lambda i: f"axon_node_{i}_{_rev_tag}",
                    internode_name=lambda i: f"axon_internode_{i}_{_rev_tag}",
                    Ra=_s4_ra(),
                )
                chain_secs = list(_rev_ch["sections"])
                total_len = float(_rev_ch["length"])
                internode_len_nominal = float(_rev_ch["internode_len"])
            while (not _rev_chain_mode) and cursor < total_len - 1e-9:
                node_len = min(node_len_nominal, total_len - cursor)
                node = h.Section(name=f'axon_node_{idx}_{soma.name()}')
                node.L = max(node_len, 1e-3)
                node.diam = diam
                node.nseg = 1
                node.connect(prev_sec(1.0))
                chain_secs.append(node)
                prev_sec = node
                cursor += node_len
                if cursor >= total_len - 1e-9:
                    break

                inter_len = min(internode_len_nominal, total_len - cursor)
                internode = h.Section(name=f'axon_internode_{idx}_{soma.name()}')
                internode.L = max(inter_len, 1e-3)
                internode.diam = diam
                internode.nseg = int(max(3, 2 * int(internode.L / 20.0) + 1))
                internode.connect(prev_sec(1.0))
                chain_secs.append(internode)
                prev_sec = internode
                cursor += inter_len
                idx += 1
            if chain_secs:
                if not _rev_chain_mode:
                    _disconnect_morph_axon_from_soma(morphology_sections, chain_secs)
                axon_sections = chain_secs
                main_axon = chain_secs[0]
                is_artificial_axon = True
                if cell is not None:
                    cell.axon = chain_secs
                    if hasattr(cell, 'axons'):
                        cell.axons = chain_secs
                logging.info(
                    f"[CV chain] {cell_type}: L_total={total_len:.1f} μm, "
                    f"internode_nom={internode_len_nominal:.1f} μm, n_sec={len(chain_secs)}"
                )
                if _rev_chain_mode and isinstance(getattr(cell, 'rev', None), dict):
                    _rev_ais = cell._rev_built.ais
                    cell.rev.update(
                        cell_type=cell_type, myelin_layers_initial=int(num_layers),
                        myelin_index_initial=float(myelin_index),
                        myelin_param_diameter_um=float(diam), diameter_source=_rev_diam_source,
                        diameter_before_variation_um=_rev_diam_before_variation,
                        axon_diam_var=float((varied_params_dict or {}).get('axon_diam_var', 1.0)),
                        node_spacing_var=float((varied_params_dict or {}).get('node_spacing_var', 1.0)),
                        internode_requested_um=float(_rev_ch["nominal_internode_len"]),
                        ais_gnabar=float(_rev_ais(0.5).gnabar_hh), ais_gkbar=float(_rev_ais(0.5).gkbar_hh),
                        ais_gl=float(_rev_ais(0.5).gl_hh), ais_nseg=int(_rev_ais.nseg),
                    )
        except Exception as _e:
            if _rev_chain_mode:
                raise  # no silent fall-back to another axon layout
            print(f"[WARN] failed to build sectional node/internode chain: {type(_e).__name__}: {_e}")

    # Set AIS (first axon segment) parameters - aligned with Section_3
    # Section_3 sets AIS parameters separately before processing other axon segments
    if not ENABLE_SECTIONAL_NODE_INTERNODE_CHAIN and axon_sections and len(axon_sections) > 0:
        ais = axon_sections[0]
        ais.push()
        if not hasattr(ais(0.5), 'hh'):
            ais.insert('hh')
        
        # Set AIS parameters based on cell type and myelin layers (aligned with Section_3)
        # For 0-layer (unmyelinated) axons, reduce AIS sodium density to ensure slower conduction
        if num_layers == 0:
            # Unmyelinated axon: reduce AIS sodium density for slower conduction
            if cell_type == 'interneuron':
                ais_gnabar = 0.12  # Reduced to ensure slower than myelinated (1.0)
                ais_gkbar = 0.3
            else:  # pyramidal
                ais_gnabar = 0.5  # Reduced to ensure slower than myelinated (0.8)
                ais_gkbar = 0.3
        else:
            # Myelinated axon: standard AIS parameters (aligned with Section_3)
            if cell_type == 'interneuron':
                ais_gnabar = 1.0  # Significantly increase interneuron AIS sodium channel density
                ais_gkbar = 0.3   # Significantly decrease interneuron AIS potassium channel density
            else:  # pyramidal
                ais_gnabar = 0.8  # Slightly decrease AIS sodium channel density
                ais_gkbar = 0.3   # Slightly decrease AIS potassium channel density
        
        _na_scale = _non_soma_na_scale_for(cell_type)
        for seg in ais:
            seg.hh.gnabar = ais_gnabar * _na_scale
            seg.hh.gkbar = ais_gkbar
            seg.hh.gl = 0.001   # Adjust leak conductance
            seg.cm = 1.0  # Standard membrane capacitance
        
        # 
        # Check AIS parameters after setup
        import json
        with open(DEBUG_LOG_PATH, 'a') as f:
            f.write(json.dumps({"hypothesisId": "B", "location": "Section_4_Simulation.py:add_myelin_ais", "message": "AIS parameters set in add_myelin", "data": {"ais_gnabar": ais_gnabar, "ais_gkbar": ais_gkbar, "num_layers": num_layers, "cell_type": cell_type}, "timestamp": __import__('time').time()}) + '\n')
        # #endregion
        h.pop_section()
    
    # Apply myelination to all axon segments
    for axon in axon_sections:
        base_Ra = _s4_ra()
        
        axon.Ra = base_Ra

        if ENABLE_SECTIONAL_NODE_INTERNODE_CHAIN:
            sec_name = axon.name().lower()
            is_node_sec = ('_node_' in sec_name) or sec_name.startswith('axon_node')
            _na_scale = _non_soma_na_scale_for(cell_type)
            if is_node_sec:
                safe_mechanism_switch(axon, 'hh')
                for seg in axon:
                    if num_layers == 0:
                        base_gnabar = 0.10 if cell_type == 'interneuron' else 0.8
                    else:
                        base_gnabar = AXON_NODE_GNABAR_INTERNEURON if cell_type == 'interneuron' else _effective_pyramidal_ranvier_gnabar(num_layers)
                    seg.gnabar_hh = base_gnabar * _na_scale
                    seg.gkbar_hh = 0.3
                    seg.gl_hh = 0.001
                    seg.cm = 1.0
            else:
                safe_mechanism_switch(axon, 'pas')
                for seg in axon:
                    denominator = myelin_index * num_layers + 1
                    seg.cm = C_m / denominator
                    seg.g_pas = g_i / denominator
                    seg.e_pas = -65
            continue
        
        # Skip AIS (first axon segment) as it's already handled above
        if axon == axon_sections[0]:
            continue
        
        # ============ Aligned with Section_3: per-section mechanism switching ============
        # Determine if this section contains a node (based on position in the axon)
        # Section_3 uses node_positions to check if section overlaps with any node
        # Here we use a simplified approach: check if section midpoint is near a node position
        
        section_midpoint = sum(sec.L for sec in axon_sections[:axon_sections.index(axon)]) + axon.L / 2
        node_spacing = params['node_length'] + params['internode_length']
        
        # Check if section contains a node (within node_length of a node position)
        nearest_node_pos = round(section_midpoint / node_spacing) * node_spacing
        distance_to_node = abs(section_midpoint - nearest_node_pos)
        contains_node = distance_to_node < params['node_length'] + axon.L / 2
        
        # For unmyelinated axons (0 layers), all sections should use HH mechanism
        if num_layers == 0:
            contains_node = True
        
        if contains_node:
            # Node section - use HH mechanism (aligned with Section_3)
            safe_mechanism_switch(axon, 'hh')
            
            if cell_type == 'interneuron':
                base_gnabar = 0.10 if num_layers == 0 else 0.75
                base_gkbar = 0.3
                base_gl = 0.001
            else:  # pyramidal
                base_gnabar = 0.8 if num_layers == 0 else _effective_pyramidal_ranvier_gnabar(num_layers)
                base_gkbar = 0.3
                base_gl = 0.001
            
            for seg in axon:
                seg.hh.gnabar = base_gnabar * _na_scale
                seg.hh.gkbar = base_gkbar
                seg.hh.gl = base_gl
                seg.cm = 1.0
        else:
            # Internode section - use PAS mechanism (aligned with Section_3)
            safe_mechanism_switch(axon, 'pas')
            
            # Calculate Q-D parameters for internode
            axon_diameter = getattr(axon, 'diam', 1.0)
            
            if cell_type == 'interneuron':
                internode_coefficient = 30.0
            else:
                internode_coefficient = 80.0
            
            internode_length = internode_coefficient * axon_diameter
            
            # Scale internode length with total fiber diameter
            if num_layers > 0 and thickness > 0:
                total_diameter = axon_diameter + 2 * thickness
                diameter_ratio = total_diameter / axon_diameter
                internode_length = internode_length * diameter_ratio

                if ENABLE_INTERNODE_OPTIMAL_CAP:
                    optimal_internode_length = _optimal_internode_length(axon_diameter, num_layers)
                    if internode_length > optimal_internode_length:
                        scaled_value = internode_length
                        internode_length = optimal_internode_length
                        logging.info(
                            f"Applied optimal internode length cap: {optimal_internode_length:.2f}μm "
                            f"(uncapped={scaled_value:.2f}μm, layers={num_layers}, D/d={diameter_ratio:.2f})"
                        )

                max_internode_length = 500.0
                if internode_length > max_internode_length:
                    logging.warning(
                        f"Internode length {internode_length:.2f}um exceeds hard limit {max_internode_length}um, capping it. "
                        f"(axon_diam={axon_diameter:.2f}um, thickness={thickness:.2f}um, "
                        f"total_diam={total_diameter:.2f}um, ratio={diameter_ratio:.2f}, "
                        f"base_length={internode_coefficient * axon_diameter:.2f}um, layers={num_layers})"
                    )
                    internode_length = max_internode_length
            
            cm, g_pas_val = calculate_qd_parameters(internode_length, num_layers, myelin_index, cell_type)
            
            for seg in axon:
                seg.cm = cm
                seg.pas.g = g_pas_val
                seg.pas.e = -65  # Resting potential for passive membrane (aligned with Section_3)

    if _rev_chain_mode and isinstance(getattr(cell, 'rev', None), dict) and getattr(cell, '_rev_chain', None):
        # Revision: membrane parameters of the chain as they stand after the loop above (t = 0)
        try:
            _rev_n0 = cell._rev_chain["nodes"][0]
            cell.rev.update(
                node_gnabar=float(_rev_n0(0.5).gnabar_hh), node_gkbar=float(_rev_n0(0.5).gkbar_hh),
                node_gl=float(_rev_n0(0.5).gl_hh), node_el_mV=float(_rev_n0(0.5).el_hh),
                node_cm=float(_rev_n0(0.5).cm), node_L_um=float(_rev_n0.L), node_Ra=float(_rev_n0.Ra),
                node_nseg=int(_rev_n0.nseg),
            )
            if cell._rev_chain["internodes"]:
                _rev_i0 = cell._rev_chain["internodes"][0]
                cell.rev.update(
                    internode_cm_initial=float(_rev_i0(0.5).cm), internode_g_pas_initial=float(_rev_i0(0.5).g_pas),
                    internode_e_pas_mV=float(_rev_i0(0.5).e_pas), internode_nseg=int(_rev_i0.nseg),
                    internode_Ra=float(_rev_i0.Ra), internode_L_um=float(_rev_i0.L),
                )
        except Exception as _rev_e:
            logging.warning(f"[REV] chain parameter summary failed: {_rev_e}")

    # Create MyelinatedAxon object
    myelinated_axon = MyelinatedAxon(main_axon, num_layers, thickness, g_ratio)
    myelinated_axon.cell_type = cell_type
    myelinated_axon.is_tracked = is_tracked
    myelinated_axon.all_axon_sections = axon_sections
    myelinated_axon.is_artificial = is_artificial_axon

    return myelinated_axon

def update_myelin_parameters(axon, myelin_manager, time_point, is_tracked=False):
    """Update axon's myelin parameters and record history"""
    thickness, new_layers, g_ratio, myelin_index = myelin_manager.calculate_myelin_parameters(
        time_point, cell_type=axon.cell_type, is_tracked_neuron=is_tracked)
    
    axon.update_parameters(time_point, thickness, new_layers, g_ratio)
    
    params = MYELIN_PARAMETERS[SIMULATION_STATE]
    
    # Update AIS (first axon segment) parameters - aligned with Section_3
    # Section_3 sets AIS parameters separately before processing other axon segments
    if (
        not ENABLE_SECTIONAL_NODE_INTERNODE_CHAIN
        and axon.all_axon_sections
        and len(axon.all_axon_sections) > 0
    ):
        ais = axon.all_axon_sections[0]
        ais.push()
        if not hasattr(ais(0.5), 'hh'):
            ais.insert('hh')
        
        # Set AIS parameters based on cell type and myelin layers (aligned with Section_3)
        # For 0-layer (unmyelinated) axons, reduce AIS sodium density to ensure slower conduction
        if new_layers == 0:
            # Unmyelinated axon: reduce AIS sodium density for slower conduction
            if axon.cell_type == 'interneuron':
                ais_gnabar = 0.12  # Reduced to ensure slower than myelinated (1.0)
                ais_gkbar = 0.3
            else:  # pyramidal
                ais_gnabar = 0.5  # Reduced to ensure slower than myelinated (0.8)
                ais_gkbar = 0.3
        else:
            # Myelinated axon: standard AIS parameters (aligned with Section_3)
            if axon.cell_type == 'interneuron':
                ais_gnabar = 1.0  # Significantly increase interneuron AIS sodium channel density
                ais_gkbar = 0.3   # Significantly decrease interneuron AIS potassium channel density
            else:  # pyramidal
                ais_gnabar = 0.8  # Slightly decrease AIS sodium channel density
                ais_gkbar = 0.3   # Slightly decrease AIS potassium channel density
        
        _na_scale = _non_soma_na_scale_for(axon.cell_type)
        for seg in ais:
            seg.hh.gnabar = ais_gnabar * _na_scale
            seg.hh.gkbar = ais_gkbar
            seg.hh.gl = 0.001   # Adjust leak conductance
            seg.cm = 1.0  # Standard membrane capacitance
        h.pop_section()
    
    if axon.cell_type == 'interneuron':
        C_m = 1.0
        g_i = 3e-5
    else:
        C_m = 1.0
        g_i = 3e-4

    for section in axon.all_axon_sections:
        if ENABLE_SECTIONAL_NODE_INTERNODE_CHAIN:
            sec_name = section.name().lower()
            is_node_sec = ('_node_' in sec_name) or sec_name.startswith('axon_node')
            _na_scale = _non_soma_na_scale_for(axon.cell_type)
            if is_node_sec:
                safe_mechanism_switch(section, 'hh')
                for seg in section:
                    if new_layers == 0:
                        base_gnabar = 0.10 if axon.cell_type == 'interneuron' else 0.8
                    else:
                        base_gnabar = AXON_NODE_GNABAR_INTERNEURON if axon.cell_type == 'interneuron' else _effective_pyramidal_ranvier_gnabar(new_layers)
                    seg.gnabar_hh = base_gnabar * _na_scale
                    seg.gkbar_hh = 0.3
                    seg.gl_hh = 0.001
                    seg.cm = 1.0
            else:
                safe_mechanism_switch(section, 'pas')
                for seg in section:
                    denominator = myelin_index * new_layers + 1.0
                    seg.cm = C_m / denominator
                    seg.g_pas = g_i / denominator
                    seg.e_pas = -65
            continue

        # Skip AIS (first axon segment) as it's already handled above
        if section == axon.all_axon_sections[0]:
            # Still update Ra for AIS
            base_Ra = _s4_ra()
            section.Ra = base_Ra
            continue
        
        base_Ra = _s4_ra()
        section.Ra = base_Ra
        
        # ============ Aligned with Section_3: per-section mechanism switching ============
        # Determine if this section contains a node (based on position in the axon)
        section_idx = axon.all_axon_sections.index(section)
        section_midpoint = sum(sec.L for sec in axon.all_axon_sections[:section_idx]) + section.L / 2
        node_spacing = params['node_length'] + params['internode_length']
        
        nearest_node_pos = round(section_midpoint / node_spacing) * node_spacing
        distance_to_node = abs(section_midpoint - nearest_node_pos)
        contains_node = distance_to_node < params['node_length'] + section.L / 2
        
        # For unmyelinated axons (0 layers), all sections should use HH mechanism
        if new_layers == 0:
            contains_node = True
        
        if contains_node:
            # Node section - use HH mechanism
            safe_mechanism_switch(section, 'hh')
            
            if axon.cell_type == 'interneuron':
                base_gnabar = 0.10 if new_layers == 0 else 0.75
                base_gkbar = 0.3
                base_gl = 0.001
            else:  # pyramidal
                base_gnabar = 0.8 if new_layers == 0 else _effective_pyramidal_ranvier_gnabar(new_layers)
                base_gkbar = 0.3
                base_gl = 0.001
            
            for seg in section:
                seg.hh.gnabar = base_gnabar * _na_scale
                seg.hh.gkbar = base_gkbar
                seg.hh.gl = base_gl
                seg.cm = params['base_cm']
        else:
            # Internode section - use PAS mechanism
            safe_mechanism_switch(section, 'pas')
            
            axon_diameter = getattr(section, 'diam', 1.0)
            
            if axon.cell_type == 'interneuron':
                internode_coefficient = 30.0
            else:
                internode_coefficient = 80.0
            
            internode_length = internode_coefficient * axon_diameter
            
            if new_layers > 0 and thickness > 0:
                total_diameter = axon_diameter + 2 * thickness
                diameter_ratio = total_diameter / axon_diameter
                internode_length = internode_length * diameter_ratio

                if ENABLE_INTERNODE_OPTIMAL_CAP:
                    optimal_internode_length = _optimal_internode_length(axon_diameter, new_layers)
                    if internode_length > optimal_internode_length:
                        scaled_value = internode_length
                        internode_length = optimal_internode_length
                        logging.info(
                            f"Applied optimal internode length cap: {optimal_internode_length:.2f}μm "
                            f"(uncapped={scaled_value:.2f}μm, layers={new_layers}, D/d={diameter_ratio:.2f})"
                        )

                max_internode_length = 500.0
                if internode_length > max_internode_length:
                    logging.warning(
                        f"Internode length {internode_length:.2f}um exceeds hard limit {max_internode_length}um, capping it. "
                        f"(axon_diam={axon_diameter:.2f}um, thickness={thickness:.2f}um, "
                        f"total_diam={total_diameter:.2f}um, ratio={diameter_ratio:.2f}, "
                        f"base_length={internode_coefficient * axon_diameter:.2f}um, layers={new_layers})"
                    )
                    internode_length = max_internode_length
            
            cm, g_pas_val = calculate_qd_parameters(internode_length, new_layers, myelin_index, axon.cell_type)
            
            for seg in section:
                seg.cm = cm
                seg.pas.g = g_pas_val
                seg.pas.e = -65  # Resting potential for passive membrane

# ---------------------- Simulation configuration class ----------------------
class SimConfig:
    """Simulation configuration class"""

    def __init__(self, model_type='detailed', save_dir='results'):
        self.model_type = model_type
        self.save_dir = save_dir
        
        # Load morphology files using the new function
        self.morphology_data = load_morphology_files()
        
        # Keep backward compatibility
        self.morph_files = {
            'pyramidal': [os.path.basename(f) for f in self.morphology_data.get('pyramidal', [])],
            'interneuron': [os.path.basename(f) for f in self.morphology_data.get('interneuron', [])]
        }
        
        # Current selected morphology file
        self.current_pre_morph_file = None
        self.current_post_morph_file = None

        # Modify simulation parameters (aligned with Section_3)
        self.sim_time = SIMULATION_PARAMS['total_time']
        # [REV] NIMG_REV_DT: integration step of the fixed-step run (unset = 0.025 ms as copied)
        self.dt = _rev_flags.integration_dt(SIMULATION_PARAMS['dt'])
        self.v_init = SIMULATION_PARAMS['v_init']  # Aligned with Section_3: -70 mV

        # Stimulation parameters will be set dynamically based on neuron type using global constants
        # Default values (will be overridden by neuron-type-specific values)
        self.stim_dur = STIM_DUR_PYRAMIDAL  # Default to pyramidal, will be updated based on pre_type
        self.stim_amp = STIM_AMP_PYRAMIDAL  # Default to pyramidal, will be updated based on pre_type
        self.stim_start = 100  # ms, aligned with Section_3 stimulation time
        
        # Modify paired stimulation time (for reference, actual times set in setup_stimulation_timepoints)
        # ISI = 10 ms to match Section 3
        self.paired_stim = {
            'first': 60,   # First stimulation time
            'second': 80,  # Second stimulation time
            'third': 90    # Third stimulation time (10 ms after second, matching Section 3)
        }

        # Synapse parameters (updated to match Section_3)
        self.syn_params = SYN_PARAMS

        # Remove duplicate morph_files definition

        # Ion channel parameters (updated to match Section_3)
        self.ion_channel_params = ION_CHANNEL_PARAMS
        

        # Set stimulation timepoints
        self.setup_stimulation_timepoints()

        # Add PSP detection parameters
        self.psp_detection = {
            'min_amplitude': 0.1,        # Minimum PSP amplitude (mV)
            'response_window': 50,       # Response window (ms)
            'baseline_window': [-10, -1] # Baseline window (relative to stimulation time)
        }
        
        # Expose connection_weights as synapse_weights for use when creating synapses
        self.synapse_weights = self.syn_params['connection_weights']

    def calculate_internode_length(self, axon_diameter, cell_type='pyramidal'):
        """Calculate internode length based on axon diameter and cell type (from Section_3)

        Parameters:
        axon_diameter (float): Axon diameter in μm
        cell_type (str): Cell type ('pyramidal' or 'interneuron')

        Returns:
        float: Internode length in μm
        """
        if cell_type == 'interneuron':
            internode_coefficient = 30.0
        else:  # pyramidal
            internode_coefficient = 80.0
        
        return internode_coefficient * axon_diameter


    def setup_stimulation_timepoints(self):
        """Set stimulation timepoints, making second/third stimulation produce overlapping PSP"""
        # Create temporary myelin manager to get phase information
        myelin_manager = MyelinDynamics()
        # Get phase timepoints, must call get_phase_times method
        phase_durations = myelin_manager.get_phase_times(myelin_manager.simulation_params['total_time'])

        # Save stimulation timepoints
        self.stim_timepoints = {}

        # Calculate start and end times for each phase
        current_time = 0
        phase_timepoints = {}
        for phase in ['initial', 'degradation', 'minimum', 'recovery', 'final']:
            phase_key = f'{phase}_phase'
            duration = phase_durations[phase_key]
            phase_timepoints[phase] = {
                'start': current_time,
                'end': current_time + duration,
                'duration': duration
            }
            current_time += duration

        # Set 3 stimulations for each phase
        for phase, phase_info in phase_timepoints.items():
            phase_start = phase_info['start']
            phase_duration = phase_info['duration']

            # First stimulation: near phase start (10%), produce independent PSP
            stim1 = phase_start + 0.1 * phase_duration

            # Second stimulation: in the middle of the phase (45%)
            stim2 = phase_start + 0.45 * phase_duration

            # Third stimulation: immediately after the second stimulation (10ms interval), ensure overlapping PSP
            # PSP duration is approximately 4-5 times tau2, our tau2=8ms, so PSP lasts 32-40ms
            # Set 10ms interval to match Section 3 and ensure overlap
            stim3 = stim2 + 10  # 10ms after the second stimulation, PSP is still decaying

            self.stim_timepoints[phase] = [stim1, stim2, stim3]

# ---------------------- Neuron creation function ----------------------
class DetailedCell:
    """Detailed morphology neuron base class"""

    def __init__(self, morph_file, condition):
        """Initialize DetailedCell"""
        self.morph_file = morph_file
        self.condition = condition
        self.sections = {}
        self.soma = None
        self.axon = []
        self.dend = []
        self.all_sections = []
        _morph_basename = os.path.basename(morph_file)
        self.is_interneuron = any(tag in _morph_basename for tag in ('BC', 'DL', 'TF', 'LK'))
        self.cell_type = 'interneuron' if self.is_interneuron else 'pyramidal'

    def create_sections(self):
        """Create neuron sections from SWC file"""
        swc_data = []
        try:
            # First try to find various possible paths - updated to match Section_6 structure
            search_paths = [
                self.morph_file,  # Use provided path directly
                os.path.join(_ROOT_S4, self.morph_file),  # Same directory as script
                os.path.join(_ROOT_S4, 'neuron_morphologies', 'pyramidal_neuron', self.morph_file),  # Section_4 neuron_morphologies subdirectory
                os.path.join(_ROOT_S4, 'neuron_morphologies', 'interneuron', self.morph_file),  # Section_4 neuron_morphologies subdirectory
                os.path.join(_ROOT_S4, 'morphologies', self.morph_file),  # morphologies subdirectory
                os.path.join(_ROOT_S4, '..', 'morphologies', self.morph_file),  # parent directory's morphologies
                os.path.join(_ROOT_S4, '..', 'Section_1_Project', self.morph_file)  # Section_1 directory
            ]

            found_file = None
            for path in search_paths:
                if os.path.exists(path):
                    found_file = path
                    logging.info(f"Found morphology file: {path}")
                    break

            if found_file is None:
                raise FileNotFoundError(f"Cannot find morphology file: {self.morph_file}")

            # Read SWC file
            with open(found_file, 'r') as f:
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

            # Organize points by parent ID
            points_by_parent = {}
            for point in swc_data:
                parent = point['parent']
                if parent not in points_by_parent:
                    points_by_parent[parent] = []
                points_by_parent[parent].append(point)

            # Create sections and add 3D points
            section_dict = {}
            for point in swc_data:
                if point['index'] not in section_dict:
                    if point['type'] == 1:  # soma
                        if self.soma is None:
                            sec = h.Section(name='soma')
                            self.soma = sec
                            self.all_sections.append(sec)
                            section_dict[point['index']] = sec
                        sec = self.soma
                    elif point['type'] in [3, 4]:  # dendrite
                        sec = h.Section(name=f'dend_{len(self.dend)}')
                        self.dend.append(sec)
                        self.all_sections.append(sec)
                        section_dict[point['index']] = sec
                    elif point['type'] == 2:  # axon
                        sec = h.Section(name=f'axon_{len(self.axon)}')
                        self.axon.append(sec)
                        self.all_sections.append(sec)
                        section_dict[point['index']] = sec

                    # Add current point and all its child points' 3D coordinates
                    sec.push()
                    h.pt3dclear()
                    # Add parent point (if exists)
                    if point['parent'] >= 0:
                        parent_point = next((p for p in swc_data if p['index'] == point['parent']), None)
                        if parent_point:
                            h.pt3dadd(parent_point['x'], parent_point['y'], parent_point['z'],
                                      parent_point['radius']*2)

                    # Add current point
                    h.pt3dadd(point['x'], point['y'], point['z'], point['radius']*2)

                    # Add child points
                    if point['index'] in points_by_parent:
                        for child in points_by_parent[point['index']]:
                            h.pt3dadd(child['x'], child['y'], child['z'], child['radius']*2)
                    h.pop_section()

            # Connect sections
            for point in swc_data:
                if point['parent'] >= 0:
                    child_sec = section_dict.get(point['index'])
                    parent_sec = section_dict.get(point['parent'])
                    if child_sec and parent_sec and child_sec != parent_sec:
                        child_sec.connect(parent_sec(1))

        except Exception as e:
            logging.error(f"Error reading SWC file: {str(e)}")
            traceback.print_exc()

    def set_passive(self):
        """Set passive electrical properties"""
        _ra = _s4_ra()
        for sec in self.all_sections:
            sec.Ra = _ra  # Axial resistance (Ω·cm)
            sec.cm = 1  # Membrane capacitance (μF/cm²)

    def set_active(self):
        """Set active electrical properties (updated to match Section_3)"""
        for sec in self.all_sections:
            sec.insert('hh')
            
            is_ais = (hasattr(self, 'axon') and len(self.axon) > 0 and sec == self.axon[0])
            
            if is_ais:
                if self.is_interneuron:
                    sec.gnabar_hh = 1.0 * NON_SOMA_NA_SCALE_INTERNEURON
                    sec.gkbar_hh = 0.3
                else:
                    sec.gnabar_hh = 0.8 * NON_SOMA_NA_SCALE_PYRAMIDAL
                    sec.gkbar_hh = 0.3
                sec.gl_hh = 0.001
            else:
                if self.is_interneuron:
                    # Intermediate neurons - use Section_3 parameters (aligned with ION_CHANNEL_PARAMS)
                    sec.gnabar_hh = 0.75
                    sec.gkbar_hh = 0.3
                    sec.gl_hh = 0.001
                    sec.el_hh = -60
                else:
                    # Pyramidal neurons - use Section_3 parameters (aligned with ION_CHANNEL_PARAMS)
                    sec.gnabar_hh = 1.2 * S4_GNABAR_SCALE_OVERRIDE
                    sec.gkbar_hh = 0.35 * S4_GKBAR_SCALE_OVERRIDE
                    sec.gl_hh = 0.001
                    sec.el_hh = -60


def _rev_resolve_morph_path(morph_file):
    """Morphology file on disk; same search order as DetailedCell.create_sections."""
    for path in (
        morph_file,
        os.path.join(_ROOT_S4, morph_file),
        os.path.join(_ROOT_S4, 'neuron_morphologies', 'pyramidal_neuron', morph_file),
        os.path.join(_ROOT_S4, 'neuron_morphologies', 'interneuron', morph_file),
        os.path.join(_ROOT_S4, 'morphologies', morph_file),
        os.path.join(_ROOT_S4, '..', 'morphologies', morph_file),
        os.path.join(_ROOT_S4, '..', 'Section_1_Project', morph_file),
    ):
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Cannot find morphology file: {morph_file}")


def create_detailed_cell(morph_file, condition, config, section_prefix=''):
    """Create neuron with detailed morphology"""
    if _rev_flags.fixed_import():
        # Revision: one section per unbranched run of the reconstruction, lengths and areas as in
        # the file, every dendrite and the axon connected to the soma; the axon is the
        # reconstructed initial segment (add_myelin attaches the node/internode chain to its
        # distal end).  Membrane parameters: DetailedCell.set_passive / set_active, unchanged
        # (the initial segment is cell.axon[0] and receives the AIS values there).
        # NIMG_REV_FIXED_IMPORT=0 restores DetailedCell.create_sections (one section per SWC
        # point, drawn through its parent, itself and all its children; only the first soma
        # point is registered, so whatever hangs on a later soma point is never connected).
        _rev_path = _rev_resolve_morph_path(morph_file)
        cell = _rev_pair.build(
            _rev_path, prefix=section_prefix,
            Ra=_s4_ra(), cm=1.0)
        _rev_base = os.path.basename(_rev_path)
        cell.morph_file = morph_file
        cell._rev_morph_path = _rev_path
        cell.condition = condition
        cell.sections = {}
        cell.is_interneuron = any(tag in _rev_base for tag in ('BC', 'DL', 'TF', 'LK'))
        cell.cell_type = 'interneuron' if cell.is_interneuron else 'pyramidal'
        DetailedCell.set_passive(cell)
        DetailedCell.set_active(cell)
        # set_active leaves the leak reversal of the initial segment at the hh default (-54.3 mV);
        # in the copied layout that section is cut off and never matters.  Here it is in the
        # conduction path and takes the value Section_3 gives its initial segment (-60 mV, the
        # value of the soma and the dendrites before the resting-potential step).
        for _rev_sec in cell.axon[:1]:
            _rev_sec.el_hh = -60.0
        cell.rev['ais_el_hh_mV'] = -60.0
        logging.info(f"[REV] imported {_rev_base}: {cell.rev}")
        return cell

    cell = DetailedCell(morph_file, condition)

    # Set cell properties
    cell.create_sections()
    cell.set_passive()
    cell.set_active()

    logging.info(f"Created cell: {len(cell.all_sections)} sections, axon segments: {len(cell.axon)}")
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
    cell.is_interneuron = 'BC' in filename or 'DL' in filename or 'TF' in filename
    cell.cell_type = 'interneuron' if cell.is_interneuron else 'pyramidal'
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

    for sec in cell.all_sections:
        sec.Ra = _s4_ra()
        sec.cm = 1
        sec.insert('hh')
        if cell.is_interneuron:
            sec.gnabar_hh = 0.75 if sec == cell.soma else 0.75 * NON_SOMA_NA_SCALE_INTERNEURON
            sec.gkbar_hh = 0.3
            sec.gl_hh = 0.001
            sec.el_hh = -60
        else:
            sec.gnabar_hh = (1.2 if sec == cell.soma else 1.2 * NON_SOMA_NA_SCALE_PYRAMIDAL) * S4_GNABAR_SCALE_OVERRIDE
            sec.gkbar_hh = 0.35 * S4_GKBAR_SCALE_OVERRIDE
            sec.gl_hh = 0.001
            sec.el_hh = -60

    logging.info(
        f"[BALL_STICK] Created cell: sections={len(cell.all_sections)}, "
        f"type={'interneuron' if cell.is_interneuron else 'pyramidal'}"
    )
    return cell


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

        # Synapse-layer design: if ECS layer is assigned, use a representative z in that layer
        layer_override = getattr(cell, 'ecs_layer_override', None)
        if layer_override in ('SO', 'SP', 'SR', 'SLM'):
            layer_midpoints = {
                'SO': -187.5,
                'SP': -87.5,
                'SR': 62.5,
                'SLM': 212.5,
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


def get_dendrite_z_coordinate(cell):
    """Get z coordinate of a dendrite section from NEURON cell object
    Returns the z coordinate of the first available dendrite section (middle point)
    Most dendrites are in SR layer, which is where most synapses are located
    
    Parameters:
        cell: NEURON cell object
    
    Returns:
        float or None: z coordinate (μm) or None if not available
    """
    try:
        if cell is None:
            return None
        
        dend = getattr(cell, 'dend', None)
        if dend is None:
            return None
        
        # Get first dendrite section
        if isinstance(dend, list):
            if len(dend) == 0:
                return None
            dend_section = dend[0]  # Use first dendrite
        else:
            dend_section = dend
        
        dend_section.push()
        n3d = int(h.n3d())
        if n3d > 0:
            # Get z coordinate of middle point (0.5 location)
            mid_point_idx = n3d // 2
            z_coord = h.z3d(mid_point_idx)
            h.pop_section()
            return z_coord
        else:
            h.pop_section()
            return None
    except Exception as e:
        logging.warning(f"Error getting dendrite z coordinate: {e}")
        return None


def determine_ca1_layer(z_position):
    return determine_ca1_layer_short(z_position)


def get_layer_specific_ecs_volume_increase(layer, myelin_layers=None, cell_type=None, repeat_index=None):
    """Get layer-specific ECS volume increase factor for demyelination
    
    When repeat_index is given (0-based): read from Section_1/Simulation_{repeat_index+1}_{layer}_New/ecs_volume_data.json
    only. Legacy non-_New per-run folders are not used.
    When repeat_index is None: try legacy Section_1/ecs_volume_data.json for backward compatibility.
    If not available, falls back to empirical formula based on pathological studies.
    
    Legacy single-run reader (repeat_index+1). Mechanism 1 uses compute_ecs_volume_factor_for_mech1
    (MY+ / MY- + log layer mapping); kept for diagnostics only.
    
    Parameters:
        layer (str): CA1 layer name ('SO', 'SP', 'SR', or 'SLM'). Raises RuntimeError if 'unknown'.
        myelin_layers (int, optional): Current myelin layer number (for logging/debugging)
        cell_type (str, optional): Cell type ('pyramidal' or 'interneuron', for logging/debugging)
        repeat_index (int, optional): 0-based repeat index; if not None, load from Simulation_{repeat_index+1}_{layer}/
    
    Returns:
        float: Maximum ECS volume increase factor (e.g., 1.35 = 35% increase from 2 layers to 16/8 layers)
    
    Raises:
        RuntimeError: If layer is 'unknown' or if partial ECS data is found for a Section 1 run
                      (some but not all 4 layers have JSON files).
    """
    if repeat_index is None:
        repeat_index = globals().get('_ECS_REPEAT_INDEX')
    import os
    import json
    script_dir = _ROOT_S4
    section_1_dir = _SECTION1_DIR_FOR_ECS
    
    layer_name_map = {
        'SR': 'stratum_radiatum',
        'SP': 'pyramidal_layer',
        'SO': 'stratum_oriens',
        'SLM': 'stratum_lacunosum',
    }
    
    if layer == 'unknown':
        raise RuntimeError(
            f"[Section 4] Cannot determine ECS volume increase: layer is 'unknown' "
            f"(z_position could not be determined). The simulation must abort. "
            f"myelin_layers={myelin_layers}, cell_type={cell_type}, repeat_index={repeat_index}"
        )
    
    section_1_layer = layer_name_map.get(layer, 'stratum_radiatum')
    
    if repeat_index is not None:
        sim_i = repeat_index + 1
        try:
            ecs_volume_factor = load_ecs_volume_factor_from_new_run(
                section_1_dir, sim_i, section_1_layer, layer_name_map
            )
        except RuntimeError:
            raise
        except (json.JSONDecodeError, OSError, KeyError, TypeError, ValueError) as e:
            raise RuntimeError(
                f"[Section 4] Failed to read ECS volume data from Section 1 run {sim_i} (_New only): {e}"
            ) from e
        layer_info = f" (layer: {section_1_layer}, repeat_index: {repeat_index}, sim: {sim_i}"
        if myelin_layers is not None:
            layer_info += f", myelin_layers: {myelin_layers}"
        if cell_type is not None:
            layer_info += f", cell_type: {cell_type}"
        layer_info += ")"
        logging.info(
            f"[Section 4] Using ECS volume factor from Section 1 run {sim_i} (_New): {ecs_volume_factor:.4f}{layer_info}"
        )
        return float(ecs_volume_factor)

    ecs_data_file = os.path.join(section_1_dir, 'ecs_volume_data.json')
    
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
                    logging.info(f"[Section 4] Using ECS volume factor from Section 1 (legacy): {ecs_volume_factor:.4f}{layer_info}")
                    return float(ecs_volume_factor)
        except (json.JSONDecodeError, IOError, KeyError) as e:
            logging.warning(f"[Section 4] Failed to read ECS volume data from Section 1: {e}, using fallback")
    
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
    logging.info(f"[Section 4] Using fallback ECS volume factor: {fallback_factor:.4f}{layer_info}")
    return fallback_factor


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
MECH1_ECS_ABSOLUTE_MAX_DILUTION = 0.5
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

NETCON_ALLOW_SOMA_FALLBACK = False
ENABLE_SECTIONAL_NODE_INTERNODE_CHAIN = True
NETCON_DISABLE_THRESHOLD_MV = 200.0


def _mech1_ecs_conc_norm(concentration_factor, max_volume_factor):
    """Map ECS dilution to [0, 1] using absolute or legacy relative mode (Section_3)."""
    dilution = max(0.0, float(1.0 - concentration_factor))
    mode = str(MECH1_ECS_NORM_MODE).strip().lower()
    if mode == "relative":
        if max_volume_factor <= 1.0 + 1e-12:
            return 0.0
        denom = 1.0 - 1.0 / max_volume_factor
        if abs(denom) < 1e-15:
            return 0.0
        return max(0.0, min(1.0, dilution / denom))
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
    
    Now considers layer-specific ECS volume increases (pathological range: 3%-35%):
    - SR layer: Higher myelin density → larger ECS increase (35% = maximum)
    - SP layer: Lower myelin density (mostly cell bodies) → smaller ECS increase (3% = minimum)
    - SO/SLM layers: Medium ECS increase (15%)
    
    Parameters:
        myelin_layers (int): Number of myelin layers (0 = fully demyelinated, 20 = normal)
        base_e_rev (float): Base reversal potential (mV) for normal myelination
        pre_type (str): Presynaptic neuron type ('pyramidal' or 'interneuron')
        pre_cell: Pre-synaptic neuron (optional; layer fallback, aligned with Section_3)
        post_cell: Post-synaptic neuron object (optional, used as fallback for CA1 layer inference)
        syn_section: NEURON section where the synapse is located (optional, preferred for layer inference)
        syn_location: relative location (0..1) on syn_section (optional, preferred for layer inference)
        syn_z_position: explicitly provide synapse z coordinate (optional, takes precedence)
    
    Returns:
        float: Adjusted reversal potential (mV)
    """
    if not ENABLE_MECHANISM1_ECS:
        return float(base_e_rev)
    normal_layers = 16 if pre_type == 'pyramidal' else 8
    if myelin_layers > normal_layers:
        myelin_layers = normal_layers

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
        if globals().get('MECH1_IPSP_EREV_LAYER_BASED', False):
            layer_frac = max(0.0, float(normal_layers - myelin_layers) / float(normal_layers))
            e_rev_shift = layer_frac * MECH1_IPSP_EREV_SHIFT_MAX_MV
        else:
            e_rev_shift = conc_norm * MECH1_IPSP_EREV_SHIFT_MAX_MV
        adjusted_e_rev = base_e_rev + e_rev_shift  # Shift positive (less negative)
        
        # Log the change for debugging
        if myelin_layers < normal_layers:
            logging.info(f"IPSP reversal potential adjusted: {base_e_rev:.2f} → {adjusted_e_rev:.2f} mV "
                        f"(layers={myelin_layers}, layer={layer}, volume_factor={volume_factor:.2f}, "
                        f"concentration_factor={concentration_factor:.2f})")
    
    return adjusted_e_rev


def get_section_z_at_rel_position(sec, rel_position):
    """
    Estimate global z at a relative location (0..1) along a NEURON section.

    We approximate using 3D points (arc3d) within the pushed section.
    Returns None when z cannot be determined.
    """
    try:
        if sec is None:
            return None
        # Ensure range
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

            # Prefer arc-length mapping for better fidelity than index mapping.
            total_arc = float(h.arc3d(n3d - 1)) if n3d > 1 else 0.0
            if total_arc > 0:
                target_arc = rel_position * total_arc
                # Find bracketing indices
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
            else:
                # Fallback: map rel_position to nearest z3d index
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
    if not dends:
        return None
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


def calculate_dynamic_resting_potential(myelin_layers, base_v_rest=-70.0, cell_type='pyramidal', cell=None, repeat_index=None):
    """Calculate dynamic resting membrane potential based on myelin layers

    Parameters:
        myelin_layers (int): Number of myelin layers (0 = fully demyelinated, 20 = normal)
        base_v_rest (float): Base resting potential (mV) for normal myelination
        cell_type (str): Cell type ('pyramidal' or 'interneuron')
        cell: NEURON cell object (optional, used to determine CA1 layer for layer-specific ECS volume)
        repeat_index (int, optional): 0-based repeat index for loading Section 1 run-matched ECS volume
    
    Returns:
        float: Adjusted resting potential (mV)"""
    if not ENABLE_MECHANISM1_ECS:
        return float(base_v_rest)
    normal_layers = 16 if cell_type == 'pyramidal' else 8
    if myelin_layers > normal_layers:
        myelin_layers = normal_layers

    leak_depolarization = MECH1_LEAK_DEPOLARIZATION_MAX_MV * (normal_layers - myelin_layers) / normal_layers

    layer = 'unknown'
    if cell is not None:
        z_coord = get_soma_z_coordinate(cell)
        layer = determine_ca1_layer(z_coord)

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
    
    # K+ concentration decrease → K+ equilibrium potential becomes more negative
    # Typical resting potential: ~-70 mV (K+ dominated)
    # Reduced K+ concentration → more negative K+ equilibrium → hyperpolarization
    k_hyperpolarization = conc_norm * MECH1_K_HYPERPOLARIZATION_MAX_MV
    
    # Net effect: leak depolarization - K+ hyperpolarization
    net_depolarization = leak_depolarization - k_hyperpolarization
    adjusted_v_rest = base_v_rest + net_depolarization
    
    # Log the change for debugging
    if myelin_layers < normal_layers:
        logging.info(f"Resting potential adjusted for {cell_type}: {base_v_rest:.2f} → {adjusted_v_rest:.2f} mV "
                    f"(layers={myelin_layers}, layer={layer}, leak_depol={leak_depolarization:.2f}mV, "
                    f"K+_hyperpol={k_hyperpolarization:.2f}mV, net_depol={net_depolarization:.2f}mV, "
                    f"volume_factor={volume_factor:.2f}, concentration_factor={concentration_factor:.2f})")
    
    return adjusted_v_rest


def calculate_dynamic_resting_potential_for_layer(
    myelin_layers,
    base_v_rest=-70.0,
    cell_type='pyramidal',
    layer='unknown',
    repeat_index=None,
):
    """Layer-aware v_rest shift using ECS factor from a specific CA1 layer."""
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
    return base_v_rest + net_depolarization


def apply_resting_potential_to_cell(cell, v_rest, cell_type='pyramidal', myelin_layers=None, repeat_index=None, base_v_rest=None):
    """Apply resting membrane potential to all soma and dendrite sections of a cell (aligned with Section_3).
    
    When myelin_layers and repeat_index are set, each section's el_hh uses ECS from its z → SO/SP/SR/SLM.
    """
    sections_to_update = []
    
    if hasattr(cell, 'soma') and cell.soma:
        if isinstance(cell.soma, list):
            sections_to_update.extend(cell.soma)
        else:
            sections_to_update.append(cell.soma)
    
    if hasattr(cell, 'dend') and cell.dend:
        if isinstance(cell.dend, list):
            sections_to_update.extend(cell.dend)
        else:
            sections_to_update.append(cell.dend)
    
    use_spatial_ecs = (
        ENABLE_MECHANISM1_ECS
        and (myelin_layers is not None)
        and (repeat_index is not None)
        and _rev_flags.pair_vrest_spatial()      # Revision (NIMG_REV_PAIR_VREST_SPATIAL=0: one value per cell, as in Sections 5 and 6)
    )
    if base_v_rest is None:
        base_v_rest = float(v_rest)

    for sec in sections_to_update:
        sec.push()
        if hasattr(sec(0.5), 'hh'):
            if use_spatial_ecs:
                sec_z = get_section_z_at_rel_position(sec, 0.5)
                sec_layer = determine_ca1_layer(sec_z) if sec_z is not None else 'unknown'
                if sec_layer == 'unknown':
                    sec_layer = determine_ca1_layer(get_soma_z_coordinate(cell))
                sec_v_rest = calculate_dynamic_resting_potential_for_layer(
                    myelin_layers=myelin_layers,
                    layer=sec_layer,
                    base_v_rest=base_v_rest,
                    cell_type=cell_type,
                    repeat_index=repeat_index,
                )
                sec.el_hh = float(sec_v_rest)
            else:
                sec.el_hh = float(v_rest)
        h.pop_section()
    
    logging.debug(
        f"Applied resting potential to {len(sections_to_update)} sections of {cell_type} cell "
        f"(spatial_ecs={'on' if use_spatial_ecs else 'off'})"
    )


def create_synapse(cell, pre_type, post_type, config, varied_params_dict=None, myelin_params=None, pre_cell=None, repeat_index=None):
    """Create synapse connection with dynamic reversal potential support (aligned with Section_3)
    
    Parameters:
        cell: post-synaptic neuron object
        pre_type (str): pre-synaptic neuron type ('pyramidal' or 'interneuron')
        post_type (str): post-synaptic neuron type ('pyramidal' or 'interneuron')
        config (SimConfig): configuration object
        varied_params_dict (dict): dictionary containing variation factors for biological variability (aligned with Section_3)
        myelin_params: Myelin parameters object, used to calculate dynamic reversal potential
        pre_cell: Pre-synaptic neuron object (optional, kept for compatibility but not used for layer determination)
    
    Returns:
        syn: synapse object
        weight: synapse weight
        syn_section: section where synapse is located (for voltage recording)
        syn_location: location on section (0-1) where synapse is located
    """
    try:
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

        # [REV] Synapse site (same switch and same reasoning as in Section_3).  In the code as
        # copied the cells stay in the coordinates of the SWC file (soma at z = 0, read as SR by the
        # layer table), no dendrite is "in SO", and the fallback takes the first dendrite by name,
        # dend_0 = the one-point section of the first dendritic SWC point, drawn through the soma
        # centre: electrically the synapse sits at the soma.  With the corrected import the rule
        # as written returns a thin basal branch in SO, where the same conductance fires the dendrite.
        #   NIMG_REV_PAIR_SYN_SITE=first_dendrite (default)  first segment of the first dendrite of
        #                                                    the file = the published site
        #   NIMG_REV_PAIR_SYN_SITE=rule                      the rule as written
        #   NIMG_REV_PAIR_SYN_SITE=basal (default)           middle of the thickest first-order basal dendrite
        #                                                    (revcore.pair_cell.basal_site), weights recalibrated
        _rev_site_mode = "rule"
        _rev_site_x = 0.5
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
                    _rev_site_x = float(_rev_site_info["x"])
            if _rev_site_mode == "first_dendrite":
                _rev_d = getattr(cell, "dend", None)
                if isinstance(_rev_d, list) and len(_rev_d) > 0:
                    dend_section = _rev_d[0]
                    _rev_site_x = 0.5 / max(1, int(dend_section.nseg))
        try:
            cell._rev_syn_site_mode = _rev_site_mode
            cell._rev_syn_site_info = None if _rev_site_info is None else {k: v for k, v in _rev_site_info.items() if k != "section"}
        except Exception:
            pass

        if dend_section is not None:
            dend_section.push()
            syn = h.Exp2Syn(_rev_site_x)
            syn_section = dend_section
            syn_location = _rev_site_x
            h.pop_section()
            logging.debug(
                f"Synapse on dendrite (ca1_ca1={post_type == 'pyramidal'}): {dend_section.name()}({_rev_site_x:.4f})"
            )
        else:
            cell.soma.push()
            syn = h.Exp2Syn(0.5)
            syn_section = cell.soma
            syn_location = 0.5
            h.pop_section()
            logging.debug("Synapse created on soma (no dendrite available)")
        
        # Get synapse parameters from SYN_PARAMS (aligned with Section_3)
        global_params = SYN_PARAMS['global_params'][pre_type]
        weight_key = (pre_type, post_type)
        weight = SYN_PARAMS['connection_weights'].get(
            weight_key,
            0.0018 if pre_type == 'pyramidal' else 0.025  # Default value (aligned with Section_3)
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
        
        # Apply synapse weight variation if available (aligned with Section_3)
        if varied_params_dict and 'synapse_weight_var' in varied_params_dict:
            weight *= varied_params_dict['synapse_weight_var']
            logging.debug(f"Applied synapse weight variation: {varied_params_dict['synapse_weight_var']:.4f}, new weight: {weight:.6f}")

        if myelin_params is not None and hasattr(myelin_params, 'layers'):
            w_mech = _mech1_presynaptic_weight_factor(float(myelin_params.layers), pre_type)
            weight = float(weight) * w_mech
            logging.debug(f"MECH1 presynaptic weight scale={w_mech:.4f}, weight={weight:.6f}")
        
        # Apply global parameters with biological variation if available (aligned with Section_3)
        tau1 = global_params['tau1']
        tau2 = global_params['tau2']
        
        # Apply tau1 and tau2 variation if available (aligned with Section_3)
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
        
        # Calculate reversal potential: use dynamic calculation if myelin_params provided (aligned with Section_3)
        base_e_rev = global_params['e_rev']
        if myelin_params is not None and hasattr(myelin_params, 'layers'):
            e_rev = calculate_dynamic_reversal_potential(
                myelin_layers=myelin_params.layers,
                base_e_rev=base_e_rev,
                pre_type=pre_type,
                pre_cell=pre_cell,
                post_cell=cell,
                syn_section=syn_section,
                syn_location=syn_location,
                repeat_index=repeat_index,
            )
        else:
            # Use base reversal potential if no myelin parameters provided
            e_rev = base_e_rev
        
        syn.e = e_rev
        
        synapse_type = "excitatory" if pre_type == 'pyramidal' else "inhibitory"
        logging.info(f"Created {synapse_type} synapse: tau1={syn.tau1}ms, tau2={syn.tau2}ms, e_rev={syn.e:.2f}mV, weight={weight:.4f}")
        
        # Store synapse objects and weights for later access
        if not hasattr(cell, 'synapses'):
            cell.synapses = []
        if not hasattr(cell, 'syn_weights'):
            cell.syn_weights = []
        
        cell.synapses.append(syn)
        cell.syn_weights.append(weight)
        
        # Return synapse, weight, and synapse location information
        return syn, weight, syn_section, syn_location
        
    except Exception as e:
        logging.error(f"Failed to create synapse: {str(e)}")
        traceback.print_exc()
        return None


MAX_IMEM_SEGMENTS_PER_CELL = 3500
def _record_segment_imem_vectors_section3_style(cell, label="cell", max_segments=MAX_IMEM_SEGMENTS_PER_CELL):
    """Section_3-aligned: record i_membrane_ per geometry segment for LFPy heatmaps."""
    vectors = []
    segments = []
    failed = 0
    first_err = None
    if not hasattr(cell, "all_sections") or not cell.all_sections:
        return vectors, segments, failed, first_err
    candidates = []  # (sec, j, n3d-1, x_mid)
    try:
        for sec in cell.all_sections:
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
                    candidates.append((sec, j, n3d - 1, x_mid))
                except Exception as e:
                    failed += 1
                    if first_err is None:
                        first_err = repr(e)
            h.pop_section()
    except Exception as e:
        logging.warning(f"[imem] {label} segment recording outer error: {e}")

    n_cand = len(candidates)
    if max_segments is not None and n_cand > max_segments:
        idx = np.linspace(0, n_cand - 1, max_segments).round().astype(int)
        idx = sorted(set(idx.tolist()))
        chosen = [candidates[i] for i in idx]
        logging.info(f"[imem] {label}: subsampled {n_cand} -> {len(chosen)} segments "
                     f"(memory cap, LFP-heatmap resolution only, no effect on PSP/CV/AP metrics)")
    else:
        chosen = candidates

    for sec, j, nseg_geom, x_mid in chosen:
        try:
            seg = sec(x_mid)
            imem_vec = h.Vector()
            imem_vec.record(seg._ref_i_membrane_)
            vectors.append(imem_vec)
            segments.append((sec, j, nseg_geom))
        except Exception as e:
            failed += 1
            if first_err is None:
                first_err = repr(e)

    logging.info(f"[imem] Section_4 {label}: {len(vectors)} segments (failed={failed})")
    return vectors, segments, failed, first_err


def _imem_segments_for_pickle(segments):
    """Convert [(Section, j, nseg_geom), ...] to pickle-safe [(sec_name, j, nseg_geom), ...]."""
    safe = []
    for tup in segments or []:
        if tup is None or len(tup) < 3:
            continue
        sec, j, n = tup[0], tup[1], tup[2]
        try:
            sec_name = sec.name() if hasattr(sec, "name") else str(sec)
        except Exception:
            sec_name = "<section>"
        safe.append((sec_name, int(j), int(n)))
    return safe


_NEURON_PICKLE_KEYS = frozenset({
    'pre_cell', 'post_cell', 'cell', 'cells', 'section', 'sections',
    'netcon', 'netcons', 'syn', 'syns', 'vec', 'vecs', 'recording_vectors',
})


def _is_neuron_object(value):
    try:
        module = type(value).__module__
    except Exception:
        return True
    return module in ('nrn', 'hoc', 'neuron')


def clean_neuron_objects(data):
    try:
        if isinstance(data, dict):
            cleaned = {}
            for key, value in data.items():
                if key in _NEURON_PICKLE_KEYS or _is_neuron_object(value):
                    continue
                cleaned[key] = clean_neuron_objects(value)
            return cleaned
        if isinstance(data, list):
            return [
                clean_neuron_objects(item)
                for item in data
                if not _is_neuron_object(item)
            ]
        if isinstance(data, tuple):
            parts = [
                clean_neuron_objects(item)
                for item in data
                if not _is_neuron_object(item)
            ]
            return tuple(parts)
        if _is_neuron_object(data):
            return None
        return data
    except ReferenceError:
        return None
    except Exception:
        return None


def simulate_connection(pre_type, post_type, config, myelin_manager=None, time_series_simulation=True, repeat_index=None):
    """Continuous dynamic myelin simulation - improved version, correctly handling complete paired PSP"""
    try:
        if myelin_manager is None:
            myelin_manager = MyelinDynamics()
            
        # Use config.save_dir as save directory
        save_dir = config.save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # Get total simulation time
        total_time = myelin_manager.simulation_params['total_time']  # 10000ms = 10 seconds
        dt = config.dt  # 0.05ms (unified sampling)
        
        logging.info(f"Start continuous dynamic simulation: {pre_type} -> {post_type}, total time: {total_time}ms")
        
        # Select morphology files - use fixed pyramidal-pyramidal and interneuron-interneuron combinations (consistent with Section 1)
        # Fixed model combinations, ensure reproducible results - use full paths from morphology_data
        model_combinations = {}
        if hasattr(config, 'morphology_data') and config.morphology_data:
            pyr_files = config.morphology_data.get('pyramidal', [])
            int_files = config.morphology_data.get('interneuron', [])
            
            if pyr_files and int_files:
                model_combinations = {
                    ('pyramidal', 'pyramidal'): (pyr_files[0], pyr_files[1] if len(pyr_files) > 1 else pyr_files[0]),
                    ('pyramidal', 'interneuron'): (pyr_files[0], int_files[0]),
                    ('interneuron', 'pyramidal'): (int_files[1] if len(int_files) > 1 else int_files[0], pyr_files[0]),
                    ('interneuron', 'interneuron'): (int_files[1] if len(int_files) > 1 else int_files[0], int_files[0])
                }
        
        # Fallback to original filenames if morphology_data is not available
        if not model_combinations:
            model_combinations = {
                ('pyramidal', 'pyramidal'): ('c10261.CNG.swc', 'c11471.CNG.swc'),
                ('pyramidal', 'interneuron'): ('c10261.CNG.swc', 'TF35-Axo-axonic-cell.CNG.swc'),
                ('interneuron', 'pyramidal'): ('DL43j_LK.CNG.swc', 'c11471.CNG.swc'),
                ('interneuron', 'interneuron'): ('DL43j_LK.CNG.swc', 'TF35-Axo-axonic-cell.CNG.swc')
            }
        
        connection_key = (pre_type, post_type)
        if connection_key in model_combinations:
            pre_morph_file, post_morph_file = model_combinations[connection_key]
            logging.info(f"Using fixed model combinations: {pre_morph_file} -> {post_morph_file}")
        else:
            # Default random selection (as backup) - use full paths from morphology_data
            import random
            if hasattr(config, 'morphology_data') and config.morphology_data:
                pyr_files = config.morphology_data.get('pyramidal', [])
                int_files = config.morphology_data.get('interneuron', [])
                
                if pre_type == 'pyramidal' and pyr_files:
                    pre_morph_file = random.choice(pyr_files)
                elif pre_type == 'interneuron' and int_files:
                    pre_morph_file = random.choice(int_files)
                else:
                    pre_morph_file = random.choice(config.morph_files[pre_type])
                
                if post_type == 'pyramidal' and pyr_files:
                    post_morph_file = random.choice([f for f in pyr_files if f != pre_morph_file])
                elif post_type == 'interneuron' and int_files:
                    post_morph_file = random.choice([f for f in int_files if f != pre_morph_file])
                else:
                    post_morph_file = random.choice([f for f in config.morph_files[post_type] if f != pre_morph_file])
            else:
                pre_morph_file = random.choice(config.morph_files[pre_type])
                post_morph_file = random.choice([f for f in config.morph_files[post_type] if f != pre_morph_file])
            logging.warning(f"Using random model combinations: {pre_morph_file} -> {post_morph_file}")
        
        # Create neurons (support fast ball-and-stick mode for debug)
        if USE_BALL_STICK_MODEL:
            pre_cell = create_ball_stick_cell(pre_morph_file, config)
            post_cell = create_ball_stick_cell(post_morph_file, config)
        else:
            # section_prefix is used by the corrected import only (pre_soma, post_dend_12, ...);
            # the copied importer names the sections of both cells alike (soma, dend_N, axon_N).
            pre_cell = create_detailed_cell(pre_morph_file, 'normal', config, section_prefix='pre')
            post_cell = create_detailed_cell(post_morph_file, 'normal', config, section_prefix='post')

        pre_varied_params_dict = add_parameter_variation({}, repeat_index=repeat_index, variation_seed_offset=0)
        post_varied_params_dict = add_parameter_variation({}, repeat_index=repeat_index, variation_seed_offset=1)

        # Apply myelination FIRST (aligned with Section_3 execution order)
        # Create myelinated axon object for dynamic update
        pre_myelinated_axon = add_myelin(
            pre_cell.soma, pre_type, myelin_manager, is_tracked=True,
            morphology_sections=pre_cell.all_sections, cell=pre_cell,
            varied_params_dict=pre_varied_params_dict)
        post_myelinated_axon = add_myelin(
            post_cell.soma, post_type, myelin_manager, is_tracked=True,
            morphology_sections=post_cell.all_sections, cell=post_cell,
            varied_params_dict=post_varied_params_dict)
        _sync_cell_axon_from_myelinated_axon(pre_cell, pre_myelinated_axon, label='pre')
        _sync_cell_axon_from_myelinated_axon(post_cell, post_myelinated_axon, label='post')
        
        # Get initial myelin parameters for synapse creation (after myelination is applied)
        initial_thickness, initial_layers, initial_g_ratio, initial_myelin_index = myelin_manager.calculate_myelin_parameters(
            0, cell_type=pre_type, is_tracked_neuron=False)
        
        # CRITICAL FIX: Apply initial resting potential based on initial myelin layers (aligned with Section_3)
        # This ensures neurons start with correct membrane potential before simulation begins
        # Without this, neurons may not be able to generate action potentials properly
        pre_v_rest = calculate_dynamic_resting_potential(
            myelin_layers=initial_layers,
            base_v_rest=config.v_init,
            cell_type=pre_type,
            cell=pre_cell,
            repeat_index=repeat_index
        )
        pre_cell.base_v_rest = config.v_init
        pre_cell.current_repeat_index = repeat_index
        pre_cell.current_myelin_layers = initial_layers
        apply_resting_potential_to_cell(
            pre_cell, pre_v_rest, pre_type,
            myelin_layers=initial_layers, repeat_index=repeat_index, base_v_rest=config.v_init,
        )
        try:
            if hasattr(pre_cell, 'axon') and pre_cell.axon is not None:
                _ax_secs = list(pre_cell.axon) if isinstance(pre_cell.axon, (list, tuple)) else [pre_cell.axon]
                pre_cell.node_positions = [
                    _section_arc_midpoint_um(_ax_secs, i)
                    for i in _list_ranvier_node_section_indices(_ax_secs)
                ]
        except Exception:
            pass
        
        # Get initial myelin parameters for post-neuron
        post_initial_thickness, post_initial_layers, post_initial_g_ratio, post_initial_myelin_index = myelin_manager.calculate_myelin_parameters(
            0, cell_type=post_type, is_tracked_neuron=False)
        
        post_v_rest = calculate_dynamic_resting_potential(
            myelin_layers=post_initial_layers,
            base_v_rest=config.v_init,
            cell_type=post_type,
            cell=post_cell,
            repeat_index=repeat_index
        )
        post_cell.base_v_rest = config.v_init
        post_cell.current_repeat_index = repeat_index
        post_cell.current_myelin_layers = post_initial_layers
        apply_resting_potential_to_cell(
            post_cell, post_v_rest, post_type,
            myelin_layers=post_initial_layers, repeat_index=repeat_index, base_v_rest=config.v_init,
        )
        
        logging.info(f"Initial resting potential set: pre ({pre_type}) = {pre_v_rest:.2f} mV, post ({post_type}) = {post_v_rest:.2f} mV")
        
        # 
        # Check initial layers
        import json
        with open(DEBUG_LOG_PATH, 'a') as f:
            f.write(json.dumps({"hypothesisId": "A", "location": "Section_4_Simulation.py:1809", "message": "Initial myelin layers after add_myelin", "data": {"initial_layers": initial_layers, "initial_thickness": initial_thickness, "initial_myelin_index": initial_myelin_index, "pre_type": pre_type}, "timestamp": __import__('time').time()}) + '\n')
        # #endregion
        
        # Create temporary myelin_params object for initial synapse setup
        class TempMyelinParams:
            def __init__(self, layers):
                self.layers = layers
        
        temp_myelin_params = TempMyelinParams(initial_layers)
        
        # Create synapse connection with dynamic reversal potential (AFTER myelination, aligned with Section_3)
        syn, weight, syn_section, syn_location = create_synapse(post_cell, pre_type, post_type, config, 
                                     varied_params_dict=pre_varied_params_dict,
                                     myelin_params=temp_myelin_params,
                                     pre_cell=pre_cell,
                                     repeat_index=repeat_index)
        if syn is None:
            logging.error("Failed to create synapse")
            return None
        
        # 
        # Check synapse parameters
        import json
        syn_params = {"weight": weight, "e_rev": syn.e, "tau1": syn.tau1, "tau2": syn.tau2}
        with open(DEBUG_LOG_PATH, 'a') as f:
            f.write(json.dumps({"hypothesisId": "H", "location": "Section_4_Simulation.py:create_synapse", "message": "Synapse parameters", "data": {"syn_params": syn_params, "pre_type": pre_type, "post_type": post_type}, "timestamp": __import__('time').time()}) + '\n')
        # #endregion
        
        axon_sections_netcon = []
        recording_points_sel = []
        if hasattr(pre_cell, 'axon'):
            try:
                if isinstance(pre_cell.axon, list):
                    axon_sections_netcon = pre_cell.axon
                else:
                    try:
                        axon_sections_netcon = list(pre_cell.axon)
                    except TypeError:
                        axon_sections_netcon = [pre_cell.axon]
                if axon_sections_netcon:
                    _init_th, _init_layers, _, _ = myelin_manager.calculate_myelin_parameters(
                        0.0, cell_type=pre_type, is_tracked_neuron=False)
                    _node_pos = getattr(pre_cell, 'node_positions', None)
                    recording_points_sel = select_axon_recording_points_s3_aligned(
                        axon_sections_netcon, config, pre_type=pre_type, post_type=post_type,
                        myelin_layers=int(_init_layers), node_positions=_node_pos)
                    if not recording_points_sel:
                        recording_points_sel = select_axon_recording_points(
                            axon_sections_netcon, config, pre_type=pre_type, post_type=post_type)
            except Exception as e:
                logging.warning(f"axon_sections for NetCon: {e}")

        # Use the most distal HH (Ranvier node) axon section as NetCon event source.
        # Strategy (aligned with Section_3):
        #   1. Try recording-point candidates with "node" label AND verified HH mechanism.
        #   2. If none found, walk backwards from terminal to find nearest HH section.
        #   3. Only fall back to soma if no HH section exists in the axon.
        pre_sec = pre_cell.soma
        netcon_source_x = 0.5
        threshold = -55.0
        netcon_source_mode = "soma_default"
        if axon_sections_netcon and recording_points_sel:
            try:
                node_entries = []
                _chain_node_idx = _list_ranvier_node_section_indices(axon_sections_netcon)
                if (getattr(pre_cell, '_rev_chain', None) is not None and _rev_flags.pair_output_at_last_node()
                        and len(_chain_node_idx) >= 1):
                    # Revision: release is triggered at the LAST node of the chain, i.e. after the
                    # spike has travelled the whole axon.  The second node (below, as copied) lies
                    # one internode from the start of the chain, so the "terminal" potential there
                    # is the electrotonic remnant of the spike at the first node.
                    # NIMG_REV_PAIR_OUTPUT_AT_LAST_NODE=0 restores the second node.
                    node_entries = [(_chain_node_idx[-1], 'last node (netcon)')]
                elif len(_chain_node_idx) >= 2:
                    node_entries = [(_chain_node_idx[1], 'Node-2 (netcon, near)')]
                elif len(_chain_node_idx) == 1:
                    node_entries = [(_chain_node_idx[0], 'Node-1 (netcon, near)')]
                else:
                    for item in recording_points_sel:
                        if len(item) < 2:
                            continue
                        idx, point_type = item[0], item[1]
                        if 'node' in str(point_type).lower() and idx < len(axon_sections_netcon):
                            candidate_sec = axon_sections_netcon[idx]
                            candidate_sec.push()
                            has_hh = hasattr(candidate_sec(0.5), 'hh')
                            h.pop_section()
                            if not has_hh:
                                logging.warning(
                                    f"NetCon candidate sec_idx={idx} labelled as '{point_type}' "
                                    f"but has NO HH mechanism — skipping"
                                )
                                continue
                            node_entries.append((idx, point_type))
                    node_entries.sort(key=lambda x: x[0])
                if node_entries:
                    src_idx, _ = node_entries[-1]
                    pre_sec = axon_sections_netcon[src_idx]
                    netcon_source_x = 0.5
                    threshold = _netcon_release_threshold_for(pre_type)
                    netcon_source_mode = "distal_axon_node"
                    logging.info(
                        f"NetCon source: distal axon node sec_idx={src_idx}, threshold={threshold}"
                    )
                else:
                    # Phase 2: walk backwards from terminal to find nearest HH section
                    found_hh = False
                    for back_idx in range(len(axon_sections_netcon) - 1, -1, -1):
                        sec = axon_sections_netcon[back_idx]
                        sec.push()
                        has_hh = hasattr(sec(0.5), 'hh')
                        h.pop_section()
                        if has_hh:
                            pre_sec = sec
                            netcon_source_x = 0.5
                            threshold = _netcon_release_threshold_for(pre_type)
                            found_hh = True
                            netcon_source_mode = "distal_axon_hh_scan"
                            logging.info(
                                f"NetCon source: backward scan found HH at axon sec_idx={back_idx}, "
                                f"threshold={threshold}"
                            )
                            break
                    if not found_hh:
                        if NETCON_ALLOW_SOMA_FALLBACK:
                            netcon_source_mode = "soma_fallback"
                            logging.warning(
                                "No HH section in entire axon — using soma as NetCon source (threshold=-55)"
                            )
                        else:
                            threshold = float(NETCON_DISABLE_THRESHOLD_MV)
                            netcon_source_mode = "disabled_no_distal_hh"
                            logging.warning(
                                "No HH section in entire axon — NetCon disabled (NETCON_ALLOW_SOMA_FALLBACK=False)"
                            )
            except Exception as e:
                if NETCON_ALLOW_SOMA_FALLBACK:
                    netcon_source_mode = "soma_fallback"
                    logging.warning(f"NetCon fallback to soma: {e}")
                else:
                    threshold = float(NETCON_DISABLE_THRESHOLD_MV)
                    netcon_source_mode = "disabled_selection_error"
                    logging.warning(f"NetCon selection failed; disabled: {e}")

        delay = S4_NETCON_DELAY_MS_OVERRIDE if S4_NETCON_DELAY_MS_OVERRIDE is not None else 0.5
        synapse_nc_delay_hint = float(delay)
        netcon_release_threshold = float(threshold)
        pre_sec.push()
        w_scale_init = _mech1_presynaptic_weight_factor(float(initial_layers), pre_type)
        netcon_base_weight = float(weight) / w_scale_init if w_scale_init > 1e-12 else float(weight)
        nc = h.NetCon(pre_sec(netcon_source_x)._ref_v, syn, threshold, delay, 0.0)
        try:
            nc.weight[0] = float(weight)
        except Exception:
            nc.weight = float(weight)
        h.pop_section()

        v_netcon_src = h.Vector()
        try:
            pre_sec.push()
            v_netcon_src.record(pre_sec(netcon_source_x)._ref_v)
            h.pop_section()
        except Exception as _e:
            logging.warning(f"Failed to record NetCon source voltage: {_e}")
            v_netcon_src = None
        
        # Create myelinated axon object for dynamic update (already done above, but keep for compatibility)
        # Note: pre_myelinated_axon and post_myelinated_axon are already created above
        
        # Set stimulation pattern - arrange stimulation by myelin dynamic phases
        # Total time 2500ms, divided into 5 phases, each phase 500ms (baseline; equal fractions)
        # Extended time to allow membrane potential to equilibrate between stimulations
        # Note: Time parameters are design differences (Section_4 uses dynamic phases), not parameter misalignment
        _phase_durations_dict = myelin_manager.get_phase_times(total_time)
        phase_names = ['initial', 'degradation', 'minimum', 'recovery', 'final']
        _phase_duration_list = [_phase_durations_dict[f'{pn}_phase'] for pn in phase_names]
        phase_duration = total_time / 5

        # Arrange stimulation for each myelin dynamic phase
        # Fixed stimulation times within each phase: 100ms (single), 250ms (paired_1st), 260ms (paired_2nd)
        # This gives ~100ms for membrane equilibration before first stim, and allows natural PSP development
        stim_times = []
        stim_info = []  # Record stimulation information for analysis

        _phase_cum_start = 0.0
        for i, phase_name in enumerate(phase_names):
            phase_start = _phase_cum_start
            _phase_cum_start += _phase_duration_list[i]
            
            # Fixed stimulation pattern within each phase:
            # 1. Single PSP stimulation - at 100ms into the phase (allows 100ms for equilibration)
            # A stimulus is given only if its 150 ms analysis window ends inside its own phase: with
            # S4_PHASE_DURATION_OVERRIDE a phase can be shorter than 400 ms, and a response spilling into
            # the next phase would be measured (and, with the PSP hold, held) there.
            _phase_end = _phase_cum_start
            single_stim_time = phase_start + 100
            if single_stim_time + 150.0 <= _phase_end + 1e-9:
                stim_times.append(single_stim_time)
                stim_info.append({'time': single_stim_time, 'type': 'single', 'phase': phase_name})
            else:
                logging.info(f"S4: {phase_name} phase ({_phase_duration_list[i]:.1f} ms) too short for the single stimulus "
                             f"at +100 ms (analysed to +250 ms); not given")
            
            # 2. Paired overlapping PSP stimulation - at 250ms and 250+STIM_PAIR_ISI_MS into the phase
            STIM_PAIR_ISI_MS = S4_STIM_ISI_MS_OVERRIDE if S4_STIM_ISI_MS_OVERRIDE is not None else 2.0
            paired_stim1_time = phase_start + 250
            paired_stim2_time = phase_start + 250 + STIM_PAIR_ISI_MS
            if paired_stim1_time + 150.0 <= _phase_end + 1e-9:
                stim_times.extend([paired_stim1_time, paired_stim2_time])
                stim_info.extend([
                    {'time': paired_stim1_time, 'type': 'paired_1st', 'phase': phase_name},
                    {'time': paired_stim2_time, 'type': 'paired_2nd', 'phase': phase_name}
                ])
            else:
                logging.info(f"S4: {phase_name} phase ({_phase_duration_list[i]:.1f} ms) too short for the paired stimulus "
                             f"at +250 ms (analysed to +400 ms); not given")
        
        # Sort stimulation times
        sorted_indices = np.argsort(stim_times)
        stim_times = [stim_times[i] for i in sorted_indices]
        stim_info = [stim_info[i] for i in sorted_indices]
        
        logging.info(f"Arrange stimulation by myelin phases (total {len(stim_times)} times):")
        _log_phase_cum = 0.0
        for i, phase_name in enumerate(phase_names):
            phase_start = _log_phase_cum
            _this_dur = _phase_duration_list[i]
            _log_phase_cum += _this_dur
            phase_stims = [(info['time'], info['type']) for info in stim_info 
                          if phase_start <= info['time'] < phase_start + _this_dur]
            logging.info(f"  {phase_name}阶段 ({phase_start:.1f}-{phase_start+_this_dur:.1f}ms): " + 
                        ", ".join([f"{t:.1f}ms({typ})" for t, typ in phase_stims]))
        
        # Create stimulators (use neuron-type-specific stimulation parameters aligned with Section_3)
        stims = []
        # Get stimulation parameters based on pre_type
        if pre_type == 'pyramidal':
            stim_dur = STIM_DUR_PYRAMIDAL
            stim_amp = STIM_AMP_PYRAMIDAL
        else:  # interneuron
            stim_dur = STIM_DUR_INTERNEURON
            stim_amp = STIM_AMP_INTERNEURON
        
        for stim_time in stim_times:
            stim = h.IClamp(pre_cell.soma(0.5))
            stim.delay = stim_time
            stim.dur = stim_dur  # Use neuron-type-specific duration
            stim.amp = stim_amp  # Use neuron-type-specific amplitude
            stims.append(stim)
        
        # Set recording - record entire time series
        h.load_file('stdrun.hoc')
        h.tstop = total_time
        h.dt = dt
        h.v_init = config.v_init
        
        t_vec = h.Vector()
        v_pre = h.Vector()
        v_post = h.Vector()
        t_vec.record(h._ref_t)
        v_pre.record(pre_cell.soma(0.5)._ref_v)
        # Record PSP at synapse location (dendrite or soma) for accurate measurement
        # PSP at synapse location is more accurate than at soma due to dendritic attenuation
        # [REV] The Methods state that PSPs are recorded at the postsynaptic soma.  The copied code
        # records at the synapse site.  With the corrected import the trace used for the PSP
        # metrics is the somatic potential (NIMG_REV_PAIR_PSP_AT_SOMA=1); the potential at the
        # other of the two places is recorded as a diagnostic.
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

        # Revision: potential at the centre of every node of the presynaptic chain; conduction from
        # the first to the last node is evaluated from these traces for the single stimulus of
        # every phase.
        _rev_node_vecs = []
        _rev_chain_pre = getattr(pre_cell, "_rev_chain", None)
        if _rev_chain_pre is not None:
            for _rev_sec in _rev_chain_pre["nodes"]:
                _rev_vec = h.Vector()
                _rev_vec.record(_rev_sec(0.5)._ref_v)
                _rev_node_vecs.append(_rev_vec)

        pre_imem_vectors = []
        post_imem_vectors = []
        pre_imem_segments = []
        post_imem_segments = []
        _rev_seg_pre = None
        _rev_seg_post = None
        _rev_lfp_diag = None
        _rev_slim_output = False
        _rev_post_currents_for_lfp = None
        if S4_LIGHTWEIGHT_SWEEP:
            logging.info("Section_4: S4_LIGHTWEIGHT_SWEEP=1 -- 跳过逐段imem记录(仅用于LFP，本次sweep不需要)")
        elif ENABLE_CVODE_FAST_IMEM_FOR_IMEM_RECORDING:
            try:
                cv = h.CVode()
                cv.use_fast_imem(1)
                try:
                    cv.active(0)
                except Exception:
                    pass
                logging.info(
                    "Section_4: CVode use_fast_imem(1) + fixed-step integrator (cv.active=0) for segment imem"
                )
            except Exception as e:
                logging.warning(f"Section_4: could not enable CVode fast_imem: {e}")
        else:
            logging.info("Section_4: skip CVode fast_imem (ENABLE_CVODE_FAST_IMEM_FOR_IMEM_RECORDING=False)")

        if (not S4_LIGHTWEIGHT_SWEEP) and _rev_flags.fixed_import():
            # Revision: i_membrane_ is the current of a whole NEURON segment (nA).  The copied
            # recorder takes one sample per 3-D interval at the segment that contains the
            # interval's midpoint (a segment spanning k intervals is entered k times, one that
            # contains no midpoint not at all) and thins the list to MAX_IMEM_SEGMENTS_PER_CELL.
            # Here every segment is recorded once and its current is spread over the intervals it
            # covers (revcore.pair_cell.SegmentCurrents); the matrix handed on has the layout the
            # plotting code builds its sources from (one row per 3-D interval, sections in
            # all_sections order, sections with fewer than two 3-D points left out).
            # NIMG_REV_PAIR_SLIM_OUTPUT=1 (default): only the postsynaptic cell is recorded (the
            # extracellular potential of the spatial heat map is that of the postsynaptic cell)
            # and the matrices are not written to the result files; 0 = both cells, written to
            # every product as in the copied code.
            _rev_slim_output = bool(_rev_flags.pair_slim_output())
            _rev_seg_post = _rev_pair.SegmentCurrents(post_cell.all_sections)
            post_imem_vectors = _rev_seg_post.vectors

            def _rev_interval_list(_cell):
                _out = []
                for _sec in _cell.all_sections:
                    _n3d = int(_sec.n3d())
                    if _n3d < 2:
                        continue
                    for _j in range(_n3d - 1):
                        _out.append((_sec, _j, _n3d - 1))
                return _out

            if not _rev_slim_output:
                _rev_seg_pre = _rev_pair.SegmentCurrents(pre_cell.all_sections)
                pre_imem_vectors = _rev_seg_pre.vectors
                pre_imem_segments = _rev_interval_list(pre_cell)
                post_imem_segments = _rev_interval_list(post_cell)
            logging.info(
                "[REV] segment currents: "
                + ("pre not recorded (slim output), " if _rev_seg_pre is None else
                   f"pre {_rev_seg_pre.n_segments} segments -> {_rev_seg_pre.n_intervals} intervals, ")
                + f"post {_rev_seg_post.n_segments} segments -> {_rev_seg_post.n_intervals} intervals"
            )
        elif not S4_LIGHTWEIGHT_SWEEP:
            pre_imem_vectors, pre_imem_segments, _pf, _pe = _record_segment_imem_vectors_section3_style(pre_cell, "pre")
            post_imem_vectors, post_imem_segments, _qf, _qe = _record_segment_imem_vectors_section3_style(post_cell, "post")

            if len(pre_imem_vectors) == 0:
                logging.error("[imem] Section_4 pre-cell segment-wise imem empty")
                if REQUIRE_SEGMENT_WISE_IMEM:
                    raise RuntimeError("Segment-wise imem required but pre_imem_vectors is empty.")
                pre_imem_vectors = []
                v = h.Vector()
                v.record(pre_cell.soma(0.5)._ref_i_membrane_)
                pre_imem_vectors.append(v)
                pre_imem_segments = [(pre_cell.soma, 0, 1)]
                logging.info("Section_4: pre_cell soma i_membrane_ fallback for LFP/imem")

            if len(post_imem_vectors) == 0:
                logging.error("[imem] Section_4 post-cell segment-wise imem empty")
                if REQUIRE_SEGMENT_WISE_IMEM:
                    raise RuntimeError("Segment-wise imem required but post_imem_vectors is empty.")
                post_imem_vectors = []
                v = h.Vector()
                v.record(post_cell.soma(0.5)._ref_i_membrane_)
                post_imem_vectors.append(v)
                post_imem_segments = [(post_cell.soma, 0, 1)]
                logging.info("Section_4: post_cell soma i_membrane_ fallback for LFP/imem")

        axon_vs = []
        axon_sections = list(axon_sections_netcon) if axon_sections_netcon else []
        axon_point_types = []
        recording_points = list(recording_points_sel) if recording_points_sel else []
        if hasattr(pre_cell, 'axon'):
            try:
                if isinstance(pre_cell.axon, list):
                    if not axon_sections:
                        axon_sections = pre_cell.axon
                    if not recording_points:
                        _init_th, _init_layers, _, _ = myelin_manager.calculate_myelin_parameters(
                            0.0, cell_type=pre_type, is_tracked_neuron=False)
                        _node_pos = getattr(pre_cell, 'node_positions', None)
                        recording_points = select_axon_recording_points_s3_aligned(
                            axon_sections, config, pre_type=pre_type, post_type=post_type,
                            myelin_layers=int(_init_layers), node_positions=_node_pos)
                        if not recording_points:
                            recording_points = select_axon_recording_points(
                                axon_sections, config, pre_type=pre_type, post_type=post_type)
                    for point_info in recording_points:
                        idx, point_type, rel_pos, _abs_pos = _parse_recording_point(point_info)
                        rel_pos = min(max(float(rel_pos), 0.0), 1.0)
                        v = h.Vector()
                        v.record(axon_sections[idx](rel_pos)._ref_v)
                        axon_vs.append(v)
                        axon_point_types.append(point_type)
                else:
                    v = h.Vector()
                    v.record(pre_cell.axon(0.5)._ref_v)
                    axon_vs.append(v)
                    axon_sections = [pre_cell.axon]
                    axon_point_types = ["AIS"]
            except Exception as e:
                logging.error(f"记录轴突电压时出错: {str(e)}")
        
        # Function to dynamically update myelin parameters during simulation
        # Note: pre_myelinated_axon and post_myelinated_axon are already created above (before synapse creation)
        # Track update count for debug logging
        _update_call_count = [0]  # Use list to allow modification in nested function
        
        def update_myelin_during_simulation():
            """Dynamically update myelin parameters during simulation"""
            current_time = h.t
            
            # 
            # Log at all stimulation times (100, 250, 260 for phase 1, etc.)
            _update_call_count[0] += 1
            # All stim times for 5 phases (10ms paired interval, aligned with Section_3)
            all_stim_times = [100, 250, 260, 600, 750, 760, 1100, 1250, 1260, 1600, 1750, 1760, 2100, 2250, 2260]
            is_near_stim = any(abs(current_time - st) <= 2 for st in all_stim_times)
            if is_near_stim or _update_call_count[0] <= 2:
                import json
                # Calculate current myelin parameters to log
                _pre_thickness, _pre_layers, _pre_g_ratio, _pre_myelin_index = myelin_manager.calculate_myelin_parameters(
                    current_time, cell_type=pre_type, is_tracked_neuron=False)
                _pre_v_rest = calculate_dynamic_resting_potential(_pre_layers, config.v_init, pre_type, cell=pre_cell, repeat_index=repeat_index)
                _e_rev = calculate_dynamic_reversal_potential(
                    _pre_layers,
                    SYN_PARAMS['global_params']['pyramidal' if pre_type == 'pyramidal' else 'interneuron']['e_rev'],
                    pre_type,
                    pre_cell=pre_cell,
                    post_cell=post_cell,
                    syn_section=syn_section,
                    syn_location=syn_location,
                    repeat_index=repeat_index,
                )
                # Get current pre-synaptic soma voltage
                _pre_v = pre_cell.soma(0.5).v if hasattr(pre_cell, 'soma') else 0
                with open(DEBUG_LOG_PATH, 'a') as f:
                    f.write(json.dumps({"hypothesisId": "D", "location": "Section_4_Simulation.py:update_myelin_during_simulation", "message": f"Update myelin (call #{_update_call_count[0]})", "data": {"current_time": current_time, "pre_layers": _pre_layers, "pre_v": _pre_v, "is_near_stim": is_near_stim}, "timestamp": __import__('time').time()}) + '\n')
            # #endregion
            
            # Update pre-synaptic neuron myelin
            if pre_myelinated_axon:
                update_myelin_parameters(pre_myelinated_axon, myelin_manager, current_time, is_tracked=True)
            
            # Update post-synaptic neuron myelin
            if post_myelinated_axon:
                update_myelin_parameters(post_myelinated_axon, myelin_manager, current_time, is_tracked=True)
            
            # Update dynamic resting potential based on current myelin layers
            pre_thickness, pre_layers, pre_g_ratio, pre_myelin_index = myelin_manager.calculate_myelin_parameters(
                current_time, cell_type=pre_type, is_tracked_neuron=False)
            pre_cell.base_v_rest = config.v_init
            pre_cell.current_repeat_index = repeat_index
            pre_cell.current_myelin_layers = pre_layers

            post_thickness, post_layers, post_g_ratio, post_myelin_index = myelin_manager.calculate_myelin_parameters(
                current_time, cell_type=post_type, is_tracked_neuron=False)
            post_cell.base_v_rest = config.v_init
            post_cell.current_repeat_index = repeat_index
            post_cell.current_myelin_layers = post_layers
            
            # Update dynamic reversal potential for synapse
            if syn is not None:
                temp_myelin_params.layers = pre_layers
                # FIX: Use correct base_e_rev from SYN_PARAMS (aligned with create_synapse)
                # Previously was 0 for pyramidal, which caused 40% increase in driving force!
                if pre_type == 'pyramidal':
                    base_e_rev = SYN_PARAMS['global_params']['pyramidal']['e_rev']  # 0 mV (Section_3 SimConfig)
                else:
                    base_e_rev = SYN_PARAMS['global_params']['interneuron']['e_rev']  # -80 mV (aligned with create_synapse)
                
                e_rev = calculate_dynamic_reversal_potential(
                    myelin_layers=pre_layers,
                    base_e_rev=base_e_rev,
                    pre_type=pre_type,
                    pre_cell=pre_cell,
                    post_cell=post_cell,
                    syn_section=syn_section,
                    syn_location=syn_location,
                    repeat_index=repeat_index,
                )
                syn.e = e_rev
                w_scale = _mech1_presynaptic_weight_factor(float(pre_layers), pre_type)
                try:
                    nc.weight[0] = float(netcon_base_weight) * float(w_scale)
                except Exception:
                    nc.weight = float(netcon_base_weight) * float(w_scale)
                
                # 
                # Verify E_rev fix
                if _update_call_count[0] <= 2:
                    import json
                    with open(DEBUG_LOG_PATH, 'a') as f:
                        f.write(json.dumps({"hypothesisId": "I", "location": "Section_4_Simulation.py:update_e_rev", "message": "E_rev updated during simulation", "data": {"base_e_rev": base_e_rev, "e_rev": e_rev, "pre_type": pre_type, "pre_layers": pre_layers}, "timestamp": __import__('time').time()}) + '\n')
                # #endregion
        
        # Set periodic update of myelin parameters (every 10ms)
        update_interval = 10  # ms
        update_times = list(range(0, int(total_time), update_interval))

        # Optional: hold myelin inside PSP analysis windows so int(layers) steps cannot land in metrics.
        # Windows match analyze_psp (single: stim..stim+150) and PAIRED_PSP_ENERGY_WINDOW_MS (150 from stim1).
        # One window per stimulus actually given (stim_info): unequal phases (S4_PHASE_DURATION_OVERRIDE) do not start on
        # the 500 ms grid, and a phase too short for the paired stimulus has none.
        _psp_hold = bool(_rev_flags.s4_skip_myelin_in_psp_window())
        _psp_hold_windows = []
        if _psp_hold:
            _psp_resp_ms = 150.0
            for _si in stim_info:
                if _si['type'] in ('single', 'paired_1st'):
                    _t0 = float(_si['time'])
                    _psp_hold_windows.append((_t0, _t0 + _psp_resp_ms))
            logging.info(
                "S4: NIMG_REV_S4_SKIP_MYELIN_IN_PSP_WINDOW=1 — skipping myelin updates in "
                f"{len(_psp_hold_windows)} PSP windows (one per single / paired stimulus given, {_psp_resp_ms:.0f} ms each)"
            )

        def _t_in_psp_hold(_t):
            for _a, _b in _psp_hold_windows:
                if _a <= _t <= _b:
                    return True
            return False
        
        # FIX: Remove FInitializeHandler - it was causing update_myelin_during_simulation to be called
        # 100 times at h.t=0 (once for each update_time), which is incorrect behavior.
        # Section_3 does not use FInitializeHandler. The manual loop at lines 2075-2082 handles updates.
        # update_events = []
        # for update_time in update_times:
        #     event = h.FInitializeHandler(lambda: update_myelin_during_simulation)
        #     update_events.append(event)
        
        logging.info("Start continuous dynamic simulation...")
        
        # Apply initial dynamic resting potential
        initial_pre_thickness, initial_pre_layers, initial_pre_g_ratio, initial_pre_myelin_index = myelin_manager.calculate_myelin_parameters(
            0, cell_type=pre_type, is_tracked_neuron=False)
        initial_pre_v_rest = calculate_dynamic_resting_potential(
            myelin_layers=initial_pre_layers,
            base_v_rest=config.v_init,
            cell_type=pre_type,
            cell=pre_cell,
            repeat_index=repeat_index
        )
        pre_cell.base_v_rest = config.v_init
        pre_cell.current_repeat_index = repeat_index
        pre_cell.current_myelin_layers = initial_pre_layers
        apply_resting_potential_to_cell(
            pre_cell, initial_pre_v_rest, pre_type,
            myelin_layers=initial_pre_layers, repeat_index=repeat_index, base_v_rest=config.v_init,
        )
        
        # 
        # Check dynamic V_rest calculation
        import json
        with open(DEBUG_LOG_PATH, 'a') as f:
            f.write(json.dumps({"hypothesisId": "C", "location": "Section_4_Simulation.py:2001", "message": "Dynamic V_rest calculation", "data": {"initial_pre_layers": initial_pre_layers, "config_v_init": config.v_init, "initial_pre_v_rest": initial_pre_v_rest, "pre_type": pre_type}, "timestamp": __import__('time').time()}) + '\n')
        # #endregion
        
        initial_post_thickness, initial_post_layers, initial_post_g_ratio, initial_post_myelin_index = myelin_manager.calculate_myelin_parameters(
            0, cell_type=post_type, is_tracked_neuron=False)
        initial_post_v_rest = calculate_dynamic_resting_potential(
            myelin_layers=initial_post_layers,
            base_v_rest=config.v_init,
            cell_type=post_type,
            cell=post_cell,
            repeat_index=repeat_index
        )
        post_cell.base_v_rest = config.v_init
        post_cell.current_repeat_index = repeat_index
        post_cell.current_myelin_layers = initial_post_layers
        apply_resting_potential_to_cell(
            post_cell, initial_post_v_rest, post_type,
            myelin_layers=initial_post_layers, repeat_index=repeat_index, base_v_rest=config.v_init,
        )
        
        # Run simulation
        # Use dynamic v_rest for finitialize (aligned with Section_3)
        # Section_3 also uses dynamic V_rest for finitialize (line 2405-2412)
        
        # 
        # Check soma and AIS parameters before finitialize
        import json
        soma_params = {"gnabar": pre_cell.soma.gnabar_hh, "gkbar": pre_cell.soma.gkbar_hh, "gl": pre_cell.soma.gl_hh, "el": pre_cell.soma.el_hh}
        ais_params = {}
        if hasattr(pre_cell, 'axon') and len(pre_cell.axon) > 0:
            ais = pre_cell.axon[0]
            ais_params = {"gnabar": ais.gnabar_hh, "gkbar": ais.gkbar_hh, "gl": ais.gl_hh}
        with open(DEBUG_LOG_PATH, 'a') as f:
            f.write(json.dumps({"hypothesisId": "F", "location": "Section_4_Simulation.py:before_finitialize", "message": "Soma and AIS params before finitialize", "data": {"soma_params": soma_params, "ais_params": ais_params, "v_init": initial_pre_v_rest}, "timestamp": __import__('time').time()}) + '\n')
        # #endregion
        
        # Set simulation temperature (CRITICAL for physiological conduction velocity and refractory period recovery)
        # Aligned with Section_3: 37.0°C for rat hippocampus
        h.celsius = 37.0
        # Revision (NIMG_REV_HH_CELSIUS): celsius only sets the hh rate factor; 15 calibrates the somatic action potential
        # to 0.63 ms half-width (run/test_s6_ap_width.py).  Unset = 37 as published.
        h.celsius = _rev_flags.hh_celsius(h.celsius)

        dedicated_probe_result = None
        if axon_sections_netcon and recording_points_sel:
            try:
                dedicated_probe_result = run_dedicated_conduction_probe(
                    pre_cell, axon_sections_netcon, recording_points_sel, config,
                    pre_type=pre_type, v_init=initial_pre_v_rest)
                if dedicated_probe_result:
                    logging.info(
                        f"[CV S3 probe @ t=0 myelin] {dedicated_probe_result['velocity']:.3f} m/s "
                        f"({dedicated_probe_result.get('velocity_um_per_ms', 0):.1f} μm/ms)")
            except Exception as e:
                logging.warning(f"Dedicated CV probe before main run failed: {e}")

        # [REV] NIMG_REV_SECONDORDER (Crank-Nicolson); unset = NEURON default (backward Euler)
        try:
            if _rev_flags.secondorder() is not None:
                h.secondorder = int(_rev_flags.secondorder())
            logging.info(f"[REV] integrator: h.dt={float(h.dt)} ms, h.secondorder={int(h.secondorder)}, "
                         f"cvode_active={bool(h.CVode().active())}")
        except Exception as _e:
            logging.warning(f"[REV] could not set secondorder: {_e}")
        h.finitialize(initial_pre_v_rest)  # Use dynamic v_init, aligned with Section_3
        h.fcurrent()
        if ENABLE_CVODE_FAST_IMEM_FOR_IMEM_RECORDING:
            try:
                h.CVode().active(0)
            except Exception:
                pass

        # 
        # Check finitialize value
        import json
        with open(DEBUG_LOG_PATH, 'a') as f:
            f.write(json.dumps({"hypothesisId": "E", "location": "Section_4_Simulation.py:2015", "message": "finitialize value", "data": {"initial_pre_v_rest": initial_pre_v_rest}, "timestamp": __import__('time').time()}) + '\n')
        # #endregion
        
        # 
        # Check axon node parameters after initialization (FInitializeHandler removed)
        import json
        axon_node_params = []
        if hasattr(pre_cell, 'axon') and len(pre_cell.axon) > 0:
            for i, axon_sec in enumerate(pre_cell.axon[:3]):  # First 3 axon segments
                for seg in axon_sec:
                    if hasattr(seg, 'hh'):
                        axon_node_params.append({"seg": f"axon[{i}]({seg.x:.2f})", "gnabar": seg.hh.gnabar, "gkbar": seg.hh.gkbar})
        with open(DEBUG_LOG_PATH, 'a') as f:
            f.write(json.dumps({"hypothesisId": "G", "location": "Section_4_Simulation.py:after_init", "message": "Axon node params after init (no FInitializeHandler)", "data": {"axon_node_params": axon_node_params[:5]}, "timestamp": __import__('time').time()}) + '\n')
        # #endregion
        
        # -------------------- Time-step resume (SaveState + chunks) --------------------
        checkpoint_dir = os.path.join(save_dir, "checkpoints")
        latest_meta_path = os.path.join(checkpoint_dir, "checkpoint_latest.pkl")
        latest_state_path = os.path.join(checkpoint_dir, "checkpoint_state_latest.bin")
        chunk_dir = os.path.join(checkpoint_dir, "signal_chunks")
        chunk_paths = []
        next_chunk_idx = 0
        chunk_last_idx = 0

        if ENABLE_TIMESTEP_RESUME:
            try:
                os.makedirs(chunk_dir, exist_ok=True)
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

        # Manually control simulation process, periodically update myelin parameters
        # IMPORTANT: use while-loop to allow resuming from h.t (checkpoint)
        update_counter = min(int(float(h.t) // update_interval), len(update_times) - 1) if update_times else 0
        ckpt_interval = 500.0 if total_time > 1000 else 100.0
        next_ckpt_t = float(h.t) + ckpt_interval

        while float(h.t) < float(total_time) - 1e-9:
            if update_times and update_counter < len(update_times) - 1 and float(h.t) >= update_times[update_counter]:
                # Always advance update_counter so skipped ticks do not queue up and flush after the window.
                if not (_psp_hold and _t_in_psp_hold(float(h.t))):
                    update_myelin_during_simulation()
                if update_counter % 50 == 0:
                    logging.info(f"Simulation progress: {h.t:.1f}ms / {total_time}ms")
                update_counter += 1

            if ENABLE_TIMESTEP_RESUME and float(h.t) >= next_ckpt_t and float(h.t) < float(total_time) - 1e-9:
                try:
                    chunk_path = os.path.join(chunk_dir, f"chunk_{next_chunk_idx:04d}.npz")
                    chunk_last_idx, ok_chunk = _save_signal_chunk_npz(chunk_path, t_vec, v_pre, v_post, axon_vs, chunk_last_idx)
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
                                "tstop": float(total_time),
                                "dt": float(dt),
                                "timestamp": datetime.now().isoformat(),
                            },
                            f,
                        )
                except Exception as e:
                    logging.warning(f"[RESUME] Failed to save checkpoint at t={float(h.t):.3f} ms: {e}")
                next_ckpt_t += ckpt_interval

            h.fadvance()

        # finalize last chunk
        if ENABLE_TIMESTEP_RESUME:
            try:
                chunk_path = os.path.join(chunk_dir, f"chunk_{next_chunk_idx:04d}.npz")
                chunk_last_idx, ok_chunk = _save_signal_chunk_npz(chunk_path, t_vec, v_pre, v_post, axon_vs, chunk_last_idx)
                if ok_chunk:
                    chunk_paths.append(chunk_path)
                    next_chunk_idx += 1
                with open(latest_meta_path, "wb") as f:
                    pickle.dump(
                        {
                            "chunks": chunk_paths,
                            "next_chunk_idx": next_chunk_idx,
                            "t": float(h.t),
                            "tstop": float(total_time),
                            "dt": float(dt),
                            "timestamp": datetime.now().isoformat(),
                        },
                        f,
                    )
            except Exception as e:
                logging.warning(f"[RESUME] Failed to finalize chunk: {e}")

        # Convert recorded data (prefer chunk reconstruction when available)
        axon_vs_array_from_chunks = None
        if ENABLE_TIMESTEP_RESUME and chunk_paths:
            t_array, v_pre_raw, v_post_raw, _axon_chunks = _load_signal_chunks_npz(chunk_paths)
            axon_vs_array_from_chunks = _axon_chunks if _axon_chunks else None
            t_array = np.asarray(t_array)
            v_pre_raw = np.asarray(v_pre_raw)
            v_post_raw = np.asarray(v_post_raw)
        else:
            t_array = np.array(t_vec)
            v_pre_raw = np.array(v_pre)
            v_post_raw = np.array(v_post)

        # FIX: Add conditional for signal noise (aligned with Section_3)
        if ENABLE_SIGNAL_NOISE:
            v_pre_array = add_minimal_noise(np.asarray(v_pre_raw))
            v_post_array = add_minimal_noise(np.asarray(v_post_raw))
        else:
            v_pre_array = np.asarray(v_pre_raw)
            v_post_array = np.asarray(v_post_raw)

        v_netcon_src_array = None
        try:
            if v_netcon_src is not None:
                v_netcon_src_array = np.asarray(v_netcon_src)
        except Exception:
            v_netcon_src_array = None
        
        # Convert axon recordings
        axon_vs_array = []
        axon_locations = []
        if axon_vs_array_from_chunks is not None and len(axon_vs_array_from_chunks) > 0:
            # Prefer reconstructed full axon traces when time-step resume is enabled
            for i, arr in enumerate(axon_vs_array_from_chunks):
                axon_vs_array.append(np.asarray(arr))
                if i < len(axon_sections):
                    location = sum(sec.L for sec in axon_sections[:i+1])
                else:
                    location = i * 100.0
                axon_locations.append(location)
        elif axon_vs:
            for i, v in enumerate(axon_vs):
                if v is not None:
                    axon_vs_array.append(np.array(v))
                    # Calculate approximate location (simplified)
                    if i < len(axon_sections):
                        location = sum(sec.L for sec in axon_sections[:i+1])
                    else:
                        location = i * 100.0  # Default spacing
                    axon_locations.append(location)
                else:
                    axon_vs_array.append(None)
                    axon_locations.append(0.0)
        
        # 
        # Debug: Analyze AP peaks at each stimulation time (10ms paired interval, aligned with Section_3)
        # Also check axon voltage to compare with soma voltage
        # NOTE: This must be AFTER axon_vs_array is defined
        import json
        # Note: os is already imported at top of file
        all_stim_times_for_analysis = [100, 250, 260, 600, 750, 760, 1100, 1250, 1260, 1600, 1750, 1760, 2100, 2250, 2260]
        ap_detection_results = []
        for st in all_stim_times_for_analysis:
            # Find peak in 15ms window after stimulation
            window_mask = (t_array >= st) & (t_array <= st + 15)
            if np.any(window_mask):
                # Soma peak
                v_soma_window = v_pre_array[window_mask]
                soma_peak_v = float(np.max(v_soma_window))
                soma_is_ap = bool(soma_peak_v > 0)
                # Axon peak (use first axon recording if available)
                axon_peak_v = None
                axon_is_ap = None
                if axon_vs_array and len(axon_vs_array) > 0 and axon_vs_array[0] is not None:
                    v_axon_window = axon_vs_array[0][window_mask]
                    axon_peak_v = float(np.max(v_axon_window))
                    axon_is_ap = bool(axon_peak_v > 0)
                ap_detection_results.append({
                    "stim_time": st, 
                    "soma_peak_v": soma_peak_v, 
                    "soma_is_ap": soma_is_ap,
                    "axon_peak_v": axon_peak_v,
                    "axon_is_ap": axon_is_ap
                })
        # Ensure directory exists (use Section_4 script directory)
        log_dir = _SECTION_4_DIR
        os.makedirs(log_dir, exist_ok=True)
        with open(DEBUG_LOG_PATH, 'a') as f:
            f.write(json.dumps({"hypothesisId": "AP_DETECTION", "location": "Section_4_Simulation.py:post_sim", "message": "AP detection (soma + axon)", "data": {"results": ap_detection_results}, "timestamp": __import__('time').time()}) + '\n')
        # #endregion
        
        logging.info(f"Simulation completed, data length: {len(t_array)} points, time range: {t_array[0]:.1f}-{t_array[-1]:.1f}ms")
        
        ap_propagation = None
        phase_stim_for_cv = {}
        if phase_names and len(phase_names) >= 5:
            _single_stims = [100, 600, 1100, 1600, 2100]
            for pname, st in zip(phase_names[:5], _single_stims):
                phase_stim_for_cv[pname] = st
        if axon_vs_array and len(axon_vs_array) > 0:
            ap_propagation = build_ap_propagation_metrics_s3(
                t_array, v_pre_array, axon_vs_array, recording_points,
                dedicated_probe_result, phase_stim_for_cv, axon_sections=axon_sections,
                pre_type=pre_type)
            logging.info(
                f"AP/CV (S3 node12): detected={ap_propagation['ap_detected']}, "
                f"cv={ap_propagation['conduction_velocity_m_per_s']:.3f} m/s "
                f"method={ap_propagation.get('cv_method')}")

        # Revision: conduction along the whole presynaptic chain for the single stimulus of every
        # phase.  Velocity = distance between the centres of the first and the last node /
        # difference of their upward crossings of -20 mV; no velocity when the last node does not
        # cross -20 mV.  The values above (two recording points about 100 um apart near the start
        # of the chain, or the separate probe run made before the main run) are kept unchanged in
        # 'ap_propagation'.
        _rev_conduction = None
        if _rev_node_vecs:
            _rev_traces = [np.array(_v.as_numpy(), dtype=float) for _v in _rev_node_vecs]
            _rev_tn = np.asarray(t_array, dtype=float)

            def _rev_count_up(_v, _t0, _t1, _level=-20.0):
                _v = np.asarray(_v, dtype=float)
                _n = min(_v.size, _rev_tn.size)
                _sel = (_rev_tn[:_n] >= _t0) & (_rev_tn[:_n] < _t1)
                _w = _v[:_n][_sel]
                return int(np.count_nonzero((_w[:-1] <= _level) & (_w[1:] > _level))) if _w.size > 1 else 0

            _rev_conduction = dict(
                release_site='last node' if _rev_flags.pair_output_at_last_node() else 'second node (as copied)',
                n_nodes=len(_rev_traces), phases={},
            )
            for _rev_phase in phase_names:
                _rev_single = [float(_i['time']) for _i in stim_info
                               if _i['phase'] == _rev_phase and _i['type'] == 'single']
                _rev_pair_t = [float(_i['time']) for _i in stim_info
                               if _i['phase'] == _rev_phase and _i['type'] == 'paired_1st']
                if not _rev_single:
                    continue
                _rev_t0 = _rev_single[0]
                _rev_t1 = _rev_pair_t[0] if _rev_pair_t else _rev_t0 + 150.0
                _rev_c = _rev_pair.chain_conduction(
                    _rev_tn, _rev_traces, _rev_chain_pre["node_mid_um"],
                    t_from=_rev_t0, t_to=_rev_t1, level=-20.0,
                    release_threshold=float(netcon_release_threshold), soma_trace=v_pre_raw,
                )
                _rev_c['stim_ms'] = _rev_t0
                _rev_c['layers_at_stim'] = int(myelin_manager.calculate_myelin_parameters(
                    _rev_t0, cell_type=pre_type, is_tracked_neuron=False)[1])
                _rev_c['myelin_index_at_stim'] = float(myelin_manager.calculate_myelin_parameters(
                    _rev_t0, cell_type=pre_type, is_tracked_neuron=False)[3])
                _rev_c['n_spikes_soma'] = _rev_count_up(v_pre_raw, _rev_t0, _rev_t1)
                _rev_c['n_spikes_first_node'] = _rev_count_up(_rev_traces[0], _rev_t0, _rev_t1)
                _rev_c['n_spikes_last_node'] = _rev_count_up(_rev_traces[-1], _rev_t0, _rev_t1)
                _rev_conduction['phases'][_rev_phase] = _rev_c
            # whole run: spikes at the soma, the first and the last node (15 stimuli are given)
            _rev_conduction['n_stimuli'] = int(len(stim_times))
            _rev_conduction['n_spikes_soma'] = _rev_count_up(v_pre_raw, 0.0, float(total_time) + 1.0)
            _rev_conduction['n_spikes_first_node'] = _rev_count_up(_rev_traces[0], 0.0, float(total_time) + 1.0)
            _rev_conduction['n_spikes_last_node'] = _rev_count_up(_rev_traces[-1], 0.0, float(total_time) + 1.0)
            logging.info("[REV] conduction per phase: " + "; ".join(
                f"{_k}: L={_c.get('layers_at_stim')}, last node {_c.get('peak_last_node_mV')} mV, "
                f"v={_c.get('velocity_m_s')}" for _k, _c in _rev_conduction['phases'].items()))
            del _rev_traces
        
        # ============= Improved PSP analysis section =============
        # Analyze PSP response for each stimulus - improved version, correctly handling complete paired PSP
        psp_results = []
        psp_amplitudes = []
        psp_times = []
        
        # First handle complete paired PSP analysis for paired stimuli
        for phase_name in phase_names:
            phase_stims = [(info['time'], info['type'], i) for i, info in enumerate(stim_info) 
                          if info['phase'] == phase_name]
            
            # Separate single and paired stimuli
            single_stims = [(time, typ, idx) for time, typ, idx in phase_stims if typ == 'single']
            paired_1st_stims = [(time, typ, idx) for time, typ, idx in phase_stims if typ == 'paired_1st']
            paired_2nd_stims = [(time, typ, idx) for time, typ, idx in phase_stims if typ == 'paired_2nd']
            
            # Process single stimuli
            for stim_time, stim_type, stim_idx in single_stims:
                next_stim_time = paired_1st_stims[0][0] if paired_1st_stims else (stim_time + 150.0)
                thickness, num_layers, g_ratio, myelin_index = myelin_manager.calculate_myelin_parameters(
                    stim_time, cell_type=pre_type, is_tracked_neuron=False)
                psp_trigger = _psp_trigger_start_for_stim(
                    t_array, v_pre_array, stim_time, next_stim_time, delay_ms=synapse_nc_delay_hint
                )
                psp_metrics = analyze_psp(
                    t_array,
                    v_post_array,
                    is_epsp=(pre_type == 'pyramidal'),
                    stim_start=psp_trigger,
                    config=config,
                    next_stim_start=next_stim_time,
                )
                psp_metrics['trigger_start'] = float(psp_trigger)
                psp_metrics['stim_ms'] = float(stim_time)
                psp_metrics['trigger_mode'] = (
                    'pre_ap_aligned' if abs(psp_trigger - float(stim_time)) > 0.05 else 'stim_aligned'
                )
                term_peak = _terminal_ap_peak_after_stim(
                    t_array, v_netcon_src_array, stim_time, window_ms=15.0
                ) if v_netcon_src_array is not None else None
                if v_netcon_src_array is not None and 'disabled' not in str(netcon_source_mode).lower():
                    release_ok = (
                        term_peak is not None and float(term_peak) >= float(netcon_release_threshold)
                    )
                    psp_metrics['terminal_ap_peak'] = term_peak
                    psp_metrics['netcon_release_threshold'] = float(netcon_release_threshold)
                    psp_metrics['synaptic_transmission_success'] = bool(release_ok)
                
                psp_result = {
                    'stim_time': stim_time,
                    'stim_type': stim_type,
                    'stim_phase': phase_name,
                    'psp_metrics': psp_metrics,
                    'myelin_index': myelin_index,
                    'thickness': thickness,
                    'num_layers': num_layers,
                    'g_ratio': g_ratio,
                    'phase': myelin_manager.get_current_phase(stim_time),
                    'time': t_array.copy(),  # Ensure time series data is properly copied
                    'v_post': v_post_array.copy()  # Ensure voltage trace data is properly copied
                }
                psp_results.append(psp_result)
                psp_amplitudes.append(psp_metrics.get('amplitude', 0))
                psp_times.append(stim_time)
            
            # Process paired stimuli - use complete paired PSP analysis
            if paired_1st_stims and paired_2nd_stims:
                stim1_time = paired_1st_stims[0][0]
                stim2_time = paired_2nd_stims[0][0]
                
                # Use complete paired PSP analysis function (returns same metrics twice for compatibility)
                paired_metrics, _ = analyze_paired_psp_complete(
                    t_array, v_post_array, stim1_time, stim2_time, 
                    is_epsp=(pre_type == 'pyramidal'), config=config)
                
                # Get myelin parameters (use average of both time points for the complete response)
                thickness1, num_layers1, g_ratio1, myelin_index1 = myelin_manager.calculate_myelin_parameters(
                    stim1_time, cell_type=pre_type, is_tracked_neuron=False)
                thickness2, num_layers2, g_ratio2, myelin_index2 = myelin_manager.calculate_myelin_parameters(
                    stim2_time, cell_type=pre_type, is_tracked_neuron=False)
                
                # Average myelin parameters for the complete paired response
                avg_thickness = (thickness1 + thickness2) / 2
                avg_num_layers = (num_layers1 + num_layers2) / 2
                avg_g_ratio = (g_ratio1 + g_ratio2) / 2
                avg_myelin_index = (myelin_index1 + myelin_index2) / 2
                
                # Single complete paired PSP result
                paired_psp_result = {
                    'stim_time': stim1_time,  # Use first stimulation time as reference
                    'stim2_time': stim2_time,  # Store second stimulation time
                    'stim_type': 'paired_complete',
                    'stim_phase': phase_name,
                    'psp_metrics': paired_metrics,
                    'myelin_index': avg_myelin_index,
                    'thickness': avg_thickness,
                    'num_layers': avg_num_layers,
                    'g_ratio': avg_g_ratio,
                    'phase': myelin_manager.get_current_phase(stim1_time),
                    'time': t_array.copy(),  # Ensure time series data is properly copied
                    'v_post': v_post_array.copy()  # Ensure voltage trace data is properly copied
                }
                
                psp_results.append(paired_psp_result)
                # Use max_amplitude from complete paired PSP analysis
                max_amplitude = paired_metrics.get('max_amplitude', 0)
                psp_amplitudes.append(max_amplitude)
                psp_times.append(stim1_time)  # Use first stimulation time as reference
        
        # Analyze complete paired PSP responses across phases
        paired_analysis = {}
        for phase_name in phase_names:
            phase_stims = [r for r in psp_results if r['stim_phase'] == phase_name]
            paired_stims = [r for r in phase_stims if r['stim_type'] == 'paired_complete']
            
            if paired_stims:
                # Use complete paired PSP metrics
                paired_metrics = paired_stims[0]['psp_metrics']
                
                max_amplitude = paired_metrics.get('max_amplitude', 0)
                total_auc = paired_metrics.get('total_auc', 0)
                total_energy = paired_metrics.get('total_energy', 0)
                summation = paired_metrics.get('summation', 0)
                
                paired_analysis[phase_name] = {
                    'max_amplitude': max_amplitude,
                    'total_auc': total_auc,
                    'total_energy': total_energy,
                    'summation': summation,
                    'analysis_method': 'complete_paired_psp'  # Marked as complete analysis
                }
        
        logging.info("Complete paired PSP analysis:")
        for phase, data in paired_analysis.items():
            logging.info(f"  {phase}: Max_amp={data['max_amplitude']:.3f}mV, Summation={data['summation']:.3f}mV, AUC={data['total_auc']:.2f}mV·ms, Energy={data['total_energy']:.2f}mV²·ms")

        try:
            diag_rows = []
            for r in psp_results:
                if r.get('stim_type') != 'single':
                    continue
                m = r.get('psp_metrics', {})
                term_peak = m.get('terminal_ap_peak')
                thr = m.get('netcon_release_threshold')
                margin = (float(term_peak) - float(thr)) if (term_peak is not None and thr is not None) else None
                w_scale = _mech1_presynaptic_weight_factor(float(r.get('num_layers', 0)), pre_type)
                diag_rows.append({
                    'phase': r.get('stim_phase'),
                    'stim_time_ms': r.get('stim_time'),
                    'num_layers': r.get('num_layers'),
                    'myelin_index': r.get('myelin_index'),
                    'terminal_ap_peak_mv': term_peak,
                    'netcon_threshold_mv': thr,
                    'conduction_margin_mv': margin,
                    'mech1_weight_scale': w_scale,
                    'synaptic_transmission_success': m.get('synaptic_transmission_success'),
                    'psp_amplitude_mv': m.get('amplitude'),
                })
            for phase_name, data in paired_analysis.items():
                paired_rec = next((r for r in psp_results
                                    if r.get('stim_phase') == phase_name and r.get('stim_type') == 'paired_complete'), None)
                peak_v = (paired_rec['psp_metrics'].get('baseline', np.nan) + data.get('max_amplitude', 0)
                          if paired_rec else np.nan)
                diag_rows.append({
                    'phase': phase_name,
                    'stim_time_ms': paired_rec.get('stim_time') if paired_rec else None,
                    'num_layers': paired_rec.get('num_layers') if paired_rec else None,
                    'myelin_index': paired_rec.get('myelin_index') if paired_rec else None,
                    'terminal_ap_peak_mv': None,
                    'netcon_threshold_mv': None,
                    'conduction_margin_mv': None,
                    'mech1_weight_scale': None,
                    'synaptic_transmission_success': None,
                    'psp_amplitude_mv': data.get('max_amplitude'),
                    'paired_post_peak_v_est_mv': peak_v,
                    'paired_post_ap_like': bool(np.isfinite(peak_v) and peak_v > 0.0),
                })
            diag_df = pd.DataFrame(diag_rows)
            diag_path = os.path.join(save_dir, 'single_stim_conduction_diagnostics.csv')
            diag_df.to_csv(diag_path, index=False)
            logging.info(f"Conduction margin diagnostics saved to: {diag_path}")
            for row in diag_rows:
                if row.get('conduction_margin_mv') is not None:
                    logging.info(
                        f"[CONDUCTION DIAG] {row['phase']}: L={row['num_layers']}, "
                        f"margin={row['conduction_margin_mv']:.2f}mV, "
                        f"w_scale={row['mech1_weight_scale']:.3f}, "
                        f"amp={row['psp_amplitude_mv']:.3f}mV"
                    )
                elif 'paired_post_ap_like' in row:
                    logging.info(
                        f"[CONDUCTION DIAG] {row['phase']} (paired): "
                        f"post_peak≈{row.get('paired_post_peak_v_est_mv')}, "
                        f"ap_like={row.get('paired_post_ap_like')}"
                    )
        except Exception as _diag_e:
            logging.warning(f"Conduction margin diagnostics failed: {_diag_e}")

        # Save complete time series data
        # Note: pre_cell and post_cell are NEURON objects and cannot be pickled
        # Store cell information as metadata instead
        def _vector_to_np(vec):
            try:
                if hasattr(vec, "to_python"):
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

        if _rev_seg_post is not None:
            # Revision: currents of all segments (nA), spread over the 3-D intervals they cover.
            pre_imem, _rev_d_pre = (None, None)
            if _rev_seg_pre is not None:
                pre_imem, _rev_d_pre = _rev_seg_pre.collect()
            pre_imem_vectors = []
            gc.collect()
            post_imem, _rev_d_post = _rev_seg_post.collect()
            post_imem_vectors = []
            gc.collect()
            _rev_lfp_diag = dict(
                method="one i_membrane_ vector per segment (nA), spread over the 3-D intervals it covers",
                pre=_rev_d_pre, post=_rev_d_post, slim_output=bool(_rev_slim_output),
                stored_in_result_files=not _rev_slim_output,
            )
            logging.info(f"[REV] segment currents collected: {_rev_lfp_diag}")
            # the spatial heat map takes the currents of the postsynaptic cell from here
            _rev_post_currents_for_lfp = post_imem
            if _rev_slim_output:
                pre_imem = None
                post_imem = None
        else:
            pre_imem = _imem_vectors_to_matrix_lowmem(pre_imem_vectors, "pre")
            pre_imem_vectors = []
            gc.collect()

            post_imem = _imem_vectors_to_matrix_lowmem(post_imem_vectors, "post")
            post_imem_vectors = []
            gc.collect()

        # Revision diagnostics of the postsynaptic side: potential at the soma and at the synapse
        # site (baseline, largest deviation after the single stimulus of every phase, spikes).
        _rev_post_diag = None
        _rev_other = None
        try:
            _rev_tn = np.asarray(t_array, dtype=float)
            _rev_other = np.asarray(_rev_v_post_other, dtype=float)

            def _rev_trace_stats(_v):
                _v = np.asarray(_v, dtype=float)
                if _v.size != _rev_tn.size or _v.size == 0:
                    return None
                _out = dict(peak_mV=float(np.max(_v)), min_mV=float(np.min(_v)),
                            n_upward_crossings_0mV=int(np.count_nonzero((_v[:-1] <= 0.0) & (_v[1:] > 0.0))),
                            phases={})
                for _ph in phase_names:
                    _s = [float(_i['time']) for _i in stim_info if _i['phase'] == _ph and _i['type'] == 'single']
                    _p = [float(_i['time']) for _i in stim_info if _i['phase'] == _ph and _i['type'] == 'paired_1st']
                    if not _s:
                        continue
                    _b = (_rev_tn >= _s[0] - 5.0) & (_rev_tn < _s[0] - 1.0)
                    _w = (_rev_tn >= _s[0]) & (_rev_tn < (_p[0] if _p else _s[0] + 150.0))
                    if not (np.any(_b) and np.any(_w)):
                        continue
                    _base = float(np.mean(_v[_b]))
                    _dev = _v[_w] - _base
                    _out['phases'][_ph] = dict(
                        baseline_mV=_base,
                        single_stim_extreme_deviation_mV=float(_dev[np.argmax(np.abs(_dev))]),
                    )
                return _out

            _rev_main_stats = _rev_trace_stats(np.asarray(v_post_raw, dtype=float))
            _rev_other_stats = _rev_trace_stats(_rev_other)
            _rev_post_diag = dict(
                psp_recorded_at='soma' if _rev_psp_at_soma else 'synapse_site',
                soma=_rev_main_stats if _rev_psp_at_soma else _rev_other_stats,
                synapse_site=_rev_other_stats if _rev_psp_at_soma else _rev_main_stats,
            )
        except Exception as _rev_e:
            logging.warning(f"[REV] postsynaptic diagnostics failed: {_rev_e}")

        time_series_data = {
            't': t_array,
            'v_pre': v_pre_array,
            'v_post': v_post_array,
            'pre_imem': pre_imem,
            'post_imem': post_imem,
            'pre_imem_segments': pre_imem_segments,
            'post_imem_segments': post_imem_segments,
            'stim_times': stim_times,
            'stim_info': stim_info,  # Add stimulation type information
            'psp_results': psp_results,
            'paired_analysis': paired_analysis,  # Add complete paired PSP analysis
            'myelin_dynamics': myelin_manager.get_tracked_neuron_data(),
            'connection_type': f'{pre_type}_to_{post_type}',
            'phase_duration': phase_duration,  # Add phase duration information
            'phase_names': phase_names,  # Add phase names
            'analysis_version': 'complete_paired_psp',  # Marked as complete paired PSP analysis
            'ap_propagation': ap_propagation,  # Add axonal AP propagation analysis
            'axon_vs_array': axon_vs_array,  # Add axon voltage recordings
            'axon_locations': axon_locations,  # Add axon recording locations
            'axon_point_types': axon_point_types,  # Add axon recording point types
            'pre_type': pre_type,  # Add pre-synaptic cell type
            'post_type': post_type  # Add post-synaptic cell type
            # Note: pre_cell and post_cell cannot be pickled (NEURON objects)
            # They are stored separately for LFPy calculations if needed
        }

        # Revision diagnostics (plain values; written to rev_manifest.json of the repeat)
        if _rev_conduction is not None:
            time_series_data['rev_conduction'] = _rev_conduction
        if _rev_lfp_diag is not None:
            time_series_data['rev_lfp'] = _rev_lfp_diag
        time_series_data['rev_cells'] = dict(
            pre=dict(getattr(pre_cell, 'rev', None) or {}), post=dict(getattr(post_cell, 'rev', None) or {}),
        )
        time_series_data['rev_seeds'] = dict(
            pre=((pre_varied_params_dict or {}).get('_variation_info') or {}).get('rev_seed'),
            post=((post_varied_params_dict or {}).get('_variation_info') or {}).get('rev_seed'),
            rng_mode=((pre_varied_params_dict or {}).get('_variation_info') or {}).get('variation_rng_mode'),
        )
        time_series_data['rev_variation'] = dict(
            pre={_k: float(_v) for _k, _v in (pre_varied_params_dict or {}).items() if isinstance(_v, (int, float))},
            post={_k: float(_v) for _k, _v in (post_varied_params_dict or {}).items() if isinstance(_v, (int, float))},
        )
        if _rev_post_diag is not None:
            time_series_data['rev_post'] = _rev_post_diag
        if _rev_other is not None and _rev_other.size == np.asarray(t_array).size:
            time_series_data['v_post_other_rev'] = _rev_other.astype(np.float32)
            time_series_data['v_post_other_rev_place'] = 'synapse_site' if _rev_psp_at_soma else 'soma'
        try:
            time_series_data['rev_synapse'] = dict(
                section=str(syn_section.name()) if syn_section is not None else None, x=float(syn_location),
                z_um=get_section_z_at_rel_position(syn_section, syn_location) if syn_section is not None else None,
                e_rev_end_mV=float(syn.e), tau1_ms=float(syn.tau1), tau2_ms=float(syn.tau2),
                weight_initial_uS=float(weight), weight_before_presynaptic_factor_uS=float(netcon_base_weight),
                netcon_threshold_mV=float(netcon_release_threshold), netcon_delay_ms=float(delay),
                netcon_source=str(pre_sec.name()), netcon_source_x=float(netcon_source_x),
                netcon_source_mode=str(netcon_source_mode),
                site_mode=getattr(post_cell, '_rev_syn_site_mode', None),
                site_info=getattr(post_cell, '_rev_syn_site_info', None),
                weight_scale=getattr(post_cell, '_rev_syn_weight_scale', None),
            )
        except Exception as _rev_e:
            logging.warning(f"[REV] synapse summary failed: {_rev_e}")
        time_series_data['rev_run'] = dict(
            dt_ms=float(h.dt), secondorder=int(h.secondorder), cvode_active=bool(h.CVode().active()), celsius=float(h.celsius),
            n_samples=int(np.asarray(t_array).size), t_end_ms=float(np.asarray(t_array)[-1]),
            lightweight=bool(S4_LIGHTWEIGHT_SWEEP),
        )
        
        # Create a separate dictionary for pickle (without NEURON objects)
        pickle_data = time_series_data.copy()
        pickle_data["pre_imem_segments"] = _imem_segments_for_pickle(
            pickle_data.get("pre_imem_segments")
        )
        pickle_data["post_imem_segments"] = _imem_segments_for_pickle(
            pickle_data.get("post_imem_segments")
        )

        # Save data (without NEURON objects)
        try:
            with open(os.path.join(save_dir, 'continuous_dynamics.pkl'), 'wb') as f:
                pickle.dump(pickle_data, f)
        except Exception as pickle_error:
            logging.warning(f"Failed to save pickle file: {pickle_error}")
            # Save as JSON instead (without NEURON objects)
            json_data = {k: v for k, v in pickle_data.items() 
                        if not isinstance(v, (np.ndarray, list)) or 
                        (isinstance(v, list) and len(v) == 0) or
                        (isinstance(v, np.ndarray) and v.size < 1000)}
            with open(os.path.join(save_dir, 'continuous_dynamics.json'), 'w') as f:
                json.dump(json_data, f, default=str)
        
        # Store cell objects separately for LFPy (not in pickle)
        time_series_data['pre_cell'] = pre_cell  # For LFPy calculations
        time_series_data['post_cell'] = post_cell  # For LFPy calculations
        
        if S4_LIGHTWEIGHT_SWEEP:
            logging.info("Section_4: S4_LIGHTWEIGHT_SWEEP=1 -- 跳过time_series.npz落盘与连续动态/热图可视化")
        else:
            # Save as numpy format for analysis
            np.savez(
                os.path.join(save_dir, 'time_series.npz'),
                t=t_array,
                v_pre=v_pre_array,
                v_post=v_post_array,
                pre_imem=pre_imem if pre_imem is not None else np.array([]),
                post_imem=post_imem if post_imem is not None else np.array([]),
                stim_times=stim_times,
                psp_amplitudes=psp_amplitudes,
                psp_times=psp_times,
            )

            # Plot continuous dynamic results
            plot_continuous_dynamics(time_series_data, save_dir, myelin_manager)

            # Generate spatial LFP heatmap
            # [REV] plot_spatial_membrane_potential_heatmap looks for the currents in
            # post_cell.imem.  The copied code never sets that attribute, so every production heat
            # map took the fallback "Transmembrane current not recorded, approximating from
            # voltage": dV/dt of the recorded postsynaptic potential as ONE current, multiplied by
            # the transfer column of the first line source.  With the corrected import the
            # recorded currents (nA, one row per line source) are handed over; if their number
            # does not match the line sources the function logs an error and makes no heat map
            # (rev_lfp.heatmap_written = False) instead of falling back silently.
            if _rev_post_currents_for_lfp is not None:
                post_cell.imem = _rev_post_currents_for_lfp
                if isinstance(time_series_data.get('rev_lfp'), dict):
                    time_series_data['rev_lfp']['heatmap_source'] = 'recorded segment currents of the postsynaptic cell'
                    time_series_data['rev_lfp']['heatmap_current_rows'] = int(_rev_post_currents_for_lfp.shape[0])
            try:
                logging.info(f"Generating spatial LFP heatmap for {pre_type} -> {post_type}")
                timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                heatmap_title = f"{pre_type}_{post_type}_dynamic_{timestamp_str}"
                _rev_heatmap_ok = plot_spatial_membrane_potential_heatmap(time_series_data, save_dir, heatmap_title)
                if isinstance(time_series_data.get('rev_lfp'), dict):
                    time_series_data['rev_lfp']['heatmap_written'] = bool(_rev_heatmap_ok)
            except Exception as e:
                logging.warning(f"Failed to generate spatial LFP heatmap: {str(e)}")
                import traceback
                logging.warning(f"Traceback: {traceback.format_exc()}")
            if _rev_post_currents_for_lfp is not None:
                post_cell.imem = None
                _rev_post_currents_for_lfp = None
                gc.collect()
        
        logging.info(f"Continuous dynamic simulation completed: {pre_type} -> {post_type}")
        
        # Clean up NEURON objects
        for sec in h.allsec():
            h.delete_section(sec=sec)
        
        return time_series_data
            
    except Exception as e:
        logging.error(f"Continuous dynamic simulation failed: {str(e)}")
        import traceback
        logging.error(f"Traceback: {traceback.format_exc()}")
        try:
            pre_imem_vectors = None
            post_imem_vectors = None
        except Exception:
            pass
        gc.collect()
        return None

def analyze_psp(t, v, baseline=None, is_epsp=True, stim_start=0, config=None, next_stim_start=None):
    # Add detailed logging
    logging.info(f"PSP analysis started: data length={len(t)}, time range=[{t[0]}, {t[-1]}], voltage range=[{np.min(v)}, {np.max(v)}]")
    logging.info(f"PSP type: {'EPSP' if is_epsp else 'IPSP'}, stimulation time: {stim_start}ms")

    metrics = {
        'is_epsp': is_epsp,
        'psp_type': 'EPSP' if is_epsp else 'IPSP',
        'amplitude': 0,
        'baseline': 0,
        'rise_time': 0,
        'decay_time': 0,
        'duration': 0,
        'half_width': 0,
        'peak_time': np.nan,
        'time_to_peak': np.nan,
        'peak_idx': -1,
        'peak_value': np.nan,
        'start_time': stim_start + 1,
        'end_time': stim_start + 30,
        'psp_window': [-1, -1],
        'auc': 0.0,  # New: AUC
        'energy': 0.0  # New: PSP energy
    }

    try:
        baseline_start = max(0, stim_start - 5)
        baseline_end = stim_start - 1
        
        baseline_mask = (t >= baseline_start) & (t <= baseline_end)
        if np.any(baseline_mask):
            baseline = np.mean(v[baseline_mask])
            logging.info(f"Baseline calculation: window=[{baseline_start:.1f}, {baseline_end:.1f}]ms, value={baseline:.2f}mV")
        else:
            baseline = v[0]  # If baseline window cannot be obtained, use the first point
            logging.info(f"Use initial value as baseline: {baseline:.2f}mV")
        
        metrics['baseline'] = baseline

        # 2. Response window analysis - aligned with Section_3 (150ms window)
        response_start = stim_start  # Start from stimulation time (aligned with Section_3)
        response_duration = 150  # Analyze 150ms window (aligned with Section_3)
        response_end = response_start + response_duration
        if next_stim_start is not None:
            try:
                next_stim = float(next_stim_start)
                if next_stim > stim_start:
                    response_end = min(response_end, next_stim - 0.5)
            except Exception:
                pass
        if response_end <= response_start:
            response_end = response_start + min(5.0, response_duration)
        
        response_mask = (t >= response_start) & (t <= response_end)
        v_response = v[response_mask]
        t_response = t[response_mask]
        
        if len(v_response) == 0:
            logging.warning("No data points in response window")
            return metrics

        # 3. Calculate AUC and energy (calculate regardless of amplitude size)
        try:
            auc = calculate_psp_auc(t, v, baseline, stim_start, window_duration=response_duration)
            energy = calculate_psp_energy(t, v, baseline, stim_start, window_duration=response_duration)
            metrics['auc'] = auc
            metrics['energy'] = energy
            logging.info(f"PSP AUC: {auc:.3f} mV·ms, Energy: {energy:.3f} mV²·ms")
        except Exception as e:
            logging.error(f"Error calculating AUC or energy: {str(e)}")
            metrics['auc'] = 0.0
            metrics['energy'] = 0.0

        # 4. PSP detection and analysis (peak search delay aligned with Section_3)
        v_shift_r = np.asarray(v_response, dtype=float) - float(baseline)
        peak_search_delay_ms = 1.0
        peak_search_mask = np.asarray(t_response, dtype=float) >= (float(stim_start) + peak_search_delay_ms)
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
            peak_idx_local = (
                int(peak_idx_candidates[0])
                if len(peak_idx_candidates) > 0
                else int(np.argmin(np.abs(np.asarray(t_response, dtype=float) - peak_time)))
            )
        else:
            if is_epsp:
                peak_idx_local = int(np.argmax(v_shift_r))
            else:
                peak_idx_local = int(np.argmin(v_shift_r))
            peak_value = float(v_response[peak_idx_local])
            peak_time = float(t_response[peak_idx_local])

        if is_epsp:
            amplitude = float(peak_value - baseline)
        else:
            amplitude = float(baseline - peak_value)
        amplitude = float(max(0.0, amplitude))
        metrics['amplitude'] = amplitude
        if amplitude > 0:
            metrics['peak_value'] = peak_value
            metrics['peak_time'] = peak_time
            metrics['time_to_peak'] = peak_time - stim_start
            response_indices = np.where(response_mask)[0]
            metrics['peak_idx'] = response_indices[peak_idx_local]
            metrics['psp_window'] = [response_indices[0], response_indices[-1]]

        min_amplitude = 0.1
        if amplitude > min_amplitude:
            v_shift = v_shift_r
            logging.info(f"Detected PSP: amplitude={amplitude:.2f}mV, peak time={peak_time:.2f}ms")
            if is_epsp:
                rise_mask = v_shift[:peak_idx_local+1] >= 0.1 * amplitude
                decay_mask = v_shift[peak_idx_local:] >= 0.37 * amplitude
            else:
                rise_mask = v_shift[:peak_idx_local+1] <= -0.1 * amplitude
                decay_mask = v_shift[peak_idx_local:] <= -0.37 * amplitude
            
            if np.any(rise_mask):
                rise_start = t_response[np.where(rise_mask)[0][0]]
                rise_end = t_response[peak_idx_local]
                metrics['rise_time'] = rise_end - rise_start
            
            if np.any(decay_mask):
                decay_start = t_response[peak_idx_local]
                decay_end = t_response[peak_idx_local + np.where(decay_mask)[0][-1]]
                metrics['decay_time'] = decay_end - decay_start
            
            # Calculate half width
            half_amplitude = amplitude / 2
            if is_epsp:
                half_width_mask = v_shift >= half_amplitude
            else:
                half_width_mask = v_shift <= -half_amplitude
            
            if np.any(half_width_mask):
                half_width_indices = np.where(half_width_mask)[0]
                metrics['half_width'] = t_response[half_width_indices[-1]] - t_response[half_width_indices[0]]
        else:
            logging.info(f"PSP amplitude ({amplitude:.2f}mV) below threshold ({min_amplitude}mV), but still calculate AUC and energy")

    except Exception as e:
        logging.error(f"PSP analysis error: {str(e)}")
        traceback.print_exc()

    # Final logging output
    logging.info(f"PSP analysis completed: amplitude={metrics['amplitude']:.2f}mV, AUC={metrics['auc']:.3f}mV·ms, energy={metrics['energy']:.3f}mV²·ms")

    return metrics

PAIRED_PSP_ENERGY_WINDOW_MS = 150.0


def analyze_paired_psp_complete(t, v, stim1_time, stim2_time, is_epsp=True, config=None):
    logging.info(f"Complete paired PSP analysis: first stimulus={stim1_time:.1f}ms, second stimulus={stim2_time:.1f}ms, type={'EPSP' if is_epsp else 'IPSP'}")
    
    baseline_window_size = 10
    phase_start_guess = stim1_time - 250.0
    if phase_start_guess >= 0:
        anchor_start = phase_start_guess
        anchor_end = phase_start_guess + (baseline_window_size - 1)
    else:
        anchor_start = max(0, stim1_time - baseline_window_size)
        anchor_end = stim1_time - 1
    baseline_mask = (t >= anchor_start) & (t <= anchor_end)
    if np.any(baseline_mask):
        baseline = np.mean(v[baseline_mask])
    else:
        baseline_start = max(0, stim1_time - baseline_window_size)
        baseline_end = stim1_time - 1
        baseline_mask = (t >= baseline_start) & (t <= baseline_end)
        baseline = np.mean(v[baseline_mask]) if np.any(baseline_mask) else v[0]
    
    # Analyze complete paired response window
    # From first stimulation to well after second stimulation
    response_start = stim1_time + 1
    response_end = stim2_time + 50  # Extended window to capture complete response
    response_mask = (t >= response_start) & (t <= response_end)
    
    paired_metrics = {
        'baseline': baseline,
        'max_amplitude': 0,
        'max_peak_time': stim1_time,
        'total_auc': 0.0,
        'total_energy': 0.0,
        'summation': 0.0,  # Total response strength as one complete process
        'duration': response_end - response_start,
        'stim1_time': stim1_time,
        'stim2_time': stim2_time,
        'inter_stimulus_interval': stim2_time - stim1_time
    }
    
    if np.any(response_mask):
        v_response = v[response_mask]
        t_response = t[response_mask]
        v_shift = v_response - baseline
        
        # Find overall maximum/minimum amplitude in the complete response
        if is_epsp:
            peak_idx = np.argmax(v_shift)
            peak_value = v_response[peak_idx]
            max_amplitude = peak_value - baseline
        else:
            peak_idx = np.argmin(v_shift)
            peak_value = v_response[peak_idx]
            max_amplitude = baseline - peak_value
        
        # Calculate total AUC and energy for complete paired response
        try:
            total_duration = PAIRED_PSP_ENERGY_WINDOW_MS
            total_auc = calculate_psp_auc(t, v, baseline, stim1_time, window_duration=total_duration)
            total_energy = calculate_psp_energy(t, v, baseline, stim1_time, window_duration=total_duration)
        except Exception as e:
            logging.error(f"Error calculating paired PSP AUC/energy: {e}")
            total_auc = 0.0
            total_energy = 0.0
        
        # Calculate summation as the integral of the complete paired response
        # This represents the total effect of the paired stimulation as one process
        summation = abs(max_amplitude)  # Use the maximum amplitude as the overall response strength
        
        paired_metrics.update({
            'max_amplitude': abs(max_amplitude),
            'max_peak_time': t_response[peak_idx],
            'total_auc': total_auc,
            'total_energy': total_energy,
            'summation': summation,
            'time_to_peak': t_response[peak_idx] - stim1_time
        })
        
        logging.info(f"Complete paired PSP analysis: max_amplitude={abs(max_amplitude):.2f}mV, total_AUC={total_auc:.2f}mV·ms, total_energy={total_energy:.2f}mV²·ms")
        logging.info(f"  Response summation={summation:.3f}mV, inter-stimulus interval={stim2_time - stim1_time:.1f}ms")
    
    # Return in the same format for backward compatibility
    # But now both "PSP1" and "PSP2" contain the same complete metrics
    return paired_metrics, paired_metrics

def plot_single_psp_phase_comparison(all_single_results, connection_type, repeat_idx, save_dir):
    """Plot comparison of single PSP waveforms across 5 phases
    
    Args:
        all_single_results: Dictionary with phase names as keys and single stim results as values
        connection_type: Type of synaptic connection
        repeat_idx: Current repeat index
        save_dir: Directory to save the plot
    """
    try:
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        
        # Define phase colors matching Section_2's phase markers
        phase_colors = {
            'initial': '#87CEEB',      # lightblue
            'degradation': '#FFA500',  # orange  
            'minimum': '#FF0000',      # red
            'recovery': '#90EE90',     # lightgreen
            'final': '#800080'         # purple
        }
        
        # Expected phases in order
        phases = ['initial', 'degradation', 'minimum', 'recovery', 'final']
        
        for i, phase in enumerate(phases):
            if phase in all_single_results and all_single_results[phase] is not None:
                result = all_single_results[phase]
                t = result['time']
                v = result['v_post']
                
                logging.info(f"Processing single PSP for phase {phase}: time length={len(t)}, voltage length={len(v)}")
                if len(t) == 0:
                    logging.warning(f"Empty time data for phase {phase}, skipping")
                    continue
                
                # Get the actual stimulation time from result
                stim_time = result.get('stim_time', None)
                if stim_time is None:
                    # Try to find from stim_info as fallback
                    for stim_t, stim_type, stim_idx in result.get('stim_info', []):
                        if stim_type == 'single':
                            stim_time = stim_t
                            break
                
                if stim_time is None:
                    logging.warning(f"No single stimulation time found for phase {phase}")
                    continue
                
                # Extract PSP window (20ms before to 80ms after stimulation)
                window_start = stim_time - 20
                window_end = stim_time + 80
                
                # Find indices for the window
                window_mask = (t >= window_start) & (t <= window_end)
                if not np.any(window_mask):
                    logging.warning(f"No data in PSP window for phase {phase}")
                    continue
                
                # Extract waveform
                t_window = t[window_mask] - stim_time  # Align to stimulation time
                v_window = v[window_mask]
                
                # Calculate baseline (10ms before stimulation)
                baseline_mask = (t >= stim_time - 10) & (t <= stim_time - 1)
                if np.any(baseline_mask):
                    baseline = np.mean(v[baseline_mask])
                else:
                    baseline = v_window[0]
                
                # Subtract baseline for comparison
                v_normalized = v_window - baseline
                
                # Plot the waveform
                color = phase_colors.get(phase, f'C{i}')
                ax.plot(t_window, v_normalized, color=color, linewidth=2.5, 
                       label=f'{phase.replace("_", " ").title()}', alpha=0.8)
                
                logging.info(f"Plotted single PSP for phase {phase}: stim_time={stim_time:.1f}ms, baseline={baseline:.3f}mV, amplitude={np.max(v_normalized):.3f}mV")
        
        # Formatting
        ax.axvline(x=0, color='black', linestyle='--', alpha=0.5, linewidth=1)
        ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3, linewidth=0.5)
        
        ax.set_xlabel('Time from Stimulation (ms)', fontsize=14, fontweight='bold')
        ax.set_ylabel('Voltage Change (mV)', fontsize=14, fontweight='bold')
        ax.set_title(f'Single PSP Waveform Comparison Across Phases\n{connection_type.replace("_", " → ").title()} - Repeat {repeat_idx}', 
                    fontsize=16, fontweight='bold', pad=20)
        
        ax.legend(loc='upper right', fontsize=12, prop={'family': 'Arial'}, framealpha=0.9)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-5, 30)
        
        # Remove background filling
        
        plt.tight_layout()
        
        # Save the plot
        save_path = os.path.join(save_dir, f'single_psp_phase_comparison_repeat_{repeat_idx}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        save_path_svg = os.path.join(save_dir, f'single_psp_phase_comparison_repeat_{repeat_idx}.svg') 
        plt.savefig(save_path_svg, format='svg', bbox_inches='tight', facecolor='white')
        plt.close()
        
        logging.info(f"Single PSP phase comparison saved: {save_path}")
        
    except Exception as e:
        logging.error(f"Error plotting single PSP phase comparison: {e}")


def plot_paired_psp_phase_comparison(all_paired_results, connection_type, repeat_idx, save_dir):
    """Plot comparison of paired PSP waveforms (as a whole) across 5 phases
    
    Args:
        all_paired_results: Dictionary with phase names as keys and paired PSP complete results as values
        connection_type: Type of synaptic connection
        repeat_idx: Current repeat index
        save_dir: Directory to save the plot
    """
    try:
        fig, ax = plt.subplots(1, 1, figsize=(14, 8))
        
        # Define phase colors matching Section_2's phase markers
        phase_colors = {
            'initial': '#87CEEB',      # lightblue
            'degradation': '#FFA500',  # orange  
            'minimum': '#FF0000',      # red
            'recovery': '#90EE90',     # lightgreen
            'final': '#800080'         # purple
        }
        
        # Expected phases in order
        phases = ['initial', 'degradation', 'minimum', 'recovery', 'final']
        
        # Plot paired PSP complete waveforms
        for i, phase in enumerate(phases):
            if phase in all_paired_results and all_paired_results[phase] is not None:
                result = all_paired_results[phase]
                t = result['time']
                v = result['v_post']
                
                logging.info(f"Processing paired PSP for phase {phase}: time length={len(t)}, voltage length={len(v)}")
                if len(t) == 0:
                    logging.warning(f"Empty time data for phase {phase}, skipping")
                    continue
                
                # Get actual stimulation times from result
                first_stim_time = result.get('stim_time', None)
                second_stim_time = result.get('stim2_time', None)
                
                if first_stim_time is None or second_stim_time is None:
                    # Try to find from stim_info as fallback
                    for stim_t, stim_type, stim_idx in result.get('stim_info', []):
                        if stim_type == 'paired_1st':
                            first_stim_time = stim_t
                        elif stim_type == 'paired_2nd':
                            second_stim_time = stim_t
                
                if first_stim_time is None or second_stim_time is None:
                    logging.warning(f"Paired stimulation times not found for phase {phase}")
                    continue
                
                # Extract complete paired PSP window (20ms before first stim to 100ms after first stim)
                window_start = first_stim_time - 20
                window_end = first_stim_time + 100  # Extended to capture complete paired response
                
                window_mask = (t >= window_start) & (t <= window_end)
                if not np.any(window_mask):
                    logging.warning(f"No data in paired PSP window for phase {phase}")
                    continue
                
                t_window = t[window_mask] - first_stim_time  # Align to first stimulation
                v_window = v[window_mask]
                
                # Calculate baseline (10ms before first stimulation)
                baseline_mask = (t >= first_stim_time - 10) & (t <= first_stim_time - 1)
                if np.any(baseline_mask):
                    baseline = np.mean(v[baseline_mask])
                else:
                    baseline = v_window[0]
                
                v_normalized = v_window - baseline
                
                color = phase_colors.get(phase, f'C{i}')
                ax.plot(t_window, v_normalized, color=color, linewidth=2.5, 
                       label=f'{phase.replace("_", " ").title()}', alpha=0.8)
                
                logging.info(f"Plotted paired PSP for phase {phase}: stim1={first_stim_time:.1f}ms, stim2={second_stim_time:.1f}ms, baseline={baseline:.3f}mV, max_amplitude={np.max(v_normalized):.3f}mV")
        
        # Add stimulation markers (will be calculated from actual data)
        ax.axvline(x=0, color='black', linestyle='--', alpha=0.7, linewidth=2, label='First Stim')
        # Second stimulation marker will be calculated based on actual inter-stimulus interval
        if len(all_paired_results) > 0:
            # Get inter-stimulus interval from first available result
            for phase in phases:
                if phase in all_paired_results and all_paired_results[phase] is not None:
                    result = all_paired_results[phase]
                    first_stim_time = None
                    second_stim_time = None
                    for stim_t, stim_type, stim_idx in result.get('stim_info', []):
                        if stim_type == 'paired_1st':
                            first_stim_time = stim_t
                        elif stim_type == 'paired_2nd':
                            second_stim_time = stim_t
                    if first_stim_time is not None and second_stim_time is not None:
                        inter_stim_interval = second_stim_time - first_stim_time
                        ax.axvline(x=inter_stim_interval, color='red', linestyle='--', alpha=0.7, linewidth=2, label='Second Stim')
                        break
        ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3, linewidth=0.5)
        
        ax.set_xlabel('Time from First Stimulation (ms)', fontsize=14, fontweight='bold')
        ax.set_ylabel('Voltage Change (mV)', fontsize=14, fontweight='bold')
        ax.set_title(f'Paired PSP Complete Waveform Comparison Across Phases\n{connection_type.replace("_", " → ").title()} - Repeat {repeat_idx}', 
                    fontsize=16, fontweight='bold', pad=20)
        
        ax.legend(loc='upper right', fontsize=12, prop={'family': 'Arial'}, framealpha=0.9)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(-5, 50)  # Extended window to show complete paired response
        
        plt.tight_layout()
        
        # Save the plot
        save_path = os.path.join(save_dir, f'paired_psp_phase_comparison_repeat_{repeat_idx}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        save_path_svg = os.path.join(save_dir, f'paired_psp_phase_comparison_repeat_{repeat_idx}.svg')
        plt.savefig(save_path_svg, format='svg', bbox_inches='tight', facecolor='white')
        plt.close()
        
        logging.info(f"Paired PSP phase comparison saved: {save_path}")
        
    except Exception as e:
        logging.error(f"Error plotting paired PSP phase comparison: {e}")


def select_axon_recording_points(axon_sections, config, pre_type=None, post_type=None):
    """Select axon recording points, specifically record nodes positions (from Section_3)

    Parameters:
        axon_sections: Axon sections list
        config: Configuration object, contains internode_length etc. parameters
        pre_type: Presynaptic neuron type (optional)
        post_type: Postsynaptic neuron type (optional)

    Returns:
        list: List of recording points containing (index, type description)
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

    # Always record AIS (first section)
    recording_points.append((0, f"{connection_desc} AIS"))

    # Find all nodes positions
    node_sections = []
    for i, section in enumerate(axon_sections):
        # Check if it is a node by checking HH mechanism
        section.push()
        has_hh = hasattr(section(0.5), 'hh')
        has_pas = hasattr(section(0.5), 'pas')
        h.pop_section()

        if has_hh:
            node_sections.append(i)

    # Only record true nodes, if no nodes are found, only record AIS
    if len(node_sections) >= 3:
        # Select first, middle and last nodes
        first_node = node_sections[0]
        mid_node = node_sections[len(node_sections) // 2]
        last_node = node_sections[-1]

        recording_points.append((first_node, f"{connection_desc} First Node"))
        recording_points.append((mid_node, f"{connection_desc} Mid Node"))
        recording_points.append((last_node, f"{connection_desc} Terminal Node"))

    elif len(node_sections) == 2:
        # Only two nodes
        recording_points.append((node_sections[0], f"{connection_desc} First Node"))
        recording_points.append((node_sections[1], f"{connection_desc} Terminal Node"))

    elif len(node_sections) == 1:
        # Only one node
        recording_points.append((node_sections[0], f"{connection_desc} Single Node"))

    else:
        # No nodes found, only record AIS
        logging.warning(f"No nodes found ({connection_desc}), only record AIS position")

    return recording_points

def _terminal_ap_peak_after_stim(t, v_src, stim_time, window_ms=15.0):
    if v_src is None or t is None or len(t) == 0 or len(v_src) == 0:
        return None
    t_np = np.asarray(t, dtype=float)
    v_np = np.asarray(v_src, dtype=float)
    n = min(len(t_np), len(v_np))
    mask = (t_np[:n] >= float(stim_time)) & (t_np[:n] <= float(stim_time) + float(window_ms))
    if not np.any(mask):
        return None
    return float(np.max(v_np[:n][mask]))


def _psp_trigger_start_for_stim(t, v_pre, stim_time, next_stim_time, delay_ms=0.5):
    """Align PSP analysis to first presynaptic soma AP after IClamp (Section_3 pre_ap_aligned)."""
    trigger = float(stim_time)
    try:
        soma_aps = detect_ap_events(t, v_pre, threshold=-40, neuron_type="pre-neuron")
        upper = float(next_stim_time) - 0.5 if next_stim_time is not None else float(stim_time) + 200.0
        valid = [
            float(ap["time"]) for ap in (soma_aps or [])
            if ap is not None and "time" in ap
            and float(ap["time"]) >= float(stim_time) - 1.0
            and float(ap["time"]) < upper
        ]
        if valid:
            trigger = min(valid) + max(0.1, float(delay_ms))
    except Exception as e:
        logging.debug(f"PSP trigger alignment fallback to stim_time: {e}")
    return trigger


def detect_ap_events(t, v, threshold=-40, neuron_type="", chunk_size=10000):
    if len(t) == 0 or len(v) == 0:
        return []
    
    ap_events = []
    n_points = len(t)
    
    for start_idx in range(0, n_points, chunk_size):
        end_idx = min(start_idx + chunk_size, n_points)
        chunk_t = t[start_idx:end_idx]
        chunk_v = v[start_idx:end_idx]
        
        for i in range(1, len(chunk_v) - 1):
            if chunk_v[i-1] < threshold and chunk_v[i] >= threshold:
                peak_idx = i
                peak_v = chunk_v[i]
                
                for j in range(i, min(i + 20, len(chunk_v))):
                    if chunk_v[j] > peak_v:
                        peak_v = chunk_v[j]
                        peak_idx = j
                    elif chunk_v[j] < peak_v - 5:
                        break
                
                global_idx = start_idx + peak_idx
                global_time = t[global_idx]
                
                ap_events.append({
                    'time': global_time,
                    'peak': peak_v,
                    'index': global_idx
                })
    
    return ap_events


def _parse_recording_point(point_info):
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


def _estimate_internode_length_for_cv(pre_type, myelin_layers, axon_diameter=1.0):
    if pre_type == 'interneuron':
        internode = 30.0 * axon_diameter
    else:
        internode = 80.0 * axon_diameter
    layers = max(0, int(myelin_layers))
    thickness = layers * 0.015
    if layers > 0:
        total_d = axon_diameter + 2 * thickness
        internode *= total_d / max(axon_diameter, 1e-9)
    return float(min(internode, 500.0))


def _section_arc_midpoint_um(axon_sections, section_idx):
    cursor = 0.0
    for i, sec in enumerate(axon_sections):
        if i == section_idx:
            return cursor + 0.5 * float(sec.L)
        cursor += float(sec.L)
    return cursor


def _list_ranvier_node_section_indices(axon_sections):
    indices = []
    for i, sec in enumerate(axon_sections):
        name = sec.name().lower()
        if 'internode' in name:
            continue
        if 'axon_node' in name or ('_node_' in name and 'internode' not in name):
            indices.append(i)
            continue
        try:
            sec.push()
            has_hh = hasattr(sec(0.5), 'hh')
            h.pop_section()
        except Exception:
            has_hh = False
        if has_hh and i > 0:
            indices.append(i)
    return indices


def _first_ap_after_time(t, v, t_min_ms, threshold=-40.0):
    t = np.asarray(t, dtype=float)
    v = np.asarray(v, dtype=float)
    n = min(len(t), len(v))
    if n < 2:
        return None
    events = detect_ap_events(t[:n], v[:n], threshold=threshold, neuron_type="node12")
    for ev in events:
        if float(ev['time']) >= float(t_min_ms) - 1e-9:
            return ev
    return None


def _node12_cv_pairing_s3(t, v_soma, axon_vs_array, recording_points, pre_type, stim_time_ms=None):
    if not axon_vs_array or not recording_points:
        return None
    parsed = [_parse_recording_point(p) for p in recording_points]
    n1_idx = n2_idx = None
    abs1 = abs2 = None
    for j, p in enumerate(parsed):
        label = str(p[1]).lower()
        if 'node-1' in label:
            n1_idx = j
            abs1 = p[3]
        elif 'node-2' in label:
            n2_idx = j
            abs2 = p[3]
    if n1_idx is None or n2_idx is None:
        n1_idx, n2_idx = 0, min(1, len(axon_vs_array) - 1)
    if n1_idx >= len(axon_vs_array) or n2_idx >= len(axon_vs_array):
        return None
    if axon_vs_array[n1_idx] is None or axon_vs_array[n2_idx] is None:
        return None

    t_np = np.asarray(t, dtype=float)
    v_pre = np.asarray(v_soma, dtype=float) if v_soma is not None else None
    t_anchor = float(stim_time_ms) if stim_time_ms is not None else 0.0
    if v_pre is not None and v_pre.size >= 2:
        soma_ev = _first_ap_after_time(t_np, v_pre, t_anchor)
        if soma_ev is not None:
            t_anchor = float(soma_ev['time']) + 0.001

    v1 = np.asarray(axon_vs_array[n1_idx], dtype=float)
    v2 = np.asarray(axon_vs_array[n2_idx], dtype=float)
    ap1 = _first_ap_after_time(t_np, v1, t_anchor)
    if ap1 is None:
        return None
    ap2 = _first_ap_after_time(t_np, v2, float(ap1['time']) + 0.001)
    if ap2 is None:
        return None

    dt = float(ap2['time']) - float(ap1['time'])
    if dt <= 0:
        return None

    if abs1 is not None and abs2 is not None:
        dist = abs(float(abs2) - float(abs1))
    else:
        dist = _estimate_internode_length_for_cv(pre_type, 16)
    if dist <= 0:
        return None

    expected_min = dist / 5000.0
    expected_max = dist / 100.0
    if dt < expected_min or dt > expected_max:
        logging.warning(
            f"[CV node12] 传导时间 {dt:.4f} ms 超出预期 [{expected_min:.4f}, {expected_max:.4f}] ms "
            f"(dist={dist:.1f} μm); 仍计算但请与 Section_3 对照")
    v_um_ms = dist / dt
    v_m_s = v_um_ms / 1000.0
    if v_m_s <= 0:
        return None
    return {
        'velocity': v_m_s,
        'velocity_um_per_ms': v_um_ms,
        'conduction_time': dt,
        'conduction_distance': dist,
        'method': 'trace_node12_s3',
        'stim_time_ms': float(stim_time_ms) if stim_time_ms is not None else None,
        'first_node_ap_ms': float(ap1['time']),
        'second_node_ap_ms': float(ap2['time']),
    }


def select_axon_recording_points_s3_aligned(
        axon_sections, config, pre_type=None, post_type=None,
        myelin_layers=16, node_positions=None):
    recording_points = []
    if not axon_sections:
        return recording_points
    if pre_type and post_type:
        connection_desc = f"{pre_type[:3].upper()}-{post_type[:3].upper()}"
    else:
        connection_desc = "Unknown"

    node_idx = _list_ranvier_node_section_indices(axon_sections)
    if len(node_idx) >= 2:
        MIN_CV_NODE_SEPARATION_UM = 100.0
        i1 = node_idx[0]
        abs1 = _section_arc_midpoint_um(axon_sections, i1)
        i2 = node_idx[1]
        abs2 = _section_arc_midpoint_um(axon_sections, i2)
        for cand in node_idx[1:]:
            cand_abs = _section_arc_midpoint_um(axon_sections, cand)
            if (cand_abs - abs1) >= MIN_CV_NODE_SEPARATION_UM:
                i2, abs2 = cand, cand_abs
                break
        else:
            i2, abs2 = node_idx[-1], _section_arc_midpoint_um(axon_sections, node_idx[-1])
        recording_points.append(
            (i1, f"{connection_desc} Node-1 (pos={abs1:.1f}μm)", 0.5, abs1))
        recording_points.append(
            (i2, f"{connection_desc} Node-2 (pos={abs2:.1f}μm)", 0.5, abs2))
        logging.info(
            f"[CV recording] HH nodes sec {i1},{i2} arc {abs1:.1f}→{abs2:.1f} μm "
            f"(Δ={abs2 - abs1:.1f} μm)")
        return recording_points

    ais_length = float(axon_sections[0].L) if axon_sections else 0.0
    node_positions_sorted = []
    if node_positions is not None:
        try:
            node_positions_sorted = sorted(float(p) for p in node_positions if p is not None)
        except Exception:
            node_positions_sorted = []
    if len(node_positions_sorted) >= 2:
        first_node_position = node_positions_sorted[0]
        second_node_position = node_positions_sorted[1]
    else:
        internode = _estimate_internode_length_for_cv(pre_type, myelin_layers)
        first_node_position = ais_length + internode
        second_node_position = ais_length + 2 * internode

    first_node_section_idx = None
    second_node_section_idx = None
    current_length = 0.0
    for i, sec in enumerate(axon_sections):
        section_start = current_length
        section_end = current_length + sec.L
        if first_node_section_idx is None and first_node_position >= section_start and first_node_position < section_end:
            first_node_section_idx = i
            rel_pos = (first_node_position - section_start) / sec.L if sec.L > 0 else 0.5
            rel_pos = min(max(rel_pos, 0.0), 1.0)
            recording_points.append(
                (i, f"{connection_desc} Node-1 (pos={first_node_position:.1f}μm)", rel_pos, first_node_position))
        if second_node_section_idx is None and second_node_position >= section_start and second_node_position < section_end:
            second_node_section_idx = i
            rel_pos = (second_node_position - section_start) / sec.L if sec.L > 0 else 0.5
            rel_pos = min(max(rel_pos, 0.0), 1.0)
            recording_points.append(
                (i, f"{connection_desc} Node-2 (pos={second_node_position:.1f}μm)", rel_pos, second_node_position))
        current_length = section_end
        if first_node_section_idx is not None and second_node_section_idx is not None:
            break
    return recording_points


def run_dedicated_conduction_probe(
        pre_cell, axon_sections, recording_points, config, pre_type='pyramidal', v_init=None):
    try:
        if not axon_sections or len(axon_sections) < 2 or not recording_points:
            return None
        parsed_points = [_parse_recording_point(p) for p in recording_points]
        first_node = next((p for p in parsed_points if 'node-1' in str(p[1]).lower()), None)
        second_node = next((p for p in parsed_points if 'node-2' in str(p[1]).lower()), None)
        if not first_node or not second_node:
            return None

        def clamp_pos(value):
            return min(max(float(value), 0.0), 1.0)

        first_idx, _, first_rel, _ = first_node
        second_idx, _, second_rel, _ = second_node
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

        if pre_type == 'interneuron':
            probe_stim_dur = STIM_DUR_INTERNEURON
            probe_stim_amp = STIM_AMP_INTERNEURON
        else:
            probe_stim_dur = STIM_DUR_PYRAMIDAL
            probe_stim_amp = STIM_AMP_PYRAMIDAL

        probe_delay = getattr(config, 'stim_start', 25.0)
        probe_stim = h.IClamp(pre_cell.soma(0.5))
        probe_stim.delay = probe_delay
        probe_stim.dur = probe_stim_dur
        probe_stim.amp = probe_stim_amp

        if v_init is None:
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

        paired = _node12_cv_pairing_s3(
            t_np, soma_np, [node1_np, node2_np], recording_points, pre_type, stim_time_ms=probe_delay)
        if paired is None:
            return None
        paired = dict(paired)
        paired['method'] = 'dedicated_probe'
        return paired
    except Exception as exc:
        logging.warning(f"Dedicated conduction probe failed: {exc}")
        return None


def inter_node_cv_from_trace_s3(
        t, axon_vs_array, recording_points, stim_time_ms,
        v_soma=None, pre_type='pyramidal', search_window_ms=25.0, ap_index_in_recording=(0, 1)):
    del search_window_ms, ap_index_in_recording
    return _node12_cv_pairing_s3(
        t, v_soma, axon_vs_array, recording_points, pre_type, stim_time_ms=stim_time_ms)


def build_ap_propagation_metrics_s3(
        t_array, v_pre_array, axon_vs_array, recording_points,
        dedicated_probe_result, phase_stim_times, axon_sections=None, myelin_params=None,
        pre_type='pyramidal'):
    per_phase = {}
    for phase_name, stim_ms in (phase_stim_times or {}).items():
        tr = inter_node_cv_from_trace_s3(
            t_array, axon_vs_array, recording_points, stim_ms,
            v_soma=v_pre_array, pre_type=pre_type)
        if tr is not None:
            per_phase[phase_name] = tr

    probe_cv = dedicated_probe_result.get('velocity') if dedicated_probe_result else None
    trace_initial = (per_phase.get('initial') or {}).get('velocity') if per_phase.get('initial') else None

    if probe_cv is not None and 0.1 <= float(probe_cv) <= 100.0:
        primary = dedicated_probe_result
        cv_for_s3_table_m_per_s = float(probe_cv)
    elif trace_initial is not None:
        primary = per_phase['initial']
        cv_for_s3_table_m_per_s = float(trace_initial)
    else:
        primary = per_phase.get('final') or (next(iter(per_phase.values())) if per_phase else None)
        cv_for_s3_table_m_per_s = float(primary['velocity']) if primary else float('nan')

    cv_m_s = float(primary['velocity']) if primary else 0.0
    cv_um_ms = float(primary.get('velocity_um_per_ms', cv_m_s * 1000.0)) if primary else 0.0
    method = primary.get('method', 'none') if primary else 'none'

    ap_detected = cv_m_s > 0.0
    safety = 0.0
    ap_amplitude_changes = []
    if axon_vs_array and len(axon_vs_array) > 0:
        try:
            locs = []
            if recording_points:
                for p in recording_points:
                    _, _, _, ab = _parse_recording_point(p)
                    locs.append(float(ab) if ab is not None else 0.0)
            while len(locs) < len(axon_vs_array):
                locs.append(float(len(locs) * 100.0))
            legacy = analyze_axonal_ap_propagation(
                t_array, v_pre_array, axon_vs_array, locs[: len(axon_vs_array)],
                myelin_params=myelin_params,
                axon_sections=axon_sections,
            )
            safety = float(legacy.get('safety_factor') or 0.0)
            ap_amplitude_changes = list(legacy.get('ap_amplitude_changes') or [])
            ap_detected = ap_detected or bool(legacy.get('ap_detected'))
        except Exception:
            pass

    return {
        'ap_detected': ap_detected,
        'conduction_velocity': cv_m_s,
        'conduction_velocity_m_per_s': cv_m_s,
        'conduction_velocity_um_per_ms': cv_um_ms,
        'cv_method': method,
        'cv_for_s3_table_m_per_s': cv_for_s3_table_m_per_s,
        'dedicated_probe_initial_m_per_s': (
            float(dedicated_probe_result['velocity']) if dedicated_probe_result else None
        ),
        'per_phase_cv_m_per_s': {
            k: float(v['velocity']) for k, v in per_phase.items()
        },
        'per_phase_cv_detail': per_phase,
        'safety_factor': safety,
        'ap_amplitude_changes': ap_amplitude_changes,
        'legacy_end_to_end_um_per_ms': None,
    }


def analyze_axonal_ap_propagation(t, v_soma, axon_vs_array, axon_locations, myelin_params=None, axon_sections=None):
    ap_propagation = {
        'ap_detected': False,
        'conduction_velocity': 0.0,
        'ap_amplitude_changes': [],
        'ap_rise_time_changes': [],
        'ap_fall_rate_changes': [],
        'inter_node_delays': [],
        'safety_factor': 0.0
    }
    
    if not axon_vs_array or len(axon_vs_array) == 0:
        return ap_propagation
    
    detected_aps = []
    for i, v_axon in enumerate(axon_vs_array):
        if v_axon is not None and len(v_axon) > 0:
            ap_events = detect_ap_events(t, v_axon, threshold=-40, neuron_type=f"axon_{i}")
            if ap_events:
                detected_aps.append(ap_events[0])
            else:
                detected_aps.append(None)
        else:
            detected_aps.append(None)
    
    soma_ap = detect_ap_events(t, v_soma, threshold=-40, neuron_type="soma")
    if not soma_ap:
        return ap_propagation
    
    ap_propagation['ap_detected'] = True
    
    if len(detected_aps) > 1:
        valid_aps = [(i, ap) for i, ap in enumerate(detected_aps) if ap is not None]
        if len(valid_aps) >= 2:
            first_ap = valid_aps[0]
            last_ap = valid_aps[-1]
            
            time_diff = last_ap[1]['time'] - first_ap[1]['time']
            distance = axon_locations[last_ap[0]] - axon_locations[first_ap[0]]
            
            if time_diff > 0 and distance > 0:
                ap_propagation['conduction_velocity'] = distance / time_diff  # μm/ms
    
    if len(detected_aps) > 1:
        for i in range(len(detected_aps) - 1):
            if detected_aps[i] is not None and detected_aps[i+1] is not None:
                amplitude_ratio = detected_aps[i+1]['peak'] / detected_aps[i]['peak']
                ap_propagation['ap_amplitude_changes'].append(amplitude_ratio)
    
    return ap_propagation

def calculate_conduction_velocity(t, v_soma, axon_sections, stim_time, v_axon):
    """Calculate the conduction velocity along the axon (from Section_3)"""
    if not v_axon or len(v_axon) == 0:
        return 0.0
    
    soma_ap = detect_ap_events(t, v_soma, threshold=-40, neuron_type="soma")
    if not soma_ap:
        return 0.0
    
    total_length = sum(sec.L for sec in axon_sections)
    
    axon_ap = detect_ap_events(t, v_axon, threshold=-40, neuron_type="axon")
    if not axon_ap:
        return 0.0
    
    conduction_time = axon_ap[0]['time'] - soma_ap[0]['time']
    
    if conduction_time > 0:
        velocity = total_length / conduction_time  # μm/ms
        return velocity
    
    return 0.0

def add_parameter_variation(params, repeat_index=None, variation_seed_offset=0):

    import copy
    from datetime import datetime
    
    is_myelin_obj = hasattr(params, 'get_all_parameters')
    
    if is_myelin_obj:
        params_dict = params.get_all_parameters()
    else:
        params_dict = copy.deepcopy(params)

    varied_params = copy.deepcopy(params_dict)

    variation_info = {
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'original_params': copy.deepcopy(params_dict),
        'variation_factors': {}
    }

    variation_info['variation_rng_mode'] = (
        'fixed_seed' if (ENABLE_BIOLOGICAL_NOISE and VARIATION_USE_FIXED_SEED and repeat_index is not None)
        else ('non_reproducible' if ENABLE_BIOLOGICAL_NOISE else 'deterministic_no_noise'))
    if ENABLE_BIOLOGICAL_NOISE and _rev_flags.pair_seeded_variation() and repeat_index is not None:
        # Revision: the +-5 % factors of a repeat come from a stream seeded by
        # (network seed of the repeat, stage 6, 0 pre / 1 post), as in Section_3.  Repeat r has the
        # same factors in the four connection types and the batch can be reproduced; the first
        # three draws (node spacing, membrane capacitance, axon diameter) are those Section_3 makes
        # for the same repeat (the later ones differ: Section_3 draws further factors in between).
        # NIMG_REV_PAIR_SEEDED_VARIATION=0 restores the lines below (OS entropy).
        _rev_seed = _rev_pair.variation_seed(int(repeat_index), int(variation_seed_offset))
        rng = np.random.default_rng(_rev_seed)
        variation_info['variation_rng_mode'] = 'rev_seeded'
        variation_info['rev_seed'] = list(_rev_seed)
    elif ENABLE_BIOLOGICAL_NOISE and VARIATION_USE_FIXED_SEED and repeat_index is not None:
        unique_seed = (repeat_index * 1000003 + variation_seed_offset * 10007) % (2**31)
        rng = np.random.RandomState(unique_seed)
    elif ENABLE_BIOLOGICAL_NOISE and VARIATION_USE_FIXED_SEED:
        rng = np.random.RandomState(0)
    elif ENABLE_BIOLOGICAL_NOISE:
        rng = np.random.default_rng()
    else:
        rng = None

    _s4_noise_sigma = S4_NOISE_SIGMA_OVERRIDE if S4_NOISE_SIGMA_OVERRIDE is not None else 0.05

    if ENABLE_BIOLOGICAL_NOISE:
        node_spacing_var = 1.0 + rng.normal(0, _s4_noise_sigma)
        membrane_cap_var = 1.0 + rng.normal(0, _s4_noise_sigma)
        synapse_weight_var = 1.0
        axon_diam_var = 1.0 + rng.normal(0, _s4_noise_sigma)
    else:
        node_spacing_var = 1.0
        membrane_cap_var = 1.0
        synapse_weight_var = 1.0
        axon_diam_var = 1.0

    variation_info['variation_factors'].update({
        'node_spacing_var': node_spacing_var,
        'membrane_cap_var': membrane_cap_var,
        'synapse_weight_var': synapse_weight_var,
        'axon_diam_var': axon_diam_var
    })

    varied_params['node_spacing_var'] = node_spacing_var
    varied_params['membrane_cap_var'] = membrane_cap_var
    varied_params['synapse_weight_var'] = synapse_weight_var
    varied_params['axon_diam_var'] = axon_diam_var

    if ENABLE_BIOLOGICAL_NOISE:
        if 'g_na_node' in varied_params:
            g_na_variation = 1 + rng.normal(0, _s4_noise_sigma)
            varied_params['g_na_node'] *= g_na_variation
            variation_info['variation_factors']['g_na_node_var'] = g_na_variation
        
        if 'g_k_node' in varied_params:
            g_k_variation = 1 + rng.normal(0, _s4_noise_sigma)
            varied_params['g_k_node'] *= g_k_variation
            variation_info['variation_factors']['g_k_node_var'] = g_k_variation
        
        if 'g_leak_node' in varied_params:
            g_leak_variation = 1 + rng.normal(0, _s4_noise_sigma)
            varied_params['g_leak_node'] *= g_leak_variation
            variation_info['variation_factors']['g_leak_node_var'] = g_leak_variation

        if 'node_length' in varied_params:
            node_length_variation = 1 + rng.normal(0, _s4_noise_sigma)
            varied_params['node_length'] *= node_length_variation
            variation_info['variation_factors']['node_length_var'] = node_length_variation

        if 'C_m' in varied_params:
            C_m_variation = 1 + rng.normal(0, _s4_noise_sigma)
            varied_params['C_m'] *= C_m_variation
            variation_info['variation_factors']['C_m_var'] = C_m_variation
        
        if 'g_i' in varied_params:
            g_i_variation = 1 + rng.normal(0, _s4_noise_sigma)
            varied_params['g_i'] *= g_i_variation
            variation_info['variation_factors']['g_i_var'] = g_i_variation

        if 'Ra' in varied_params:
            Ra_variation = 1 + rng.normal(0, _s4_noise_sigma)
            varied_params['Ra'] *= Ra_variation
            variation_info['variation_factors']['Ra_var'] = Ra_variation

        tau1_variation = 1 + rng.normal(0, _s4_noise_sigma)
        tau2_variation = 1 + rng.normal(0, _s4_noise_sigma)

        if 'tau1' in varied_params:
            varied_params['tau1'] *= tau1_variation
        else:
            varied_params['tau1_variation_factor'] = tau1_variation

        if 'tau2' in varied_params:
            varied_params['tau2'] *= tau2_variation
        else:
            varied_params['tau2_variation_factor'] = tau2_variation

        variation_info['variation_factors']['tau1_var'] = tau1_variation
        variation_info['variation_factors']['tau2_var'] = tau2_variation

    varied_params['_variation_info'] = variation_info
    return varied_params

def add_minimal_noise(v, noise_level=0.0025):
    v = np.asarray(v)
    white_noise = np.random.normal(0, noise_level * 1.0, len(v))

    f = np.fft.fftfreq(len(v))
    f[0] = np.inf
    pink_noise = np.random.normal(0, noise_level * 1.0, len(v)) / np.abs(f)
    pink_noise = np.real(np.fft.ifft(pink_noise))

    t = np.linspace(0, len(v) / 10000, len(v))
    slow_oscillation = noise_level * 0.2 * np.sin(2 * np.pi * 0.1 * t + np.random.rand() * 2 * np.pi)

    hf_oscillation = noise_level * 0.2 * np.sin(2 * np.pi * 5 * t + np.random.rand() * 2 * np.pi)

    return v + white_noise + pink_noise * 0.2 + slow_oscillation + hf_oscillation


# scipy.io.savemat (MAT v5) on Windows uses 32-bit C long in places; huge 2D imem exceeds this.
_MATLAB5_SAFE_MAX_ELEMENTS = (2**31) - 1024


def _matlab5_safe_numeric_dict(raw: dict) -> dict:
    """Build a dict safe for scipy.io.savemat: float64, C-contiguous; drop arrays that are too large."""
    out = {}
    for key, val in raw.items():
        if val is None:
            continue
        arr = np.ascontiguousarray(np.asarray(val))
        if arr.dtype == object:
            logging.warning(
                f"MAT: skip '{key}' (object dtype); use NPZ for full data."
            )
            continue
        if arr.size > _MATLAB5_SAFE_MAX_ELEMENTS:
            logging.warning(
                f"MAT: omit '{key}' (size={arr.size} elements > {_MATLAB5_SAFE_MAX_ELEMENTS}); "
                f"full array remains in .npz / .csv where applicable."
            )
            continue
        if arr.size == 0:
            out[key] = arr.astype(np.float64, copy=False)
            continue
        if np.issubdtype(arr.dtype, np.floating):
            out[key] = arr.astype(np.float64, copy=False)
        elif np.issubdtype(arr.dtype, np.integer):
            out[key] = arr.astype(np.float64, copy=False)
        elif np.issubdtype(arr.dtype, np.bool_):
            out[key] = arr.astype(np.float64, copy=False)
        else:
            out[key] = arr.astype(np.float64, copy=False)
    return out


def save_signals_simple(result, base_name, signal_dir):
    """Simpler signal saving function, avoiding complex object issues.

    Returns:
        dict with keys 'npz', 'csv', 'mat' -> bool success flags.
    """
    npz_ok = csv_ok = mat_ok = False

    # 1. Save as NPZ format (most reliable)
    try:
        np.savez(os.path.join(signal_dir, f"{base_name}.npz"),
                t=result.get('t', np.array([])),
                v_pre=result.get('v_pre', np.array([])),
                v_post=result.get('v_post', np.array([])),
                # [REV] None (currents not kept: NIMG_REV_PAIR_SLIM_OUTPUT=1) is written as an empty
                # array, not as an object array that np.load refuses without allow_pickle
                pre_imem=np.asarray(result.get('pre_imem') if result.get('pre_imem') is not None else np.array([])),
                post_imem=np.asarray(result.get('post_imem') if result.get('post_imem') is not None else np.array([])),
                stim_times=result.get('stim_times', np.array([])),
                pre_type=result.get('pre_type', ''),
                post_type=result.get('post_type', ''),
                phase=result.get('phase', ''))
        logging.info(f"Signal saved as NPZ format: {base_name}.npz")
        npz_ok = True
    except Exception as e:
        logging.error(f"Error saving NPZ file: {str(e)}")

    # 2. Try saving as CSV format (as backup)
    try:
        csv_data = np.column_stack((
            result.get('t', np.array([])),
            result.get('v_pre', np.array([])),
            result.get('v_post', np.array([]))
        ))
        np.savetxt(os.path.join(signal_dir, f"{base_name}.csv"),
                  csv_data, delimiter=',',
                  header='Time(ms),V_pre(mV),V_post(mV)')
        logging.info(f"Signal saved as CSV format: {base_name}.csv")
        csv_ok = True
    except Exception as e:
        logging.error(f"Error saving CSV file: {str(e)}")

    # 3. Try saving as simplified MAT format
    try:
        mat_raw = {
            't': np.array(result.get('t', [])) if result.get('t') is not None else np.array([]),
            'v_pre': np.array(result.get('v_pre', [])) if result.get('v_pre') is not None else np.array([]),
            'v_post': np.array(result.get('v_post', [])) if result.get('v_post') is not None else np.array([]),
            'pre_imem': np.array(result.get('pre_imem', [])) if result.get('pre_imem', None) is not None else np.array([]),
            'post_imem': np.array(result.get('post_imem', [])) if result.get('post_imem', None) is not None else np.array([]),
        }
        if 'stim_times' in result and result['stim_times'] is not None:
            try:
                mat_raw['stim_times'] = np.array(result['stim_times'])
            except Exception:
                mat_raw['stim_times'] = np.array([])
        else:
            mat_raw['stim_times'] = np.array([])

        mat_data = _matlab5_safe_numeric_dict(mat_raw)
        savemat(
            os.path.join(signal_dir, f"{base_name}.mat"),
            mat_data,
            do_compression=True,
        )
        logging.info(f"Signal saved as MAT format: {base_name}.mat")
        mat_ok = True
    except Exception as e:
        logging.error(f"Error saving MAT file: {str(e)}")

    return {'npz': npz_ok, 'csv': csv_ok, 'mat': mat_ok}


def plot_section(sec, offset=0, color='b', style='-', label=None, alpha=1.0, ax=None):
    """Plot a section of a neuron

    Args:
        sec: neuron section
        offset: X-axis offset
        color: plot color
        style: line style"""
    try:
        if ax is None:
            ax = plt.gca()
            
        if isinstance(sec, list):
            for i, s in enumerate(sec):
                s.push()
                n3d = int(h.n3d())
                if n3d > 0:
                    x = [h.x3d(j) + offset for j in range(n3d)]
                    y = [h.y3d(j) for j in range(n3d)]
                    ax.plot(x, y,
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
                ax.plot(x, y,
                       color=color,
                       linestyle=style,
                       linewidth=NATURE_STYLE['major_line']['linewidth'] if style == '-' else
                       NATURE_STYLE['minor_line']['linewidth'],
                       label=label,
                       alpha=alpha)
            h.pop_section()
    except Exception as e:
        logging.error(f"Error plotting neuron section: {str(e)}")
        traceback.print_exc()

def plot_myelinated_axon(axon, offset=0, is_pre=True, myelin_data=None, ax=None):
    """Special function to plot myelinated axon
    
    Args:
        axon: axon object
        offset: X-axis offset
        is_pre: whether it is a pre-synaptic neuron
        myelin_data: myelin data
        ax: matplotlib axis object
    """
    if ax is None:
        ax = plt.gca()
        
    base_color = NATURE_COLORS['blue'] if is_pre else NATURE_COLORS['red']
    cell_type = 'Pre' if is_pre else 'Post'
    PRE_MYELIN_COLOR = '#FFD8A8'  # Pre-synaptic neuron myelin remains light orange
    POST_MYELIN_COLOR = 'lavender'  # Post-synaptic neuron myelin uses lavender
    myelin_color = PRE_MYELIN_COLOR if is_pre else POST_MYELIN_COLOR

    # Get myelin thickness
    thickness = 0.2
    if myelin_data:
        if is_pre and 'pre_axon' in myelin_data:
            thickness = myelin_data['pre_axon'].thickness
        elif not is_pre and 'post_axon' in myelin_data:
            thickness = myelin_data['post_axon'].thickness

    if hasattr(axon, 'nseg'):  # Ordinary NEURON Section
        axon.push()
        n3d = int(h.n3d())
        if n3d > 0:
            x = [h.x3d(i) + offset for i in range(n3d)]
            y = [h.y3d(i) for i in range(n3d)]

            # Plot basic axon
            ax.plot(x, y,
                   color=base_color,
                   linestyle='-',
                   linewidth=1.0,
                   label=f'{cell_type} Axon',
                   alpha=0.8)

            # Plot myelin
            dx = np.diff(x)
            dy = np.diff(y)
            angles = np.arctan2(dy, dx)

            for i in range(len(x) - 1):
                length = np.sqrt(dx[i] ** 2 + dy[i] ** 2)
                angle = angles[i]

                # Calculate perpendicular direction to axon
                perp_angle = angle + np.pi / 2

                # Calculate four corners of myelin
                x1 = x[i] + thickness * np.cos(perp_angle)
                y1 = y[i] + thickness * np.sin(perp_angle)
                x2 = x[i] - thickness * np.cos(perp_angle)
                y2 = y[i] - thickness * np.sin(perp_angle)
                x3 = x[i + 1] - thickness * np.cos(perp_angle)
                y3 = y[i + 1] - thickness * np.sin(perp_angle)
                x4 = x[i + 1] + thickness * np.cos(perp_angle)
                y4 = y[i + 1] + thickness * np.sin(perp_angle)

                # Plot myelin segment
                if i % 2 == 0:  # Assume alternating nodes and internodes
                    ax.fill([x1, x2, x3, x4, x1], [y1, y2, y3, y4, y1],
                           color=myelin_color, alpha=0.6,
                           label=f'{cell_type} Myelin' if i == 0 else None)
        h.pop_section()
    else:
        # Handle list or other types of axon
        plot_section(axon, offset=offset, color=base_color, style='-', 
                    label=f'{cell_type} Axon', alpha=1.0, ax=ax)

def plot_morphology(pre_cell, post_cell, pre_type, post_type, fig, condition, subplot_spec=None, myelin_data=None):
    """Plot neuron morphology, including myelin visualization"""
    # Determine how to create subplot based on whether subplot_spec is provided
    if subplot_spec:
        ax_morph = fig.add_subplot(subplot_spec)
    else:
        ax_morph = fig.add_subplot(313)  # Keep original 313 layout

    # Plot pre-synaptic neuron
    plot_section(pre_cell.soma, color=NATURE_COLORS['blue'], style='-',
                 label=f'Pre ({pre_type}) - Soma', ax=ax_morph)
    plot_section(pre_cell.dend, color=NATURE_COLORS['blue'], style='--',
                 label=f'Pre ({pre_type}) - Dendrite', ax=ax_morph)
    plot_myelinated_axon(pre_cell.axon, is_pre=True, myelin_data=myelin_data, ax=ax_morph)

    # Plot post-synaptic neuron (with offset)
    offset = 50
    plot_section(post_cell.soma, offset=offset, color=NATURE_COLORS['red'], style='-',
                 label=f'Post ({post_type}) - Soma', ax=ax_morph)
    plot_section(post_cell.dend, offset=offset, color=NATURE_COLORS['red'], style='--',
                 label=f'Post ({post_type}) - Dendrite', ax=ax_morph)
    plot_myelinated_axon(post_cell.axon, offset=offset, is_pre=False, myelin_data=myelin_data, ax=ax_morph)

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
    else:
        # Fallback to default ranges
        ax_morph.set_xlim(-750, 750)
        ax_morph.set_ylim(-750, 750)
    
    ax_morph.set_xlabel('X (μm)', **NATURE_STYLE['axis_label'])
    ax_morph.set_ylabel('Y (μm)', **NATURE_STYLE['axis_label'])
    ax_morph.set_title(f'Neuron Morphology ({condition})', **NATURE_STYLE['subtitle'])
    ax_morph.legend(bbox_to_anchor=(1.05, 1), loc='upper left', **NATURE_STYLE['legend'])
    ax_morph.grid(False)  # Remove grid lines
    # Use 'auto' aspect ratio instead of 'equal' to allow better space utilization
    ax_morph.set_aspect('auto')
    ax_morph.tick_params(labelsize=NATURE_STYLE['tick_label']['size'])
    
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
    """
    try:
        print(f"DEBUG [_plot_single_neuron_heatmap]: Starting for {title}")
        print(f"DEBUG [_plot_single_neuron_heatmap]: cell is None: {cell is None}")
        
        if not LFPY_AVAILABLE:
            ax.text(0.5, 0.5, "LFPy not available", ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title, **NATURE_STYLE['subtitle'])
            return

        # Convert to numpy arrays
        tvec = np.array(t)
        v_soma = np.array(v)

        print(f"DEBUG [_plot_single_neuron_heatmap]: tvec length={len(tvec)}, v_soma length={len(v_soma)}")

        if len(tvec) == 0 or len(v_soma) == 0:
            ax.text(0.5, 0.5, "No data available", ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title, **NATURE_STYLE['subtitle'])
            return
        
        if cell is None:
            print(f"DEBUG [_plot_single_neuron_heatmap]: cell is None, cannot create heatmap")
            ax.text(0.5, 0.5, "Cell object not available", ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title, **NATURE_STYLE['subtitle'])
            return

        # Initialize default colorbar range (will be updated if data is available)
        lfp_vmin = -8.0
        lfp_vmax = 8.0

        # Calculate electrode ranges based on actual neuron morphology
        electrode_ranges = calculate_electrode_ranges_from_cell(cell, buffer_factor=1.5, min_range=400, max_range=2000)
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

        # Get transmembrane currents:
        # 1) prefer explicitly provided imem from simulation result
        # 2) else try to get it from cell.imem
        if imem is None and cell is not None:
            try:
                if hasattr(cell, 'imem') and cell.imem is not None:
                    if hasattr(cell.imem, 'to_python'):
                        imem = np.array(cell.imem.to_python())
                    elif isinstance(cell.imem, np.ndarray):
                        imem = cell.imem
                    else:
                        imem = np.array(cell.imem)
            except Exception as e:
                logging.warning(f"Could not extract imem from cell: {e}")

        # If imem is not available, approximate from voltage
        if imem is None:
            logging.warning("Transmembrane current not recorded, approximating from voltage")
            dt = tvec[1] - tvec[0] if len(tvec) > 1 else 0.05
            dv_dt = np.gradient(v_soma, dt)
            C_m = 1.0  # Membrane capacitance (μF/cm²)
            imem_approx = dv_dt * C_m * 1e-3
            imem = imem_approx.reshape(1, -1)

        # Ensure imem has correct shape
        if imem.ndim == 1:
            imem = imem.reshape(1, -1)

        # Create LFPy RecExtElectrode
        try:
            sections = getattr(cell, 'all_sections', None) or getattr(cell, 'all', [])
            
            print(f"DEBUG [_plot_single_neuron_heatmap]: Found {len(sections)} sections")
            
            if len(sections) == 0:
                print(f"DEBUG [_plot_single_neuron_heatmap]: No sections found, trying alternative methods")
                if hasattr(cell, 'soma'):
                    sections = [cell.soma]
                elif hasattr(cell, 'dend'):
                    sections = cell.dend if isinstance(cell.dend, list) else [cell.dend]
                elif hasattr(cell, 'axon'):
                    sections = cell.axon if isinstance(cell.axon, list) else [cell.axon]
                else:
                    sections = []
            
            x_segments = []
            y_segments = []
            z_segments = []
            diameters_segments = []
            
            for sec in sections:
                try:
                    n3d = int(h.n3d(sec=sec))
                    if n3d < 2:
                        continue
                    
                    sec_x = [h.x3d(i, sec=sec) for i in range(n3d)]
                    sec_y = [h.y3d(i, sec=sec) for i in range(n3d)]
                    sec_z = [h.z3d(i, sec=sec) for i in range(n3d)]
                    sec_diams = [h.diam3d(i, sec=sec) for i in range(n3d)]
                    
                    for i in range(n3d - 1):
                        x_segments.append([sec_x[i], sec_x[i+1]])
                        y_segments.append([sec_y[i], sec_y[i+1]])
                        z_segments.append([sec_z[i], sec_z[i+1]])
                        diameters_segments.append((sec_diams[i] + sec_diams[i+1]) / 2.0)
                except Exception as e:
                    print(f"DEBUG [_plot_single_neuron_heatmap]: Error processing section: {e}")
                    continue

            print(f"DEBUG [_plot_single_neuron_heatmap]: Created {len(x_segments)} segments")

            if len(x_segments) == 0:
                print(f"DEBUG [_plot_single_neuron_heatmap]: No segments found, using fallback geometry")
                x_segments = [[0, 0]]
                y_segments = [[0, 0]]
                z_segments = [[0, 10]]
                diameters_segments = [10]

            x_arr = np.array(x_segments)
            y_arr = np.array(y_segments)
            z_arr = np.array(z_segments)
            d_arr = np.array(diameters_segments)
            
            if x_arr.ndim == 1:
                x_arr = x_arr.reshape(-1, 2)
            if y_arr.ndim == 1:
                y_arr = y_arr.reshape(-1, 2)
            if z_arr.ndim == 1:
                z_arr = z_arr.reshape(-1, 2)
            
            if x_arr.shape[1] != 2:
                raise ValueError(f"Expected x_arr.shape[1] == 2, got {x_arr.shape}")
            
            cell_geometry = CellGeometry(x=x_arr, y=y_arr, z=z_arr, d=d_arr)
            electrode = RecExtElectrode(cell_geometry, **electrodeParameters)
            M = electrode.get_transformation_matrix()

            if imem.shape[0] == M.shape[1]:
                V_ex = M @ imem
            else:
                if imem.shape[0] == 1:
                    V_ex = M[:, 0:1] @ imem
                else:
                    V_ex = M[:, 0:1] @ imem[0:1, :]

            # LFPy V_ex is in mV (per official LFPy docs); convert mV -> uV via *1e3, not *1e6.
            lfp_data = V_ex * 1e3
            
            print(f"DEBUG [_plot_single_neuron_heatmap]: lfp_data shape={lfp_data.shape}, min={np.nanmin(lfp_data)}, max={np.nanmax(lfp_data)}")
            
            if np.all(np.isnan(lfp_data)) or np.all(lfp_data == 0):
                print(f"DEBUG [_plot_single_neuron_heatmap]: WARNING - lfp_data is all NaN or zero!")
                raise ValueError("LFP data is invalid (all NaN or zero)")
            
            # Calculate normalized colorbar range based on data percentiles
            lfp_data_flat = lfp_data.flatten()
            lfp_data_flat = lfp_data_flat[np.isfinite(lfp_data_flat)]
            
            if len(lfp_data_flat) > 0:
                vmin_percentile = np.nanpercentile(lfp_data_flat, LFP_COLORBAR_PERCENTILE_LOW)
                vmax_percentile = np.nanpercentile(lfp_data_flat, LFP_COLORBAR_PERCENTILE_HIGH)
                max_abs = max(abs(vmin_percentile), abs(vmax_percentile))
                padding = max_abs * 0.05
                lfp_vmin = -max_abs - padding
                lfp_vmax = max_abs + padding
                print(f"DEBUG [_plot_single_neuron_heatmap]: Normalized range - vmin={lfp_vmin:.3f}, vmax={lfp_vmax:.3f} μV")

                # Persist computed heatmap arrays for later debugging/reproducibility
                if data_save_dir and data_filename_prefix:
                    try:
                        os.makedirs(data_save_dir, exist_ok=True)
                        data_path = os.path.join(data_save_dir, f"{data_filename_prefix}_lfp_heatmap_data.npz")
                        np.savez_compressed(
                            data_path,
                            title=str(title),
                            t=tvec.astype(np.float32),
                            z_positions=np.asarray(z_positions, dtype=np.float32),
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

            # In case percentile-range computation didn't trigger saving (e.g. no finite values),
            # still persist the last computed heatmap data (with vmin/vmax defaults if needed).
            if data_save_dir and data_filename_prefix:
                try:
                    os.makedirs(data_save_dir, exist_ok=True)
                    data_path = os.path.join(data_save_dir, f"{data_filename_prefix}_lfp_heatmap_data.npz")
                    if not os.path.exists(data_path):
                        np.savez_compressed(
                            data_path,
                            title=str(title),
                            t=tvec.astype(np.float32),
                            z_positions=np.asarray(z_positions, dtype=np.float32),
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
                        logging.info(f"Saved heatmap data (fallback): {data_path}")
                except Exception as save_e:
                    logging.warning(f"Failed fallback-saving heatmap data for '{title}': {save_e}")

        except Exception as e:
            logging.error(f"Error using LFPy RecExtElectrode: {str(e)}")
            import traceback
            print(f"DEBUG [_plot_single_neuron_heatmap]: Exception traceback:\n{traceback.format_exc()}")
            ax.text(0.5, 0.5, f"LFPy error: {str(e)}", ha='center', va='center', transform=ax.transAxes, fontsize=8)
            ax.set_title(title, **NATURE_STYLE['subtitle'])
            return

        tvec_disp, lfp_data_disp = _decimate_heatmap_for_display(tvec, lfp_data)
        T, Z = np.meshgrid(tvec_disp, z_positions)
        print(f"DEBUG [_plot_single_neuron_heatmap]: Plotting heatmap with T shape={T.shape}, Z shape={Z.shape}, lfp_data shape={lfp_data_disp.shape}")
        # Use normalized colorbar range based on data percentiles
        im = ax.pcolormesh(T, Z, lfp_data_disp, shading='auto', cmap='plasma',
                          vmin=lfp_vmin, vmax=lfp_vmax)

        ax.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
        ax.set_ylabel('Z Position (μm)', **NATURE_STYLE['axis_label'])
        ax.set_title(title, **NATURE_STYLE['subtitle'])
        ax.grid(True, **NATURE_STYLE['grid_line'])
        ax.tick_params(labelsize=NATURE_STYLE['tick_label']['size'], width=NATURE_STYLE.get('axes_linewidth', 1))

        im.set_clim(lfp_vmin, lfp_vmax)  # Use normalized range
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('LFP Amplitude (μV)', **NATURE_STYLE['annotation'])
        cbar.ax.tick_params(labelsize=NATURE_STYLE['tick_label']['size'])
        for label in cbar.ax.get_yticklabels():
            label.set_fontfamily('Arial')
            label.set_fontweight('bold')
        cbar.ax.yaxis.label.set_fontfamily('Arial')
        cbar.ax.yaxis.label.set_fontweight('bold')

        stim_start = 100
        ax.axvline(x=stim_start, color='red', linestyle='--', alpha=0.7, linewidth=1.5)

    except Exception as e:
        logging.error(f"Error in _plot_single_neuron_heatmap: {str(e)}")
        import traceback
        logging.error(f"Traceback: {traceback.format_exc()}")
        ax.text(0.5, 0.5, f"Heatmap error: {str(e)}", ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title, **NATURE_STYLE['subtitle'])

def plot_results(t, v_pre, v_post, pre_type, post_type, save_dir, pre_cell=None, post_cell=None,
                 simulation_state='unified', psp_metrics=None, phase='initial', myelin_data=None):
    """Plot simulation results, including all PSP responses and myelin dynamic changes"""
    try:
        # Create figure with 4 rows: membrane potential, myelin dynamics, pre heatmap, post heatmap
        # Reduced figure size for better font-to-content ratio (keeping 7pt font)
        # Further reduced figure size for better font-to-content ratio (keeping 7pt font)
        fig = plt.figure(figsize=(12, 10))  # Further reduced from (15, 12) to (12, 10)
        # Adjust height ratios: make morphology subplot smaller
        # Row 0: membrane potential (large)
        # Row 1: myelin dynamics (medium)
        # Row 2: heatmaps (medium) - morphology is in row 2, col 1
        # Row 3: (not used in current layout)
        # Increase spacing to prevent overlap
        gs = GridSpec(4, 2, figure=fig, height_ratios=[2, 1, 1.2, 0.8], width_ratios=[1, 1], hspace=0.4, wspace=0.4)  # Increased from 0.3 to 0.4

        # Data-save directory for heatmap inputs/outputs
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        fig_data_dir = os.path.join(save_dir, 'fig_data')
        os.makedirs(fig_data_dir, exist_ok=True)

        # 1. Top part: membrane potential response (spanning both columns)
        ax_v = fig.add_subplot(gs[0, :])
        
        # Plot membrane potential of pre-synaptic and post-synaptic neurons
        ax_v.plot(t, v_pre, color=colors_psp['pyramidal_to_pyramidal'], 
                 linewidth=1.5, label=f'{pre_type.capitalize()} Neuron')
        ax_v.plot(t, v_post, color=colors_psp['interneuron_to_pyramidal'], 
                 linewidth=1.5, label=f'{post_type.capitalize()} Neuron')

        # Add phase background colors
        phase_colors = {
            'initial': '#E8F8F5',      # Light cyan
            'degradation': '#FDEDEC',  # Light red
            'minimum': '#FFE4B5',      # Light orange
            'recovery': '#EBF5FB',     # Light blue
            'final': '#E9F7EF'         # Light green
        }
        phase_names = ['Initial', 'Degradation', 'Minimum', 'Recovery', 'Final']
        
        # Add background colors and labels for each phase
        phase_duration = 100  # 100ms per phase
        for i, (phase_name, color) in enumerate(zip(phase_names, phase_colors.values())):
            start_time = i * phase_duration
            end_time = (i + 1) * phase_duration
            ax_v.axvspan(start_time, end_time, color=color, alpha=0.3, label=phase_name)
            
            # Add phase labels
            ax_v.text((start_time + end_time) / 2, ax_v.get_ylim()[1],
                     phase_name, ha='center', va='bottom')

        # Add stimulation time markers
        if 'stim_times' in psp_metrics:
            # Single stimulation marker
            for stim_time in psp_metrics['stim_times']['single']:
                ax_v.axvline(x=stim_time, color='gray', linestyle='--', alpha=0.5)
                ax_v.text(stim_time, ax_v.get_ylim()[1], 'Single', 
                         ha='right', va='bottom', rotation=90)
            
            # Paired stimulation marker
            for stim1, stim2 in psp_metrics['stim_times']['paired']:
                ax_v.axvline(x=stim1, color='red', linestyle='--', alpha=0.5)
                ax_v.axvline(x=stim2, color='red', linestyle='--', alpha=0.5)
                ax_v.text(stim1, ax_v.get_ylim()[1], 'Paired1', 
                         ha='right', va='bottom', rotation=90)
                ax_v.text(stim2, ax_v.get_ylim()[1], 'Paired2', 
                         ha='right', va='bottom', rotation=90)

        ax_v.set_title('Membrane Potential Response with Dynamic Myelin Changes', **NATURE_STYLE['subtitle'])
        ax_v.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
        ax_v.set_ylabel('Membrane Potential (mV)', **NATURE_STYLE['axis_label'])
        ax_v.grid(True, alpha=0.3)
        ax_v.legend(loc='upper right', bbox_to_anchor=(1.15, 1))

        # 2. Bottom part: myelin dynamic changes (spanning both columns)
        ax_myelin = fig.add_subplot(gs[1, :])
        
        # 3. Pre-synaptic neuron LFP heatmap
        ax_pre_heatmap = fig.add_subplot(gs[2, 0])
        try:
            _plot_single_neuron_heatmap(
                ax_pre_heatmap,
                t,
                v_pre,
                pre_cell,
                f'Presynaptic ({pre_type})',
                data_save_dir=fig_data_dir,
                data_filename_prefix=f"{pre_type}_to_{post_type}_{phase}_{simulation_state}_pre_spatial_lfp_{timestamp}",
            )
        except Exception as e:
            logging.error(f"Error plotting presynaptic heatmap: {e}")
            import traceback
            logging.error(f"Traceback: {traceback.format_exc()}")
            ax_pre_heatmap.text(0.5, 0.5, f"Heatmap error: {str(e)}", ha='center', va='center', transform=ax_pre_heatmap.transAxes)
            ax_pre_heatmap.set_title('Presynaptic LFP Heatmap - Error', **NATURE_STYLE['subtitle'])
        
        # 4. Post-synaptic neuron LFP heatmap
        ax_post_heatmap = fig.add_subplot(gs[2, 1])
        try:
            _plot_single_neuron_heatmap(
                ax_post_heatmap,
                t,
                v_post,
                post_cell,
                f'Postsynaptic ({post_type})',
                data_save_dir=fig_data_dir,
                data_filename_prefix=f"{pre_type}_to_{post_type}_{phase}_{simulation_state}_post_spatial_lfp_{timestamp}",
            )
        except Exception as e:
            logging.error(f"Error plotting postsynaptic heatmap: {e}")
            import traceback
            logging.error(f"Traceback: {traceback.format_exc()}")
            ax_post_heatmap.text(0.5, 0.5, f"Heatmap error: {str(e)}", ha='center', va='center', transform=ax_post_heatmap.transAxes)
            ax_post_heatmap.set_title('Postsynaptic LFP Heatmap - Error', **NATURE_STYLE['subtitle'])
        
        # If there is myelin data, plot myelin index changes
        if myelin_data and hasattr(myelin_data, 'get_myelin_index'):
            time_points = np.linspace(0, 500, 1000)
            myelin_indices = [myelin_data.get_myelin_index(t) for t in time_points]
            
            ax_myelin.plot(time_points, myelin_indices, 'k-', linewidth=2, label='Myelin Index')
            
            # Add phase background colors (consistent with top part)
            for i, (phase_name, color) in enumerate(zip(phase_names, phase_colors.values())):
                start_time = i * phase_duration
                end_time = (i + 1) * phase_duration
                ax_myelin.axvspan(start_time, end_time, color=color, alpha=0.3)

            ax_myelin.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
            ax_myelin.set_ylabel('Myelin Index', **NATURE_STYLE['axis_label'])
            ax_myelin.grid(True, alpha=0.3)
            ax_myelin.set_ylim(0, 1.2)
            ax_myelin.legend(loc='upper right')

        # Adjust layout
        # Adjust layout with more padding to prevent overlap
        plt.tight_layout(pad=2.0)  # Increased padding

        # Save figure
        base_name = f"{pre_type}_to_{post_type}_dynamic_response"
        plt.savefig(os.path.join(save_dir, f"{base_name}.png"), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(save_dir, f"{base_name}.svg"), format='svg', bbox_inches='tight')
        plt.close()

    except Exception as e:
        logging.error(f"Error plotting results: {str(e)}")
        traceback.print_exc()

def _decimate_heatmap_for_display(tvec, data_2d, target_cols=2000):
    """Envelope-preserving time-axis decimation, used ONLY for pcolormesh rendering.

    pcolormesh with far more time columns than output pixels (e.g. ~1e5 native-dt
    samples squeezed into a ~1000px-wide PNG) makes Matplotlib/Agg's rasterizer
    alias narrow (few-ms) synaptic-current transients into sharp, blocky vertical
    bands that look like a sampling-rate artifact even though the underlying
    imem/LFP arrays are at full native dt resolution (verified: e.g. dt=0.025 ms,
    100002 samples over 2500 ms -- not decimated upstream). Binning by max-|value|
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
        pre_type = result.get('pre_type', result.get('connection_type', 'unknown').split('_to_')[0] if 'connection_type' in result else 'unknown')
        post_type = result.get('post_type', result.get('connection_type', 'unknown').split('_to_')[1] if 'connection_type' in result and '_to_' in result.get('connection_type', '') else 'unknown')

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
        electrode_ranges = calculate_electrode_ranges_from_cell(post_cell, buffer_factor=1.5, min_range=400, max_range=2000)
        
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

        # Get transmembrane currents from NEURON cell
        imem = None
        if post_cell is not None:
            try:
                if hasattr(post_cell, 'imem') and post_cell.imem is not None:
                    if hasattr(post_cell.imem, 'to_python'):
                        imem = np.array(post_cell.imem.to_python())
                    elif isinstance(post_cell.imem, np.ndarray):
                        imem = post_cell.imem
                    else:
                        imem = np.array(post_cell.imem)
            except Exception as e:
                logging.warning(f"Could not extract imem from cell: {e}")

        # If imem is not available, approximate from voltage
        if imem is None:
            logging.warning("Transmembrane current not recorded, approximating from voltage")
            dt = tvec[1] - tvec[0] if len(tvec) > 1 else 0.05
            dv_dt = np.gradient(v_soma, dt)
            C_m = 1.0  # Membrane capacitance (μF/cm²)
            imem_approx = dv_dt * C_m * 1e-3
            imem = imem_approx.reshape(1, -1)

        # Ensure imem has correct shape
        if imem.ndim == 1:
            imem = imem.reshape(1, -1)

        # Get cell geometry from NEURON cell
        x_segments = []
        y_segments = []
        z_segments = []
        diameters_segments = []
        
        if post_cell is not None:
            sections = getattr(post_cell, 'all_sections', None) or getattr(post_cell, 'all', [])
            
            for sec in sections:
                n3d = int(h.n3d(sec=sec))
                if n3d < 2:
                    continue
                
                sec_x = [h.x3d(i, sec=sec) for i in range(n3d)]
                sec_y = [h.y3d(i, sec=sec) for i in range(n3d)]
                sec_z = [h.z3d(i, sec=sec) for i in range(n3d)]
                sec_diams = [h.diam3d(i, sec=sec) for i in range(n3d)]
                
                for i in range(n3d - 1):
                    x_segments.append([sec_x[i], sec_x[i+1]])
                    y_segments.append([sec_y[i], sec_y[i+1]])
                    z_segments.append([sec_z[i], sec_z[i+1]])
                    diameters_segments.append((sec_diams[i] + sec_diams[i+1]) / 2.0)

        if len(x_segments) == 0:
            logging.warning("Could not extract cell geometry, using fallback")
            x_segments = [[0, 0]]
            y_segments = [[0, 0]]
            z_segments = [[0, 10]]
            diameters_segments = [10]

        # Create CellGeometry object
        x_arr = np.array(x_segments)
        y_arr = np.array(y_segments)
        z_arr = np.array(z_segments)
        d_arr = np.array(diameters_segments)
        
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(-1, 2)
        if y_arr.ndim == 1:
            y_arr = y_arr.reshape(-1, 2)
        if z_arr.ndim == 1:
            z_arr = z_arr.reshape(-1, 2)
        
        if x_arr.shape[1] != 2:
            raise ValueError(f"Expected x_arr.shape[1] == 2, got {x_arr.shape}")
        
        cell_geometry = CellGeometry(x=x_arr, y=y_arr, z=z_arr, d=d_arr)

        # [REV] The 20 points on every electrode contact are drawn from NumPy's global generator
        # (MEAutility.get_random_points_inside re-seeds it with a random integer below 10000), so
        # the same currents give a slightly different heat map in every run.  With the corrected
        # import the generator is put into a fixed state for the three electrode arrays -- the same
        # contact points in every run, repeat and connection type -- and restored afterwards.
        _rev_np_state = None
        if _rev_flags.fixed_import():
            _rev_np_state = np.random.get_state()
            np.random.seed(180909)
            if int(imem.shape[0]) != int(x_arr.shape[0]):
                raise ValueError(
                    f"[REV] {imem.shape[0]} current rows for {x_arr.shape[0]} line sources: the heat map "
                    f"would be an approximation from the recorded potential, not an extracellular potential")

        # Create RecExtElectrode for each direction and calculate LFP
        electrode_z = RecExtElectrode(cell_geometry, **electrodeParameters_z)
        M_z = electrode_z.get_transformation_matrix()
        if imem.shape[0] == M_z.shape[1]:
            V_ex_z = M_z @ imem
        else:
            if imem.shape[0] == 1:
                V_ex_z = M_z[:, 0:1] @ imem
            else:
                V_ex_z = M_z[:, 0:1] @ imem[0:1, :]
        lfp_data_z = V_ex_z * 1e3  # LFPy V_ex is in mV; convert mV -> uV
        
        electrode_x = RecExtElectrode(cell_geometry, **electrodeParameters_x)
        M_x = electrode_x.get_transformation_matrix()
        if imem.shape[0] == M_x.shape[1]:
            V_ex_x = M_x @ imem
        else:
            if imem.shape[0] == 1:
                V_ex_x = M_x[:, 0:1] @ imem
            else:
                V_ex_x = M_x[:, 0:1] @ imem[0:1, :]
        lfp_data_x = V_ex_x * 1e3  # LFPy V_ex is in mV; convert mV -> uV
        
        electrode_y = RecExtElectrode(cell_geometry, **electrodeParameters_y)
        M_y = electrode_y.get_transformation_matrix()
        if imem.shape[0] == M_y.shape[1]:
            V_ex_y = M_y @ imem
        else:
            if imem.shape[0] == 1:
                V_ex_y = M_y[:, 0:1] @ imem
            else:
                V_ex_y = M_y[:, 0:1] @ imem[0:1, :]
        lfp_data_y = V_ex_y * 1e3  # LFPy V_ex is in mV; convert mV -> uV
        if _rev_np_state is not None:
            np.random.set_state(_rev_np_state)
        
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
            
            print(f"DEBUG: LFP data range - min={np.nanmin(all_lfp_data):.3f}, max={np.nanmax(all_lfp_data):.3f} μV")
            print(f"DEBUG: Percentile range ({LFP_COLORBAR_PERCENTILE_LOW}-{LFP_COLORBAR_PERCENTILE_HIGH}%) - min={vmin_percentile:.3f}, max={vmax_percentile:.3f} μV")
            print(f"DEBUG: Normalized colorbar range - vmin={lfp_vmin:.3f}, vmax={lfp_vmax:.3f} μV")
        else:
            # Fallback to default symmetric range
            lfp_vmin = -8.0
            lfp_vmax = 8.0
            print(f"DEBUG: No valid LFP data, using default range: {lfp_vmin} to {lfp_vmax} μV")

        # Create figure with GridSpec for precise layout control
        # Reduced figure size for better font-to-content ratio (keeping 7pt font)
        fig = plt.figure(figsize=(12, 9))  # Reduced from (16, 12) to (12, 9)
        
        gs = GridSpec(5, 2, figure=fig, 
                      width_ratios=[0.98, 0.02],
                      hspace=0.3, wspace=0.02)
        
        fig.suptitle(f'Spatial Membrane Potential Heatmap\n{pre_type} → {post_type} ({title_suffix})',
                    **NATURE_STYLE['main_title'], y=0.995)
        
        axes = []
        for i in range(5):
            if i == 0:
                ax = fig.add_subplot(gs[i, 0])
            else:
                ax = fig.add_subplot(gs[i, 0], sharex=axes[0])
            axes.append(ax)

        # Subplot 1: Somatic membrane potential
        axes[0].plot(tvec, v_soma, color=NATURE_COLORS['blue'], 
                    linewidth=NATURE_STYLE['major_line']['linewidth'])
        axes[0].set_ylabel('V_soma (mV)', **NATURE_STYLE['axis_label'])
        axes[0].grid(True, **NATURE_STYLE['grid_line'])
        axes[0].set_title('Somatic Membrane Potential', **NATURE_STYLE['subtitle'])
        axes[0].tick_params(labelsize=NATURE_STYLE['tick_label']['size'], 
                           width=NATURE_STYLE.get('axes_linewidth', 1))

        # Subplot 2: Single electrode LFP trace
        center_electrode_idx = n_electrodes // 2
        axes[1].plot(tvec, lfp_data_z[center_electrode_idx, :], color=NATURE_COLORS['red'],
                    linewidth=NATURE_STYLE['major_line']['linewidth'])
        axes[1].set_ylabel('LFP (μV)', **NATURE_STYLE['axis_label'])
        axes[1].grid(True, **NATURE_STYLE['grid_line'])
        axes[1].set_title(f'LFP at z = {z_positions[center_electrode_idx]:.0f} μm', 
                         **NATURE_STYLE['subtitle'])
        axes[1].tick_params(labelsize=NATURE_STYLE['tick_label']['size'], 
                           width=NATURE_STYLE.get('axes_linewidth', 1))

        # Subplot 3: Spatial LFP heatmap - Z direction
        # Decimate (envelope-preserving) before meshing/pcolormesh -- see
        # _decimate_heatmap_for_display docstring for why this is needed.
        tvec_disp_z, lfp_data_z_disp = _decimate_heatmap_for_display(tvec, lfp_data_z)
        T_z, Z = np.meshgrid(tvec_disp_z, z_positions)
        # Use normalized colorbar range based on data percentiles
        im_z = axes[2].pcolormesh(T_z, Z, lfp_data_z_disp, shading='auto', cmap='plasma',
                                  vmin=lfp_vmin, vmax=lfp_vmax)
        axes[2].set_ylabel('Z Position (μm)', **NATURE_STYLE['axis_label'])
        # Use plain text instead of "⊥" to avoid missing-glyph warnings in Arial.
        axes[2].set_title('Spatial LFP Heatmap - Z (perp. to XY plane)', **NATURE_STYLE['subtitle'])
        axes[2].grid(True, **NATURE_STYLE['grid_line'])
        axes[2].tick_params(labelsize=NATURE_STYLE['tick_label']['size'], 
                           width=NATURE_STYLE.get('axes_linewidth', 1))

        cbar_ax_z = fig.add_subplot(gs[2, 1])
        im_z.set_clim(lfp_vmin, lfp_vmax)  # Use normalized range
        cbar_z = plt.colorbar(im_z, cax=cbar_ax_z)
        cbar_z.set_label('LFP (μV)', **NATURE_STYLE['annotation'])
        cbar_z.ax.tick_params(labelsize=NATURE_STYLE['tick_label']['size'])
        for label in cbar_z.ax.get_yticklabels():
            label.set_fontfamily('Arial')
            label.set_fontweight('bold')
        cbar_z.ax.yaxis.label.set_fontfamily('Arial')
        cbar_z.ax.yaxis.label.set_fontweight('bold')

        # Subplot 4: Spatial LFP heatmap - X direction
        tvec_disp_x, lfp_data_x_disp = _decimate_heatmap_for_display(tvec, lfp_data_x)
        T_x, X = np.meshgrid(tvec_disp_x, x_positions_elec)
        # Use normalized colorbar range based on data percentiles
        im_x = axes[3].pcolormesh(T_x, X, lfp_data_x_disp, shading='auto', cmap='plasma',
                                  vmin=lfp_vmin, vmax=lfp_vmax)
        axes[3].set_ylabel('X Position (μm)', **NATURE_STYLE['axis_label'])
        axes[3].set_title('Spatial LFP Heatmap - X (in XY plane)', **NATURE_STYLE['subtitle'])
        axes[3].grid(True, **NATURE_STYLE['grid_line'])
        axes[3].tick_params(labelsize=NATURE_STYLE['tick_label']['size'], 
                           width=NATURE_STYLE.get('axes_linewidth', 1))

        cbar_ax_x = fig.add_subplot(gs[3, 1])
        im_x.set_clim(lfp_vmin, lfp_vmax)  # Ensure consistent range (set on image, not colorbar)
        cbar_x = plt.colorbar(im_x, cax=cbar_ax_x)
        cbar_x.set_label('LFP (μV)', **NATURE_STYLE['annotation'])
        cbar_x.ax.tick_params(labelsize=NATURE_STYLE['tick_label']['size'])
        for label in cbar_x.ax.get_yticklabels():
            label.set_fontfamily('Arial')
            label.set_fontweight('bold')
        cbar_x.ax.yaxis.label.set_fontfamily('Arial')
        cbar_x.ax.yaxis.label.set_fontweight('bold')

        # Subplot 5: Spatial LFP heatmap - Y direction
        tvec_disp_y, lfp_data_y_disp = _decimate_heatmap_for_display(tvec, lfp_data_y)
        T_y, Y = np.meshgrid(tvec_disp_y, y_positions_elec)
        # Use unified colorbar range for comparability across different myelin layers
        im_y = axes[4].pcolormesh(T_y, Y, lfp_data_y_disp, shading='auto', cmap='plasma',
                                  vmin=lfp_vmin, vmax=lfp_vmax)
        axes[4].set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
        axes[4].set_ylabel('Y Position (μm)', **NATURE_STYLE['axis_label'])
        axes[4].set_title('Spatial LFP Heatmap - Y (in XY plane)', **NATURE_STYLE['subtitle'])
        axes[4].grid(True, **NATURE_STYLE['grid_line'])
        axes[4].tick_params(labelsize=NATURE_STYLE['tick_label']['size'], 
                           width=NATURE_STYLE.get('axes_linewidth', 1))

        cbar_ax_y = fig.add_subplot(gs[4, 1])
        im_y.set_clim(lfp_vmin, lfp_vmax)  # Ensure consistent range (set on image, not colorbar)
        cbar_y = plt.colorbar(im_y, cax=cbar_ax_y)
        cbar_y.set_label('LFP (μV)', **NATURE_STYLE['annotation'])
        cbar_y.ax.tick_params(labelsize=NATURE_STYLE['tick_label']['size'])
        for label in cbar_y.ax.get_yticklabels():
            label.set_fontfamily('Arial')
            label.set_fontweight('bold')
        cbar_y.ax.yaxis.label.set_fontfamily('Arial')
        cbar_y.ax.yaxis.label.set_fontweight('bold')

        # Highlight stimulation period
        stim_start = 100
        for ax in axes:
            ax.axvline(x=stim_start, color='red', linestyle='--', alpha=0.7, 
                      linewidth=NATURE_STYLE['minor_line']['linewidth'])

        axes[0].legend(['Stimulation'], loc='upper right', **NATURE_STYLE['legend'])

        plt.subplots_adjust(top=0.94, bottom=0.06)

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
                stim_start=np.int32(100),
                title_suffix=str(title_suffix),
            )
            logging.info(f"Saved spatial heatmap data: {data_path}")
        except Exception as save_e:
            logging.warning(f"Failed to save spatial heatmap data: {save_e}")

        print(f"DEBUG: Saving heatmap to: {filepath}")
        plt.savefig(filepath, dpi=PNG_DPI, bbox_inches='tight')
        print(f"Spatial LFP heatmap saved: {filepath}")

        plt.close(fig)
        return True

    except Exception as e:
        print(f"DEBUG: Exception in plot_spatial_membrane_potential_heatmap: {str(e)}")
        import traceback
        print(f"DEBUG: Traceback: {traceback.format_exc()}")
        logging.error(f"Error creating spatial LFP heatmap: {str(e)}")
        return False

def plot_section_2d(ax, section, color='blue', offset=[0, 0], label=None):
    """Plot a part of a neuron on a 2D axis"""
    try:
        if hasattr(section, 'x3d') and callable(getattr(section, 'x3d')):
            # Try calling method
            try:
                x = np.array(section.x3d()) + offset[0]
                y = np.array(section.y3d()) + offset[1]
            except TypeError:
                # If method requires parameters, try passing 0
                x = np.array(section.x3d(0)) + offset[0]
                y = np.array(section.y3d(0)) + offset[1]
        elif hasattr(section, 'x3d'):
            # If it is an attribute
            x = np.array(section.x3d) + offset[0]
            y = np.array(section.y3d) + offset[1]
        elif hasattr(section, 'x'):
            # Section object has x attribute
            x = np.array(section.x) + offset[0]
            y = np.array(section.y) + offset[1]
        else:
            # Simple circular representation
            theta = np.linspace(0, 2*np.pi, 100)
            radius = getattr(section, 'diam', 10) / 2
            x = radius * np.cos(theta) + offset[0]
            y = radius * np.sin(theta) + offset[1]
            ax.plot(x, y, color=color)
            if label:
                ax.text(offset[0], offset[1], label, color=color,
                      ha='center', va='center')
            return True

        ax.plot(x, y, color=color, label=label)
        return True

    except Exception as e:
        print(f"Error plotting neuron section: {str(e)}")
        return False

def plot_continuous_dynamics(time_series_data, save_dir, myelin_manager):
    """Plot continuous dynamic simulation results - similar to Section 5 visualization"""
    try:
        import matplotlib.pyplot as plt
        
        # Get total simulation time
        total_time = myelin_manager.simulation_params['total_time']
        # total_time_minutes = total_time / 60000  # Convert to minutes (1 minute = 60000 ms)
        
        # Extract data
        t = time_series_data['t']
        v_pre = time_series_data['v_pre']
        v_post = time_series_data['v_post']
        stim_times = time_series_data['stim_times']
        psp_results = time_series_data['psp_results']
        connection_type = time_series_data['connection_type']
        
        # Extract axonal conduction data (from Section_3)
        ap_propagation = time_series_data.get('ap_propagation', None)
        axon_vs_array = time_series_data.get('axon_vs_array', [])
        axon_locations = time_series_data.get('axon_locations', [])
        axon_point_types = time_series_data.get('axon_point_types', [])
        
        # Use milliseconds, no conversion
        t_ms = t  # Keep milliseconds
        stim_times_ms = stim_times  # Keep milliseconds
        
        # Save signal as MAT file - this is the missing function!
        signals_dir = os.path.join(save_dir, 'signals')
        os.makedirs(signals_dir, exist_ok=True)
        
        # Construct basic file name
        base_name = f"{connection_type}_continuous_dynamics"
        
        # Use existing save_signals_simple function
        signal_data = {
            't': t,
            'v_pre': v_pre,
            'v_post': v_post,
            'stim_times': stim_times,
            'pre_type': connection_type.split('_to_')[0],
            'post_type': connection_type.split('_to_')[1],
            'phase': 'continuous_dynamics',
            'pre_imem': time_series_data.get('pre_imem'),
            'post_imem': time_series_data.get('post_imem'),
        }
        
        saved = save_signals_simple(signal_data, base_name, signals_dir)
        if saved.get('mat'):
            logging.info(f"Continuous dynamic signal saved as MAT file: {base_name}.mat")
        else:
            logging.warning(
                f"MAT not written or failed for {base_name}.mat (NPZ ok={saved.get('npz')}, "
                f"CSV ok={saved.get('csv')}); large imem may be omitted from MAT — use .npz."
            )
        
        single_results_ts = [r for r in psp_results if r.get('stim_type') == 'single']
        paired_results_ts = [r for r in psp_results if r.get('stim_type') == 'paired_complete']
        psp_times_single = [r['stim_time'] for r in single_results_ts]
        psp_amplitudes_single = [r['psp_metrics'].get('amplitude', 0) for r in single_results_ts]
        psp_times_paired = [r['stim_time'] for r in paired_results_ts]
        psp_amplitudes_paired = [r['psp_metrics'].get('max_amplitude', 0) for r in paired_results_ts]
        myelin_indices_single = [r['myelin_index'] for r in single_results_ts]
        phases_single = [r['phase'] for r in single_results_ts]

        psp_times = psp_times_single
        psp_amplitudes = psp_amplitudes_single
        myelin_indices = myelin_indices_single
        phases = phases_single
        myelin_corr = [r['myelin_index'] for r in single_results_ts]
        amp_corr = [r['psp_metrics'].get('amplitude', 0) for r in single_results_ts]
        phases_corr = [r['phase'] for r in single_results_ts]
        n_pts = len(amp_corr)
        if n_pts >= 2 and np.std(myelin_corr) > 1e-10 and np.std(amp_corr) > 1e-10:
            r_pearson, p_pearson = pearsonr(myelin_corr, amp_corr)
            coeffs = np.polyfit(myelin_corr, amp_corr, 1)
            myelin_fit = np.linspace(min(myelin_corr), max(myelin_corr), 50)
            psp_fit = np.polyval(coeffs, myelin_fit)
        else:
            r_pearson, p_pearson = np.nan, np.nan
            myelin_fit = psp_fit = None
        try:
            corr_dict = {'r': float(r_pearson), 'p': float(p_pearson), 'n': n_pts,
                         'connection_type': connection_type, 'stim_type_for_correlation': 'single'}
            with open(os.path.join(save_dir, 'correlation_psp_myelin_index.json'), 'w') as f:
                json.dump(corr_dict, f, indent=2)
            logging.info(f"Correlation (PSP vs myelin index, single stim only): r = {r_pearson:.4f}, p = {p_pearson:.4f}, n = {n_pts}")
        except Exception as e:
            logging.warning(f"Could not save correlation_psp_myelin_index.json: {e}")
        
        # Use milliseconds, no conversion
        psp_times_ms = psp_times  # Keep milliseconds
        
        # Debug information: check phase data
        logging.info(f"Debug information - detected phases: {set(phases)}")
        for phase in set(phases):
            phase_count = phases.count(phase)
            logging.info(f"   Phase '{phase}': {phase_count} data points")
        
        # Create multi-panel figure
        # Reduced figure size for better font-to-content ratio (keeping 7pt font)
        fig = plt.figure(figsize=(15, 11))  # Reduced from (20, 15) to (15, 11)
        gs = GridSpec(4, 2, figure=fig, height_ratios=[2, 1, 1, 1], width_ratios=[3, 1])
        
        # 1. Complete membrane potential time series (top part)
        ax1 = fig.add_subplot(gs[0, :])
        
        # Plot membrane potential
        ax1.plot(t_ms, v_pre, 'b-', linewidth=0.8, alpha=0.7, label='Pre-synaptic')
        ax1.plot(t_ms, v_post, 'r-', linewidth=0.8, alpha=0.7, label='Post-synaptic')
        
        # Mark stimulation times
        for stim_time_ms in stim_times_ms[::5]:  # Mark every 5th time to avoid too dense
            ax1.axvline(x=stim_time_ms, color='gray', linestyle='--', alpha=0.3, linewidth=0.5)
        
        # Add phase background colors
        add_phase_markers(ax1, myelin_manager)
        
        ax1.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
        ax1.set_ylabel('Membrane Potential (mV)', **NATURE_STYLE['axis_label'])
        ax1.set_title(f'Continuous Dynamic Simulation: {connection_type}', **NATURE_STYLE['main_title'])
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0, total_time)
        
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.plot(psp_times_single, psp_amplitudes_single, 'ko-', linewidth=2, markersize=5,
                 label='Single stim EPSP')
        if paired_results_ts:
            ax2_t = ax2.twinx()
            ax2_t.plot(psp_times_paired, psp_amplitudes_paired, 's--', color='coral', linewidth=1.5,
                       markersize=4, alpha=0.85, label='Paired peak−baseline')
            ax2_t.set_ylabel('Paired response (mV)', color='coral', **NATURE_STYLE['axis_label'])
            ax2_t.tick_params(axis='y', labelcolor='coral')
            ax2_t.set_ylim(0, max(psp_amplitudes_paired) * 1.1 if psp_amplitudes_paired else 1.0)
        ax2.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
        ax2.set_ylabel('Single PSP Amplitude (mV)', **NATURE_STYLE['axis_label'])
        ax2.set_title('PSP Amplitude Dynamics (single primary)', **NATURE_STYLE['subtitle'])
        if psp_amplitudes_single:
            ax2.set_ylim(-0.5, max(12.0, max(psp_amplitudes_single) * 1.25))
        ax2.legend(loc='upper left', fontsize=8)
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(0, total_time)
        add_phase_markers(ax2, myelin_manager)
        
        # 3. Myelin index changes with time
        ax3 = fig.add_subplot(gs[2, 0])
        ax3.plot(psp_times_ms, myelin_indices, 'go-', linewidth=2, markersize=4)
        ax3.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
        ax3.set_ylabel('Myelin Index', **NATURE_STYLE['axis_label'])
        ax3.set_title('Myelin Index Dynamics', **NATURE_STYLE['subtitle'])
        ax3.grid(True, alpha=0.3)
        ax3.set_xlim(0, total_time)
        add_phase_markers(ax3, myelin_manager)
        
        # 4. PSP vs myelin index correlation (single stim only: one point per phase)
        ax4 = fig.add_subplot(gs[3, 0])
        
        phase_color_map = {
            'initial': NATURE_COLORS['blue'],
            'degradation': NATURE_COLORS['orange'],
            'minimum': NATURE_COLORS['red'],
            'recovery': NATURE_COLORS['green'],
            'final': NATURE_COLORS['purple']
        }
        for phase in set(phases_corr):
            phase_mask = [p == phase for p in phases_corr]
            phase_myelin = [m for i, m in enumerate(myelin_corr) if phase_mask[i]]
            phase_psp = [a for i, a in enumerate(amp_corr) if phase_mask[i]]
            ax4.scatter(phase_myelin, phase_psp,
                       c=phase_color_map.get(phase, 'gray'),
                       label=phase.capitalize(), s=30, alpha=0.7)
        if myelin_fit is not None and psp_fit is not None:
            ax4.plot(myelin_fit, psp_fit, 'k--', linewidth=1.5, alpha=0.8, label='Linear fit')
        p_str = f'{p_pearson:.2e}' if np.isfinite(p_pearson) and p_pearson > 0 else 'N/A'
        r_str = f'r = {r_pearson:.3f}' if np.isfinite(r_pearson) else 'r = N/A'
        ax4.text(0.05, 0.95, f'{r_str}, p = {p_str}', transform=ax4.transAxes,
                 fontsize=9, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        ax4.set_xlabel('Myelin Index', **NATURE_STYLE['axis_label'])
        ax4.set_ylabel('PSP Amplitude (mV)', **NATURE_STYLE['axis_label'])
        ax4.set_title('PSP vs Myelin Index Correlation', **NATURE_STYLE['subtitle'])
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. PSP distribution for each phase (right side) - separate single and paired stimulation
        ax5 = fig.add_subplot(gs[1:3, 1])
        
        # Separate single stimulation and paired stimulation
        single_stim_data = {}
        paired_stim_data = {}
        expected_phases = ['initial', 'degradation', 'minimum', 'recovery', 'final']
        
        # Initialize data structure
        for phase in expected_phases:
            single_stim_data[phase] = []
            paired_stim_data[phase] = []
        
        # Separate data collection
        for result in psp_results:
            phase = result['phase']
            stim_type = result.get('stim_type', 'unknown')
            
            if phase in expected_phases:
                if stim_type == 'single':
                    amplitude = result['psp_metrics'].get('amplitude', 0)
                    single_stim_data[phase].append(amplitude)
                elif stim_type == 'paired_complete':
                    # For paired stimulation, use max_amplitude from complete analysis
                    amplitude = result['psp_metrics'].get('max_amplitude', 0)
                    paired_stim_data[phase].append(amplitude)
        
        # Check data and select what to plot
        single_data_exists = any(single_stim_data[phase] for phase in expected_phases)
        paired_data_exists = any(paired_stim_data[phase] for phase in expected_phases)
        
        if single_data_exists:
            # Plot box plot for single stimulation (in correct order)
            box_data = []
            box_labels = []
            phase_labels = ['Initial', 'Degrad.', 'Minimum', 'Recovery', 'Final']
            
            for i, phase in enumerate(expected_phases):
                if single_stim_data[phase]:  # Only add if there is data
                    box_data.append(single_stim_data[phase])
                    box_labels.append(phase_labels[i])
            
            if box_data:  # Only plot box plot if there is data
                bp = ax5.boxplot(box_data, tick_labels=box_labels, patch_artist=True)
                
                # Color box plot in correct order
                colors = [NATURE_COLORS['blue'], NATURE_COLORS['orange'], NATURE_COLORS['red'], 
                         NATURE_COLORS['green'], NATURE_COLORS['purple']]
                for i, patch in enumerate(bp['boxes']):
                    if i < len(colors):
                        patch.set_facecolor(colors[i])
                        patch.set_alpha(0.7)
                
                ax5.set_ylabel('Single PSP Amplitude (mV)', **NATURE_STYLE['axis_label'])
                ax5.set_title('Single Stimulation PSP Distribution', **NATURE_STYLE['subtitle'])
            else:
                ax5.text(0.5, 0.5, 'No Single Stimulation Data', ha='center', va='center', transform=ax5.transAxes)
        
        elif paired_data_exists:
            # If there is no single stimulation data, plot complete paired stimulation
            box_data = []
            box_labels = []
            phase_labels = ['Initial', 'Degrad.', 'Minimum', 'Recovery', 'Final']
            
            for i, phase in enumerate(expected_phases):
                if paired_stim_data[phase]:  # Only add if there is data
                    box_data.append(paired_stim_data[phase])
                    box_labels.append(phase_labels[i])
            
            if box_data:  # Only plot box plot if there is data
                bp = ax5.boxplot(box_data, tick_labels=box_labels, patch_artist=True)
                
                # Use different colors to indicate this is paired stimulation
                for i, patch in enumerate(bp['boxes']):
                    patch.set_facecolor('lightcoral')
                    patch.set_alpha(0.7)
                
                ax5.set_ylabel('Paired PSP Amplitude (mV)', **NATURE_STYLE['axis_label'])
                ax5.set_title('Complete Paired Stimulation PSP', **NATURE_STYLE['subtitle'])
            else:
                ax5.text(0.5, 0.5, 'No Paired Stimulation Data', ha='center', va='center', transform=ax5.transAxes)
        
        else:
            ax5.text(0.5, 0.5, 'No PSP Data Available', ha='center', va='center', transform=ax5.transAxes)
        
        ax5.grid(True, alpha=0.3)
        plt.setp(ax5.get_xticklabels(), rotation=45)
        
        # 6. Statistics (bottom right)
        ax6 = fig.add_subplot(gs[3, 1])
        ax6.axis('off')
        
        # Calculate statistics (single-stim only for PSP mean/std)
        total_stims = len(psp_times_single)
        mean_psp = float(np.mean(psp_amplitudes_single)) if psp_amplitudes_single else float('nan')
        std_psp = float(np.std(psp_amplitudes_single)) if psp_amplitudes_single else float('nan')
        mean_myelin = float(np.mean(myelin_indices_single)) if myelin_indices_single else float('nan')
        std_myelin = float(np.std(myelin_indices_single)) if myelin_indices_single else float('nan')
        
        r_val = f'{r_pearson:.3f}' if np.isfinite(r_pearson) else 'N/A'
        p_val = f'{p_pearson:.2e}' if np.isfinite(p_pearson) and p_pearson > 0 else 'N/A'
        stats_text = f"""Statistics (single stim):
Single PSP points: {total_stims}
PSP Amplitude: {mean_psp:.3f} ± {std_psp:.3f} mV
Myelin Index: {mean_myelin:.3f} ± {std_myelin:.3f}
Correlation: r = {r_val}, p = {p_val}
Paired phases: {len(paired_results_ts)} (see coral axis / paired plots)

Simulation Duration: {t[-1]:.1f} ms
Time Step: {t[1]-t[0]:.3f} ms
Total Data Points: {len(t)}"""
        
        ax6.text(0.05, 0.95, stats_text, transform=ax6.transAxes, 
                verticalalignment='top', fontsize=10, fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        
        plt.tight_layout()
        
        # Save combined figure
        plt.savefig(os.path.join(save_dir, 'continuous_dynamics.png'), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(save_dir, 'continuous_dynamics.svg'), format='svg', bbox_inches='tight')
        plt.close()
        
        # ==================== Split and save independent subplots ====================
        
        # 1. Save membrane potential time series figure
        fig1, ax1 = plt.subplots(figsize=(15, 6))
        ax1.plot(t_ms, v_pre, 'b-', linewidth=0.8, alpha=0.7, label='Pre-synaptic')
        ax1.plot(t_ms, v_post, 'r-', linewidth=0.8, alpha=0.7, label='Post-synaptic')
        
        # Mark stimulation times
        for stim_time_ms in stim_times_ms[::5]:
            ax1.axvline(x=stim_time_ms, color='gray', linestyle='--', alpha=0.3, linewidth=0.5)
        
        add_phase_markers(ax1, myelin_manager)
        ax1.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
        ax1.set_ylabel('Membrane Potential (mV)', **NATURE_STYLE['axis_label'])
        ax1.set_title(f'{connection_type} - Membrane Potential Time Series', **NATURE_STYLE['main_title'])
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0, total_time)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'membrane_potential_timeseries.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Save PSP amplitude dynamics figure
        fig2, ax2 = plt.subplots(figsize=(12, 6))
        ax2.plot(psp_times_single, psp_amplitudes_single, 'ko-', linewidth=2, markersize=5,
                 label='Single stim EPSP')
        if paired_results_ts:
            ax2b = ax2.twinx()
            ax2b.plot(psp_times_paired, psp_amplitudes_paired, 's--', color='coral', linewidth=1.5,
                      markersize=4, label='Paired peak−baseline')
            ax2b.set_ylabel('Paired response (mV)', color='coral')
            ax2b.tick_params(axis='y', labelcolor='coral')
        add_phase_markers(ax2, myelin_manager)
        ax2.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
        ax2.set_ylabel('Single PSP Amplitude (mV)', **NATURE_STYLE['axis_label'])
        ax2.set_title(f'{connection_type} - Single-Stim PSP Dynamics', **NATURE_STYLE['main_title'])
        ax2.legend(loc='upper left', fontsize=8)
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(0, total_time)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'psp_amplitude_dynamics.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Save myelin index dynamics figure
        fig3, ax3 = plt.subplots(figsize=(12, 6))
        ax3.plot(psp_times_ms, myelin_indices, 'go-', linewidth=2, markersize=4)
        add_phase_markers(ax3, myelin_manager)
        ax3.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
        ax3.set_ylabel('Myelin Index', **NATURE_STYLE['axis_label'])
        ax3.set_title(f'{connection_type} - Myelin Index Dynamics', **NATURE_STYLE['main_title'])
        ax3.grid(True, alpha=0.3)
        ax3.set_xlim(0, total_time)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'myelin_index_dynamics.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Save PSP vs myelin index correlation figure (standalone, with regression and r, p)
        fig4, ax4 = plt.subplots(figsize=(10, 8))
        
        phase_color_map = {
            'initial': NATURE_COLORS['blue'],
            'degradation': NATURE_COLORS['orange'],
            'minimum': NATURE_COLORS['red'],
            'recovery': NATURE_COLORS['green'],
            'final': NATURE_COLORS['purple']
        }
        
        for phase in set(phases_corr):
            phase_mask = [p == phase for p in phases_corr]
            phase_myelin = [m for i, m in enumerate(myelin_corr) if phase_mask[i]]
            phase_psp = [a for i, a in enumerate(amp_corr) if phase_mask[i]]
            ax4.scatter(phase_myelin, phase_psp,
                       c=phase_color_map.get(phase, 'gray'),
                       label=phase.capitalize(), s=50, alpha=0.7)
        if myelin_fit is not None and psp_fit is not None:
            ax4.plot(myelin_fit, psp_fit, 'k--', linewidth=2, alpha=0.8, label='Linear fit')
        p_str = f'{p_pearson:.2e}' if np.isfinite(p_pearson) and p_pearson > 0 else 'N/A'
        r_str = f'r = {r_pearson:.3f}' if np.isfinite(r_pearson) else 'r = N/A'
        ax4.text(0.05, 0.95, f'{r_str}, p = {p_str} (n={n_pts}, single stim)', transform=ax4.transAxes,
                 fontsize=11, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
        ax4.set_xlabel('Myelin Index', **NATURE_STYLE['axis_label'])
        ax4.set_ylabel('PSP Amplitude (mV)', **NATURE_STYLE['axis_label'])
        ax4.set_title(f'{connection_type} - PSP vs Myelin Index (single stim)', **NATURE_STYLE['main_title'])
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'psp_myelin_correlation.png'), dpi=300, bbox_inches='tight')
        plt.savefig(os.path.join(save_dir, 'psp_myelin_correlation.svg'), format='svg', bbox_inches='tight')
        plt.close()
        
        # 5. Save PSP distribution boxplot
        fig5, ax5 = plt.subplots(figsize=(10, 8))
        
        # Regenerate boxplot data
        if single_data_exists:
            box_data = []
            box_labels = []
            phase_labels = ['Initial', 'Degradation', 'Minimum', 'Recovery', 'Final']
            
            for i, phase in enumerate(expected_phases):
                if single_stim_data[phase]:
                    box_data.append(single_stim_data[phase])
                    box_labels.append(phase_labels[i])
            
            if box_data:
                bp = ax5.boxplot(box_data, tick_labels=box_labels, patch_artist=True)
                
                colors = ['lightblue', 'orange', 'red', 'lightgreen', 'purple']
                for i, patch in enumerate(bp['boxes']):
                    if i < len(colors):
                        patch.set_facecolor(colors[i])
                        patch.set_alpha(0.7)
                
                ax5.set_xlabel('Myelin Phase', **NATURE_STYLE['axis_label'])
                ax5.set_ylabel('Single PSP Amplitude (mV)', **NATURE_STYLE['axis_label'])
                ax5.set_title(f'{connection_type} - Single Stimulation PSP Distribution', **NATURE_STYLE['main_title'])
            else:
                ax5.text(0.5, 0.5, 'No Single Stimulation Data', ha='center', va='center', transform=ax5.transAxes)
        
        elif paired_data_exists:
            box_data = []
            box_labels = []
            phase_labels = ['Initial', 'Degradation', 'Minimum', 'Recovery', 'Final']
            
            for i, phase in enumerate(expected_phases):
                if paired_stim_data[phase]:
                    box_data.append(paired_stim_data[phase])
                    box_labels.append(phase_labels[i])
            
            if box_data:
                bp = ax5.boxplot(box_data, tick_labels=box_labels, patch_artist=True)
                
                for i, patch in enumerate(bp['boxes']):
                    patch.set_facecolor('lightcoral')
                    patch.set_alpha(0.7)
                
                ax5.set_xlabel('Myelin Phase', **NATURE_STYLE['axis_label'])
                ax5.set_ylabel('Paired PSP Amplitude (mV)', **NATURE_STYLE['axis_label'])
                ax5.set_title(f'{connection_type} - Complete Paired Stimulation PSP Distribution', **NATURE_STYLE['main_title'])
            else:
                ax5.text(0.5, 0.5, 'No Paired Stimulation Data', ha='center', va='center', transform=ax5.transAxes)
        
        else:
            ax5.text(0.5, 0.5, 'No PSP Data Available', ha='center', va='center', transform=ax5.transAxes)
        
        ax5.grid(True, alpha=0.3)
        
        # Add axonal conduction analysis visualization (from Section_3)
        if ap_propagation and ap_propagation['ap_detected']:
            # Create a text box with conduction analysis results
            conduction_text = f"AP Propagation Analysis:\n"
            cv_show = ap_propagation.get('conduction_velocity_m_per_s', ap_propagation.get('conduction_velocity', 0))
            conduction_text += f"Conduction Velocity (S3 node1→2): {cv_show:.3f} m/s\n"
            amp_changes = ap_propagation.get('ap_amplitude_changes') or []
            conduction_text += f"Amplitude Changes: {len(amp_changes)} nodes\n"
            safety_factor = float(ap_propagation.get('safety_factor') or 0.0)
            if safety_factor > 0:
                conduction_text += f"Safety Factor: {safety_factor:.3f}\n"
            
            # Add text box to the plot
            ax5.text(0.02, 0.98, conduction_text, transform=ax5.transAxes, 
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
                    fontsize=10)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'psp_distribution_boxplot.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        logging.info(f"Continuous dynamic visualization completed, figures saved to {save_dir}")
        
    except Exception as e:
        logging.error(f"Error plotting continuous dynamic figure: {str(e)}")
        traceback.print_exc()

def add_phase_markers(ax, myelin_manager):
    """Add myelin dynamic phase markers - use background filling"""
    if not hasattr(myelin_manager, 'phase_times'):
        return
    
    phase_times = myelin_manager.phase_times
    total_time = myelin_manager.simulation_params['total_time']
    
    # Define phase colors and names
    colors = ['lightblue', 'orange', 'red', 'lightgreen', 'purple']
    phases = ['initial', 'degradation', 'minimum', 'recovery', 'final']
    
    # Calculate time ranges for each phase (milliseconds)
    current_time = 0
    phase_durations = [
        phase_times['initial_phase'],
        phase_times['degradation_phase'], 
        phase_times['minimum_phase'],
        phase_times['recovery_phase'],
        phase_times['final_phase']
    ]
    
    # Add background filling areas
    for i, (phase, duration) in enumerate(zip(phases, phase_durations)):
        end_time = current_time + duration
        ax.axvspan(current_time, end_time, 
                  alpha=0.2, color=colors[i], label=phase.capitalize())
        current_time = end_time
    
    # Add legend (outside top right)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

def add_phase_markers_minutes(ax, myelin_manager):
    """Add phase markers - time axis in minutes"""
    phase_times = myelin_manager.phase_times
    colors = ['lightblue', 'orange', 'red', 'lightgreen', 'purple']
    phases = ['initial', 'degradation', 'minimum', 'recovery', 'final']
    
    current_time_minutes = 0  # in minutes
    for i, phase in enumerate(phases):
        duration_ms = phase_times[f'{phase}_phase']
        duration_minutes = duration_ms / 60000  # Convert to minutes
        ax.axvspan(current_time_minutes, current_time_minutes + duration_minutes, 
                  alpha=0.2, color=colors[i], label=phase.capitalize())
        current_time_minutes += duration_minutes
    
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

# ==================== Myelin dynamic visualization function ====================
def plot_myelin_dynamics(myelin_manager, save_dir):
    """Plot myelin dynamics with connection-type specific plots"""
    
    # Detect connection type from save_dir path
    connection_type = 'unknown'
    if save_dir:
        if 'pyramidal_to_pyramidal' in save_dir:
            connection_type = 'pyramidal_to_pyramidal'
            relevant_cell_types = ['pyramidal']
        elif 'pyramidal_to_interneuron' in save_dir:
            connection_type = 'pyramidal_to_interneuron'
            relevant_cell_types = ['pyramidal', 'interneuron']
        elif 'interneuron_to_pyramidal' in save_dir:
            connection_type = 'interneuron_to_pyramidal'
            relevant_cell_types = ['pyramidal', 'interneuron']
        elif 'interneuron_to_interneuron' in save_dir:
            connection_type = 'interneuron_to_interneuron'
            relevant_cell_types = ['interneuron']
        else:
            # Default includes all types
            relevant_cell_types = ['pyramidal', 'interneuron']
    else:
        relevant_cell_types = ['pyramidal', 'interneuron']
    
    logging.info(f"Myelin dynamic visualization - connection type: {connection_type}, relevant cell types: {relevant_cell_types}")
    
    # Clean and prepare data
    pyramidal_data = myelin_manager.get_tracked_neuron_data('pyramidal')
    interneuron_data = myelin_manager.get_tracked_neuron_data('interneuron')
    
    # Clean duplicate time points
    def clean_duplicate_timepoints(data_dict):
        """Clean duplicate time points"""
        if not data_dict['time']:
            return data_dict
        
        # Get time series and ensure uniqueness
        times = np.array(data_dict['time'])
        
        # Find unique time points, maintain order
        _, unique_indices = np.unique(np.round(times, 1), return_index=True)
        unique_indices = np.sort(unique_indices)
        
        # Clean all related arrays
        cleaned_data = {}
        for key, values in data_dict.items():
            if values and len(values) == len(times):
                cleaned_data[key] = [values[i] for i in unique_indices]
            else:
                cleaned_data[key] = values
        
        return cleaned_data
    
    pyramidal_data = clean_duplicate_timepoints(pyramidal_data)
    interneuron_data = clean_duplicate_timepoints(interneuron_data)
    
    # Prepare data
    time_pyr = pyramidal_data['time'] if pyramidal_data['time'] else []
    thickness_pyr = pyramidal_data['thickness'] if pyramidal_data['thickness'] else []
    layers_pyr = pyramidal_data['num_layers'] if pyramidal_data['num_layers'] else []
    
    time_int = interneuron_data['time'] if interneuron_data['time'] else []
    thickness_int = interneuron_data['thickness'] if interneuron_data['thickness'] else []
    layers_int = interneuron_data['num_layers'] if interneuron_data['num_layers'] else []
    
    # Myelin index data (all time points)
    myelin_indices = []
    time_points = []
    for t in range(0, 1001, 1):  # Sample every 10ms
        try:
            index = myelin_manager.get_myelin_index(t)
            myelin_indices.append(index)
            time_points.append(t)
        except:
            continue
    
    # Save subplots - smartly generated based on connection type
    subplots = [
        ('myelin_index_evolution', (time_points, myelin_indices), 'Myelin Index Evolution', 'Myelin Index'),
    ]
    
    # Add subplots based on relevant cell types
    if 'pyramidal' in relevant_cell_types:
        subplots.extend([
            ('pyramidal_thickness_dynamics', (time_pyr, thickness_pyr), 'Pyramidal Thickness Dynamics', 'Thickness (μm)'),
            ('pyramidal_layer_dynamics', (time_pyr, layers_pyr), 'Pyramidal Layer Dynamics', 'Number of Layers'),
        ])
    
    if 'interneuron' in relevant_cell_types:
        subplots.extend([
            ('interneuron_thickness_dynamics', (time_int, thickness_int), 'Interneuron Thickness Dynamics', 'Thickness (μm)'),
            ('interneuron_layer_dynamics', (time_int, layers_int), 'Interneuron Layer Dynamics', 'Number of Layers'),
        ])
    
    logging.info(f"Will generate {len(subplots)} myelin dynamic subplots")
    
    for filename, (time_data, y_data), title, ylabel in subplots:
        if isinstance(time_data, tuple):
            time_vals, y_vals = time_data, y_data
        else:
            time_vals, y_vals = time_data, y_data
        
        if not time_vals or not y_vals or len(time_vals) != len(y_vals):
            logging.warning(f"Skipping {filename}: data length mismatch or empty")
            continue
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Data validation
        if len(time_vals) < 2:
            logging.warning(f"Skipping {filename}: not enough time points ({len(time_vals)} points)")
            continue
        
        try:
            ax.plot(time_vals, y_vals, 'b-', linewidth=2, alpha=0.7)
            
            # Add myelin phase markers
            add_phase_markers(ax, myelin_manager)
            
            ax.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
            ax.set_ylabel(ylabel, **NATURE_STYLE['axis_label'])
            ax.set_title(f'{connection_type} - {title}', **NATURE_STYLE['main_title'])
            ax.grid(True, alpha=0.3)
                
            plt.tight_layout()
                
            save_path = os.path.join(save_dir, f'{filename}.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
                
            logging.info(f"Myelin dynamic subplot saved: {save_path}")
        
        except Exception as e:
            logging.warning(f"Error plotting {filename}: {e}")
            plt.close()
            continue

def plot_myelin_thickness_dynamics(myelin_manager, save_dir=None):
    """Plot myelin thickness dynamics with subplots"""
    
    # Get total simulation time
    total_time = myelin_manager.simulation_params['total_time']
    
    # Detailed debug information
    logging.info(f"Debug - myelin thickness dynamic data check:")
    
    fig = None
    try:
        # Get tracked data
        tracked_data = myelin_manager.get_tracked_neuron_data('pyramidal')
        
        logging.info(f"  tracked_data type: {type(tracked_data)}")
        logging.info(f"  tracked_data keys: {list(tracked_data.keys()) if tracked_data else 'empty'}")
        
        if tracked_data:
            for key, value in tracked_data.items():
                if isinstance(value, list):
                    logging.info(f"  {key}: length={len(value)}, first 5 values={value[:5] if len(value) > 0 else 'empty'}")
                else:
                    logging.info(f"  {key}: {type(value)} = {value}")
        
        # Safe check tracked data
        if not tracked_data or 'time' not in tracked_data or 'thickness' not in tracked_data:
            logging.warning("plot_myelin_thickness_dynamics: missing valid tracked data")
            return
            
        time_points = np.array(tracked_data['time'])
        thickness_values = np.array(tracked_data['thickness'])
        
        # Detailed data analysis
        # logging.info(f"Debug - time point analysis:")
        # logging.info(f"  time point count: {len(time_points)}")
        # logging.info(f"  time point range: {time_points.min if len(time_points) > 0 else 'N/A'} - {time_points.max if len(time_points) > 0 else 'N/A'}")
        # if len(time_points) > 1:
        #     time_diffs = np.diff(time_points)
        #     logging.info(f"  time interval statistics: min={time_diffs.min:.3f}, max={time_diffs.max:.3f}, mean={time_diffs.mean:.3f}")
        #     logging.info(f"  is monotonically increasing: {np.all(time_diffs > 0)}")
        #     logging.info(f"  duplicate time point count: {len(time_points) - len(np.unique(time_points))}")
        
        # Validate data validity
        if len(time_points) == 0 or len(thickness_values) == 0 or len(time_points) != len(thickness_values):
            logging.warning("plot_myelin_thickness_dynamics: time and thickness data length mismatch")
            return
        
        # Check for NaN and infinity values
        if np.any(~np.isfinite(time_points)) or np.any(~np.isfinite(thickness_values)):
            logging.warning("plot_myelin_thickness_dynamics: data contains NaN or infinity values")
            return
        
        # Create 2x2 subplot layout
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Myelin Thickness Dynamics Analysis', fontsize=16)
        
        # 1. Thickness over time
        ax1.plot(time_points, thickness_values, 'b-', linewidth=2, alpha=0.7)
        ax1.set_title('Myelin Thickness Over Time')
        ax1.set_xlabel('Time (ms)')
        ax1.set_xlim(0, total_time)
        ax1.set_ylabel('Thickness (μm)')
        ax1.grid(True, alpha=0.3)
        add_phase_markers(ax1, myelin_manager)
        
        # 2. Thickness distribution
        ax2.hist(thickness_values, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        ax2.set_title('Thickness Distribution')
        ax2.set_xlabel('Thickness (μm)')
        ax2.set_ylabel('Frequency')
        ax2.grid(True, alpha=0.3)
        
        # Add statistics
        mean_thickness = np.mean(thickness_values)
        std_thickness = np.std(thickness_values)
        ax2.axvline(mean_thickness, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_thickness:.3f}')
        ax2.legend()
    
        # 3. Thickness rate of change
        if len(time_points) > 1:
            # Safe gradient calculation
            with np.errstate(divide='ignore', invalid='ignore'):
                thickness_gradient = np.gradient(thickness_values, time_points)
                # Filter invalid values
                valid_mask = np.isfinite(thickness_gradient)
                if np.any(valid_mask):
                    ax3.plot(time_points[valid_mask], thickness_gradient[valid_mask], 'g-', linewidth=2, alpha=0.7)
                    ax3.set_title('Rate of Thickness Change')
                    ax3.set_xlabel('Time (ms)')
                    ax3.set_xlim(0, total_time)
                    ax3.set_ylabel('dThickness/dt (μm/ms)')
                    ax3.grid(True, alpha=0.3)
                    add_phase_markers(ax3, myelin_manager)
                else:
                    ax3.text(0.5, 0.5, 'No valid gradient data', transform=ax3.transAxes, ha='center', va='center')
                    ax3.set_title('Rate of Thickness Change (No Data)')
        else:
            ax3.text(0.5, 0.5, 'Insufficient data for gradient', transform=ax3.transAxes, ha='center', va='center')
            ax3.set_title('Rate of Thickness Change (Insufficient Data)')
        
        # 4. Cumulative thickness change
        initial_thickness = thickness_values[0] if len(thickness_values) > 0 else 0
        thickness_change = thickness_values - initial_thickness
        ax4.plot(time_points, thickness_change, 'r-', linewidth=2, alpha=0.7)
        ax4.set_title('Cumulative Thickness Change')
        ax4.set_xlabel('Time (ms)')
        ax4.set_xlim(0, total_time)
        ax4.set_ylabel('Change from Initial (μm)')
        ax4.grid(True, alpha=0.3)
        ax4.axhline(0, color='black', linestyle='-', alpha=0.5)
        add_phase_markers(ax4, myelin_manager)
    
        plt.tight_layout()
        
        # Save figure
        if save_dir:
            save_path = os.path.join(save_dir, 'myelin_thickness_dynamics.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logging.info(f"Myelin thickness dynamic figure saved to: {save_path}")
        
        # Ensure figure is closed
        plt.close(fig)
        
    except Exception as e:
        logging.error(f"Error in plot_myelin_thickness_dynamics: {e}")
        if fig is not None:
            plt.close(fig)
        # As a backup, close all figures
        plt.close('all')

def plot_myelin_layer_dynamics(myelin_manager, save_dir=None):
    """Plot myelin layer dynamics with separate individual plots based on connection type"""
    
    # Get total simulation time
    total_time = myelin_manager.simulation_params['total_time']
    
    # Detect connection type from save_dir path
    connection_type = 'unknown'
    if save_dir:
        if 'pyramidal_to_pyramidal' in save_dir:
            connection_type = 'pyramidal_to_pyramidal'
            relevant_cell_types = ['pyramidal']
        elif 'pyramidal_to_interneuron' in save_dir:
            connection_type = 'pyramidal_to_interneuron'
            relevant_cell_types = ['pyramidal', 'interneuron']
        elif 'interneuron_to_pyramidal' in save_dir:
            connection_type = 'interneuron_to_pyramidal'
            relevant_cell_types = ['pyramidal', 'interneuron']
        elif 'interneuron_to_interneuron' in save_dir:
            connection_type = 'interneuron_to_interneuron'
            relevant_cell_types = ['interneuron']
        else:
            relevant_cell_types = ['pyramidal', 'interneuron']  # Default includes all types
    
    logging.info(f"Myelin layer dynamic analysis - connection type: {connection_type}, relevant cell types: {relevant_cell_types}")
    
    # Get tracked data for primary cell type
    primary_cell_type = relevant_cell_types[0]
    tracked_data = myelin_manager.get_tracked_neuron_data(primary_cell_type)
    
    # Safe check tracked data
    if not tracked_data or 'time' not in tracked_data or 'num_layers' not in tracked_data:
        logging.warning("plot_myelin_layer_dynamics: missing valid tracked data")
        return
        
    time_points = np.array(tracked_data['time'])
    layer_values = np.array(tracked_data['num_layers'])
    
    # Validate data validity
    if len(time_points) == 0 or len(layer_values) == 0 or len(time_points) != len(layer_values):
        logging.warning("plot_myelin_layer_dynamics: time and layer data length mismatch")
        return
    
    # Check for NaN and infinity values
    if np.any(~np.isfinite(time_points)) or np.any(~np.isfinite(layer_values)):
        logging.warning("plot_myelin_layer_dynamics: data contains NaN or infinity values")
        return
    
    # Define color mapping
    color_map = {
        'pyramidal': NATURE_COLORS['blue'],
        'interneuron': NATURE_COLORS['orange'],
    }
    
    fig1 = None
    fig2 = None  
    fig3 = None
    fig4 = None
    
    try:
        # 1. Layers over time (save separately)
        fig1, ax = plt.subplots(figsize=(10, 6))
        ax.plot(time_points, layer_values, linewidth=2, color=color_map[primary_cell_type], 
                label=f'{primary_cell_type.capitalize()} Layers')
        ax.set_title(f'{primary_cell_type.capitalize()} Myelin Layers Over Time', fontweight='bold')
        ax.set_xlabel('Time (ms)')
        ax.set_xlim(0, total_time)
        ax.set_ylabel('Number of Layers')
        ax.grid(True, alpha=0.3)
        ax.legend()
        add_phase_markers(ax, myelin_manager)
        
        if save_dir:
            save_path1 = os.path.join(save_dir, f'{primary_cell_type}_layers_over_time.png')
            plt.savefig(save_path1, dpi=300, bbox_inches='tight')
            logging.info(f"Myelin layer time dynamic figure saved to: {save_path1}")
        plt.close(fig1)
        fig1 = None
        
        # 2. Layer comparison between cell types (smartly handle based on connection type)
        fig2, ax = plt.subplots(figsize=(10, 6))
        
        # Plot data and legend only for actual relevant cell types
        plotted_any = False
        for cell_type in relevant_cell_types:
            cell_data = myelin_manager.get_tracked_neuron_data(cell_type)
            if cell_data and 'time' in cell_data and 'num_layers' in cell_data and len(cell_data['time']) > 0:
                ax.plot(cell_data['time'], cell_data['num_layers'], 
                       linewidth=2, color=color_map[cell_type], 
                       label=f'{cell_type.capitalize()}')
                plotted_any = True
        
        if plotted_any:
            ax.set_title(f'Myelin Layer Comparison ({connection_type})', fontweight='bold')
            ax.set_xlabel('Time (ms)')
            ax.set_xlim(0, total_time)
            ax.set_ylabel('Number of Layers')
            ax.grid(True, alpha=0.3)
            ax.legend()
            add_phase_markers(ax, myelin_manager)
        else:
            ax.text(0.5, 0.5, 'No valid data for comparison', transform=ax.transAxes, ha='center', va='center')
            ax.set_title('Myelin Layer Comparison (No Data)', fontweight='bold')
        
        if save_dir:
            save_path2 = os.path.join(save_dir, 'myelin_layer_comparison.png')
            plt.savefig(save_path2, dpi=300, bbox_inches='tight')
            logging.info(f"Myelin layer comparison figure saved to: {save_path2}")
        plt.close(fig2)
        fig2 = None
        
        # 3. Layer distribution histogram (save separately)
        fig3, ax = plt.subplots(figsize=(10, 6))
        ax.hist(layer_values, bins=30, alpha=0.7, color=color_map[primary_cell_type], edgecolor='black')
        ax.set_title(f'{primary_cell_type.capitalize()} Myelin Layer Distribution', fontweight='bold')
        ax.set_xlabel('Number of Layers')
        ax.set_ylabel('Frequency')
        ax.grid(True, alpha=0.3)
        
        # Add statistics
        mean_layers = np.mean(layer_values)
        std_layers = np.std(layer_values)
        ax.axvline(mean_layers, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_layers:.1f}')
        ax.axvline(mean_layers + std_layers, color='orange', linestyle=':', linewidth=1, label=f'+1 STD: {mean_layers + std_layers:.1f}')
        ax.axvline(mean_layers - std_layers, color='orange', linestyle=':', linewidth=1, label=f'-1 STD: {mean_layers - std_layers:.1f}')
        ax.legend()
        
        if save_dir:
            save_path3 = os.path.join(save_dir, f'{primary_cell_type}_layer_distribution.png')
            plt.savefig(save_path3, dpi=300, bbox_inches='tight')
            logging.info(f"Myelin layer distribution figure saved to: {save_path3}")
        plt.close(fig3)
        fig3 = None
        
        # 4. Layer change rate (save separately)
        fig4, ax = plt.subplots(figsize=(10, 6))
        
        if len(time_points) > 1:
            # Safe gradient calculation, handle cases where time points are not suitable for gradient calculation
            with np.errstate(divide='ignore', invalid='ignore'):
                layer_gradient = np.gradient(layer_values, time_points)
                # Filter invalid values
                valid_mask = np.isfinite(layer_gradient)
                if np.any(valid_mask):
                    ax.plot(time_points[valid_mask], layer_gradient[valid_mask], 'r-', linewidth=2, alpha=0.7)
                    ax.set_title(f'{primary_cell_type.capitalize()} Layer Change Rate', fontweight='bold')
                    ax.set_xlabel('Time (ms)')
                    ax.set_xlim(0, total_time)
                    ax.set_ylabel('dLayers/dt (layers/ms)')
                    ax.grid(True, alpha=0.3)
                    ax.axhline(0, color='black', linestyle='-', alpha=0.5)
                    add_phase_markers(ax, myelin_manager)
                else:
                    logging.warning("Time point data not suitable for gradient calculation")
                    ax.text(0.5, 0.5, 'Time point data not suitable for gradient calculation', 
                           transform=ax.transAxes, ha='center', va='center')
                    ax.set_title(f'{primary_cell_type.capitalize()} Layer Change Rate (No Valid Data)', fontweight='bold')
        else:
            ax.text(0.5, 0.5, 'Insufficient data for gradient calculation', 
                   transform=ax.transAxes, ha='center', va='center')
            ax.set_title(f'{primary_cell_type.capitalize()} Layer Change Rate (Insufficient Data)', fontweight='bold')
        
        if save_dir:
            save_path4 = os.path.join(save_dir, f'{primary_cell_type}_layer_change_rate.png')
            plt.savefig(save_path4, dpi=300, bbox_inches='tight')
            logging.info(f"Myelin layer change rate figure saved to: {save_path4}")
        plt.close(fig4)
        fig4 = None
        
        logging.info(f"Myelin layer dynamic analysis completed - 4 independent figures generated, connection type: {connection_type}")
        
    except Exception as e:
        logging.error(f"Error in plot_myelin_layer_dynamics: {e}")
        # Ensure all figures are closed
        for fig in [fig1, fig2, fig3, fig4]:
            if fig is not None:
                plt.close(fig)
        # As a backup, close all figures
        plt.close('all')

def plot_myelin_index_evolution(myelin_manager, save_dir=None):
    """Plot myelin index evolution - time axis in milliseconds"""
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    
    total_time = myelin_manager.simulation_params['total_time']
    time_points = np.linspace(0, total_time, 500)
    
    myelin_indices = []
    for t in time_points:
        myelin_index = myelin_manager.get_myelin_index(t)
        myelin_indices.append(myelin_index)
    
    ax.plot(time_points, myelin_indices, linewidth=3, color=NATURE_COLORS['red'])
    ax.set_xlabel('Time (ms)', fontweight='bold')
    ax.set_xlim(0, total_time)
    ax.set_ylabel('Myelin Index', fontweight='bold')
    ax.set_title('Myelin Index Evolution', fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    add_phase_markers(ax, myelin_manager)
    
    plt.tight_layout()
    if save_dir:
        plt.savefig(os.path.join(save_dir, 'myelin_index_evolution.png'), dpi=300, bbox_inches='tight')
    plt.close()

def create_comprehensive_myelin_report(myelin_manager, save_dir):
    """Create comprehensive myelin dynamic report"""
    os.makedirs(save_dir, exist_ok=True)
    
    # Generate all visualizations
    plot_myelin_dynamics(myelin_manager, save_dir)
    plot_myelin_thickness_dynamics(myelin_manager, save_dir)
    plot_myelin_layer_dynamics(myelin_manager, save_dir)
    plot_myelin_index_evolution(myelin_manager, save_dir)
    
    # Generate statistics report
    stats = myelin_manager.get_statistics()
    
    report_path = os.path.join(save_dir, 'myelin_dynamics_report.json')
    with open(report_path, 'w') as f:
        json.dump(stats, f, indent=2, default=str)
    
    logging.info(f"Comprehensive myelin dynamic report saved to {save_dir}")

# ==================== Repeat experiment management function ====================
def _rev_manifest_fields(result, pre_type, post_type, repeat_idx):
    """Plain-value summary of one Section_4 run for rev_manifest.json (also used by run)."""
    def _num(v):
        try:
            f = float(v)
        except Exception:
            return None
        return f if np.isfinite(f) else None

    phases = {}
    for r in (result.get('psp_results') or []):
        m = r.get('psp_metrics') or {}
        ph = str(r.get('stim_phase'))
        d = phases.setdefault(ph, {})
        if r.get('stim_type') == 'single':
            d.update(
                stim_ms=_num(r.get('stim_time')), layers=_num(r.get('num_layers')),
                myelin_index=_num(r.get('myelin_index')),
                psp_amplitude_mV=_num(m.get('amplitude')), psp_baseline_mV=_num(m.get('baseline')),
                psp_peak_value_mV=_num(m.get('peak_value')), psp_time_to_peak_ms=_num(m.get('time_to_peak')),
                psp_rise_time_ms=_num(m.get('rise_time')), psp_decay_time_ms=_num(m.get('decay_time')),
                psp_half_width_ms=_num(m.get('half_width')), psp_trigger_start_ms=_num(m.get('trigger_start')),
                terminal_ap_peak_mV=_num(m.get('terminal_ap_peak')),
                netcon_release_threshold_mV=_num(m.get('netcon_release_threshold')),
                synaptic_transmission_success=m.get('synaptic_transmission_success'),
            )
        elif r.get('stim_type') == 'paired_complete':
            d.update(
                paired_stim_ms=_num(r.get('stim_time')), paired_layers=_num(r.get('num_layers')),
                paired_max_amplitude_mV=_num(m.get('max_amplitude')),
                paired_summation_mV=_num(m.get('summation')),
                paired_total_auc_mV_ms=_num(m.get('total_auc')),
            )
    ap = result.get('ap_propagation') or {}
    t = result.get('t')
    return dict(
        status="completed", section="Section_4",
        connection_type=f"{pre_type}_to_{post_type}", repeat=int(repeat_idx + 1),
        ecs_source=f"Section_1 Simulation_{repeat_idx + 1}_*_New",
        biological_noise=bool(ENABLE_BIOLOGICAL_NOISE), simulation_state=str(SIMULATION_STATE),
        n_samples=int(len(t)) if t is not None else None,
        run=result.get('rev_run'), seeds=result.get('rev_seeds'), variation=result.get('rev_variation'),
        cells=result.get('rev_cells'), synapse=result.get('rev_synapse'), post=result.get('rev_post'),
        conduction=result.get('rev_conduction'), segment_currents=result.get('rev_lfp'),
        phases=phases,
        legacy_cv=dict(
            cv_for_s3_table_m_per_s=_num(ap.get('cv_for_s3_table_m_per_s')),
            conduction_velocity_m_per_s=_num(ap.get('conduction_velocity_m_per_s')),
            dedicated_probe_initial_m_per_s=_num(ap.get('dedicated_probe_initial_m_per_s')),
            per_phase_cv_m_per_s={str(k): _num(v) for k, v in (ap.get('per_phase_cv_m_per_s') or {}).items()},
            method=ap.get('cv_method'),
        ),
    )


def run_single_simulation(pre_type, post_type, repeat_idx, config, myelin_manager, base_save_dir):
    """Run single simulation experiment
    
    Args:
        pre_type: pre-neuron type
        post_type: post-neuron type  
        repeat_idx: repeat index
        config: configuration object
        myelin_manager: myelin manager
        base_save_dir: base save directory
        
    Returns:
        dict: single experiment result
    """
    logging.info(f"Starting {repeat_idx+1}th repeat experiment: {pre_type} -> {post_type}")
    
    # Clear myelin tracking data to prevent data contamination between repeat experiments
    myelin_manager.tracked_neuron_data = {
        'pyramidal': {
            'thickness': [],
            'num_layers': [],
            'g_ratio': [],
            'myelin_index': [],
            'time': []
        },
        'interneuron': {
            'thickness': [],
            'num_layers': [],
            'g_ratio': [],
            'myelin_index': [],
            'time': []
        }
    }
    myelin_manager.statistics = {
        'pyramidal': {
            'thickness': [],
            'num_layers': [],
            'g_ratio': [],
            'time': []
        },
        'interneuron': {
            'thickness': [],
            'num_layers': [],
            'g_ratio': [],
            'time': []
        }
    }
    myelin_manager.current_time = 0
    logging.info("Myelin tracking data cleared, ready for new repeat experiment")
    
    # Create separate directory for each repeat
    repeat_dir = os.path.join(base_save_dir, f"repeat_{repeat_idx+1}")
    os.makedirs(repeat_dir, exist_ok=True)

    repeat_done_path = os.path.join(repeat_dir, "run_done.json")
    repeat_cache_path = os.path.join(repeat_dir, "repeat_result.pkl")
    if ENABLE_TASK_RESUME and os.path.exists(repeat_done_path) and os.path.exists(repeat_cache_path):
        try:
            with open(repeat_cache_path, "rb") as f:
                cached = pickle.load(f)
            if isinstance(cached, dict) and cached:
                logging.info(f"[RESUME] Repeat {repeat_idx+1} 已完成，直接加载缓存结果并跳过仿真")
                return cached
        except Exception as e:
            logging.warning(f"[RESUME] 读取重复缓存失败，将重新运行 repeat {repeat_idx+1}: {e}")
    
    # Modify config.save_dir to let simulate_connection know the correct save location
    original_save_dir = config.save_dir
    config.save_dir = repeat_dir
    
    try:
        # Run simulation
        result = simulate_connection(pre_type, post_type, config, myelin_manager, time_series_simulation=True, repeat_index=repeat_idx)
        
        if result:
            # Analyze single and paired stimulations separately
            single_stim_data, paired_stim_data = analyze_separated_stimulations(result)
            
            # Save single experiment result
            # Remove NEURON objects from result before saving (they cannot be pickled)
            result_for_saving = result.copy() if result else {}
            result_for_saving.pop('pre_cell', None)
            result_for_saving.pop('post_cell', None)
            result_for_saving['pre_imem_segments'] = _imem_segments_for_pickle(
                result_for_saving.get('pre_imem_segments'))
            result_for_saving['post_imem_segments'] = _imem_segments_for_pickle(
                result_for_saving.get('post_imem_segments'))
            
            single_result = {
                'repeat_idx': repeat_idx + 1,
                'connection_type': f"{pre_type}_to_{post_type}",
                'single_stim_data': single_stim_data,
                'paired_stim_data': paired_stim_data,
                'time_series': result_for_saving,  # Use cleaned result without NEURON objects
                'config': {
                    'pre_type': pre_type,
                    'post_type': post_type,
                    'simulation_state': SIMULATION_STATE
                }
            }
            
            # Save separated results
            save_separated_results(single_result, repeat_dir)

            if not S4_LIGHTWEIGHT_SWEEP:
                # Save separated visualizations
                plot_separated_results(single_result, repeat_dir)

            try:
                cache_payload = clean_neuron_objects(single_result)
                with open(repeat_cache_path, "wb") as f:
                    pickle.dump(cache_payload, f)
                with open(repeat_done_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "status": "completed",
                            "timestamp": datetime.now().isoformat(),
                            "connection_type": f"{pre_type}_to_{post_type}",
                            "repeat": repeat_idx + 1,
                        },
                        f,
                        ensure_ascii=False,
                        indent=2,
                    )
            except Exception as e:
                logging.warning(f"[RESUME] 写入repeat缓存/完成标记失败: {e}")

            # Revision: manifest of the repeat (code version, switches, seeds, the two cells as
            # built, conduction along the chain in every phase, current bookkeeping, PSP per phase).
            try:
                _rev_manifest.write(
                    os.path.join(repeat_dir, "rev_manifest.json"), _REPO_ROOT_FOR_REV,
                    **_rev_manifest_fields(result, pre_type, post_type, repeat_idx),
                )
            except Exception as _e_rev:
                logging.warning(f"[REV] rev_manifest.json not written: {_e_rev}")
            
            if not S4_LIGHTWEIGHT_SWEEP:
                # Create myelin dynamic analysis for each repeat experiment
                myelin_report_dir = os.path.join(repeat_dir, 'myelin_dynamics_analysis')
                create_comprehensive_myelin_report(myelin_manager, myelin_report_dir)
                logging.info(f"Myelin dynamic analysis saved to: {myelin_report_dir}")
            
            logging.info(f"{repeat_idx+1}th repeat experiment completed")
            return single_result
        
        return None
        
    finally:
        # Restore original config.save_dir
        config.save_dir = original_save_dir

def analyze_separated_stimulations(result):
    """Analyze separated stimulation data"""
    psp_results = result.get('psp_results', [])
    
    # Separate single and paired stimulations
    single_stim_results = [r for r in psp_results if r['stim_type'] == 'single']
    paired_complete_results = [r for r in psp_results if r['stim_type'] == 'paired_complete']
    
    # Analyze single stimulation
    single_stim_data = analyze_single_stim_data(single_stim_results)
    
    # Analyze paired stimulation
    paired_stim_data = analyze_paired_stim_data_complete(paired_complete_results)
    
    return single_stim_data, paired_stim_data

def analyze_single_stim_data(single_results):
    """Analyze single stimulation data"""
    phase_metrics = {}
    
    for result in single_results:
        phase = result['stim_phase']
        metrics = result['psp_metrics']
        
        phase_metrics[phase] = {
            'amplitude': metrics.get('amplitude', 0),
            'rise_time': metrics.get('rise_time', 0),
            'decay_time': metrics.get('decay_time', 0),
            'half_width': metrics.get('half_width', 0),
            'time_to_peak': metrics.get('time_to_peak', 0),
            'peak_time': metrics.get('peak_time', 0),
            'baseline': metrics.get('baseline', 0),
            'auc': metrics.get('auc', 0),  # New: AUC for single stimulation
            'energy': metrics.get('energy', 0),  # New: energy for single stimulation
            'myelin_index': result['myelin_index'],
            'thickness': result['thickness'],
            'num_layers': result['num_layers'],
            'g_ratio': result['g_ratio']
        }
    
    return phase_metrics

def calculate_psp_auc(t, v, baseline, stim_time, window_duration=50):
    """Calculate PSP's area under the curve (AUC)
    
    Args:
        t: time array
        v: voltage array  
        baseline: baseline voltage
        stim_time: stimulation time
        window_duration: analysis window duration (ms)
    
    Returns:
        float: PSP's area under the curve
    """
    try:
        # Validate input data validity
        if len(t) == 0 or len(v) == 0 or len(t) != len(v):
            logging.warning(f"calculate_psp_auc: invalid input data length t={len(t)}, v={len(v)}")
            return 0.0
            
        # Check for NaN or inf values in data
        if np.any(~np.isfinite(t)) or np.any(~np.isfinite(v)):
            logging.warning("calculate_psp_auc: input data contains NaN or infinity values")
            return 0.0
            
        # Find analysis window
        start_idx = np.where(t >= stim_time)[0]
        if len(start_idx) == 0:
            return 0.0
        start_idx = start_idx[0]
        
        end_time = stim_time + window_duration
        end_idx = np.where(t <= end_time)[0]
        if len(end_idx) == 0:
            return 0.0
        end_idx = end_idx[-1]
        
        # Ensure index range is valid
        if start_idx >= end_idx:
            return 0.0
            
        # Extract data within window
        t_window = t[start_idx:end_idx+1]
        v_window = v[start_idx:end_idx+1] - baseline  # Subtract baseline
        
        # Re-check window data validity
        if len(t_window) <= 1 or np.any(~np.isfinite(t_window)) or np.any(~np.isfinite(v_window)):
            return 0.0
            
        # Check if time window is monotonically increasing
        if not np.all(np.diff(t_window) > 0):
            logging.warning("calculate_psp_auc: time window is not monotonically increasing")
            return 0.0
        
        # Calculate area under the curve (using trapezoidal integration)
        with np.errstate(divide='ignore', invalid='ignore'):
            auc = np.trapezoid(np.abs(v_window), t_window)
            if not np.isfinite(auc):
                return 0.0
            return float(auc)
            
    except Exception as e:
        logging.warning(f"calculate_psp_auc failed: {e}")
        return 0.0

def calculate_psp_energy(t, v, baseline, stim_time, window_duration=50):
    """Calculate PSP's energy (integral of voltage squared)
    
    Args:
        t: time array
        v: voltage array
        baseline: baseline voltage
        stim_time: stimulation time
        window_duration: analysis window duration (ms)
    
    Returns:
        float: PSP's energy
    """
    try:
        # Validate input data validity
        if len(t) == 0 or len(v) == 0 or len(t) != len(v):
            logging.warning(f"calculate_psp_energy: invalid input data length t={len(t)}, v={len(v)}")
            return 0.0
            
        # Check for NaN or inf values in data
        if np.any(~np.isfinite(t)) or np.any(~np.isfinite(v)):
            logging.warning("calculate_psp_energy: input data contains NaN or infinity values")
            return 0.0
            
        # Find analysis window
        start_idx = np.where(t >= stim_time)[0]
        if len(start_idx) == 0:
            return 0.0
        start_idx = start_idx[0]
        
        end_time = stim_time + window_duration
        end_idx = np.where(t <= end_time)[0]
        if len(end_idx) == 0:
            return 0.0
        end_idx = end_idx[-1]
        
        # Ensure index range is valid
        if start_idx >= end_idx:
            return 0.0
            
        # Extract data within window
        t_window = t[start_idx:end_idx+1]
        v_window = v[start_idx:end_idx+1] - baseline  # Subtract baseline
        
        # Re-check window data validity
        if len(t_window) <= 1 or np.any(~np.isfinite(t_window)) or np.any(~np.isfinite(v_window)):
            return 0.0
            
        # Check if time window is monotonically increasing
        if not np.all(np.diff(t_window) > 0):
            logging.warning("calculate_psp_energy: time window is not monotonically increasing")
            return 0.0
        
        # Calculate energy (integral of voltage squared)
        with np.errstate(divide='ignore', invalid='ignore'):
            energy = np.trapezoid(v_window**2, t_window)
            if not np.isfinite(energy):
                return 0.0
            return float(energy)
            
    except Exception as e:
        logging.warning(f"calculate_psp_energy failed: {e}")
        return 0.0

def analyze_paired_stim_data(paired_1st_results, paired_2nd_results):
    """Analyze paired stimulation data - now treating as complete waveforms"""
    phase_metrics = {}
    
    # Since paired_1st_results and paired_2nd_results now contain the same complete metrics,
    # we only need to process one of them (they should be identical)
    for result_1st in paired_1st_results:
        phase = result_1st['stim_phase']
        
        # Get complete paired PSP metrics
        psp_metrics = result_1st['psp_metrics']
        
        logging.info(f"Debug - Complete paired PSP metrics keys: {list(psp_metrics.keys())}")
        
        # Extract complete paired response metrics
        max_amplitude = psp_metrics.get('max_amplitude', 0)
        total_auc = psp_metrics.get('total_auc', 0)
        total_energy = psp_metrics.get('total_energy', 0)
        summation = psp_metrics.get('summation', 0)
        duration = psp_metrics.get('duration', 0)
        stim1_time = psp_metrics.get('stim1_time', 0)
        stim2_time = psp_metrics.get('stim2_time', 20)
        inter_stimulus_interval = psp_metrics.get('inter_stimulus_interval', 20)
        
        phase_metrics[phase] = {
            'max_amplitude': max_amplitude,
            'total_auc': total_auc,
            'total_energy': total_energy,
            'summation': summation,  # Total response strength as one process
            'duration': duration,
            'stim1_time': stim1_time,
            'stim2_time': stim2_time,
            'inter_stimulus_interval': inter_stimulus_interval,
            'myelin_index': result_1st['myelin_index'],
            'thickness': result_1st['thickness'],
            'num_layers': result_1st['num_layers'],
            'g_ratio': result_1st['g_ratio']
        }
        
        # Add debugging log
        logging.info(f"Complete paired stimulation analysis - phase: {phase}")
        logging.info(f"  Max amplitude: {max_amplitude:.2f}mV")
        logging.info(f"  Total AUC: {total_auc:.2f}mV·ms")
        logging.info(f"  Total energy: {total_energy:.2f}mV²·ms")
        logging.info(f"  Response strength: {summation:.3f}mV")
        logging.info(f"  Duration: {duration:.1f}ms")
        logging.info(f"  Inter-stimulus interval: {inter_stimulus_interval:.1f}ms")
    
    return phase_metrics

def analyze_paired_stim_data_complete(paired_complete_results):
    """Analyze complete paired stimulation data"""
    phase_metrics = {}
    
    for result in paired_complete_results:
        phase = result['stim_phase']
        
        # Get complete paired PSP metrics
        psp_metrics = result['psp_metrics']
        
        logging.info(f"Debug - Complete paired PSP metrics keys: {list(psp_metrics.keys())}")
        
        # Extract complete paired response metrics
        max_amplitude = psp_metrics.get('max_amplitude', 0)
        total_auc = psp_metrics.get('total_auc', 0)
        total_energy = psp_metrics.get('total_energy', 0)
        summation = psp_metrics.get('summation', 0)
        duration = psp_metrics.get('duration', 0)
        stim1_time = psp_metrics.get('stim1_time', 0)
        stim2_time = psp_metrics.get('stim2_time', 20)
        inter_stimulus_interval = psp_metrics.get('inter_stimulus_interval', 20)
        
        phase_metrics[phase] = {
            'max_amplitude': max_amplitude,
            'total_auc': total_auc,
            'total_energy': total_energy,
            'summation': summation,  # Total response strength as one process
            'duration': duration,
            'stim1_time': stim1_time,
            'stim2_time': stim2_time,
            'inter_stimulus_interval': inter_stimulus_interval,
            'myelin_index': result['myelin_index'],
            'thickness': result['thickness'],
            'num_layers': result['num_layers'],
            'g_ratio': result['g_ratio']
        }
        
        # Add debugging log
        logging.info(f"Complete paired stimulation analysis - phase: {phase}")
        logging.info(f"  Max amplitude: {max_amplitude:.2f}mV")
        logging.info(f"  Total AUC: {total_auc:.2f}mV·ms")
        logging.info(f"  Total energy: {total_energy:.2f}mV²·ms")
        logging.info(f"  Response strength: {summation:.3f}mV")
        logging.info(f"  Duration: {duration:.1f}ms")
        logging.info(f"  Inter-stimulus interval: {inter_stimulus_interval:.1f}ms")
    
    return phase_metrics

def save_separated_results(result, save_dir):
    """Save single and paired stimulation results to Excel"""
    
    # Save single stimulation results
    single_stim_data = result['single_stim_data']
    if single_stim_data:
        single_df_data = []
        for phase, metrics in single_stim_data.items():
            row = {'phase': phase}
            row.update(metrics)
            single_df_data.append(row)
        
        single_df = pd.DataFrame(single_df_data)
        single_excel_path = os.path.join(save_dir, 'single_stim_results.xlsx')
        single_df.to_excel(single_excel_path, index=False)
        logging.info(f"Single stimulation results saved to: {single_excel_path}")
    
    # Save paired stimulation results
    paired_stim_data = result['paired_stim_data']
    if paired_stim_data:
        paired_df_data = []
        for phase, metrics in paired_stim_data.items():
            row = {'phase': phase}
            row.update(metrics)
            paired_df_data.append(row)
        
        paired_df = pd.DataFrame(paired_df_data)
        paired_excel_path = os.path.join(save_dir, 'paired_stim_results.xlsx')
        paired_df.to_excel(paired_excel_path, index=False)
        logging.info(f"Paired stimulation results saved to: {paired_excel_path}")

def plot_separated_results(result, save_dir):
    """Save single and paired stimulation visualization results"""
    
    connection_type = result['connection_type']
    repeat_idx = result['repeat_idx']
    
    # Plot single stimulation metrics
    plot_single_stim_metrics(result['single_stim_data'], connection_type, repeat_idx, save_dir)
    
    # Plot paired stimulation metrics
    plot_paired_stim_metrics(result['paired_stim_data'], connection_type, repeat_idx, save_dir)

def plot_single_stim_metrics(single_data, connection_type, repeat_idx, save_dir):
    """Plot single stimulation metrics, each metric saved separately"""
    
    if not single_data:
        return
    
    phases = list(single_data.keys())
    
    # Define metrics to plot
    metrics_to_plot = ['amplitude', 'rise_time', 'decay_time', 'half_width']
    
    for metric in metrics_to_plot:
        plt.figure(figsize=(8, 6))
        
        values = [single_data[phase].get(metric, 0) for phase in phases]
        
        plt.plot(phases, values, 'o-', linewidth=2, markersize=8, alpha=0.8)
        plt.title(f'{connection_type} - Single Stimulation {metric.replace("_", " ").title()}\nRepeat {repeat_idx}', 
                 fontsize=14, fontweight='bold')
        plt.xlabel('Myelin Phase', fontsize=12)
        plt.ylabel(f'{metric.replace("_", " ").title()}', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save file
        filename = f'single_stim_{metric}.png'
        save_path = os.path.join(save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logging.info(f"Single stimulation {metric} plot saved to: {save_path}")

def plot_paired_stim_metrics(paired_data, connection_type, repeat_idx, save_dir):
    """Plot paired stimulation metrics, including AUC and energy"""
    
    if not paired_data:
        logging.warning("Paired stimulation data is empty, skipping plot")
        return
    
    phases = list(paired_data.keys())
    logging.info(f"Plotting paired stimulation metrics, phases: {phases}")
    
    # Print debugging information
    for phase in phases:
        data = paired_data[phase]
        logging.info(f"Phase {phase}: total_auc={data.get('total_auc', 'N/A')}, total_energy={data.get('total_energy', 'N/A')}")
    
    # Plot max amplitude
    plt.figure(figsize=(8, 6))
    max_amplitude_values = [paired_data[phase].get('max_amplitude', 0) for phase in phases]
    logging.info(f"Plotting max amplitude values: {max_amplitude_values}")
    
    plt.plot(phases, max_amplitude_values, 'o-', linewidth=2, markersize=8, alpha=0.8, color='red')
    plt.title(f'{connection_type} - Paired PSP Maximum Amplitude\nRepeat {repeat_idx}', 
             fontsize=14, fontweight='bold')
    plt.xlabel('Myelin Phase', fontsize=12)
    plt.ylabel('Max Amplitude (mV)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    amp_save_path = os.path.join(save_dir, 'paired_stim_max_amplitude.png')
    plt.savefig(amp_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"Paired stimulation max amplitude plot saved to: {amp_save_path}")
    
    # Plot total AUC
    plt.figure(figsize=(8, 6))
    total_auc_values = [paired_data[phase].get('total_auc', 0) for phase in phases]
    logging.info(f"Plotting total AUC values: {total_auc_values}")
    
    plt.plot(phases, total_auc_values, 'o-', linewidth=2, markersize=8, alpha=0.8, color='blue')
    plt.title(f'{connection_type} - Complete Paired PSP Area Under Curve\nRepeat {repeat_idx}', 
             fontsize=14, fontweight='bold')
    plt.xlabel('Myelin Phase', fontsize=12)
    plt.ylabel('Total AUC (mV·ms)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    auc_save_path = os.path.join(save_dir, 'paired_stim_total_auc.png')
    plt.savefig(auc_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"Paired stimulation total AUC plot saved to: {auc_save_path}")
    
    # Plot total energy
    plt.figure(figsize=(8, 6))
    total_energy_values = [paired_data[phase].get('total_energy', 0) for phase in phases]
    logging.info(f"Plotting total energy values: {total_energy_values}")
    
    plt.plot(phases, total_energy_values, 'o-', linewidth=2, markersize=8, alpha=0.8, color='green')
    plt.title(f'{connection_type} - Complete Paired PSP Energy\nRepeat {repeat_idx}', 
             fontsize=14, fontweight='bold')
    plt.xlabel('Myelin Phase', fontsize=12) 
    plt.ylabel('Total Energy (mV²·ms)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    energy_save_path = os.path.join(save_dir, 'paired_stim_total_energy.png')
    plt.savefig(energy_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"Paired stimulation total energy plot saved to: {energy_save_path}")
    
    # Plot summation (complete paired PSP response strength)
    plt.figure(figsize=(8, 6))
    summation_values = [paired_data[phase].get('summation', 0) for phase in phases]
    logging.info(f"Plotting summation values: {summation_values}")
    plt.plot(phases, summation_values, 'o-', linewidth=2, markersize=8, alpha=0.8, color='orange')
    plt.title(f'{connection_type} - Paired PSP Response Strength\nRepeat {repeat_idx}', 
             fontsize=14, fontweight='bold')
    plt.xlabel('Myelin Phase', fontsize=12) 
    plt.ylabel('Response Strength (mV)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    summation_save_path = os.path.join(save_dir, 'paired_stim_summation.png')
    plt.savefig(summation_save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logging.info(f"Paired stimulation response strength plot saved to: {summation_save_path}")

def analyze_repeated_experiments(all_repeat_results, connection_type, save_dir):
    """Analyze repeated experiment results and generate summary statistics"""
    
    summary_dir = os.path.join(save_dir, 'summary')
    os.makedirs(summary_dir, exist_ok=True)
    
    logging.info(f"Analyzing {connection_type} repeated experiment results...")
    
    # Summarize single stimulation data
    summarize_single_stim_results(all_repeat_results, connection_type, summary_dir)
    
    # Summarize paired stimulation data
    summarize_paired_stim_results(all_repeat_results, connection_type, summary_dir)
    
    # Generate PSP phase comparison plots for each repeat
    generate_psp_phase_comparisons(all_repeat_results, connection_type, save_dir)
    
    # Summarize transmission success rate
    summarize_transmission_success_rate(all_repeat_results, connection_type, summary_dir)


def generate_psp_phase_comparisons(all_repeat_results, connection_type, save_dir):
    """Generate PSP phase comparison plots for each repeat experiment
    
    Args:
        all_repeat_results: List of all repeat experiment results
        connection_type: Type of synaptic connection
        save_dir: Directory to save the plots
    """
    logging.info(f"Generating PSP phase comparison plots for {connection_type}...")
    
    try:
        for result in all_repeat_results:
            repeat_idx = result['repeat_idx']
            time_series = result.get('time_series', {})
            
            if not time_series or 'psp_results' not in time_series:
                logging.warning(f"No time series data found for repeat {repeat_idx}")
                continue
                
            # Extract PSP results by phase and type
            psp_results = time_series['psp_results']
            
            # Organize results by phase and stimulation type
            all_single_results = {}
            all_paired_results = {}
            
            for psp_data in psp_results:
                phase = psp_data.get('stim_phase', 'unknown')
                stim_type = psp_data.get('stim_type', 'unknown')
                
                # Extract time series data with stimulation info
                if 'time' in psp_data and 'v_post' in psp_data:
                    time_data = {
                        'time': psp_data['time'],
                        'v_post': psp_data['v_post'],
                        'stim_info': time_series.get('stim_info', []),  # Include stim_info
                        'stim_time': psp_data.get('stim_time', None),
                        'stim2_time': psp_data.get('stim2_time', None)
                    }
                    
                    if stim_type == 'single':
                        all_single_results[phase] = time_data
                    elif stim_type == 'paired_complete':
                        # For complete paired stimulation, store the complete time series
                        all_paired_results[phase] = time_data
            
            # Generate comparison plots if we have enough data
            repeat_dir = os.path.join(save_dir, f"repeat_{repeat_idx}")
            
            # Single PSP phase comparison
            if len(all_single_results) >= 2:  # Need at least 2 phases to compare
                plot_single_psp_phase_comparison(
                    all_single_results, connection_type, repeat_idx, repeat_dir
                )
                logging.info(f"Single PSP phase comparison generated for repeat {repeat_idx}")
            
            # Paired PSP phase comparison (as complete waveform)
            if len(all_paired_results) >= 2:
                plot_paired_psp_phase_comparison(
                    all_paired_results, connection_type, repeat_idx, repeat_dir
                )
                logging.info(f"Paired PSP phase comparison generated for repeat {repeat_idx}")
        
        logging.info(f"PSP phase comparison plots generation completed for {connection_type}")
        
    except Exception as e:
        logging.error(f"Error generating PSP phase comparison plots: {e}")


def summarize_transmission_success_rate(all_repeat_results, connection_type, summary_dir):
    """Summarize axonal transmission success rate across repeats."""
    try:
        rows = []
        for result in all_repeat_results:
            ts = result.get('time_series', {}) if isinstance(result, dict) else {}
            ap = ts.get('ap_propagation', {}) if isinstance(ts, dict) else {}
            ap_detected = bool(ap.get('ap_detected', False)) if isinstance(ap, dict) else False
            cv = ap.get('cv_for_s3_table_m_per_s', ap.get('conduction_velocity_m_per_s', ap.get('conduction_velocity', 0.0))) if isinstance(ap, dict) else 0.0
            try:
                cv_val = float(cv) if cv is not None else 0.0
            except Exception:
                cv_val = 0.0
            cv_um = ap.get('conduction_velocity_um_per_ms') if isinstance(ap, dict) else None
            try:
                cv_um_val = float(cv_um) if cv_um is not None else (cv_val * 1000.0 if cv_val > 0 else 0.0)
            except Exception:
                cv_um_val = 0.0
            success = bool(ap_detected and cv_val > 0.0)
            rows.append({
                'connection_type': connection_type,
                'repeat': result.get('repeat_idx'),
                'ap_detected': ap_detected,
                'conduction_velocity_m_per_s': cv_val,
                'conduction_velocity_um_per_ms': cv_um_val,
                'cv_method': ap.get('cv_method', '') if isinstance(ap, dict) else '',
                'transmission_success': success,
            })

        if not rows:
            return

        df = pd.DataFrame(rows)
        raw_csv = os.path.join(summary_dir, 'transmission_success_by_repeat.csv')
        df.to_csv(raw_csv, index=False, encoding='utf-8-sig')

        overall = pd.DataFrame([{
            'connection_type': connection_type,
            'n_repeats': int(len(df)),
            'n_success': int(df['transmission_success'].sum()),
            'transmission_success_rate': float(df['transmission_success'].mean()),
            'mean_cv_success_only_m_per_s': float(
                df.loc[df['transmission_success'], 'conduction_velocity_m_per_s'].mean()
            ) if np.any(df['transmission_success']) else np.nan,
            'mean_cv_success_only_um_per_ms': float(
                df.loc[df['transmission_success'], 'conduction_velocity_um_per_ms'].mean()
            ) if np.any(df['transmission_success']) else np.nan,
        }])
        overall_csv = os.path.join(summary_dir, 'transmission_success_summary.csv')
        overall.to_csv(overall_csv, index=False, encoding='utf-8-sig')
        logging.info(f"Transmission success summary saved: {raw_csv}, {overall_csv}")
    except Exception as e:
        logging.warning(f"summarize_transmission_success_rate failed: {e}")


def summarize_single_stim_results(all_repeat_results, connection_type, summary_dir):
    """Summarize single stimulation results"""
    
    # Collect all repeated single stimulation data
    all_single_data = []
    
    for result in all_repeat_results:
        single_data = result['single_stim_data']
        for phase, metrics in single_data.items():
            row = {
                'repeat': result['repeat_idx'],
                'phase': phase,
                **metrics
            }
            all_single_data.append(row)
    
    if all_single_data:
        # Convert to DataFrame
        single_df = pd.DataFrame(all_single_data)
        
        # Calculate summary statistics
        metrics_columns = ['amplitude', 'rise_time', 'decay_time', 'half_width']
        summary_stats = []
        
        for phase in single_df['phase'].unique():
            phase_data = single_df[single_df['phase'] == phase]
            for metric in metrics_columns:
                if metric in phase_data.columns:
                    values = phase_data[metric].values
                    summary_stats.append({
                        'phase': phase,
                        'metric': metric,
                        'mean': np.mean(values),
                        'std': np.std(values),
                        'median': np.median(values),
                        'min': np.min(values),
                        'max': np.max(values),
                        'n': len(values)
                    })
        
        # Save detailed data and summary statistics
        single_excel_path = os.path.join(summary_dir, 'single_stim_summary.xlsx')
        with pd.ExcelWriter(single_excel_path) as writer:
            single_df.to_excel(writer, sheet_name='Raw Data', index=False)
            pd.DataFrame(summary_stats).to_excel(writer, sheet_name='Summary Statistics', index=False)
        
        logging.info(f"Single stimulation summary results saved to: {single_excel_path}")
        
        # Generate summary visualization
        plot_single_stim_summary(single_df, connection_type, summary_dir)

def summarize_paired_stim_results(all_repeat_results, connection_type, summary_dir):
    """Summarize paired stimulation results"""
    
    # Collect all repeated paired stimulation data
    all_paired_data = []
    
    for result in all_repeat_results:
        paired_data = result['paired_stim_data']
        for phase, metrics in paired_data.items():
            row = {
                'repeat': result['repeat_idx'],
                'phase': phase,
                **metrics
            }
            all_paired_data.append(row)
    
    if all_paired_data:
        # Convert to DataFrame
        paired_df = pd.DataFrame(all_paired_data)
        
        # Calculate summary statistics
        metrics_columns = ['max_amplitude', 'total_auc', 'total_energy', 'summation']
        summary_stats = []
        
        for phase in paired_df['phase'].unique():
            phase_data = paired_df[paired_df['phase'] == phase]
            for metric in metrics_columns:
                if metric in phase_data.columns:
                    values = phase_data[metric].values
                    summary_stats.append({
                        'phase': phase,
                        'metric': metric,
                        'mean': np.mean(values),
                        'std': np.std(values),
                        'median': np.median(values),
                        'min': np.min(values),
                        'max': np.max(values),
                        'n': len(values)
                    })
        
        # Save detailed data and summary statistics
        paired_excel_path = os.path.join(summary_dir, 'paired_stim_summary.xlsx')
        with pd.ExcelWriter(paired_excel_path) as writer:
            paired_df.to_excel(writer, sheet_name='Raw Data', index=False)
            pd.DataFrame(summary_stats).to_excel(writer, sheet_name='Summary Statistics', index=False)
        
        logging.info(f"Paired stimulation summary results saved to: {paired_excel_path}")
        
        # Generate summary visualization
        plot_paired_stim_summary(paired_df, connection_type, summary_dir)

def plot_single_stim_summary(single_df, connection_type, summary_dir):
    """Plot single stimulation summary statistics"""
    
    metrics_to_plot = ['amplitude', 'rise_time', 'decay_time', 'half_width']
    
    for metric in metrics_to_plot:
        if metric in single_df.columns:
            plt.figure(figsize=(10, 6))
            
            # Prepare boxplot data in correct physiological order
            expected_phases = ['initial', 'degradation', 'minimum', 'recovery', 'final']
            phase_labels = ['Initial', 'Degradation', 'Minimum', 'Recovery', 'Final']
            
            # Ensure data is collected in correct order
            data_for_boxplot = []
            labels_for_boxplot = []
            
            for i, phase in enumerate(expected_phases):
                phase_data = single_df[single_df['phase'] == phase][metric].values
                if len(phase_data) > 0:  # Only include phases with data
                    data_for_boxplot.append(phase_data)
                    labels_for_boxplot.append(phase_labels[i])
            
            if data_for_boxplot:  # Ensure there is data to plot
                # Plot boxplot
                bp = plt.boxplot(data_for_boxplot, tick_labels=labels_for_boxplot, patch_artist=True)
                
                # Color boxplot by phase order
                colors = ['lightblue', 'orange', 'red', 'lightgreen', 'purple']
                for i, patch in enumerate(bp['boxes']):
                    if i < len(colors):
                        patch.set_facecolor(colors[i])
                        patch.set_alpha(0.7)
                
                plt.title(f'{connection_type} - Single Stimulation {metric.replace("_", " ").title()}\nSummary (n={GLOBAL_NUM_REPEATS})', 
                         fontsize=14, fontweight='bold')
                plt.xlabel('Myelin Phase', fontsize=12)
                plt.ylabel(f'{metric.replace("_", " ").title()}', fontsize=12)
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                
                # Save file
                filename = f'single_stim_{metric}_summary.png'
                save_path = os.path.join(summary_dir, filename)
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                plt.close()
                
                logging.info(f"Single stimulation {metric} summary plot saved to: {save_path}")
            else:
                logging.warning(f"Single stimulation {metric} has no data, skipping plot")

def plot_paired_stim_summary(paired_df, connection_type, summary_dir):
    """Plot paired stimulation summary statistics"""
    
    metrics_to_plot = ['max_amplitude', 'total_auc', 'total_energy', 'summation']
    
    for metric in metrics_to_plot:
        if metric in paired_df.columns:
            plt.figure(figsize=(10, 6))
            
            # Prepare boxplot data in correct physiological order
            expected_phases = ['initial', 'degradation', 'minimum', 'recovery', 'final']
            phase_labels = ['Initial', 'Degradation', 'Minimum', 'Recovery', 'Final']
            
            # Ensure data is collected in correct order
            data_for_boxplot = []
            labels_for_boxplot = []
            
            for i, phase in enumerate(expected_phases):
                phase_data = paired_df[paired_df['phase'] == phase][metric].values
                if len(phase_data) > 0:  # Only include phases with data
                    data_for_boxplot.append(phase_data)
                    labels_for_boxplot.append(phase_labels[i])
            
            if data_for_boxplot:  # Ensure there is data to plot
                # Plot boxplot
                bp = plt.boxplot(data_for_boxplot, tick_labels=labels_for_boxplot, patch_artist=True)
                
                # Color boxplot by phase order
                colors = ['lightblue', 'orange', 'red', 'lightgreen', 'purple']
                for i, patch in enumerate(bp['boxes']):
                    if i < len(colors):
                        patch.set_facecolor(colors[i])
                    else:
                        patch.set_facecolor('lightgreen')
                    patch.set_alpha(0.7)
                
                plt.title(f'{connection_type} - {metric.upper()}\nSummary (n={GLOBAL_NUM_REPEATS})', 
                         fontsize=14, fontweight='bold')
                plt.xlabel('Myelin Phase', fontsize=12)
                plt.ylabel(metric.upper(), fontsize=12)
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                
                # Save file
                filename = f'paired_stim_{metric}_summary.png'
                save_path = os.path.join(summary_dir, filename)
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                plt.close()
                
                logging.info(f"Paired stimulation {metric} summary plot saved to: {save_path}")
            else:
                logging.warning(f"Paired stimulation {metric} has no data, skipping plot")
    
def main(num_repeat=GLOBAL_NUM_REPEATS, simulation_state='csds'):
    """Main function - execute Section_4 repeated experiment (separate analysis of single and paired stimulation)"""
    
    global SIMULATION_STATE
    SIMULATION_STATE = simulation_state
    
    logging.info(f"Starting Section_4 repeated experiment... state: {simulation_state}, number of repeats: {num_repeat}")
    
    # Set base directory - save results inside Section_4 folder.
    _script_dir = _ROOT_S4
    _resume_dir_env = os.environ.get('S4_RESUME_RESULTS_DIR', '').strip()
    if _resume_dir_env:
        base_dir = _resume_dir_env if os.path.isabs(_resume_dir_env) else os.path.join(_script_dir, _resume_dir_env)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_dir = os.path.join(_script_dir, "results",
                                f"Section_4_repeated_simulation_{simulation_state}_{timestamp}")
    os.makedirs(base_dir, exist_ok=True)
    
    config = SimConfig(save_dir=base_dir)
    save_initial_parameter_snapshot(base_dir, config=config)
    
    myelin_manager = MyelinDynamics(state=simulation_state)
    
    all_connection_types = [
        ('pyramidal', 'pyramidal'),    # c10261 -> c11471
        ('pyramidal', 'interneuron'),  # c10261 -> BC2
        ('interneuron', 'pyramidal'),  # BC2 -> c11471  
        ('interneuron', 'interneuron') # BC2 -> BC3
    ]
    
    connection_map = {
        'P-P': ('pyramidal', 'pyramidal'),
        'P-I': ('pyramidal', 'interneuron'),
        'I-P': ('interneuron', 'pyramidal'),
        'I-I': ('interneuron', 'interneuron')
    }
    
    if DEBUG_CONNECTION == 'ALL':
        connection_types = all_connection_types
        logging.info("运行模式: 全部连接类型 (P-P, P-I, I-P, I-I)")
    elif isinstance(DEBUG_CONNECTION, list):
        connection_types = []
        for conn_abbrev in DEBUG_CONNECTION:
            if conn_abbrev in connection_map:
                connection_types.append(connection_map[conn_abbrev])
                logging.info(f"添加连接类型: {conn_abbrev} -> {connection_map[conn_abbrev]}")
            else:
                logging.warning(f"未知连接类型缩写: {conn_abbrev}")
        logging.info(f"运行模式: 指定连接类型 {DEBUG_CONNECTION}")
    elif DEBUG_CONNECTION in connection_map:
        connection_types = [connection_map[DEBUG_CONNECTION]]
        logging.info(f"运行模式: 单一连接类型 {DEBUG_CONNECTION} -> {connection_map[DEBUG_CONNECTION]}")
    else:
        logging.warning(f"未知连接类型: {DEBUG_CONNECTION}, 使用默认全部连接类型")
        connection_types = all_connection_types
    
    logging.info(f"将要运行的连接类型:")
    for pre_type, post_type in connection_types:
        conn_abbrev = None
        for abbrev, (p, q) in connection_map.items():
            if (p, q) == (pre_type, post_type):
                conn_abbrev = abbrev
                break
        if conn_abbrev:
            logging.info(f"  {conn_abbrev}: {pre_type} -> {post_type}")
        else:
            logging.info(f"  {pre_type} -> {post_type}")
    
    # Execute repeated experiment for each connection type
    all_connection_results = {}
    
    for pre_type, post_type in connection_types:
        connection_type = f"{pre_type}_to_{post_type}"
        logging.info(f"\nStarting repeated experiment: {connection_type}")
        
        # Create connection type result directory
        connection_dir = os.path.join(base_dir, connection_type)
        os.makedirs(connection_dir, exist_ok=True)
        
        # Execute multiple repeated experiments
        repeat_results = []
        repeat_indices = range(num_repeat) if SECTION_ONLY_REPEAT_INDICES is None else [
            i for i in SECTION_ONLY_REPEAT_INDICES if i < num_repeat
        ]
        for repeat_idx in repeat_indices:
            globals()['_ECS_REPEAT_INDEX'] = repeat_idx
            logging.info(
                f"\nStarting repeated experiment: {connection_type} "
                f"(repeat {repeat_idx + 1}/{num_repeat}, ECS Simulation_{repeat_idx + 1}_*_New)"
            )
            single_result = run_single_simulation(
                pre_type, post_type, repeat_idx, 
                config, myelin_manager, connection_dir
            )
            
            if single_result:
                repeat_results.append(single_result)
        
        # Save repeated experiment results
        all_connection_results[connection_type] = repeat_results
        
        if repeat_results:
            analyze_repeated_experiments(repeat_results, connection_type, connection_dir)
            logging.info(f"Repeated experiment for {connection_type} completed")
    
    final_results_path = os.path.join(base_dir, 'complete_repeated_results.pkl')

    cleaned_results = clean_neuron_objects(all_connection_results)

    def _json_safe_default(obj):
        try:
            return str(obj)
        except Exception:
            return None

    json_path = os.path.join(base_dir, 'complete_repeated_results.json')
    try:
        import json
        with open(json_path, 'w') as f:
            json.dump(cleaned_results, f, default=_json_safe_default, indent=2)
        logging.info(f"Complete repeated results saved as JSON: {json_path}")
    except Exception as json_error:
        logging.error(f"Failed to save JSON file: {json_error}")
        logging.error(f"Traceback: {traceback.format_exc()}")

    def _save_pickle(payload):
        with open(final_results_path, 'wb') as f:
            pickle.dump(payload, f)

    _base_payload = {
        'repeated_results': cleaned_results,
        'num_repeats': num_repeat,
        'config': config,
        'simulation_state': simulation_state,
    }
    try:
        _save_pickle({**_base_payload, 'myelin_manager': myelin_manager})
        logging.info(f"Complete repeated results saved to: {final_results_path}")
    except Exception as e:
        logging.warning(f"Pickle with myelin_manager failed ({e}); retrying without it")
        try:
            _save_pickle(_base_payload)
            logging.info(f"Complete repeated results saved (without myelin_manager) to: {final_results_path}")
        except Exception as e2:
            logging.error(f"Failed to save pickle file: {e2}")
            logging.error(f"Traceback: {traceback.format_exc()}")
    
    logging.info(f"\nSection_4 repeated experiment completed!")
    logging.info(f"State: {simulation_state}")
    logging.info(f"Number of repeats: {num_repeat}")
    logging.info(f"Results saved to: {base_dir}")
    logging.info(f"File structure:")
    logging.info(f"  ├── pyramidal_to_pyramidal/")
    logging.info(f"  │   ├── repeat_1/ (single stimulation + paired stimulation results)")
    logging.info(f"  │   │   └── myelin_dynamics_analysis/ (each repeat)")
    logging.info(f"  │   ├── repeat_2/ ... repeat_{num_repeat}/") 
    logging.info(f"  │   └── summary/ (summary statistics and visualization)")
    logging.info(f"  ├── pyramidal_to_interneuron/ (same as above)")
    logging.info(f"  ├── interneuron_to_pyramidal/ (same as above)")
    logging.info(f"  └── interneuron_to_interneuron/ (same as above)")
    
    return all_connection_results

if __name__ == "__main__":
    SIMULATION_STATE = 'csds'  
    
    print(f"Starting Section_4 repeated experiment, state: {SIMULATION_STATE}")
    print(f"Number of repeats: {GLOBAL_NUM_REPEATS}")
    print("Supported states: 'csds' (chronic social defeat stress) or 'normal' (normal state)")
    print("Connection types: pyramidal-pyramidal, pyramidal-interneuron, interneuron-pyramidal, interneuron-interneuron")
    print("Analysis method: separate analysis of single and paired stimulation")
    print("Myelin model: Quandt & Davis mathematical model")
    
    results = main(num_repeat=GLOBAL_NUM_REPEATS, simulation_state=SIMULATION_STATE)
