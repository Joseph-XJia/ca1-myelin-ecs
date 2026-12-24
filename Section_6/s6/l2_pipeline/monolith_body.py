# -*- coding: utf-8 -*-
import itertools
import os
import traceback
import logging
import matplotlib.font_manager as fm
import seaborn as sns
import random
import scipy
import pandas as pd
import sys
import LFPy
from lfpykit import CellGeometry as _LFPKitCellGeometry, RecExtElectrode as _LFPKitRecExtElectrode
import numpy as np
import json
import time
import copy
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import scipy.io
from scipy.signal import filtfilt, butter, find_peaks, welch, convolve
from scipy.ndimage import gaussian_filter
from neuron import h
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.io import savemat
from matplotlib import rcParams
from matplotlib.transforms import Affine2D
from datetime import datetime
import builtins as _builtins

_ORIGINAL_PRINT = _builtins.print


def _safe_print(*args, **kwargs):
    try:
        _ORIGINAL_PRINT(*args, **kwargs)
    except OSError:
        pass


print = _safe_print
_builtins.print = _safe_print

# Section_6 package root (stable after move to s6/l2_pipeline/monolith_body.py)
_HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.basename(_HERE) == "l2_pipeline":
    _ROOT_S6 = os.path.dirname(os.path.dirname(_HERE))  # .../Section_6
else:
    _ROOT_S6 = _HERE
_SECTION6_DIR = _ROOT_S6
_REPO_ROOT = os.path.dirname(_ROOT_S6)
_SECTION1_DIR_FOR_ECS = os.path.join(_REPO_ROOT, 'Section_1')


def _section6_morph_path(cell_subdir: str, filename: str) -> str:
    return os.path.join(_SECTION6_DIR, 'neuron_morphologies', cell_subdir, filename)
if _SECTION1_DIR_FOR_ECS not in sys.path:
    sys.path.insert(0, _SECTION1_DIR_FOR_ECS)

# ---- revision: shared corrected building blocks (see revcore/flags.py) ----
_REPO_ROOT_FOR_REV = _REPO_ROOT
if _REPO_ROOT_FOR_REV not in sys.path:
    sys.path.insert(0, _REPO_ROOT_FOR_REV)
from revcore import flags as _rev_flags          # noqa: E402
from revcore import swc_import as _rev_swc       # noqa: E402
from revcore import axon_chain as _rev_chain     # noqa: E402
from revcore import registry as _rev_registry    # noqa: E402
from revcore import online_lfp as _rev_lfp       # noqa: E402
from revcore import manifest as _rev_manifest    # noqa: E402
from revcore import model_probe as _rev_model_probe  # noqa: E402
from revcore import ca1_channels as _rev_ca1     # noqa: E402
# Revision (NIMG_REV_ECS_DATA_DIR): the ECS volume data may come from another set of Section 1 geometries; the s1 package stays
# imported from Section_1 (sys.path above), only the data lookups below use this directory.
_SECTION1_DIR_FOR_ECS = _rev_flags.ecs_data_dir(_SECTION1_DIR_FOR_ECS)

_REV_STATE = {
    'network_seed': None,      # seed of np.random / random for the current repeat
    'schaffer_seed': None,     # seed of the Schaffer streams for the current repeat
    'lfp': None,               # OnlineLFP recorder of the current run
    'network_summary': None,   # counts written to the run manifest
    't_wall_start': None,
    'resumed_from_ms': None,
    'wrap_log': [],            # (time_ms, [wrap count of every axon]) at every parameter update
}

# stage 6 ('variation') is used directly in add_parameter_variation with the cell index;
# stage 7 ('update') restarts the streams at every 100-ms parameter update, so that the wrap
# counts drawn at update k do not depend on what was drawn before (needed for a resume).
_REV_SEED_STAGES = {'positions': 1, 'cell': 2, 'connections': 3, 'stimuli': 4, 'run': 5,
                    'variation': 6, 'update': 7}


def _rev_reseed(stage, index=0):
    """Restart the global numpy/python random streams for one stage of a repeat.

    Active only when a network seed was set for the repeat (main).  Every stage - soma
    positions and cell types, the build of cell ``index``, the connection draw, the stimuli,
    the run - starts from a seed derived from (network seed, stage, index), so the structure of
    the network does not depend on how many random numbers an earlier stage consumed (same
    rule as Section_5)."""
    seed = _REV_STATE.get('network_seed')
    if seed is None:
        return None
    import random as _py_random
    import numpy as _np
    ss = _np.random.SeedSequence([int(seed), int(_REV_SEED_STAGES[stage]), int(index)])
    s = int(ss.generate_state(1)[0])
    _np.random.seed(s)
    _py_random.seed(s)
    return s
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

MECH1_LAYER_NAME_MAP = {
    'SR': 'stratum_radiatum',
    'SP': 'pyramidal_layer',
    'SO': 'stratum_oriens',
    'SLM': 'stratum_lacunosum',
}

# =============================================================================
# =============================================================================
SECTION6_NUM_REPEATS = int(os.environ.get("SECTION6_NUM_REPEATS_OVERRIDE", "8"))
_section6_only_repeat_env = os.environ.get("SECTION6_ONLY_REPEAT_INDICES_OVERRIDE", "").strip()
if _section6_only_repeat_env:
    SECTION_ONLY_REPEAT_INDICES = [int(x) for x in _section6_only_repeat_env.split(",") if x.strip() != ""]
else:
    SECTION_ONLY_REPEAT_INDICES = None

SECTION6_TIMESTAMP_OUTPUT_SESSION = True

# Spike detection minimum ISI (ms) for AP/LFP comparisons
SECTION6_SPIKE_DETECTION_MIN_ISI_MS = 2.0
USE_BALL_STICK_MODEL = os.environ.get("SECTION6_USE_BALL_STICK_MODEL_OVERRIDE", "1") != "0"

USE_SPATIAL_HYBRID_MORPHOLOGY = os.environ.get("SECTION6_USE_SPATIAL_HYBRID_MORPHOLOGY_OVERRIDE", "1") != "0"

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


def save_initial_parameter_snapshot(save_dir, run_index=None):
    """Write static initial parameter snapshot into the current run folder."""
    try:
        os.makedirs(save_dir, exist_ok=True)
        tracked_keys = [
            "SIMULATION_STATE",
            "SECTION6_NUM_REPEATS",
            "SECTION6_TIMESTAMP_OUTPUT_SESSION",
            "SECTION6_DISABLE_ALL_VARIATION_AND_NOISE",
            "ENABLE_TASK_RESUME",
            "ENABLE_TIMESTEP_RESUME",
            "ENABLE_BIOLOGICAL_NOISE",
            "VARIATION_USE_FIXED_SEED",
            "ENABLE_SIGNAL_NOISE",
            "ENABLE_CVODE_FAST_IMEM_FOR_IMEM_RECORDING",
            "NON_SOMA_NA_SCALE_PYRAMIDAL",
            "NON_SOMA_NA_SCALE_INTERNEURON",
            "PYRAMIDAL_RATIO",
            "CURRENT_RUN_DIR",
        ]
        snapshot = {
            "section": "Section_6",
            "recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "run_index": run_index,
            "static_globals": {k: copy.deepcopy(globals().get(k)) for k in tracked_keys if k in globals()},
            "simulation_params": copy.deepcopy(globals().get("SIMULATION_PARAMS", {})),
            # Revision: tuple keys cannot be written by json (the snapshot of earlier runs failed here)
            "synaptic_weights": {
                ("->".join(str(x) for x in k) if isinstance(k, tuple) else str(k)): v
                for k, v in globals().get("SYNAPTIC_WEIGHTS", {}).items()
            },
        }

        txt_path = os.path.join(save_dir, "initial_parameters_snapshot.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(snapshot, ensure_ascii=False, indent=2, default=str))

        rows = []
        _flatten_snapshot_for_rows("", snapshot, rows)
        csv_path = os.path.join(save_dir, "initial_parameters_snapshot.csv")
        pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"Initial parameter snapshot saved: {txt_path}")
    except Exception as e:
        print(f"Warning: failed to save initial parameter snapshot: {e}")

# set the system encoding to avoid Windows encoding problems
def setup_encoding():
    """set the system encoding to avoid Windows encoding problems"""
    try:
        # ensure the standard output uses UTF-8 encoding
        import io
        if hasattr(sys.stdout, 'reconfigure'):
            sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        if hasattr(sys.stderr, 'reconfigure'):
            sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# define a safe print function
def safe_print(*args, **kwargs):
    """a safe print function, avoid encoding errors"""
    try:
        # try to use the original print function
        original_print = None
        
        # try to get the original print function from different positions
        try:
            if isinstance(__builtins__, dict):
                original_print = __builtins__.get('__original_print__')
            else:
                original_print = getattr(__builtins__, '__original_print__', None)
        except Exception:
            pass
        
        if original_print is None:
            try:
                import builtins
                original_print = getattr(builtins, '__original_print__', None)
            except Exception:
                pass
        
        # if the original print is not found, use the built-in print
        if original_print is None:
            import builtins
            original_print = builtins.print
        
        # try to print
        original_print(*args, **kwargs)
        
    except (UnicodeEncodeError, OSError):
        try:
            # if there is an encoding error, try to encode as ASCII
            safe_args = []
            for arg in args:
                if isinstance(arg, str):
                    safe_args.append(arg.encode('ascii', 'replace').decode('ascii'))
                else:
                    safe_args.append(str(arg))
            original_print(*safe_args, **kwargs)
        except Exception:
            # the last backup - write to file
            try:
                with open('debug_output.txt', 'a', encoding='utf-8') as f:
                    f.write(' '.join(str(arg) for arg in args) + '\n')
            except Exception:
                pass

# save the original print function and replace it
try:
    # compatible with different Python environments __builtins__
    if isinstance(__builtins__, dict):
        builtins_dict = __builtins__
    else:
        builtins_dict = __builtins__.__dict__
    
    if '__original_print__' not in builtins_dict:
        builtins_dict['__original_print__'] = print
        print = safe_print
except Exception:
    # if the modification of __builtins__ fails, use a simpler method
    import builtins
    if not hasattr(builtins, '__original_print__'):
        builtins.__original_print__ = print
        print = safe_print

# call the encoding setting
setup_encoding()

# additional Windows encoding repair
try:
    import locale
    locale.setlocale(locale.LC_ALL, 'en_US.UTF-8')
except Exception:
    try:
        locale.setlocale(locale.LC_ALL, 'C.UTF-8')
    except Exception:
        pass

# repair the Windows console encoding problem
try:
    import os
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    if hasattr(sys, 'stdout') and hasattr(sys.stdout, 'buffer'):
        import codecs
        sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
        sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')
except Exception:
    pass

# Set default to use English labels instead of Chinese
def setup_matplotlib_fonts():
    try:
        # Try to use common English fonts in the system
        font_list = ['Arial', 'DejaVu Sans', 'Bitstream Vera Sans', 'Tahoma', 'Times New Roman']
        for font in font_list:
            if any([f.name == font for f in fm.fontManager.ttflist]):
                rcParams['font.family'] = font
                print(f"Using font: {font}")
                break
        
        # Set global parameters
        rcParams['axes.unicode_minus'] = False  # Correctly display negative sign
        plt.rcParams['savefig.dpi'] = 300
        plt.rcParams['figure.dpi'] = 300
    except Exception as e:
        print(f"Warning: Font setup failed: {e}")

# Call the function to set the font
setup_matplotlib_fonts()

# Define global variables, set default values to Section_7 directory
CURRENT_RUN_DIR = "Section_6"
_ECS_REPEAT_INDEX = None

# Mapping: NEURON section object id -> CA1 layer label (SO/SP/SR/SLM).
# Needed because Section construction from SWC in this script may not populate 3D points
# (so h.n3d==0 and h.z3d inference fails).
SECTION_ECS_LAYER_OVERRIDE = {}
SECTION6_MECH1_BASE_EL = {}

# ======================== Resume / Checkpoint Control =========================
ENABLE_TASK_RESUME = True
ENABLE_TIMESTEP_RESUME = os.environ.get("SECTION6_ENABLE_TIMESTEP_RESUME_OVERRIDE", "1").strip() not in ("0", "false", "False")
# ==============================================================================

# ==============================================================================
SKIP_CLOUD_SPIKE_LFP_METRICS = os.environ.get("S6_SKIP_METRICS", "1").strip() not in ("0", "false", "False")
# ==============================================================================

# Nature style basic settings supplement
NATURE_STYLE = {
    'main_title': {'fontsize': 16, 'fontweight': 'bold'},
    'subtitle': {'fontsize': 14, 'fontweight': 'bold'},  
    'axis_label': {'fontsize': 12},
    'annotation': {'fontsize': 10},
    'legend': {'fontsize': 10, 'framealpha': 0.7, 'loc': 'best'},
    'tick_label': {'size': 10},
    'major_line': {'linewidth': 1.5},  
    'minor_line': {'linewidth': 1.0},
    'grid_line': {'linestyle': '--', 'alpha': 0.3},
    'axes_linewidth': 1,
}
# Set plotting style (Nature style)
plt.rcParams.update({
    # Font settings
    'font.family': 'Arial',
    'font.size': 10,
    'font.weight': 'bold',

    # Axis label settings
    'axes.titlesize': 14,
    'axes.titleweight': 'bold',
    'axes.labelsize': 12,
    'axes.labelweight': 'bold',
    'axes.linewidth': 1,

    # Tick settings
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'xtick.major.width': 1,
    'ytick.major.width': 1,
    'xtick.major.size': 4,
    'ytick.major.size': 4,

    # Legend settings
    'legend.fontsize': 10,
    'legend.frameon': True,
    'legend.edgecolor': 'black',
    'legend.framealpha': 0.8,

    # Figure settings
    'figure.figsize': (8, 6),
    'figure.dpi': 300,
    'figure.titlesize': 14,
    'figure.titleweight': 'bold',

    # Grid settings
    'grid.linewidth': 0.5,
    'grid.alpha': 0.3,

    # Save settings
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'svg.fonttype': 'none'  # Ensure text in SVG is editable
})

NATURE_COLORS = {
    'blue': '#FFA07A',  # pyramidal 255,160,122
    'orange': '#FFFFE0',  # interneuron 255,255,224
    'purple': '#8A7197',  # astrocyte 138,113,151
    'grey': '#B0C4DE',  # oligodendrocyte 176,196,222
    'red': '#E64B35',  # Emphasis/warning
    'green': '#4DBBD5'  # Supplementary data
}

# Set color scheme
colors = ['#FFA07A', '#FFFFE0', '#8A7197', '#B0C4DE']

# unified cell type color definition
UNIFIED_CELL_COLORS = {
    'pyramidal': '#FFA07A',  # Section 1 type 1
    'interneuron': '#FFFFE0',  # Section 1 type 2
    'astrocyte': '#8A7197',  # Section 1 type 3
    'oligodendrocyte': '#B0C4DE',  # Section 1 type 4
    'microglia': '#FF8C8C',  # Section 1 type 5
}

def save_figure_dual_format(save_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none'):
    """
    Save figure in SVG and PNG formats
    
    Args:
        save_path: base save path (without extension)
        dpi: resolution
        bbox_inches: bounding box settings
        facecolor: background color
        edgecolor: edge color
    
    Returns:
        tuple: (svg_path, png_path) saved file paths
    """
    import os
    
    # Remove existing extension (if any)
    base_path = os.path.splitext(save_path)[0]
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(base_path), exist_ok=True)
    
    # Save SVG format (vector image, suitable for papers and zoom)
    svg_path = f"{base_path}.svg"
    try:
        plt.savefig(svg_path, format='svg', dpi=dpi, bbox_inches=bbox_inches, 
                   facecolor=facecolor, edgecolor=edgecolor)
        print(f"✅ SVG saved: {os.path.basename(svg_path)}")
    except Exception as e:
        print(f"❌ SVG save failed: {e}")
    
    # Save PNG format (high-quality bitmap, good compatibility, suitable for web and general use)
    png_path = f"{base_path}.png"
    try:
        plt.savefig(png_path, format='png', dpi=dpi, bbox_inches=bbox_inches, 
                   facecolor=facecolor, edgecolor=edgecolor)
        print(f"✅ PNG saved: {os.path.basename(png_path)}")
    except Exception as e:
        print(f"❌ PNG save failed: {e}")
    
    return svg_path, png_path

def save_subplots_and_combined(fig, base_save_path, subplot_names=None, dpi=300):
    """
    Save combined figure and individual subplots
    
    Args:
        fig: matplotlib figure object
        base_save_path: base save path (without extension)
        subplot_names: subplot names list, if None then use default naming
        dpi: resolution
        
    Returns:
        list: list of all saved file paths
    """
    import os
    
    # Save combined figure
    print(f"Saving combined figure...")
    combined_svg, combined_png = save_figure_dual_format(f"{base_save_path}_combined", dpi=dpi)
    saved_files = [combined_svg, combined_png]
    
    # Get all subplot axes
    axes = fig.get_axes()
    
    if not axes:
        print("⚠️ No subplots found in figure")
        return saved_files
    
    # If no subplot names are provided, use default naming
    if subplot_names is None:
        subplot_names = [f"subplot_{i+1}" for i in range(len(axes))]
    
    # Save each subplot
    print(f"Saving {len(axes)} individual subplots...")
    
    for i, (ax, name) in enumerate(zip(axes, subplot_names)):
        try:
            # Create new figure only containing current subplot - precise detection for different plot types
            is_time_series = any(keyword in name.lower() for keyword in ['g_ratio', 'dynamics']) and \
                           not any(keyword in name.lower() for keyword in ['spatial', 'health_analysis', 'connectivity'])
            
            is_history_plot = any(keyword in name.lower() for keyword in ['cell_count', 'health_status', 'myelin_index']) and \
                            'oligodendrocyte' in name.lower()
            
            if is_time_series or is_history_plot:
                individual_fig = plt.figure(figsize=(12, 8), dpi=dpi)
            else:
                individual_fig = plt.figure(figsize=(10, 8), dpi=dpi)
            
            # Copy subplot content to new figure
            new_ax = individual_fig.add_subplot(111, projection=ax.name if hasattr(ax, 'name') else None)
            
            # Copy 3D projection settings
            if hasattr(ax, 'zaxis'):
                new_ax = individual_fig.add_subplot(111, projection='3d')
            
            # Copy all lines
            for line in ax.get_lines():
                new_ax.plot(line.get_xdata(), line.get_ydata(), 
                           color=line.get_color(), linewidth=line.get_linewidth(),
                           linestyle=line.get_linestyle(), alpha=line.get_alpha(),
                           label=line.get_label(), marker=line.get_marker(),
                           markersize=line.get_markersize())
            
            # Copy scatter plots and collections
            for collection in ax.collections:
                try:
                    if hasattr(ax, 'zaxis'):  # 3D scatter plot
                        # Try multiple methods to get 3D scatter plot data
                        if hasattr(collection, '_offsets3d') and collection._offsets3d is not None:
                            # Method 1: use _offsets3d
                            x_data, y_data, z_data = collection._offsets3d
                            if x_data is not None and y_data is not None and z_data is not None:
                                colors = collection.get_facecolors()
                                sizes = collection.get_sizes() if hasattr(collection, 'get_sizes') else 50
                                alpha = collection.get_alpha() if collection.get_alpha() is not None else 0.7
                                new_ax.scatter(x_data, y_data, z_data, c=colors, s=sizes, alpha=alpha)
                        elif hasattr(collection, '_verts3d') and collection._verts3d is not None:
                            # Method 2: use _verts3d (some 3D graphics)
                            x_data, y_data, z_data = collection._verts3d
                            if x_data is not None and y_data is not None and z_data is not None:
                                colors = collection.get_facecolors()
                                sizes = collection.get_sizes() if hasattr(collection, 'get_sizes') else 50
                                alpha = collection.get_alpha() if collection.get_alpha() is not None else 0.7
                                new_ax.scatter(x_data, y_data, z_data, c=colors, s=sizes, alpha=alpha)
                    else:  # 2D scatter plot
                        if hasattr(collection, '_offsets') and collection._offsets is not None and len(collection._offsets) > 0:
                            offsets = collection._offsets
                            colors = collection.get_facecolors()
                            sizes = collection.get_sizes() if hasattr(collection, 'get_sizes') else 50
                            alpha = collection.get_alpha() if collection.get_alpha() is not None else 0.7
                            edgecolors = collection.get_edgecolors()
                            linewidths = collection.get_linewidths()
                            new_ax.scatter(offsets[:, 0], offsets[:, 1], c=colors, s=sizes, 
                                         alpha=alpha, edgecolors=edgecolors, linewidths=linewidths)
                except Exception as e:
                    if "NoneType" not in str(e):
                        print(f"  ⚠️ Warning: Could not copy collection: {e}")
                    continue
            
            # Copy histograms and bar plots (patches)
            for patch in ax.patches:
                try:
                    # Copy rectangle patches (for histograms and bar plots)
                    if hasattr(patch, 'get_xy'):
                        xy = patch.get_xy()
                        width = patch.get_width()
                        height = patch.get_height()
                        facecolor = patch.get_facecolor()
                        alpha = patch.get_alpha()
                        edgecolor = patch.get_edgecolor()
                        linewidth = patch.get_linewidth()
                        linestyle = patch.get_linestyle()
                        
                        # Create new rectangle patch
                        new_patch = plt.Rectangle(xy, width, height, 
                                                facecolor=facecolor, alpha=alpha,
                                                edgecolor=edgecolor, linewidth=linewidth,
                                                linestyle=linestyle)
                        new_ax.add_patch(new_patch)
                    
                    # Copy other patch types (circles, polygons, etc.)
                    elif hasattr(patch, 'get_path'):
                        # For more complex patches, copy the path
                        path = patch.get_path()
                        facecolor = patch.get_facecolor()
                        alpha = patch.get_alpha()
                        edgecolor = patch.get_edgecolor()
                        linewidth = patch.get_linewidth()
                        
                        from matplotlib.patches import PathPatch
                        new_patch = PathPatch(path, facecolor=facecolor, alpha=alpha,
                                            edgecolor=edgecolor, linewidth=linewidth)
                        new_ax.add_patch(new_patch)
                        
                except Exception as e:
                    if "NoneType" not in str(e):
                        print(f"  ⚠️ Warning: Could not copy patch: {e}")
                    continue
            
            # Copy images (for heatmaps, imshow, etc.)
            for image in ax.get_images():
                try:
                    # Get image data and properties
                    data = image.get_array()
                    extent = image.get_extent()
                    cmap = image.get_cmap()
                    alpha = image.get_alpha()
                    vmin = image.get_clim()[0]
                    vmax = image.get_clim()[1]
                    origin = getattr(image, '_origin', 'upper')
                    interpolation = getattr(image, '_interpolation', 'none')
                    
                    # Plot image on new axes
                    new_image = new_ax.imshow(data, extent=extent, cmap=cmap, alpha=alpha,
                                            vmin=vmin, vmax=vmax, origin=origin,
                                            interpolation=interpolation)
                    
                    # Add colorbar if the original has one
                    # Check if there's a colorbar associated with this image
                    try:
                        # Find colorbars in the original figure
                        for child in fig.get_children():
                            if hasattr(child, 'mappable') and child.mappable == image:
                                # Found a colorbar for this image
                                cbar = individual_fig.colorbar(new_image, ax=new_ax, shrink=0.8)
                                if hasattr(child, 'get_label'):
                                    cbar.set_label(child.get_label())
                                break
                    except:
                        pass  # If colorbar copying fails, continue without it
                        
                except Exception as e:
                    if "NoneType" not in str(e):
                        print(f"  ⚠️ Warning: Could not copy image: {e}")
                    continue
            
            # Copy text annotations
            for text in ax.texts:
                try:
                    x, y = text.get_position()
                    text_str = text.get_text()
                    fontsize = text.get_fontsize()
                    color = text.get_color()
                    alpha = text.get_alpha()
                    ha = text.get_ha()
                    va = text.get_va()
                    transform = text.get_transform()
                    
                    # Check if text uses axes coordinates
                    if transform == ax.transAxes:
                        new_ax.text(x, y, text_str, fontsize=fontsize, color=color,
                                   alpha=alpha, ha=ha, va=va, transform=new_ax.transAxes)
                    else:
                        new_ax.text(x, y, text_str, fontsize=fontsize, color=color,
                                   alpha=alpha, ha=ha, va=va)
                except Exception as e:
                    if "NoneType" not in str(e):
                        print(f"  ⚠️ Warning: Could not copy text: {e}")
                    continue
            
            # Copy title and labels
            new_ax.set_title(ax.get_title())
            new_ax.set_xlabel(ax.get_xlabel())
            new_ax.set_ylabel(ax.get_ylabel())
            
            # Copy 3D z-axis label
            if hasattr(ax, 'zaxis'):
                new_ax.set_zlabel(ax.get_zlabel())
                new_ax.view_init(ax.elev, ax.azim)
            
            # Copy axis limits
            new_ax.set_xlim(ax.get_xlim())
            new_ax.set_ylim(ax.get_ylim())
            if hasattr(ax, 'zaxis'):
                new_ax.set_zlim(ax.get_zlim())
            
            # Copy tick parameters
            try:
                new_ax.tick_params(axis='x', which='major', labelsize=ax.xaxis.get_tick_params()['labelsize'])
                new_ax.tick_params(axis='y', which='major', labelsize=ax.yaxis.get_tick_params()['labelsize'])
            except:
                pass  # If tick parameter copying fails, use defaults
            
            # Copy grid
            try:
                if hasattr(ax, 'xaxis') and hasattr(ax.xaxis, '_gridOnMajor'):
                    new_ax.grid(ax.xaxis._gridOnMajor)
                elif hasattr(ax, 'grid'):
                    # Try to get current grid state
                    grid_visible = any([line.get_visible() for line in ax.xaxis.get_gridlines()] + 
                                     [line.get_visible() for line in ax.yaxis.get_gridlines()])
                    new_ax.grid(grid_visible)
                else:
                    new_ax.grid(True, alpha=0.3)  # Default grid
            except:
                new_ax.grid(True, alpha=0.3)  # If all fail, use default grid
            
            # Copy legend
            if ax.get_legend():
                try:
                    # Get legend properties
                    legend = ax.get_legend()
                    labels = [t.get_text() for t in legend.get_texts()]
                    handles = legend.legendHandles
                    loc = legend._loc
                    
                    # Create new legend
                    new_ax.legend(handles, labels, loc=loc)
                except Exception as e:
                    # If legend copying fails, try simple legend
                    try:
                        new_ax.legend()
                    except:
                        pass  # No legend if all fails
            
            # Copy and adjust aspect ratio - fix flat axis issue
            try:
                aspect = ax.get_aspect()
                if aspect != 'auto':
                    new_ax.set_aspect(aspect)
                else:
                    # For time series and history plots, force a better aspect ratio to avoid flat axes
                    if is_time_series or is_history_plot:
                        new_ax.set_aspect('auto')
                        
                        pos = new_ax.get_position()
                        new_pos = [pos.x0, pos.y0 * 0.9, pos.width, pos.height * 1.1]
                        new_ax.set_position(new_pos)
            except Exception as e:
                if "NoneType" not in str(e):
                    print(f"  ⚠️ Warning: Could not set aspect ratio: {e}")
                pass
            
            # Adjust layout with appropriate padding based on plot type
            if is_time_series or is_history_plot:
                individual_fig.tight_layout(pad=3.0)
            else:
                individual_fig.tight_layout(pad=2.0)
            
            # Save single subplot
            subplot_path = f"{base_save_path}_{name}"
            subplot_svg, subplot_png = save_figure_dual_format(subplot_path, dpi=dpi)
            saved_files.extend([subplot_svg, subplot_png])
            
            plt.close(individual_fig)
            print(f"  ✅ Subplot {i+1} ({name}) saved")
            
        except Exception as e:
            print(f"  ❌ Failed to save subplot {i+1} ({name}): {e}")
            import traceback
            traceback.print_exc()
    
    print(f"Total {len(saved_files)} files saved")
    return saved_files

# Define a color palette for all connection types
colors_psp = {
    'pyramidal_to_pyramidal': '#1f77b4',  # Blue
    'pyramidal_to_interneuron': '#ff7f0e',  # Orange
    'interneuron_to_pyramidal': '#2ca02c',  # Green
    'interneuron_to_interneuron': '#d62728'  # Red
}
SIMULATION_PARAMS = {
    'total_time': int(os.environ.get("SECTION6_TOTAL_TIME_OVERRIDE", "10000")),
    'dt': 0.025,           # Time step in ms (40 kHz sampling)
    'v_init': -70.0,      # Initial Vm (mV) — aligned with Section_3/4/5
    'record_interval': 1,
    'update_interval': 5,
    'num_neurons': int(os.environ.get("SECTION6_NUM_NEURONS_OVERRIDE", "200")),
    'num_repeats': 1,
}

NON_SOMA_NA_SCALE_PYRAMIDAL = 2.5
NON_SOMA_NA_SCALE_INTERNEURON = 1.3
NON_SOMA_NA_SCALE = NON_SOMA_NA_SCALE_PYRAMIDAL

PYRAMIDAL_RANVIER_GNABAR_BOOST_MIN_LAYERS = 10
PYRAMIDAL_RANVIER_GNABAR_BOOST_FACTOR = 1.22


def _non_soma_na_scale_for(cell_type):
    return NON_SOMA_NA_SCALE_INTERNEURON if cell_type == 'interneuron' else NON_SOMA_NA_SCALE_PYRAMIDAL


def _myelin_layers_for_cell_type(cell_type, myelin_layers=None, myelin_manager=None):
    if myelin_layers is not None:
        return int(myelin_layers)
    if myelin_manager is not None:
        try:
            md = myelin_manager.calculate_myelin_parameters(0, cell_type=cell_type)
            return int(md.get('num_layers', 16 if cell_type == 'pyramidal' else 8))
        except Exception:
            pass
    return 8 if cell_type == 'interneuron' else 16


def _s3_ranvier_node_gnabar_gkbar_gl(cell_type, myelin_layers):
    if int(myelin_layers) == 0:
        if cell_type == 'interneuron':
            return 0.10, 0.3, 0.001
        return 0.8, 0.3, 0.001
    if cell_type == 'interneuron':
        return AXON_NODE_PARAMETERS['interneuron']['gnabar'], AXON_NODE_PARAMETERS['interneuron']['gkbar'], AXON_NODE_PARAMETERS['interneuron']['gl']
    p = AXON_NODE_PARAMETERS['pyramidal']
    gnabar = float(p['gnabar'])
    ml = int(myelin_layers)
    if ml >= int(PYRAMIDAL_RANVIER_GNABAR_BOOST_MIN_LAYERS):
        gnabar *= float(PYRAMIDAL_RANVIER_GNABAR_BOOST_FACTOR)
    return gnabar, p['gkbar'], p['gl']


def _s3_ais_gnabar_gkbar(myelin_layers, cell_type):
    L = int(myelin_layers)
    if L == 0:
        if cell_type == 'interneuron':
            return 0.12, 0.3
        return 0.5, 0.3
    if cell_type == 'interneuron':
        return 1.0, 0.3
    return 0.8, 0.3


def _apply_s3_ais_to_sections(neuron_sections, cell_type, myelin_layers=None, myelin_manager=None):
    if cell_type not in ('pyramidal', 'interneuron'):
        return
    layers = _myelin_layers_for_cell_type(cell_type, myelin_layers, myelin_manager)
    ais_gnabar, ais_gkbar = _s3_ais_gnabar_gkbar(layers, cell_type)
    scale = _non_soma_na_scale_for(cell_type)
    for section in neuron_sections:
        if hasattr(section, 'name') and 'axon' in section.name().lower():
            if _rev_ca1.is_converted(section):
                break  # Revision (NIMG_REV_PYR_CHANNELS=ca1): the initial segment keeps its CA1 channels
            if not hasattr(section(0.5), 'hh'):
                section.insert('hh')
            section.gnabar_hh = ais_gnabar * scale
            section.gkbar_hh = ais_gkbar
            section.gl_hh = 0.001
            break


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


def _s3_scaled_internode_length(base_internode_length, axon_diameter, num_layers, thickness):
    L = float(base_internode_length)
    d = float(axon_diameter) if axon_diameter and axon_diameter > 0 else 1.0
    ml = int(num_layers)
    th = float(thickness) if thickness is not None else 0.0
    if ml > 0 and th > 0:
        total_diameter = d + 2.0 * th
        L *= total_diameter / d
    if ENABLE_INTERNODE_OPTIMAL_CAP and ml > 0:
        optimal = _optimal_internode_length(d, ml)
        if L > optimal:
            L = optimal
    if L > 500.0:
        L = 500.0
    return L

# Spatial boundaries for CA1 simulation (micrometers)
# Match Section_5: 20×20×500 μm space
SPATIAL_BOUNDS = {
    'x_range': [-10, 10],      # Rostrocaudal direction (20 μm total) - Match Section_5
    'y_range': [-10, 10],      # Mediolateral direction (20 μm total) - Match Section_5
    'z_range': [-250, 250],   # Dorsoventral direction (500 μm total, ALL layers)
    'dimensions': {
        'x': 20,  # Rostrocaudal extent (20 μm) - Match Section_5
        'y': 20,  # Mediolateral extent (20 μm) - Match Section_5
        'z': 500   # Dorsoventral extent (500 μm) - contains complete layer structure
    }
}

ENABLE_REFINED_LFP_IMEM = os.environ.get("SECTION6_ENABLE_REFINED_LFP_IMEM_OVERRIDE", "0") != "0"
REFINED_LFP_REGION_HALF = {'x': 5.0, 'y': 5.0, 'z': 125.0}

def position_in_refined_lfp_region(pos):
    if not ENABLE_REFINED_LFP_IMEM:
        return False
    return position_in_core_morphology_region(pos)


def position_in_core_morphology_region(pos, half=None):
    hlf = half if half is not None else REFINED_LFP_REGION_HALF
    try:
        return (
            abs(float(pos[0])) <= hlf['x']
            and abs(float(pos[1])) <= hlf['y']
            and abs(float(pos[2])) <= hlf['z']
        )
    except Exception:
        return False


def _align_neuron_trace_1d(arr, n_target):
    a = np.asarray(arr, dtype=float).ravel()
    if a.size >= n_target:
        return a[:n_target]
    if a.size == 0:
        return np.zeros(n_target)
    out = np.zeros(n_target)
    out[:a.size] = a
    out[a.size:] = a[-1]
    return out


def _maybe_enable_cvode_fast_imem_for_soma_lfp():
    if not ENABLE_REFINED_LFP_IMEM or not NEURON_SOMA_IMEM:
        return
    try:
        cv = h.CVode()
        cv.use_fast_imem(1)
        try:
            cv.active(0)
        except Exception:
            pass
        logging.info("Section_6: CVode fast_imem enabled for refined-region soma i_membrane_ LFP")
    except Exception as e:
        logging.warning(f"Section_6: could not enable CVode fast_imem for soma imem: {e}")

PLOT_BOX_ASPECT = (1, 1, 10)

ISOLATE_DISABLE_ECS_DYNAMICS = False
ISOLATE_DISABLE_ECS_EREV = False
ISOLATE_DISABLE_ECS_VREST = False
ISOLATE_DISABLE_ECS_WEIGHT = False
ISOLATE_DISABLE_POISSON_STIM = True
POISSON_AMP_SCALE = 1.0
if ISOLATE_DISABLE_ECS_DYNAMICS:
    ISOLATE_DISABLE_ECS_EREV = True
    ISOLATE_DISABLE_ECS_VREST = True
    ISOLATE_DISABLE_ECS_WEIGHT = True

# Revision: 'csds' as produced for Section 6.  NIMG_REV_S6_CENSUS=normal selects the normal census of Section 5
# (the static networks of Section 5 are run with this program, NIMG_REV_MYELIN_HOLD).
SIMULATION_STATE = _rev_flags.s6_census()

SECTION6_DISABLE_ALL_VARIATION_AND_NOISE = False
# ==========================================================================================

# ======================== Biological Noise Control ============================
"""
Biological Noise Control:
--------------
Control whether to add biological noise and parameter variation in the simulation
- ENABLE_BIOLOGICAL_NOISE = True:   Enable biological noise and parameter variation
- ENABLE_BIOLOGICAL_NOISE = False: Disable biological noise, use deterministic parameters
"""
ENABLE_BIOLOGICAL_NOISE = True
VARIATION_USE_FIXED_SEED = False
# ==============================================================================

# ======================== Signal Noise Control (aligned with Section_3/4/5) ==========================
ENABLE_SIGNAL_NOISE = False
# ==============================================================================

if SECTION6_DISABLE_ALL_VARIATION_AND_NOISE:
    ENABLE_BIOLOGICAL_NOISE = False
    ENABLE_SIGNAL_NOISE = False


def add_minimal_noise(v, noise_level=0.0025):
    v = np.asarray(v)
    if not ENABLE_SIGNAL_NOISE:
        return v
    white_noise = np.random.normal(0, noise_level * 1.0, len(v))
    f = np.fft.fftfreq(len(v))
    f[0] = np.inf
    pink_noise = np.random.normal(0, noise_level * 1.0, len(v)) / np.abs(f)
    pink_noise = np.real(np.fft.ifft(pink_noise))
    t = np.linspace(0, len(v) / 10000, len(v))
    slow_oscillation = noise_level * 0.2 * np.sin(2 * np.pi * 0.1 * t + np.random.rand() * 2 * np.pi)
    hf_oscillation = noise_level * 0.2 * np.sin(2 * np.pi * 5 * t + np.random.rand() * 2 * np.pi)
    return v + white_noise + pink_noise * 0.2 + slow_oscillation + hf_oscillation


# Global dictionary to store glial cell instances
GLIAL_INSTANCES = {}
CELL_RATIOS = {
    'normal': {
        'neurons': 0.50,
        'astrocytes': 0.2666666667,
        'oligodendrocytes': 0.1777777778,
        'microglia': 0.0555555555,
    },
    'csds': {
        'neurons': 0.50,
        'astrocytes': 0.28,
        'oligodendrocytes': 0.14,
        'microglia': 0.08,
    },
}
if SIMULATION_STATE == 'normal':
    # Revision: the 'normal' entry above is the one of the copied Section_6, which no production run uses.  The normal
    # census of the static networks (Section 5) is 55 % neurons, 24 % astrocytes, 16 % oligodendrocytes, 5 % microglia.
    CELL_RATIOS['normal'] = {
        'neurons': 0.55,
        'astrocytes': 0.24,
        'oligodendrocytes': 0.16,
        'microglia': 0.05,
    }

# AIS (Axon Initial Segment) parameters - from Section_3
AIS_PARAMETERS = {
    'pyramidal': {
        'gnabar': 0.8,
        'gkbar': 0.3,
        'gl': 0.001
    },
    'interneuron': {
        'gnabar': 1.0,
        'gkbar': 0.3,
        'gl': 0.001
    }
}

AXON_NODE_PARAMETERS = {
    'pyramidal': {
        'gnabar': 0.12,
        'gkbar': 0.3,
        'gl': 0.001
    },
    'interneuron': {
        'gnabar': 0.75,
        'gkbar': 0.3,
        'gl': 0.001
    }
}

# Revision: optional overrides used only by the conduction characterisation and by explicitly
# labelled sensitivity runs (same switches as Section_5).  Unset = the published parameter set.
#   NIMG_REV_PYR_NODE_GNABAR_BASE   pyramidal nodal gNa before the axonal factor 2.5 (S/cm2)
#   NIMG_REV_PYR_NODE_BOOST         factor applied for N >= 10 (published 1.22; 1 = none)
_rev_v = os.environ.get("NIMG_REV_PYR_NODE_GNABAR_BASE", "").strip()
if _rev_v:
    AXON_NODE_PARAMETERS['pyramidal']['gnabar'] = float(_rev_v)
_rev_v = os.environ.get("NIMG_REV_PYR_NODE_BOOST", "").strip()
if _rev_v:
    PYRAMIDAL_RANVIER_GNABAR_BOOST_FACTOR = float(_rev_v)
del _rev_v


def _effective_pyramidal_ranvier_gnabar(myelin_layers):
    gnabar = float(AXON_NODE_PARAMETERS['pyramidal']['gnabar'])
    if myelin_layers is not None:
        ml = int(myelin_layers)
        if ml >= int(PYRAMIDAL_RANVIER_GNABAR_BOOST_MIN_LAYERS):
            gnabar *= float(PYRAMIDAL_RANVIER_GNABAR_BOOST_FACTOR)
    return gnabar

SYNAPTIC_WEIGHTS = {
    ('pyramidal', 'pyramidal'): 0.02,   # Section_3 SimConfig connection_weights
    ('pyramidal', 'interneuron'): 0.002,
    ('interneuron', 'interneuron'): 0.2,
    ('interneuron', 'pyramidal'): 0.2
}

# ============================================================================
# ----------------------------------------------------------------------------
#   (calculate_dynamic_reversal_potential / _mech1_presynaptic_weight_factor)
# ============================================================================
ENABLE_SCHAFFER_ECS_DRIVE = True
SCHAFFER_ECS_RATE_HZ = 5.0
SCHAFFER_ECS_WEIGHT = 0.8
SCHAFFER_ECS_SYN_PER_PYR = 6
SCHAFFER_ECS_TAU1_MS = 0.5
SCHAFFER_ECS_TAU2_MS = 5.0
SCHAFFER_ECS_NOISE = 1.0
SCHAFFER_ECS_START_MS = 20.0
SCHAFFER_ECS_DELAY_MS = 0.5
SCHAFFER_ECS_TARGET_LAYER = 'SR'
SCHAFFER_ECS_BASE_E_REV = 0.0
SCHAFFER_ECS_SEED = 9173

RECURRENT_WEIGHT_SCALE = 0.0

RECURRENT_WEIGHT_SCALE_BY_TYPE = {
    ('pyramidal', 'pyramidal'): 0.0,
    ('pyramidal', 'interneuron'): 40.0,
    ('interneuron', 'pyramidal'): 1.0,
    ('interneuron', 'interneuron'): 0.0,
}


def _recurrent_scale(pre_type, post_type):
    try:
        return float(RECURRENT_WEIGHT_SCALE_BY_TYPE[(str(pre_type), str(post_type))])
    except Exception:
        return float(RECURRENT_WEIGHT_SCALE)

PYR2INT_FAST_SYNAPSE = True
PYR2INT_TAU1_MS = 0.5
PYR2INT_TAU2_MS = 5.0

SECTION6_CELL_SECTIONS = {}
_SCHAFFER_ECS_DRIVE = None


def _schaffer_env_override():
    g = globals()
    # Revision: an unparsable value used to be ignored silently, so a mistyped override left the published
    # constant in place while the manifest recorded the override; it raises now.
    def _f(name):
        v = os.environ.get(name)
        if v is not None:
            try:
                g[name] = float(v)
            except ValueError:
                raise ValueError(f"{name}={v!r} is not a number") from None
    def _i(name):
        v = os.environ.get(name)
        if v is not None:
            try:
                g[name] = int(float(v))
            except ValueError:
                raise ValueError(f"{name}={v!r} is not a number") from None
    def _b(name):
        v = os.environ.get(name)
        if v is not None:
            w = str(v).strip().lower()
            if w not in ('1', 'true', 'yes', 'on', '0', 'false', 'no', 'off', ''):
                raise ValueError(f"{name}={v!r}: expected one of 0/1/true/false/yes/no/on/off")
            g[name] = w in ('1', 'true', 'yes', 'on')
    _b('ENABLE_SCHAFFER_ECS_DRIVE')
    _f('SCHAFFER_ECS_RATE_HZ'); _f('SCHAFFER_ECS_WEIGHT')
    _i('SCHAFFER_ECS_SYN_PER_PYR'); _f('SCHAFFER_ECS_TAU1_MS'); _f('SCHAFFER_ECS_TAU2_MS')
    _f('SCHAFFER_ECS_NOISE'); _f('SCHAFFER_ECS_START_MS'); _f('RECURRENT_WEIGHT_SCALE')
    v = os.environ.get('RECURRENT_SCALE_PYR2INT')
    if v is not None:
        try:
            RECURRENT_WEIGHT_SCALE_BY_TYPE[('pyramidal', 'interneuron')] = float(v)
        except ValueError:
            raise ValueError(f"RECURRENT_SCALE_PYR2INT={v!r} is not a number") from None
    v = os.environ.get('RECURRENT_SCALE_INT2PYR')
    if v is not None:
        try:
            RECURRENT_WEIGHT_SCALE_BY_TYPE[('interneuron', 'pyramidal')] = float(v)
        except ValueError:
            raise ValueError(f"RECURRENT_SCALE_INT2PYR={v!r} is not a number") from None
    _b('PYR2INT_FAST_SYNAPSE'); _f('PYR2INT_TAU1_MS'); _f('PYR2INT_TAU2_MS')


_schaffer_env_override()

# Cell parameters
CELL_PARAMETERS = {
    'normal': {
        'pyramidal': {
            'gnabar': 1.2,
            'gkbar': 0.35,
            'gl': 0.001,    # Leak conductance (from Section_3)
            'el': -60,      # Resting potential (from Section_3)
            'ena': 50,      # Sodium reversal potential
            'ek': -77       # Potassium reversal potential
        },
        'interneuron': {  # Interneuron — aligned with Section_5 / Section_3
            'gnabar': 0.75,
            'gkbar': 0.3,
            'gl': 0.001,
            'el': -60,
            'ena': 50,
            'ek': -77
        },
        'astrocyte': {  # Astrocyte
            'L': 8,
            'diam': 8,
            'gnabar': 0.00002,  # Reduced sodium channel density, astrocytes express few voltage-gated sodium channels
            'gkbar': 0.00005,  # Low potassium channel density, mainly inward rectifying potassium channels
            'gl': 0.0002,  # Increased leak conductance, astrocytes have higher leak currents
            'el': -80,  # Adjusted resting potential (more negative)
            'ena': 50,
            'ek': -85,
            'tau_m': 20.0,  # Membrane time constant
            'ca_factor': 0.005  # Calcium channel factor
        },
        'oligodendrocyte': {  # Oligodendrocyte
            'L': 6,
            'diam': 6,
            'gnabar': 0.00003,  # Reduced sodium channel density
            'gkbar': 0.00001,  # Reduced potassium channel density
            'gl': 0.00008,  # Moderate leak conductance
            'el': -70,
            'ena': 50,
            'ek': -80,
            'tau_m': 15.0,  # Membrane time constant
            'ca_factor': 0.01  # Calcium channel factor
        },
        'microglia': {  # Microglia - immune cells
            'L': 5,
            'diam': 5,
            'gnabar': 0.000005,  # Very low sodium channel density
            'gkbar': 0.00002,  # Inward rectifying K+ channels
            'gl': 0.00005,  # Low leak conductance
            'el': -70,  # Resting potential
            'ena': 50,
            'ek': -90,  # More negative K+ reversal
            'tau_m': 50.0,  # Long membrane time constant
            'ca_factor': 0.005,  # Ca2+ channels for activation
            'input_resistance': 500.0  # High input resistance (MΩ)
        }
    },
    'csds': {
        'pyramidal': {
            'gnabar': 1.2,
            'gkbar': 0.35,
            'gl': 0.001,    # Leak conductance (from Section_3)
            'el': -60,      # Resting potential (from Section_3)
            'ena': 50,      # Sodium reversal potential
            'ek': -77       # Potassium reversal potential
        },
        'interneuron': {  # Interneuron — aligned with Section_5 / Section_3
            'gnabar': 0.75,
            'gkbar': 0.3,
            'gl': 0.001,
            'el': -60,
            'ena': 50,
            'ek': -77
        },
        'astrocyte': {  # Astrocyte
            'L': 8,
            'diam': 8,
            'gnabar': 0.00002,  # Reduced sodium channel density, astrocytes express few voltage-gated sodium channels
            'gkbar': 0.00005,  # Low potassium channel density, mainly inward rectifying potassium channels
            'gl': 0.0002,  # Increased leak conductance, astrocytes have higher leak currents
            'el': -80,  # Adjusted resting potential (more negative)
            'ena': 50,
            'ek': -85,
            'tau_m': 20.0,  # Membrane time constant
            'ca_factor': 0.005  # Calcium channel factor
        },
        'oligodendrocyte': {  # Oligodendrocyte
            'L': 6,
            'diam': 6,
            'gnabar': 0.00003,  # Reduced sodium channel density
            'gkbar': 0.00001,  # Reduced potassium channel density
            'gl': 0.00008,  # Moderate leak conductance
            'el': -70,
            'ena': 50,
            'ek': -80,
            'tau_m': 15.0,  # Membrane time constant
            'ca_factor': 0.01  # Calcium channel factor
        },
        'microglia': {  # Microglia - activated in CSDS
            'L': 5,
            'diam': 5,
            'gnabar': 0.00001,  # Slightly increased Na+ channels (activation)
            'gkbar': 0.00003,  # Increased K+ channels
            'gl': 0.0001,  # Increased leak conductance (activation)
            'el': -65,  # Less negative resting potential (activated)
            'ena': 50,
            'ek': -90,
            'tau_m': 30.0,  # Shorter time constant (more responsive)
            'ca_factor': 0.01,  # Increased Ca2+ for activation
            'input_resistance': 300.0,  # Lower resistance (activated state)
            'activation_bias': 0.3  # Bias towards activated state in CSDS
        }
    }
}

# Parameter change ranges - REMOVED: Replaced with add_parameter_variation function from Section_3
# PARAMETER_RANGES has been removed and replaced with biological variation system

# Glial cell dynamics parameters (consistent across normal and csds states)
GLIAL_DYNAMICS = {
    'astrocyte': {
        'calcium_oscillation': {
            'base_freq': 0.05,  # Hz, base calcium oscillation frequency (lowered to more physiological frequency: every 20 seconds)
            'amplitude': 0.05,   # Oscillation amplitude (lowered amplitude, calcium wave should be the main calcium signal)
            'noise_level': 0.01 # Noise level (lowered noise)
        },
        'gap_junction': {
            'coupling_strength': 0.05,  # Gap junction coupling strength
            'network_size': 5,           # Number of neighbors each astrocyte connects to
            'sync_factor': 0.8           # Synchronization factor
        },
        'atp_release': {
            'threshold': 0.8,      # ATP release threshold
            'release_rate': 0.1,   # Release rate
            'decay_tau': 100.0     # ATP decay time constant(ms)
        },
        'membrane_dynamics': {
            'k_conductance': 0.15,     # Enhanced K+ conductance
            'ca_activated_k': 0.05,    # Calcium-activated K+ channel
            'input_resistance': 150    # Input resistance(MΩ)
        }
    },
    'oligodendrocyte': {
        'membrane_dynamics': {
            'kir_conductance': 0.12,   # Kir channel conductance
            'ka_conductance': 0.03,    # A-type potassium channel conductance
            'ca_dynamics': {
                'tau_rise': 5.0,       # Calcium signal rise time(ms)
                'tau_decay': 50.0,     # Calcium signal decay time(ms)
                'baseline': 0.1        # Baseline calcium level
            }
        },
        'myelin_coupling': {
            'formation_threshold': 0.5,  # Myelin formation threshold
            'maintenance_factor': 0.3,   # Maintenance factor
            'activity_sensitivity': 0.2  # Activity sensitivity
        }
    }
}

# Layer probabilities for glia placement (by thickness)
CA1_LAYER_PROBABILITIES = {'SO': 0.25, 'SP': 0.15, 'SR': 0.45, 'SLM': 0.15}
# Among neurons: pyramidal soma in SP only, interneuron soma in SO/SR/SLM
PYRAMIDAL_RATIO = 0.90
INTERNEURON_LAYER_PROB = {'SO': 0.25, 'SR': 0.50, 'SLM': 0.25}  # interneurons in SO/SR/SLM only

# Layer distribution parameters (relative weights within each layer; rows sum to 1).
# CA1 soma biology: pyramidal somata in SP only; SO/SR/SLM have interneurons + glia (SR/SLM are dendritic fields for SP pyramids, not soma layers).
# Used by determine_cell_type(z); create_ca1_positions already places pyramidal z in SP only.
LAYER_CELL_DISTRIBUTION = {
    'stratum_oriens': {
        'pyramidal': 0.0,     # No pyramidal somata in SO (CA1)
        'interneuron': 0.80,  # 0.35 + former pyramidal 0.45
        'astrocyte': 0.12,
        'oligodendrocyte': 0.06,
        'microglia': 0.02
    },
    'pyramidal_layer': {
        'pyramidal': 0.75,
        'interneuron': 0.10,
        'astrocyte': 0.08,
        'oligodendrocyte': 0.05,
        'microglia': 0.02
    },
    'stratum_radiatum': {
        'pyramidal': 0.0,     # No pyramidal somata in SR
        'interneuron': 0.55,  # 0.25 + former pyramidal 0.30
        'astrocyte': 0.25,
        'oligodendrocyte': 0.15,
        'microglia': 0.05
    },
    'stratum_lacunosum': {
        'pyramidal': 0.0,     # No pyramidal somata in SLM
        'interneuron': 0.50,  # 0.30 + former pyramidal 0.20
        'astrocyte': 0.30,
        'oligodendrocyte': 0.15,
        'microglia': 0.05
    }
}

# Myelin dynamics parameters
MYELIN_DYNAMICS = {
    'normal': {
        'myelin_index': 1.0,
        'stability': 0.95,
        'num_layers_pyramidal': 16,  # Pyramidal default: 16 layers (max 16)
        'num_layers_interneuron': 8,  # Interneuron default: 8 layers (max 8)
        'layer_variation': 2,
        'thickness_mean': 0.2,
        'thickness_std': 0.02,
        'time_constants': {
            'update_interval': 25,
            'fluctuation_rate': 0.02
        }
    },
    'csds': {
        'myelin_index_start': 1.0,
        'myelin_index_min': 0.125,
        'myelin_index_min_by_cell_type': {
            'pyramidal': 0.125,
            'interneuron': 0.0625,
        },
        'myelin_index_recovery': 1.0,  
        'degradation_rate': 1.0,
        'recovery_rate': 1.0,
        'num_layers_range_pyramidal': (2, 16),  # Pyramidal: 2-16 layers
        'num_layers_range_interneuron': (2, 8),  # Interneuron: 2-8 layers
        'layer_variation': 2,
        'thickness_mean': 0.1,
        'thickness_std': 0.03,
        'time_constants': {
            'update_interval': 25,
            'fluctuation_rate': 0.02
        }
    }
}


def get_myelin_index_min(params, cell_type='pyramidal'):
    by_type = params.get('myelin_index_min_by_cell_type')
    if isinstance(by_type, dict):
        if cell_type == 'interneuron':
            return float(by_type.get('interneuron', 0.0625))
        return float(by_type.get('pyramidal', 0.125))
    if cell_type == 'interneuron':
        return 0.0625
    return float(params.get('myelin_index_min', 0.125))

# Myelin basic parameters
MYELIN_PARAMETERS = {
    'normal': {
        'thickness': 0.2,
        'node_length': 1,
        'internode_length': 150,  # Updated to CNS-appropriate value (~150μm vs PNS ~2mm)
        'g_myelin': 0.001,
        'node_gnabar': 2.0,  # Match Section_3 myelination_params: g_na_node = 2.0 S/cm²
        'node_gkbar': 0.3,  # Match Section_3 myelination_params: g_k_node = 0.3 S/cm²
        'node_gl': 0.0003,  # Match Section_3 myelination_params: g_leak_node = 0.0003 S/cm²
        'myelin_gnabar': 0.001,
        'myelin_gkbar': 0.0003,
        'myelin_gl': 0.0003,  # Updated to standard g_i value (0.3 mS/cm²)
        'recording': {
            'sampling_rate': 20000,  # Hz (dt = 0.05 ms)
            'record_interval': 50  # Record every 100 time steps
        }
    },
    'csds': {
        'thickness': 0.2,  # Half the thickness for demyelinated
        'node_length': 1,  # Slightly longer nodes
        'internode_length': 150,  # Shorter internode for demyelinated state (~80% of normal)
        'g_myelin': 0.001,  # Slightly adjust insulation (depending on experiments)
        'node_gnabar': 2.0,  # Match Section_3 myelination_params: g_na_node = 2.0 S/cm²
        'node_gkbar': 0.3,  # Match Section_3 myelination_params: g_k_node = 0.3 S/cm²
        'node_gl': 0.0003,  # Match Section_3 myelination_params: g_leak_node = 0.0003 S/cm²
        'myelin_gnabar': 0.001,  # Keep the same myelin sodium channel density as normal state
        'myelin_gkbar': 0.0003,  # Keep the same myelin potassium channel density as normal state
        'myelin_gl': 0.0003,  # Updated to match standard g_i value
        'recording': {
            'sampling_rate': 20000,
            'record_interval': 50
        }
    }
}


# Tetrode positions: z inside SP (Stratum Pyramidale) for pyramidal soma recording
# SP z-range: -125 to -50 μm; use z = -80 μm (within SP)
# x,y scaled ×0.4 so contacts lie in SPATIAL_BOUNDS ±10 μm (20×20 μm²); domain unchanged
TETRODE_POSITIONS = np.array([
    [0, 0, -80],
    [10, 0, -80],
    [5, 8.66, -80],
    [5, -8.66, -80],
])

def safe_mechanism_switch(section, target_mechanism):
    """Safely switch the ion channel mechanism of section, avoid NEURON's tree_changed error
    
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
        h.pop_section()
        return False


def read_swc_file(filename):
    """
    Read SWC file and return neuronal morphology data

    Args:
        filename: SWC file name

    Returns:
        dict: Dictionary containing neuronal morphology data
    """
    # Initialize data structure
    swc_data = {
        'id': [],
        'type': [],
        'x': [],
        'y': [],
        'z': [],
        'radius': [],
        'parent': [],
        'children': {},
        'path': filename,   # revision: the corrected importer reads the file itself
    }

    # Read file
    with open(filename, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue

            parts = line.strip().split()
            if len(parts) < 7:
                continue

            id = int(parts[0])
            type = int(parts[1])
            x = float(parts[2])
            y = float(parts[3])
            z = float(parts[4])
            radius = float(parts[5])
            parent = int(parts[6])

            swc_data['id'].append(id)
            swc_data['type'].append(type)
            swc_data['x'].append(x)
            swc_data['y'].append(y)
            swc_data['z'].append(z)
            swc_data['radius'].append(radius)
            swc_data['parent'].append(parent)

            # Establish parent-child relationship
            if parent != -1:
                if parent not in swc_data['children']:
                    swc_data['children'][parent] = []
                swc_data['children'][parent].append(id)

    return swc_data


def setup_ais_parameters(neuron_sections, cell_type, myelin_layers=None, myelin_manager=None):
    _apply_s3_ais_to_sections(
        neuron_sections, cell_type, myelin_layers=myelin_layers, myelin_manager=myelin_manager
    )

def setup_axon_node_parameters(axon_sections, cell_type):
    """
    Setup axon node (Ranvier node) parameters - from Section_3
    
    Args:
        axon_sections: List of axon sections
        cell_type: Cell type ('pyramidal' or 'interneuron')
    """
    if cell_type not in AXON_NODE_PARAMETERS:
        return
    
    # Get axon node parameters for the cell type
    node_params = AXON_NODE_PARAMETERS[cell_type]
    
    # Apply parameters to all axon sections (nodes)
    for section in axon_sections:
        if hasattr(section, 'name') and 'axon' in section.name().lower():
            section.insert('hh')
            
            # Set axon node parameters
            section.gnabar_hh = node_params['gnabar'] * _non_soma_na_scale_for(cell_type)
            section.gkbar_hh = node_params['gkbar']
            section.gl_hh = node_params['gl']
            
    print(f"Axon node parameters set for {cell_type}: gnabar={node_params['gnabar']}, gkbar={node_params['gkbar']}, gl={node_params['gl']}")

def _extract_soma_axon_diam_from_swc(swc_data):
    if not swc_data:
        return None, None
    try:
        types = swc_data['type']
        radii = swc_data['radius']
        soma_r = [radii[i] for i, t in enumerate(types) if t == 1]
        axon_r = [radii[i] for i, t in enumerate(types) if t == 2]
        soma_diam = float(np.mean(soma_r)) * 2.0 if soma_r else None
        axon_diam = float(np.mean(axon_r)) * 2.0 if axon_r else None
        return soma_diam, axon_diam
    except Exception:
        return None, None


_BALL_STICK_SOMA_IDS = set()


def create_ball_stick_neuron(cell_name, cell_type=None, soma_diam=None, axon_diam=None, basal_diam=None,
                               rng=None):
    if cell_type is None:
        cell_type = determine_cell_type_from_name(cell_name)
    if rng is None:
        rng = np.random.default_rng()

    def _jitter(val, frac=0.05):
        if not ENABLE_BIOLOGICAL_NOISE:
            return val
        return float(val) * (1.0 + rng.normal(0, frac))

    soma_diam = _jitter(soma_diam, 0.05) if soma_diam and soma_diam > 0 else 20.0
    axon_diam = _jitter(axon_diam, 0.05) if axon_diam and axon_diam > 0 else 1.0
    basal_diam = _jitter(basal_diam, 0.10) if basal_diam and basal_diam > 0 else 2.0
    soma_diam = float(np.clip(soma_diam, 5.0, 40.0))
    axon_diam = float(np.clip(axon_diam, 0.2, 4.0))
    basal_diam = float(np.clip(basal_diam, 0.5, 6.0))

    soma = h.Section(name=f'soma_{cell_name}')
    soma.L = soma_diam
    soma.diam = soma_diam
    soma.nseg = 1

    axon = h.Section(name=f'axon_0_{cell_name}')
    axon.L = 100.0
    axon.diam = axon_diam
    axon.nseg = 5
    axon.connect(soma(1))

    basal = h.Section(name=f'basal_0_{cell_name}')
    basal.L = 200.0
    basal.diam = basal_diam
    basal.nseg = 5
    basal.connect(soma(0))

    all_sections = [soma, axon, basal]

    if cell_type in ('pyramidal', 'interneuron'):
        try:
            setup_ais_parameters(all_sections, cell_type)
        except Exception as _e:
            print(f"[ball_stick] setup_ais_parameters failed: {type(_e).__name__}")
        try:
            setup_axon_node_parameters([axon], cell_type)
        except Exception as _e:
            print(f"[ball_stick] setup_axon_node_parameters failed: {type(_e).__name__}")

    _BALL_STICK_SOMA_IDS.add(id(soma))
    return soma, all_sections


_REV_TREE_CACHE = {}


def _rev_cell_index_from_name(cell_name):
    try:
        return int(str(cell_name).rsplit('_', 1)[-1])
    except Exception:
        return 0


def _rev_create_neuron_from_swc(swc_data, cell_name, pos=None, cell_type=None):
    """Revision (NIMG_REV_FIXED_IMPORT=1): instantiate the reconstruction with its real geometry.

    Same rule as Section_5: one section per unbranched SWC path, 3-D points, d_lambda nseg
    (revcore.swc_import).  Neurons: dendritic axis rotated on to +z (the laminar axis), random
    rotation about z from a stream seeded by (network seed, cell index), soma root translated to
    ``pos``; only the first NIMG_REV_AIS_LENGTH_UM of the reconstructed main axon are
    instantiated (initial segment) - add_myelin attaches the node/internode chain to its distal
    end.  Glia: translated only.  Section names keep the baseline pattern ('soma_<cell>',
    '<kind>_<swc id>_<cell>') because several downstream rules select sections by name.
    """
    path = swc_data.get('path') if isinstance(swc_data, dict) else None
    if not path:
        raise ValueError("corrected SWC import needs swc_data['path']")
    key = os.path.normpath(os.path.abspath(path))
    tree = _REV_TREE_CACHE.get(key)
    if tree is None:
        tree = _rev_swc.read_swc(path)
        _REV_TREE_CACHE[key] = tree

    is_neuron_type = cell_type in ('pyramidal', 'interneuron')
    idx = _rev_cell_index_from_name(cell_name)
    azimuth = 0.0
    if is_neuron_type and _rev_flags.random_azimuth():
        seed = _REV_STATE.get('network_seed')
        seed = 0 if seed is None else int(seed)
        azimuth = float(np.random.default_rng([seed, idx, 7919]).uniform(0.0, 2.0 * np.pi))

    def _name(kind, swc_id):
        if kind == 'soma':
            return f'soma_{cell_name}'
        return f'{kind}_{swc_id}_{cell_name}'

    built = _rev_swc.build_cell(
        tree, _name,
        position=None if pos is None else [float(pos[0]), float(pos[1]), float(pos[2])],
        align='auto' if is_neuron_type else None,
        azimuth=azimuth,
        axon_mode=('ais_only' if _rev_flags.fixed_axon() else 'full') if is_neuron_type else 'full',
        ais_length=_rev_flags.ais_length_um(),
        d_lambda=_rev_flags.d_lambda(), freq=_rev_flags.d_lambda_freq(),
        Ra=35.4, cm=1.0,   # NEURON defaults; this section's code never changes Ra of morphological sections
    )
    rec = _rev_registry.CellRecord(built.soma, cell_type=cell_type, index=idx)
    rec.position = None if pos is None else np.array(pos, dtype=float)
    rec.sections = list(built.all_sections)
    rec.ais = built.ais
    rec.axon_path = built.axon_path
    rec.morph_file = key
    rec.soma_kind = built.soma_kind
    rec.stats = dict(built.stats)
    rec.azimuth = azimuth
    # mean diameter of the reconstructed axon (SWC type 2): the calibre d of L = k d
    _, _axon_d = _extract_soma_axon_diam_from_swc(swc_data)
    rec.stats['axon_mean_diam'] = float(_axon_d) if (_axon_d and _axon_d > 0) else 1.0
    _rev_registry.add(rec)
    return built.soma, list(built.all_sections)


def create_neuron_from_swc(swc_data, cell_name, pos=None, cell_type=None):
    """Create NEURON model from SWC data

    Args:
        swc_data: SWC data
        cell_name: Cell name

    Returns:
        soma: Soma Section
        all_sections: List of all Sections"""
    if _rev_flags.fixed_import():
        # Revision: every cell carries its reconstructed morphology; the ball-and-stick and
        # spatial-hybrid switches are ignored on this path.
        return _rev_create_neuron_from_swc(swc_data, cell_name, pos=pos, cell_type=cell_type)

    is_neuron_type = cell_type in ('pyramidal', 'interneuron') if cell_type is not None else True
    if pos is not None and USE_SPATIAL_HYBRID_MORPHOLOGY and is_neuron_type:
        use_ball_stick_here = not position_in_core_morphology_region(pos)
    elif not is_neuron_type:
        use_ball_stick_here = False
    else:
        use_ball_stick_here = USE_BALL_STICK_MODEL

    if use_ball_stick_here:
        soma_diam, axon_diam = _extract_soma_axon_diam_from_swc(swc_data)
        return create_ball_stick_neuron(cell_name, soma_diam=soma_diam, axon_diam=axon_diam)

    # Create a dictionary to store all sections
    sections = {}
    all_sections = []

    # First find the soma (type 1)
    soma_indices = [i for i, t in enumerate(swc_data['type']) if t == 1]
    if not soma_indices:
        print(f"Warning: No soma found in {cell_name}")
        return None, []

    # Create soma
    soma = h.Section(name=f'soma_{cell_name}')
    soma.L = 2 * swc_data['radius'][soma_indices[0]]  # Diameter to length
    soma.diam = 2 * swc_data['radius'][soma_indices[0]]
    sections[swc_data['id'][soma_indices[0]]] = soma
    all_sections.append(soma)

    # Create other parts (axon, dendrites, etc.)
    for i, section_type in enumerate(swc_data['type']):
        if section_type == 1:  # Soma already created
            continue

        section_id = swc_data['id'][i]
        parent_id = swc_data['parent'][i]

        # If parent node is not in sections, skip
        if parent_id not in sections:
            continue

        # Check if a new section needs to be created
        if section_id not in sections:
            # Create new section
            section = h.Section(name=f'{get_section_name(section_type)}_{section_id}_{cell_name}')
            section.L = 2 * swc_data['radius'][i]  # Use diameter as length for now
            section.diam = 2 * swc_data['radius'][i]
            section.connect(sections[parent_id](1))
            sections[section_id] = section
            all_sections.append(section)

    # Setup AIS parameters if this is a neuron (not glial cell)
    # Determine cell type from cell name or morphology
    cell_type = determine_cell_type_from_name(cell_name)
    if cell_type in ['pyramidal', 'interneuron']:
        setup_ais_parameters(all_sections, cell_type)
        
        # Setup axon node parameters for axon sections
        axon_sections = [sec for sec in all_sections if 'axon' in sec.name().lower()]
        if axon_sections:
            setup_axon_node_parameters(axon_sections, cell_type)

    return soma, all_sections


def determine_cell_type_from_name(cell_name):
    """
    Determine cell type from cell name - from Section_3 logic
    
    Args:
        cell_name: Name of the cell
        
    Returns:
        str: Cell type ('pyramidal', 'interneuron', 'astrocyte', 'oligodendrocyte')
    """
    # Check if it's a BC file (interneuron) or c file (pyramidal)
    if 'BC' in cell_name or 'bc' in cell_name.lower():
        return 'interneuron'
    elif 'c' in cell_name.lower() and 'CNG' in cell_name:
        return 'pyramidal'
    else:
        # Default to pyramidal for unknown types
        return 'pyramidal'

def get_section_name(section_type):
    """Return section name based on SWC type"""
    if section_type == 1:
        return 'soma'
    elif section_type == 2:
        return 'axon'
    elif section_type == 3:
        return 'basal'
    elif section_type == 4:
        return 'apical'
    else:
        return f'type{section_type}'


def load_morphology_files():
    """Load multiple morphology files and create morphology library.

    Returns:
        tuple: (morphology_data, morphology_paths) — same keys; paths[i] matches data[i] per cell type.
    """
    morphology_data = {
        'pyramidal': [],    # Pyramidal cell morphology library
        'interneuron': [],  # Interneuron morphology library
        'astrocyte': [],    # Astrocyte morphology library
        'oligodendrocyte': [], # Oligodendrocyte morphology library
        'microglia': []     # Microglia morphology library
    }
    morphology_paths = {k: [] for k in morphology_data}

    try:
        # Pyramidal cell morphology (choose 1 of 4)
        pyramidal_files = ['c10261.CNG.swc', 'c11471.CNG.swc', 'c20465.CNG.swc']
        for file in pyramidal_files:
            try:
                file_path = _section6_morph_path('pyramidal_neuron', file)
                morphology_data['pyramidal'].append(read_swc_file(file_path))
                morphology_paths['pyramidal'].append(os.path.normpath(os.path.abspath(file_path)))
                print(f"Successfully loaded pyramidal morphology: {file_path}")
            except Exception as e:
                print(f"Error loading pyramidal morphology {file_path}: {e}")
                
        interneuron_files = ['TF35-Axo-axonic-cell.CNG.swc']
        for file in interneuron_files:
            try:
                file_path = _section6_morph_path('interneuron', file)
                morphology_data['interneuron'].append(read_swc_file(file_path))
                morphology_paths['interneuron'].append(os.path.normpath(os.path.abspath(file_path)))
                print(f"Successfully loaded interneuron morphology: {file_path}")
            except Exception as e:
                print(f"Error loading interneuron morphology {file_path}: {e}")
                
        # Astrocyte morphology (choose 1 of 3)
        astrocyte_files = ['GW-PE-168-Cell-1.CNG.swc', 'GW-PE-168-Cell-2.CNG.swc', 'GW-PE-170-Cell-2.CNG.swc']
        for file in astrocyte_files:
            try:
                file_path = _section6_morph_path('astrocyte', file)
                morphology_data['astrocyte'].append(read_swc_file(file_path))
                morphology_paths['astrocyte'].append(os.path.normpath(os.path.abspath(file_path)))
                print(f"Successfully loaded astrocyte morphology: {file_path}")
            except Exception as e:
                print(f"Error loading astrocyte morphology {file_path}: {e}")
                
        # Oligodendrocyte morphology (choose 1 of 3)
        oligodendrocyte_files = ['OPC1_042012c_with-scale.CNG.swc', 'OPC2_041612b_with-scale.CNG.swc', 'OPC3_053012c_withscale.CNG.swc']
        for file in oligodendrocyte_files:
            try:
                file_path = _section6_morph_path('oligodendrocyte', file)
                morphology_data['oligodendrocyte'].append(read_swc_file(file_path))
                morphology_paths['oligodendrocyte'].append(os.path.normpath(os.path.abspath(file_path)))
                print(f"Successfully loaded oligodendrocyte morphology: {file_path}")
            except Exception as e:
                print(f"Error loading oligodendrocyte morphology {file_path}: {e}")
        
        # Microglia morphology files (choose 1 of 5)
        microglia_files = ['7_83.CNG.swc', '11_92.CNG.swc', '3-4_6.CNG.swc', '14-4_4.CNG.swc', '9-4_4.CNG.swc']
        for file in microglia_files:
            try:
                file_path = _section6_morph_path('microglia', file)
                morphology_data['microglia'].append(read_swc_file(file_path))
                morphology_paths['microglia'].append(os.path.normpath(os.path.abspath(file_path)))
                print(f"Successfully loaded microglia morphology: {file_path}")
            except Exception as e:
                print(f"Error loading microglia morphology {file_path}: {e}")
        
        # Verify that at least one morphology file is loaded for each cell type
        for cell_type, morphologies in morphology_data.items():
            if not morphologies:
                print(f"Warning: No morphology files loaded for {cell_type}!")
            else:
                print(f"Loaded {len(morphologies)} morphology files for {cell_type}")
                
    except Exception as e:
        print(f"Error in morphology library creation: {e}")
        traceback.print_exc()

    return morphology_data, morphology_paths


def layers_to_quandt_davis_myelin_index(num_layers, cell_type='pyramidal'):
    idx_min = 0.0625 if cell_type == 'interneuron' else 0.125
    idx_max = 1.0
    if cell_type == 'interneuron':
        L_min, L_max = 2, 8
    else:
        L_min, L_max = 2, 16
    try:
        L = int(round(float(num_layers)))
    except (TypeError, ValueError):
        L = L_min
    L = int(np.clip(L, L_min, L_max))
    if L_max <= L_min:
        return float(idx_min)
    step = (idx_max - idx_min) / float(L_max - L_min)
    _iota = float(idx_min + (L - L_min) * step)
    _p = _rev_flags.qd_iota_exponent()      # Revision (NIMG_REV_QD_IOTA_EXPONENT, default 1 = unchanged)
    return _iota if _p == 1.0 else float(_iota ** _p)


def quandt_davis_myelin_index_to_layers(myelin_index, cell_type='pyramidal'):
    """Inverse of layers_to_quandt_davis_myelin_index (same function as Section 4): nearest valid wrap number."""
    idx_min = 0.0625 if cell_type == 'interneuron' else 0.125
    idx_max = 1.0
    if cell_type == 'interneuron':
        L_min, L_max = 2, 8
    else:
        L_min, L_max = 2, 16
    idx = float(np.clip(float(myelin_index), idx_min, idx_max))
    ratio = (idx - idx_min) / float(idx_max - idx_min)
    layers = int(round(L_min + ratio * (L_max - L_min)))
    return int(np.clip(layers, L_min, L_max))


def apply_bounded_myelin_index_noise(base_index):
    b = float(base_index)
    if not ENABLE_BIOLOGICAL_NOISE:
        return b
    noise_factor = 1.0 + np.random.normal(0.0, 0.025)
    noise_factor = float(np.clip(noise_factor, 0.93, 1.07))
    return float(np.clip(b * noise_factor, 0.05, 1.0))


class MyelinParameters:
    """Myelin parameter class, used to manage all myelin-related parameters - from Section_3"""
    def __init__(self, layers=None, thickness=None, integrity=None, cell_type='pyramidal', morph_file=None):
        if morph_file is not None:
            filename = os.path.basename(morph_file)
            if filename.startswith('BC') or filename.startswith('0309'):
                cell_type = 'interneuron'
            elif filename.startswith('c') and filename.endswith('.CNG.swc'):
                cell_type = 'pyramidal'
            else:
                print(f'[WARNING] 未知形态学文件名，无法判断cell_type，默认pyramidal: {filename}')
                cell_type = 'pyramidal'
        
        self.cell_type = cell_type

        # Basic parameters
        self.g_ratio = 0.7  # Default g-ratio
        
        # Extract axon diameter from morphology file
        self.diameter = self.extract_axon_diameter_from_morph(morph_file) if morph_file else 1.0
        
        # Calculate internode length based on axon diameter and cell type
        if self.cell_type == 'interneuron':
            internode_coefficient = 30.0
        else:  # pyramidal
            internode_coefficient = 80.0
        
        self.internodal_length = internode_coefficient * self.diameter
        
        # Standard thickness per myelin layer (μm)
        self.layer_thickness = 0.015  # ~15nm per layer (unified with Section_1)
        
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
        """Extract axon diameter from morphology file - from Section_3"""
        try:
            if not morph_file or not os.path.exists(morph_file):
                print(f"Morphology file does not exist: {morph_file}, using default axon diameter 1.0μm")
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
                print(f"No axon data found in morphology file {morph_file}, using default diameter 1.0μm")
                return 1.0

        except Exception as e:
            print(f"Error extracting axon diameter: {str(e)}, using default diameter 1.0μm")
            return 1.0
    
    def calculate_thickness_from_layers(self, n_layers):
        """Calculate myelin thickness based on number of layers"""
        return n_layers * self.layer_thickness
    
    def calculate_layers_from_thickness(self, thickness):
        """Calculate number of myelin layers based on thickness"""
        return max(0, round(thickness / self.layer_thickness))
    
    def calculate_static_myelin_index(self, cell_type='pyramidal'):
        ct = cell_type if cell_type else self.cell_type
        L = int(round(self.layers)) if getattr(self, 'layers', None) is not None else 2
        return layers_to_quandt_davis_myelin_index(L, ct)

class MyelinDynamics:
    def __init__(self, state='normal'):
        self.state = state
        self.params = MYELIN_DYNAMICS[state]
        # Revision: None = the myelin parameters follow the five phases (Section 6); otherwise they are held at one fixed
        # value for the whole run (static networks of Section 5): ('phase', name) or ('level', wraps_pyramidal, wraps_interneuron).
        self.hold = _rev_flags.myelin_hold()
        self.simulation_params = SIMULATION_PARAMS
        self.phase_times = self.get_phase_times(SIMULATION_PARAMS['total_time'])
        
        # Initialize tracking data
        self.tracked_neuron_data = {
            'pyramidal': {
                'thickness': [],
                'num_layers': [],
                'g_ratio': [],
                'myelin_index': [],
                'phase_dynamics_index': [],
                'time': []
            },
            'interneuron': {
                'thickness': [],
                'num_layers': [],
                'g_ratio': [],
                'myelin_index': [],
                'phase_dynamics_index': [],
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
            
        print("Initialized MyelinDynamics with tracking enabled")

    def get_phase_times(self, total_time):
        """Dynamically generate phase times to avoid KeyError"""
        return {
            'initial_phase': self.params.get('initial_phase', total_time * 0.2),
            'degradation_phase': self.params.get('degradation_phase', total_time * 0.2),
            'minimum_phase': self.params.get('minimum_phase', total_time * 0.2),
            'recovery_phase': self.params.get('recovery_phase', total_time * 0.2),
            'final_phase': total_time - (total_time * 0.2 * 4)
        }

    def get_statistics(self):
        """Get statistical data of myelin dynamics"""
        # Build statistical data with myelin_index and time_points
        # Get myelin_index data from tracked_neuron_data
        myelin_index_data = []
        time_points_data = []
        
        # First, try to get data from pyramidal neurons
        if self.tracked_neuron_data['pyramidal']['myelin_index']:
            myelin_index_data = self.tracked_neuron_data['pyramidal']['myelin_index']
            time_points_data = self.tracked_neuron_data['pyramidal']['time']
        # If no data from pyramidal neurons, try to get from interneurons
        elif self.tracked_neuron_data['interneuron']['myelin_index']:
            myelin_index_data = self.tracked_neuron_data['interneuron']['myelin_index']
            time_points_data = self.tracked_neuron_data['interneuron']['time']
        
        # If still no data found, generate some basic myelin_index data
        if not myelin_index_data and self.phase_times:
            # Generate 100 time points
            total_time = sum(self.phase_times.values())
            time_points_data = np.linspace(0, total_time, 100)
            
            # Calculate myelin_index for each time point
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
            # Add myelin_index and time_points statistical data
            'myelin_index': myelin_index_data,
            'time_points': time_points_data
        }
    
    def calculate_myelin_parameters(self, time_point, cell_type=None, is_tracked_neuron=False, force_phase=None):
        """Calculate myelin parameters at a specific time point.

        Revision: ``force_phase`` ('initial', 'minimum' or 'final') draws as in that phase whatever the time; the geometry of
        the axon is built with force_phase='initial' (as the dynamic run does at t = 0).  With self.hold set (NIMG_REV_MYELIN_HOLD) the
        draws of every call follow the held phase / level instead of the time.  Without either, nothing changes: the same
        random numbers are drawn in the same order."""
        self.current_time = time_point

        MAX_LAYERS = {'pyramidal': 16, 'interneuron': 8}

        if self.state == 'csds':
            phase_times = self.phase_times
            initial_end = phase_times['initial_phase']
            degradation_end = initial_end + phase_times['degradation_phase']
            minimum_end = degradation_end + phase_times['minimum_phase']
            recovery_end = minimum_end + phase_times['recovery_phase']
            final_end = recovery_end + phase_times['final_phase']

            # Revision: a requested phase (force_phase, or the held phase / level) replaces the choice by time
            _hold = getattr(self, 'hold', None)
            _req_phase = force_phase
            if _req_phase is None and _hold is not None:
                _req_phase = _hold[1] if _hold[0] == 'phase' else 'initial'
            _level_wraps = None
            if force_phase is None and _hold is not None and _hold[0] == 'level':
                _level_wraps = int(_hold[2] if cell_type == 'interneuron' else _hold[1])

            # Determine the current phase based on time and set corresponding base value and jitter standard deviation
            if _req_phase is not None:
                current_phase = _req_phase
                if _req_phase == 'minimum':
                    base_index = get_myelin_index_min(self.params, cell_type if cell_type else 'pyramidal')
                    jitter_std = 0.02
                elif _req_phase == 'final':
                    base_index = self.params.get('myelin_index_recovery', 1.0)
                    jitter_std = 0.05
                else:  # 'initial'
                    base_index = self.params.get('myelin_index_start', 1.0)
                    jitter_std = 0.05
            elif time_point < initial_end:
                current_phase = 'initial'
                base_index = self.params.get('myelin_index_start', 1.0)
                jitter_std = 0.05  # Slight jitter in the initial phase
            elif time_point < degradation_end:
                current_phase = 'degradation'
                progress = (time_point - initial_end) / phase_times['degradation_phase']
                idx_min = get_myelin_index_min(self.params, cell_type if cell_type else 'pyramidal')
                decay_rate = -np.log(idx_min)
                base_index = self.params.get('myelin_index_start', 1.0) * np.exp(-decay_rate * progress)
                jitter_std = 0.05
            elif time_point < minimum_end:
                current_phase = 'minimum'
                base_index = get_myelin_index_min(self.params, cell_type if cell_type else 'pyramidal')
                jitter_std = 0.02  # More stable in the minimum phase, but allow slight jitter
            elif time_point < recovery_end:
                current_phase = 'recovery'
                progress = (time_point - minimum_end) / phase_times['recovery_phase']
                min_index = get_myelin_index_min(self.params, cell_type if cell_type else 'pyramidal')
                max_index = self.params.get('myelin_index_recovery', 1.0)
                # Use logarithmic recovery mapping, using a simple logarithmic function here
                a = 5  # Adjustment coefficient for recovery curve
                base_index = min_index + (max_index - min_index) * np.log(1 + a * progress) / np.log(1 + a)
                jitter_std = 0.03
            else:
                current_phase = 'final'
                base_index = self.params.get('myelin_index_recovery', 1.0)
                jitter_std = 0.05

            # Add random jitter: Allow slight random fluctuations within each phase
            if ENABLE_BIOLOGICAL_NOISE:
                jitter_factor = 1 + np.random.normal(0, jitter_std)
            else:
                jitter_factor = 1.0
            adjusted_index = base_index * jitter_factor
            idx_min_clip = get_myelin_index_min(self.params, cell_type if cell_type else 'pyramidal')
            adjusted_index = np.clip(adjusted_index, idx_min_clip, 1.0)

            # Myelin thickness calculation: Depends on adjusted_index in a non-linear way, with some jitter added
            base_thickness = self.params.get('thickness_mean', 0.1)
            if ENABLE_BIOLOGICAL_NOISE:
                thickness_variation = np.random.normal(0, self.params.get('thickness_std', 0.02))
            else:
                thickness_variation = 0.0
            phase_thickness_factors = {
                'initial': 1.0,
                'degradation': np.exp(-2 * (1 - adjusted_index)),
                'minimum': 0.6,
                'recovery': 1 - np.exp(-2 * adjusted_index),
                'final': 1.0
            }
            thickness = base_thickness * (adjusted_index ** 1.5) * phase_thickness_factors[current_phase] * (
                        1 + thickness_variation)
            thickness = np.clip(thickness, 0.01, 0.3)

            # Adjust thickness based on cell type
            if cell_type == 'pyramidal':
                thickness *= 1.2  # Thicker myelin in pyramidal cells
            elif cell_type == 'interneuron':
                thickness *= 0.8  # Thinner myelin in interneurons

            # Myelin layer calculation: Map adjusted_index continuously to the corresponding layer range in each phase, then add integer random fluctuation
            if cell_type == 'pyramidal':
                phase_layer_ranges = {
                    'initial': (10, 16),
                    'degradation': (3, 10),
                    'minimum': (2, 3),
                    'recovery': (3, 10),
                    'final': (10, 16)
                }
            elif cell_type == 'interneuron':
                phase_layer_ranges = {
                    'initial': (5, 8),
                    'degradation': (2, 5),
                    'minimum': (2, 2),
                    'recovery': (2, 6),
                    'final': (5, 8)
                }
            else:
                phase_layer_ranges = {
                    'initial': (10, 16),
                    'degradation': (3, 10),
                    'minimum': (2, 3),
                    'recovery': (3, 10),
                    'final': (10, 16)
                }
            layer_range = phase_layer_ranges[current_phase]
            if _level_wraps is not None:
                # Revision (dose-response of Section 5): the wrap number is held at a given level L; the draw is the one of the
                # phases, L + randint(-1, 2), limited to L-1 ... L+1 (and to 2 ... maximum); an interneuron at level 2 is fixed at 2
                # as in the minimum phase.
                _lmax = 8 if cell_type == 'interneuron' else 16
                layer_range = (_level_wraps, _level_wraps) if (cell_type == 'interneuron' and _level_wraps == 2) else \
                    (max(2, _level_wraps - 1), min(_lmax, _level_wraps + 1))
            # Use exponential mapping to get a continuous value
            base_layers = layer_range[0] + (layer_range[1] - layer_range[0]) * (1 - np.exp(-3 * adjusted_index))
            base_layers = int(np.round(base_layers))
            if _level_wraps is not None:
                base_layers = _level_wraps
            # Revision (NIMG_REV_S6_CONTINUOUS_WRAPS=1): in the degradation and recovery phases the wrap number is the
            # nearest integer to the value that corresponds to the index, as in Section 4, instead of a position in a phase range.
            # The initial, minimum and final phases and all random draws are unchanged.
            if (_level_wraps is None and current_phase in ('degradation', 'recovery')
                    and os.environ.get('NIMG_REV_S6_CONTINUOUS_WRAPS', '').strip() == '1'):
                _ct = cell_type if cell_type in MAX_LAYERS else 'pyramidal'
                base_layers = quandt_davis_myelin_index_to_layers(adjusted_index, _ct)
                layer_range = (2, MAX_LAYERS[_ct])
            layer_oscillation = int(np.random.randint(-1, 2)) if ENABLE_BIOLOGICAL_NOISE else 0
            num_layers = base_layers + layer_oscillation
            num_layers = int(np.clip(num_layers, layer_range[0], layer_range[1]))

            if cell_type in MAX_LAYERS:
                num_layers = min(num_layers, MAX_LAYERS[cell_type])
                if is_tracked_neuron:
                    print(f"{cell_type.capitalize()} neuron - Phase: {current_phase}, Original layers: {base_layers}, "
                          f"Adjusted layers: {num_layers}, Phase dynamics index: {adjusted_index:.3f}")

        else:
            # normal state: Use smaller random oscillation
            if ENABLE_BIOLOGICAL_NOISE:
                base_oscillation = np.exp(-0.5 * np.random.normal(0, 0.1))
            else:
                base_oscillation = 1.0
            fast_osc = 0.02 * np.sin(2 * np.pi * time_point / 100)
            medium_osc = 0.03 * np.sin(2 * np.pi * time_point / 500)
            slow_osc = 0.04 * np.sin(2 * np.pi * time_point / 1000)
            total_oscillation = (fast_osc + medium_osc + slow_osc) * base_oscillation
            jitter_std = 0.03
            if ENABLE_BIOLOGICAL_NOISE:
                jitter_factor = 1 + np.random.normal(0, jitter_std)
            else:
                jitter_factor = 1.0
            adjusted_index = self.params.get('myelin_index', 1.0) * base_oscillation * jitter_factor
            adjusted_index = np.clip(adjusted_index, 0.8, 1.0)  
            base_thickness = self.params.get('thickness_mean', 0.1)
            thickness = base_thickness * (adjusted_index ** 1.2)
            thickness = np.clip(thickness, 0.08, 0.15)

            # Adjust thickness based on cell type
            if cell_type == 'pyramidal':
                thickness *= 1.2
            elif cell_type == 'interneuron':
                thickness *= 0.8

            if cell_type == 'pyramidal':
                base_layers = 16
                max_layers = 16
            elif cell_type == 'interneuron':
                base_layers = 6
                max_layers = 8
            else:
                base_layers = self.params.get('num_layers', 14)
                max_layers = 16
            num_layers = int(np.round(base_layers * (adjusted_index ** 0.5)))
            num_layers = int(np.clip(num_layers, 2, max_layers))

            current_phase = 'normal'

        # Calculate g_ratio based on fixed axon diameter
        axon_diameter = 1.0
        myelin_diameter = axon_diameter + 2 * thickness
        g_ratio = axon_diameter / myelin_diameter

        ct_for_qd = cell_type if cell_type in ('pyramidal', 'interneuron') else 'pyramidal'
        qd_myelin_index = layers_to_quandt_davis_myelin_index(num_layers, ct_for_qd)
        qd_myelin_index = apply_bounded_myelin_index_noise(qd_myelin_index)

        # If it's a tracked neuron, record data
        if is_tracked_neuron and cell_type in ['pyramidal', 'interneuron']:
            self.tracked_neuron_data[cell_type].setdefault('phase_dynamics_index', [])
            self.tracked_neuron_data[cell_type]['thickness'].append(thickness)
            self.tracked_neuron_data[cell_type]['num_layers'].append(num_layers)
            self.tracked_neuron_data[cell_type]['g_ratio'].append(g_ratio)
            self.tracked_neuron_data[cell_type]['myelin_index'].append(qd_myelin_index)
            self.tracked_neuron_data[cell_type]['phase_dynamics_index'].append(float(adjusted_index))
            self.tracked_neuron_data[cell_type]['time'].append(time_point)
            
            # Print debugging information
            if len(self.tracked_neuron_data[cell_type]['time']) % 100 == 0:
                print(f"Recorded {cell_type} myelin data at {time_point}ms: thickness={thickness:.3f}, layers={num_layers}")

            # Update statistical data
            self.statistics[cell_type]['thickness'].append(thickness)
            self.statistics[cell_type]['num_layers'].append(num_layers)
            self.statistics[cell_type]['g_ratio'].append(g_ratio)
            self.statistics[cell_type]['time'].append(time_point)

        return thickness, num_layers, g_ratio, qd_myelin_index
    
    def get_myelin_index(self, time_point=None):
        """Get current myelin index with proper phase handling"""
        if time_point is None:
            time_point = self.current_time
            
        # In csds state, calculate from phase times
        if self.state == 'csds':
            phase_times = self.phase_times
            initial_end = phase_times['initial_phase']
            degradation_end = initial_end + phase_times['degradation_phase']
            minimum_end = degradation_end + phase_times['minimum_phase']
            recovery_end = minimum_end + phase_times['recovery_phase']
            
            # Determine myelin index based on current time
            if time_point < initial_end:
                # Initial phase: Slight fluctuations around 1.0, no downward trend
                base_value = self.params.get('myelin_index_start', 1.0)
                random_noise = (
                    np.random.normal(0, 0.01) if ENABLE_BIOLOGICAL_NOISE else 0.0
                )
                return np.clip(base_value + random_noise, 0.95, 1.0)  
                
            elif time_point < degradation_end:
                # Degradation phase: Exponential decay (faster decay)
                progress = (time_point - initial_end) / phase_times['degradation_phase']
                start_value = self.params.get('myelin_index_start', 1.0)
                min_value = get_myelin_index_min(self.params, 'pyramidal')
                # Very gentle exponential decay for smooth degradation
                decay_rate = 5.0  # Further reduced decay rate for much more gradual degradation
                result = start_value * np.exp(-decay_rate * progress) + min_value * (1 - np.exp(-decay_rate * progress))
                return np.clip(result, 0.0, 1.0)  
                
            elif time_point < minimum_end:
                # Minimum phase: Stable around the minimum value
                base_value = get_myelin_index_min(self.params, 'pyramidal')
                random_noise = (
                    np.random.normal(0, 0.005) if ENABLE_BIOLOGICAL_NOISE else 0.0
                )
                return np.clip(base_value + random_noise, 0.1, 0.15)
                
            elif time_point < recovery_end:
                # Recovery phase: Logarithmic recovery (more obvious recovery curve)
                progress = (time_point - minimum_end) / phase_times['recovery_phase']
                min_value = get_myelin_index_min(self.params, 'pyramidal')
                max_value = self.params.get('myelin_index_recovery', 0.9)  # Recovery to 90%
                # Logarithmic recovery: Enhanced for faster recovery
                recovery_factor = np.log(1 + 8 * progress) / np.log(9)  # Faster recovery curve
                result = min_value + (max_value - min_value) * recovery_factor
                return np.clip(result, 0.0, 1.0)  # Ensure it doesn't exceed 1.0
                
            else:
                # Final phase: Stable around the recovery value
                base_value = self.params.get('myelin_index_recovery', 1.0)
                random_noise = (
                    np.random.normal(0, 0.008) if ENABLE_BIOLOGICAL_NOISE else 0.0
                )
                return np.clip(base_value + random_noise, 0.85, 1.0)
        else:
            # Return fixed value in normal state
            result = self.params.get('myelin_index', 1.0)
            
        # Add final safety check and debugging output
        if result > 1.0:
            print(f"Warning: Myelin index {result:.3f} > 1.0 at time {time_point}ms, clipping to 1.0")
            result = 1.0
        elif result < 0.0:
            print(f"Warning: Myelin index {result:.3f} < 0.0 at time {time_point}ms, clipping to 0.0")
            result = 0.0
            
        return result
    
    def get_tracked_neuron_data(self, cell_type=None):
        """Get tracked neuron data, including myelin change history"""
        # Check if there is tracking data
        has_pyr_data = (len(self.tracked_neuron_data['pyramidal'].get('time', [])) > 0 and 
                        len(self.tracked_neuron_data['pyramidal'].get('g_ratio', [])) > 0)
        has_inter_data = (len(self.tracked_neuron_data['interneuron'].get('time', [])) > 0 and 
                         len(self.tracked_neuron_data['interneuron'].get('g_ratio', [])) > 0)
        
        # If there is no enough tracking data, return placeholder message
        if not has_pyr_data and not has_inter_data:
            print("WARNING: No real myelin tracking data available for visualization.")
            return {"error": "No myelin tracking data can be visualized"}
        
        # Format existing data to match the required format
        result = {}
        for cell_type_key in ['pyramidal', 'interneuron']:
            if ((cell_type_key == 'pyramidal' and has_pyr_data) or 
                (cell_type_key == 'interneuron' and has_inter_data)):
                result[cell_type_key] = {
                    'time_points': self.tracked_neuron_data[cell_type_key]['time'],
                    'thickness': self.tracked_neuron_data[cell_type_key]['thickness'],
                    'num_layers': self.tracked_neuron_data[cell_type_key]['num_layers'],
                    'g_ratio': self.tracked_neuron_data[cell_type_key]['g_ratio'],
                    'myelin_index': self.tracked_neuron_data[cell_type_key].get('myelin_index', []),
                    'phase_dynamics_index': self.tracked_neuron_data[cell_type_key].get(
                        'phase_dynamics_index', []
                    ),
                }
        
        # If cell_type is specified, return only that type of data
        if cell_type and cell_type in result:
            return {cell_type: result[cell_type]}
        
        # Return all tracking data
        return result

    def _generate_simulated_tracking_data_DISABLED_FOR_ACADEMIC_INTEGRITY(self):
        """Generate simulated myelin tracking data for visualization"""
        # Get phase time points
        total_time = 2000  # 2000ms simulation
        phase_times = self.get_phase_times(total_time)
        
        # Create time point array (every 50ms)
        time_points = np.arange(0, total_time, 50)
        
        # Create data for pyramidal and interneurons
        cell_types = ['pyramidal', 'interneuron']
        result = {}
        
        for cell_type in cell_types:
            # Base values
            base_thickness = 0.5 if cell_type == 'pyramidal' else 0.3
            base_num_layers = 10 if cell_type == 'pyramidal' else 6
            base_g_ratio = 0.75 if cell_type == 'pyramidal' else 0.8
            
            # Create array to store values
            thickness_values = []
            num_layers_values = []
            g_ratio_values = []
            
            # Fill values based on phase
            for t in time_points:
                # Determine current phase
                current_phase = "initial_phase"
                for phase, (start, end) in phase_times.items():
                    if start <= t <= end:
                        current_phase = phase
                        break
                
                # Adjust values based on phase
                if current_phase == "initial_phase":
                    # Initial phase - normal value
                    thickness = base_thickness
                    num_layers = base_num_layers
                    g_ratio = base_g_ratio
                elif current_phase == "degradation_phase":
                    # Degradation phase - myelin thins, g-ratio increases
                    progress = (t - phase_times["degradation_phase"][0]) / (phase_times["degradation_phase"][1] - phase_times["degradation_phase"][0])
                    thickness = base_thickness * (1 - 0.3 * progress)
                    num_layers = max(2, int(base_num_layers * (1 - 0.3 * progress)))
                    g_ratio = min(0.95, base_g_ratio + 0.15 * progress)
                elif current_phase == "minimum_phase":
                    # Minimum phase - thinnest myelin
                    thickness = base_thickness * 0.7
                    num_layers = max(2, int(base_num_layers * 0.7))
                    g_ratio = min(0.95, base_g_ratio + 0.15)
                elif current_phase == "recovery_phase":
                    # Recovery phase - myelin gradually thickens
                    progress = (t - phase_times["recovery_phase"][0]) / (phase_times["recovery_phase"][1] - phase_times["recovery_phase"][0])
                    thickness = base_thickness * (0.7 + 0.3 * progress)
                    num_layers = max(2, int(base_num_layers * (0.7 + 0.3 * progress)))
                    g_ratio = base_g_ratio + 0.15 * (1 - progress)
                else:  # final_phase
                    # Final phase - back to normal
                    thickness = base_thickness
                    num_layers = base_num_layers
                    g_ratio = base_g_ratio
                
                # Add some random fluctuations
                thickness += np.random.normal(0, 0.01)
                num_layers = max(2, int(num_layers + np.random.randint(-1, 2)))
                g_ratio = min(0.95, max(0.65, g_ratio + np.random.normal(0, 0.01)))
                
                # Store values
                thickness_values.append(thickness)
                num_layers_values.append(num_layers)
                g_ratio_values.append(g_ratio)
            
            # Save data
            result[cell_type] = {
                'time_points': time_points,
                'thickness': thickness_values,
                'num_layers': num_layers_values,
                'g_ratio': g_ratio_values
            }
        
        return result

class MyelinatedAxon:
    """Myelinated axon class, managing axon's myelin parameters and history"""

    def __init__(self, section, num_layers, thickness, g_ratio):
        """Initialize myelinated axon
        
        Args:
            section: NEURON Section object
            num_layers: Number of myelin layers
            thickness: Myelin thickness (μm)
            g_ratio: Axon diameter / total diameter ratio
        """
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
        
        # Nature/Science style color scheme
        self.style = {
            'colors': {
                'node': '#E64B35',      # Red
                'paranode': '#4DBBD5',   # Blue
                'juxtaparanode': '#00A087',  # Green
                'internode': '#3C5488',  # Dark blue
                'background': '#F0F0F0'  # Light gray background
            },
            'noise_levels': {
                'node': {'mean': 1.0, 'std': 0.15, 'temporal_std': 0.08},
                'paranode': {'mean': 1.0, 'std': 0.12, 'temporal_std': 0.06},
                'juxtaparanode': {'mean': 1.0, 'std': 0.10, 'temporal_std': 0.05},
                'internode': {'mean': 1.0, 'std': 0.08, 'temporal_std': 0.04}
            }
        }
        
        # Initialize random number generator
        # Revision: this generator only feeds the "channel noise" drawn onto the channel /
        # conductance profile figures (it never reaches a NEURON parameter).  It was unseeded;
        # with a network seed it is (network seed, 8, running number of the axon), so that two
        # runs with the same seeds write identical figure data.
        if _REV_STATE.get('network_seed') is not None:
            _k = int(_REV_STATE.get('_axon_counter', 0))
            _REV_STATE['_axon_counter'] = _k + 1
            self.rng = np.random.default_rng([int(_REV_STATE['network_seed']), 8, _k])
        else:
            self.rng = np.random.default_rng()
        
        # Initialize channel noise
        self._initialize_channel_noise()
        if not ENABLE_BIOLOGICAL_NOISE:
            for region in list(self.channel_noise.keys()):
                n = len(self.channel_noise[region]["spatial"])
                self.channel_noise[region]["spatial"] = np.ones(n, dtype=float)
                self.channel_noise[region]["temporal_base"] = np.zeros(n, dtype=float)
                self.channel_noise[region]["current"] = np.ones(n, dtype=float)
        
        # Record initial parameters
        self.update_parameters(0, thickness, num_layers, g_ratio)

    def _initialize_channel_noise(self):
        """Initialize channel noise, including spatial and temporal correlation"""
        # Spatial correlation parameters
        correlation_length = 5.0  # μm
        nseg = self.section.nseg
        
        # Generate noise for each region
        self.channel_noise = {}
        for region, params in self.style['noise_levels'].items():
            # Generate spatial noise
            spatial_noise = self._generate_spatial_noise(
                nseg, params['std'], correlation_length)
            
            # Generate temporal noise base
            temporal_base = self._generate_temporal_noise_base(
                nseg, params['temporal_std'])
            
            self.channel_noise[region] = {
                'spatial': spatial_noise,
                'temporal_base': temporal_base,
                'current': spatial_noise  # Initial value set to spatial noise
            }

    def _generate_spatial_noise(self, length, std, correlation_length):
        """Generate spatially correlated noise"""
        # Generate white noise
        white_noise = self.rng.normal(0, std, length)
        
        # Create Gaussian smoothing kernel
        dx = self.section.L / length
        kernel_size = int(correlation_length / dx)
        if kernel_size % 2 == 0:
            kernel_size += 1
        x = np.linspace(-correlation_length/2, correlation_length/2, kernel_size)
        kernel = np.exp(-x**2 / (2 * (correlation_length/4)**2))
        kernel = kernel / np.sum(kernel)
        
        # Apply smoothing
        correlated_noise = np.convolve(white_noise, kernel, mode='same')
        return 1.0 + correlated_noise

    def _generate_temporal_noise_base(self, length, std):
        """Generate temporal noise base"""
        return self.rng.normal(0, std, length)

    def update_parameters(self, time_point, thickness, num_layers, g_ratio):
        """Update axon parameters and record history"""
        # Check for significant changes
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
            
            # Update channel noise
            self._update_channel_noise(time_point)

    def _update_channel_noise(self, time_point):
        """Update channel noise, adding temporal correlation"""
        if not ENABLE_BIOLOGICAL_NOISE:
            return
        for region in self.channel_noise.keys():
            # Get base noise
            spatial = self.channel_noise[region]['spatial']
            temporal = self.channel_noise[region]['temporal_base']
            
            # Generate new temporal noise
            new_temporal = self.rng.normal(
                0, 
                self.style['noise_levels'][region]['temporal_std'],
                len(temporal)
            )
            
            # Update temporal noise base
            self.channel_noise[region]['temporal_base'] = (
                0.7 * temporal + 0.3 * new_temporal
            )
            
            # Combine spatial and temporal noise
            combined_noise = (
                spatial * (1.0 + self.channel_noise[region]['temporal_base'])
            )
            
            # Store current noise
            self.channel_noise[region]['current'] = combined_noise

    def get_channel_conductance(self, position):
        """Get channel conductance at specific position, including noise
        
        Args:
            position: Distance from the axon starting point (μm)
            
        Returns:
            tuple: (na_conductance, k_conductance) Conductance values with noise
        """
        # Determine position type
        position_type = self._determine_position_type(position)
        
        # Get segment index for this position
        seg_index = int(position / self.section.L * self.section.nseg)
        seg_index = min(seg_index, self.section.nseg - 1)
        
        # Get noise factor
        noise_factor = self.channel_noise[position_type]['current'][seg_index]
        
        # Calculate base conductance
        if position_type == 'node':
            na_base = 120.0
            k_base = 36.0
        elif position_type == 'paranode':
            na_base = 36.0
            k_base = 10.8
        elif position_type == 'juxtaparanode':
            na_base = 10.0
            k_base = 80.0
        else:  # internode
            myelin_factor = 1.0 / (self.thickness * self.num_layers + 1)
            na_base = 5.0 * myelin_factor
            k_base = 10.0 * myelin_factor
        
        # Apply noise and return result
        return na_base * noise_factor, k_base * noise_factor

    def _determine_position_type(self, position):
        """Determine the type of position on the axon"""
        internode_length = 150  # μm - CNS appropriate value
        node_width = 1.0       # μm
        paranodal_width = 5.0  # μm
        juxtaparanodal_width = 10.0  # μm
        
        # Find the nearest node position
        node_positions = np.arange(0, self.section.L, internode_length)
        dist_to_nodes = np.abs(position - node_positions)
        min_dist = np.min(dist_to_nodes)
        
        if min_dist < node_width/2:
            return 'node'
        elif min_dist < node_width/2 + paranodal_width:
            return 'paranode'
        elif min_dist < node_width/2 + paranodal_width + juxtaparanodal_width:
            return 'juxtaparanode'
        else:
            return 'internode'

    def get_style(self):
        """Get style settings"""
        return self.style


def add_myelin(soma, cell_type, myelin_manager, is_tracked=False, morphology_sections=None):
    """Improved myelinated axon addition function, respecting original morphology
    Args:
        soma: Section object of the neuron soma
        cell_type: Cell type ('pyramidal' or 'interneuron')
        myelin_manager: MyelinDynamics instance
        is_tracked: Whether the neuron is being tracked
        morphology_sections: All neuron sections created from SWC
    Returns:
        MyelinatedAxon object or None
    """
    if cell_type not in ['pyramidal', 'interneuron']:
        return None

    # Calculate initial parameters
    # Revision: the geometry of the axon is always the one of the initial phase (the dynamic run draws it at t = 0, and the
    # chain is not rebuilt later), also when the myelin parameters are held at another phase or level (NIMG_REV_MYELIN_HOLD).
    thickness, num_layers, g_ratio, myelin_index = myelin_manager.calculate_myelin_parameters(
        0, cell_type=cell_type, is_tracked_neuron=is_tracked, force_phase='initial')

    if morphology_sections:
        _apply_s3_ais_to_sections(
            morphology_sections, cell_type, num_layers, myelin_manager=myelin_manager
        )

    # 🔄 CRITICAL FIX: Handle 0 layers (unmyelinated axon) separately
    # Unmyelinated axons should have HH mechanism everywhere (continuous conduction)
    if num_layers == 0:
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
            axon.nseg = 10
            axon.connect(soma(1))
            axon_sections = [axon]
            main_axon = axon
            is_artificial_axon = True
        else:
            main_axon = sorted(axon_sections, key=lambda sec: sec.L, reverse=True)[0]
            is_artificial_axon = False
        
        # Apply HH mechanism to all segments (unmyelinated = continuous conduction)
        for axon in axon_sections:
            axon.insert('hh')
            for seg in axon:
                # Use reduced sodium density for unmyelinated axons (slower continuous conduction)
                if cell_type == 'interneuron':
                    seg.gnabar_hh = 0.10 * NON_SOMA_NA_SCALE_INTERNEURON  # Reduced from 1.2 for continuous conduction
                    seg.gkbar_hh = AXON_NODE_PARAMETERS['interneuron']['gkbar']
                    seg.gl_hh = AXON_NODE_PARAMETERS['interneuron']['gl']
                else:  # pyramidal
                    seg.gnabar_hh = 0.8 * NON_SOMA_NA_SCALE_PYRAMIDAL  # Reduced from 1.0 for continuous conduction
                    seg.gkbar_hh = AXON_NODE_PARAMETERS['pyramidal']['gkbar']
                    seg.gl_hh = AXON_NODE_PARAMETERS['pyramidal']['gl']
                seg.cm = 1.0  # Standard membrane capacitance
        
        # Create MyelinatedAxon object (even though unmyelinated)
        myelinated_axon = MyelinatedAxon(main_axon, 0, 0.0, 1.0)
        myelinated_axon.cell_type = cell_type
        myelinated_axon.is_tracked = is_tracked
        myelinated_axon.all_axon_sections = axon_sections
        myelinated_axon.is_artificial = is_artificial_axon
        return myelinated_axon

    params = MYELIN_PARAMETERS[SIMULATION_STATE].copy()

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
        # 1. Sort by length
        sorted_axons = sorted(axon_sections, key=lambda sec: sec.L, reverse=True)

        # 2. Try to find an axon segment with reasonable length
        main_axon = None
        for sec in sorted_axons:
            if sec.L >= 20 and sec.diam <= 3 and sec.L / sec.diam >= 5:
                main_axon = sec
                break

        # 3. If no ideal axon segment, use the longest
        if main_axon is None:
            main_axon = sorted_axons[0]

        # Mark using original axon
        is_artificial_axon = False

    # Revision (NIMG_REV_FIXED_AXON=1): the cell was imported with its reconstructed initial
    # segment only; the chain is laid out along the reconstructed main axon (see below).
    _rev_rec = _rev_registry.get(soma) if _rev_flags.fixed_axon() else None
    if _rev_rec is not None and (_rev_rec.ais is None or _rev_rec.axon_path is None):
        _rev_rec = None

    coeff = 30.0 if cell_type == 'interneuron' else 80.0
    if _rev_rec is not None:
        # axon calibre = mean diameter of the reconstructed axon (the d of L = k d; as Section_3/5)
        axon_diam = float(max(_rev_rec.stats.get('axon_mean_diam', 1.0), 0.1))
    else:
        axon_diam = float(max(main_axon.diam, 0.1))
    base_internode = coeff * axon_diam
    params['internode_length'] = _s3_scaled_internode_length(
        base_internode, axon_diam, num_layers, thickness
    )

    # Q-D model basic parameters (different membrane capacitance and ion conductance based on cell type)
    # 🔄 CRITICAL FIX: Use same parameters as Section_3 for consistency
    if cell_type == 'interneuron':
        C_m = 1.0  # Interneuron membrane capacitance (μF/cm²)
        g_i = 3e-5  # Interneuron ion conductance (S/cm²) - 0.3 mS/cm², myelin section low leak conductance
    else:  # pyramidal
        C_m = 1.0   # Pyramidal membrane capacitance (μF/cm²)
        g_i = 3e-4  # Pyramidal ion conductance (S/cm²) - 3 mS/cm², myelin section low leak conductance

    if _rev_rec is not None:
        # soma -> reconstructed initial segment -> (node, internode) x n -> terminal node, laid out
        # along the reconstructed main axon.  The geometry is fixed by the wrap count at t = 0 (as
        # in the baseline); update_myelin_parameters changes the electrical parameters only and
        # recognises nodes and internodes by the section names used here.
        _chain = _rev_chain.build_chain(
            _rev_rec.ais, _rev_rec.axon_path,
            start_arc=float(_rev_rec.axon_path.get('ais_end_arc', 0.0)),
            node_len=float(params['node_length']),
            internode_len=float(params['internode_length']),
            diam=axon_diam,
            node_name=lambda _i: f'axon_node_{_i}_{soma.name()}',
            internode_name=lambda _i: f'axon_internode_{_i}_{soma.name()}',
            total_length=_rev_flags.chain_length_um(), fit=_rev_flags.chain_fit(),
        )
        chain_secs = list(_chain['sections'])
        _rev_rec.chain = chain_secs
        _rev_rec.chain_info = {k: _chain[k] for k in (
            'n_pairs', 'internode_len', 'node_len', 'diam', 'length', 'start_arc', 'rel_adjust',
            'nominal_internode_len', 'fit', 'last_section_is_node', 'last_internode_len')}
        _rev_rec.chain_info['num_layers_at_build'] = int(num_layers)
        _rev_rec.chain_info['ais_length'] = float(_rev_rec.ais.L)
        axon_sections = chain_secs
        main_axon = chain_secs[0]
        is_artificial_axon = True
    elif ENABLE_SECTIONAL_NODE_INTERNODE_CHAIN and main_axon is not None:
        try:
            total_len = float(max(main_axon.L, params['node_length'] + params['internode_length']))
            diam = float(max(main_axon.diam, 0.1))
            chain_secs = []
            cursor = 0.0
            idx = 0
            prev_sec = soma
            while cursor < total_len - 1e-9:
                node_len = min(float(params['node_length']), total_len - cursor)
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

                inter_len = min(float(params['internode_length']), total_len - cursor)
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
                axon_sections = chain_secs
                main_axon = chain_secs[0]
                is_artificial_axon = True
        except Exception as _e:
            print(f"[WARN] failed to build sectional node/internode chain: {type(_e).__name__}: {_e}")

    # Apply myelination to all axon segments
    # 🔄 CRITICAL FIX: Check if section contains any nodes first, then set mechanism for entire section
    # This matches Section_3 logic: one section = one mechanism (HH or pas)
    for axon in axon_sections:
        if ENABLE_SECTIONAL_NODE_INTERNODE_CHAIN:
            sec_name = axon.name().lower()
            is_node_sec = ('_node_' in sec_name) or sec_name.startswith('axon_node')
            if is_node_sec:
                safe_mechanism_switch(axon, 'hh')
                for seg in axon:
                    if num_layers == 0:
                        if cell_type == 'interneuron':
                            seg.gnabar_hh = 0.10 * NON_SOMA_NA_SCALE_INTERNEURON
                            seg.gkbar_hh = AXON_NODE_PARAMETERS['interneuron']['gkbar']
                            seg.gl_hh = AXON_NODE_PARAMETERS['interneuron']['gl']
                        else:
                            seg.gnabar_hh = 0.8 * NON_SOMA_NA_SCALE_PYRAMIDAL
                            seg.gkbar_hh = AXON_NODE_PARAMETERS['pyramidal']['gkbar']
                            seg.gl_hh = AXON_NODE_PARAMETERS['pyramidal']['gl']
                    else:
                        if cell_type == 'interneuron':
                            seg.gnabar_hh = AXON_NODE_PARAMETERS['interneuron']['gnabar'] * NON_SOMA_NA_SCALE_INTERNEURON
                            seg.gkbar_hh = AXON_NODE_PARAMETERS['interneuron']['gkbar']
                            seg.gl_hh = AXON_NODE_PARAMETERS['interneuron']['gl']
                        else:
                            seg.gnabar_hh = _effective_pyramidal_ranvier_gnabar(num_layers) * NON_SOMA_NA_SCALE_PYRAMIDAL
                            seg.gkbar_hh = AXON_NODE_PARAMETERS['pyramidal']['gkbar']
                            seg.gl_hh = AXON_NODE_PARAMETERS['pyramidal']['gl']
                    seg.cm = 1.0
            else:
                safe_mechanism_switch(axon, 'pas')
                for seg in axon:
                    denominator = myelin_index * num_layers + 1
                    seg.cm = C_m / denominator
                    seg.g_pas = g_i / denominator
                    seg.e_pas = -65
            continue

        # 🔄 CRITICAL FIX: For 0 layers, all sections should be nodes (HH mechanism everywhere)
        if num_layers == 0:
            contains_node = True  # Force all sections to be nodes
        else:
            # Check if this section contains any node positions
            # Calculate node positions based on internode_length
            contains_node = False
            current_pos = 0.0
            while current_pos < axon.L:
                # Check if node position is within this section
                node_start = current_pos
                node_end = current_pos + params['node_length']
                if node_end <= axon.L:
                    contains_node = True
                    break
                current_pos += params['node_length'] + params['internode_length']
        
        if contains_node:
            # Ranvier node (or unmyelinated axon) - use HH mechanism for entire section
            safe_mechanism_switch(axon, 'hh')
            
            # Set parameters for all segments in this section
            for seg in axon:
                # 🔄 CRITICAL FIX: For unmyelinated axons (0 layers), reduce sodium density
                if num_layers == 0:
                    # Unmyelinated axon: lower sodium density for slower continuous conduction
                    if cell_type == 'interneuron':
                        seg.gnabar_hh = 0.10 * NON_SOMA_NA_SCALE_INTERNEURON  # Reduced from 1.2 for continuous conduction
                        seg.gkbar_hh = AXON_NODE_PARAMETERS['interneuron']['gkbar']
                        seg.gl_hh = AXON_NODE_PARAMETERS['interneuron']['gl']
                    else:  # pyramidal
                        seg.gnabar_hh = 0.8 * NON_SOMA_NA_SCALE_PYRAMIDAL  # Reduced from 1.0 for continuous conduction
                        seg.gkbar_hh = AXON_NODE_PARAMETERS['pyramidal']['gkbar']
                        seg.gl_hh = AXON_NODE_PARAMETERS['pyramidal']['gl']
                else:
                    # Myelinated axon nodes: standard high density
                    if cell_type == 'interneuron':
                        seg.gnabar_hh = AXON_NODE_PARAMETERS['interneuron']['gnabar'] * NON_SOMA_NA_SCALE_INTERNEURON
                        seg.gkbar_hh = AXON_NODE_PARAMETERS['interneuron']['gkbar']
                        seg.gl_hh = AXON_NODE_PARAMETERS['interneuron']['gl']
                    else:  # pyramidal
                        seg.gnabar_hh = _effective_pyramidal_ranvier_gnabar(num_layers) * NON_SOMA_NA_SCALE_PYRAMIDAL
                        seg.gkbar_hh = AXON_NODE_PARAMETERS['pyramidal']['gkbar']
                        seg.gl_hh = AXON_NODE_PARAMETERS['pyramidal']['gl']
                seg.cm = 1.0  # Standard membrane capacitance at nodes
        else:
            # 🔄 CRITICAL FIX: Myelin segment should use pas mechanism (not HH)
            # Myelin segments are passive and should not have voltage-gated channels
            safe_mechanism_switch(axon, 'pas')
            
            # Set parameters for all segments in this section (all are internodes)
            for seg in axon:
                # Quandt and Davis model for myelinated internodes
                # Number of myelin wraps (w)
                myelin_wraps = num_layers
                
                # Myelination index (ι_my)
                my_index = myelin_index
                
                # Standard Q-D model formula: Ci = (2*π*axon_radius*internodal_distance*membrane_capacitance)/(myelin_index*layers + 1)
                # Note: NEURON will automatically handle geometric factors, here only need to calculate unit area membrane capacitance
                denominator = my_index * myelin_wraps + 1
                seg.cm = C_m / denominator
                
                # Standard Q-D model formula: g^i_l = (2*π*axon_radius*internodal_distance*internodal_membrane_conduction)/(myelin_index*layers + 1)
                # Note: NEURON will automatically handle geometric factors, here only need to calculate unit area conductance
                seg.g_pas = g_i / denominator
                seg.e_pas = -65

    # Create MyelinatedAxon object
    myelinated_axon = MyelinatedAxon(main_axon, num_layers, thickness, g_ratio)
    myelinated_axon.cell_type = cell_type  # Add cell_type attribute
    myelinated_axon.is_tracked = is_tracked  # Add tracking marker
    myelinated_axon.all_axon_sections = axon_sections  # Store all axon sections
    myelinated_axon.is_artificial = is_artificial_axon  # Mark if axon is artificially generated

    # No longer adjust visualization size
    if main_axon.L < 20 or main_axon.diam > 3 or main_axon.L / main_axon.diam < 5:
        print(
            f"Note: Axon {main_axon.name()} has suboptimal dimensions (L={main_axon.L:.2f}μm, D={main_axon.diam:.2f}μm, Ratio={main_axon.L / main_axon.diam:.2f})")

        # Save original dimensions, but no longer set different visualization parameters
        myelinated_axon.original_L = main_axon.L
        myelinated_axon.original_diam = main_axon.diam

    return myelinated_axon


def update_myelin_parameters(axon, myelin_manager, time_point, is_tracked=False):
    """Update axon's myelin parameters and record history
    
    Args:
        axon: MyelinatedAxon object
        myelin_manager: MyelinDynamics instance
        time_point: Current simulation time
        is_tracked: Whether this is a tracked neuron
    """
    # Calculate current parameters
    thickness, new_layers, g_ratio, myelin_index = myelin_manager.calculate_myelin_parameters(
        time_point, cell_type=axon.cell_type, is_tracked_neuron=is_tracked)
    
    # Update axon object
    axon.update_parameters(time_point, thickness, new_layers, g_ratio)
    
    # Get parameters for the current state
    params = MYELIN_PARAMETERS[SIMULATION_STATE]
    
    # Q-D model basic parameters (different membrane capacitance and ion conductance based on cell type)
    # 🔄 CRITICAL FIX: Use same parameters as Section_3 for consistency
    if axon.cell_type == 'interneuron':
        C_m = 1.0  # Interneuron membrane capacitance (μF/cm²)
        g_i = 3e-5  # Interneuron ion conductance (S/cm²) - 0.3 mS/cm², myelin section low leak conductance
    else:  # pyramidal
        C_m = 1.0   # Pyramidal membrane capacitance (μF/cm²)
        g_i = 3e-4  # Pyramidal ion conductance (S/cm²) - 3 mS/cm², myelin section low leak conductance

    # Update channel parameters on axon segments
    # 🔄 CRITICAL FIX: Check if section contains any nodes first, then set mechanism for entire section
    # This matches Section_3 logic: one section = one mechanism (HH or pas)
    for section in axon.all_axon_sections:
        if ENABLE_SECTIONAL_NODE_INTERNODE_CHAIN:
            sec_name = section.name().lower()
            is_node_sec = ('_node_' in sec_name) or sec_name.startswith('axon_node')
            if is_node_sec and axon.cell_type == 'pyramidal' and _rev_ca1.is_converted(section):
                # Revision (NIMG_REV_PYR_CHANNELS=ca1): the densities hh would get, on nax / kdr / pas
                _gna = (0.8 * NON_SOMA_NA_SCALE_PYRAMIDAL) if new_layers == 0 else (
                    _effective_pyramidal_ranvier_gnabar(new_layers) * NON_SOMA_NA_SCALE_PYRAMIDAL)
                _rev_ca1.set_node(section, _gna, AXON_NODE_PARAMETERS['pyramidal']['gkbar'],
                                  AXON_NODE_PARAMETERS['pyramidal']['gl'])
                for seg in section:
                    seg.cm = 1.0
                continue
            if is_node_sec:
                safe_mechanism_switch(section, 'hh')
                for seg in section:
                    if new_layers == 0:
                        if axon.cell_type == 'interneuron':
                            seg.gnabar_hh = 0.10 * NON_SOMA_NA_SCALE_INTERNEURON
                            seg.gkbar_hh = AXON_NODE_PARAMETERS['interneuron']['gkbar']
                            seg.gl_hh = AXON_NODE_PARAMETERS['interneuron']['gl']
                        else:
                            seg.gnabar_hh = 0.8 * NON_SOMA_NA_SCALE_PYRAMIDAL
                            seg.gkbar_hh = AXON_NODE_PARAMETERS['pyramidal']['gkbar']
                            seg.gl_hh = AXON_NODE_PARAMETERS['pyramidal']['gl']
                    else:
                        if axon.cell_type == 'interneuron':
                            seg.gnabar_hh = AXON_NODE_PARAMETERS['interneuron']['gnabar'] * NON_SOMA_NA_SCALE_INTERNEURON
                            seg.gkbar_hh = AXON_NODE_PARAMETERS['interneuron']['gkbar']
                            seg.gl_hh = AXON_NODE_PARAMETERS['interneuron']['gl']
                        else:
                            seg.gnabar_hh = _effective_pyramidal_ranvier_gnabar(new_layers) * NON_SOMA_NA_SCALE_PYRAMIDAL
                            seg.gkbar_hh = AXON_NODE_PARAMETERS['pyramidal']['gkbar']
                            seg.gl_hh = AXON_NODE_PARAMETERS['pyramidal']['gl']
                    seg.cm = 1.0
            else:
                safe_mechanism_switch(section, 'pas')
                for seg in section:
                    denominator = myelin_index * new_layers + 1.0
                    seg.cm = C_m / denominator
                    seg.g_pas = g_i / denominator
                    seg.e_pas = -65
            continue

        # 🔄 CRITICAL FIX: For 0 layers, all sections should be nodes (HH mechanism everywhere)
        if new_layers == 0:
            contains_node = True  # Force all sections to be nodes
        else:
            # Check if this section contains any node positions
            # Calculate node positions based on internode_length
            contains_node = False
            current_pos = 0.0
            while current_pos < section.L:
                # Check if node position is within this section
                node_start = current_pos
                node_end = current_pos + params['node_length']
                if node_end <= section.L:
                    contains_node = True
                    break
                current_pos += params['node_length'] + params['internode_length']
        
        if contains_node and axon.cell_type == 'pyramidal' and _rev_ca1.active():
            raise RuntimeError("NIMG_REV_PYR_CHANNELS=ca1 needs the sectional node/internode chain "
                               "(ENABLE_SECTIONAL_NODE_INTERNODE_CHAIN)")
        if contains_node:
            # Ranvier node (or unmyelinated axon) - use HH mechanism for entire section
            safe_mechanism_switch(section, 'hh')
            
            # Set parameters for all segments in this section
            for seg in section:
                # 🔄 CRITICAL FIX: For unmyelinated axons (0 layers), reduce sodium density
                if new_layers == 0:
                    # Unmyelinated axon: lower sodium density for slower continuous conduction
                    if axon.cell_type == 'interneuron':
                        seg.gnabar_hh = 0.10 * NON_SOMA_NA_SCALE_INTERNEURON  # Reduced from 1.2 for continuous conduction
                        seg.gkbar_hh = AXON_NODE_PARAMETERS['interneuron']['gkbar']
                        seg.gl_hh = AXON_NODE_PARAMETERS['interneuron']['gl']
                    else:  # pyramidal
                        seg.gnabar_hh = 0.8 * NON_SOMA_NA_SCALE_PYRAMIDAL  # Reduced from 1.0 for continuous conduction
                        seg.gkbar_hh = AXON_NODE_PARAMETERS['pyramidal']['gkbar']
                        seg.gl_hh = AXON_NODE_PARAMETERS['pyramidal']['gl']
                else:
                    # Myelinated axon nodes: standard high density
                    if axon.cell_type == 'interneuron':
                        seg.gnabar_hh = AXON_NODE_PARAMETERS['interneuron']['gnabar'] * NON_SOMA_NA_SCALE_INTERNEURON
                        seg.gkbar_hh = AXON_NODE_PARAMETERS['interneuron']['gkbar']
                        seg.gl_hh = AXON_NODE_PARAMETERS['interneuron']['gl']
                    else:  # pyramidal
                        seg.gnabar_hh = _effective_pyramidal_ranvier_gnabar(new_layers) * NON_SOMA_NA_SCALE_PYRAMIDAL
                        seg.gkbar_hh = AXON_NODE_PARAMETERS['pyramidal']['gkbar']
                        seg.gl_hh = AXON_NODE_PARAMETERS['pyramidal']['gl']
                seg.cm = 1.0  # Standard membrane capacitance at nodes
        else:
            # 🔄 CRITICAL FIX: Myelin segment should use pas mechanism (not HH)
            # Myelin segments are passive and should not have voltage-gated channels
            safe_mechanism_switch(section, 'pas')
            
            # Set parameters for all segments in this section (all are internodes)
            for seg in section:
                # Quandt and Davis model for myelinated internodes
                # Number of myelin wraps (w)
                myelin_wraps = new_layers
                
                # Myelination index (ι_my)
                my_index = myelin_index
                
                # Standard Q-D model formula: Ci = (2*π*axon_radius*internodal_distance*membrane_capacitance)/(myelin_index*layers + 1)
                # Note: NEURON will automatically handle geometric factors, here only need to calculate unit area membrane capacitance
                denominator = my_index * myelin_wraps + 1
                seg.cm = C_m / denominator
                
                # Standard Q-D model formula: g^i_l = (2*π*axon_radius*internodal_distance*internodal_membrane_conduction)/(myelin_index*layers + 1)
                # Note: NEURON will automatically handle geometric factors, here only need to calculate unit area conductance
                seg.g_pas = g_i / denominator
                seg.e_pas = -65


# ECS volume effects on reversal and resting potentials (aligned with Section_4)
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


def get_layer_specific_ecs_volume_increase(layer, myelin_layers=None, cell_type=None, repeat_index=None):
    """Get layer-specific ECS volume increase factor for demyelination.

    Single-run legacy reader. Mechanism 1 uses compute_ecs_volume_factor_for_mech1 (MY+ / MY- + log mapping).
    Uses _ECS_REPEAT_INDEX when repeat_index is None.
    """
    import os
    import json
    if repeat_index is None:
        repeat_index = globals().get('_ECS_REPEAT_INDEX')
    script_dir = _ROOT_S6
    section_1_dir = _SECTION1_DIR_FOR_ECS
    layer_name_map = {
        'SR': 'stratum_radiatum',
        'SP': 'pyramidal_layer',
        'SO': 'stratum_oriens',
        'SLM': 'stratum_lacunosum',
    }
    if layer == 'unknown':
        raise RuntimeError(
            f"[Section 6] Layer could not be determined (layer='unknown'). "
            f"Cannot proceed without a valid CA1 layer. Simulation must abort."
        )
    section_1_layer = layer_name_map.get(layer, 'stratum_radiatum')

    if repeat_index is not None:
        sim_i = repeat_index + 1
        try:
            v = load_ecs_volume_factor_from_new_run(
                section_1_dir, sim_i, section_1_layer, layer_name_map
            )
        except RuntimeError:
            raise
        except (json.JSONDecodeError, OSError, KeyError, TypeError, ValueError) as e:
            raise RuntimeError(
                f"[Section 6] Failed to read ECS volume data from Section 1 run {sim_i} (_New only): {e}"
            ) from e
        logging.info(
            f"[Section 6] Using ECS volume factor from Section 1 run {sim_i} (_New): {v:.4f} (layer: {section_1_layer})"
        )
        return float(v)

    ecs_data_file = os.path.join(section_1_dir, 'ecs_volume_data.json')

    if os.path.exists(ecs_data_file):
        try:
            with open(ecs_data_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if section_1_layer in data:
                v = data[section_1_layer].get('ecs_volume_factor', None)
                if v is not None:
                    logging.info(f"[Section 6] Using ECS volume factor from Section 1 (legacy): {v:.4f} (layer: {section_1_layer})")
                    return float(v)
        except (json.JSONDecodeError, IOError, KeyError) as e:
            logging.warning(f"[Section 6] Failed to read ECS volume data from Section 1: {e}, using fallback")

    # Fallback to empirical formula (based on pathological studies)
    # Only reached when NO Section 1 JSON files exist at all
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
    logging.info(f"[Section 6] Using fallback ECS volume factor: {fallback_factor:.4f}{layer_info}")
    return fallback_factor


ENABLE_MECHANISM1_ECS = True
MECH1_LEAK_DEPOLARIZATION_MAX_MV = 4.0
MECH1_K_HYPERPOLARIZATION_MAX_MV = 3.0
MECH1_EPSP_EREV_SHIFT_MAX_MV = 6.0
MECH1_IPSP_EREV_SHIFT_MAX_MV = 10.0
MECH1_IPSP_EREV_LAYER_BASED = True
MECH1_ECS_NORM_MODE = "absolute"
MECH1_ECS_ABSOLUTE_MAX_DILUTION = 0.5
MECH1_PRESYNAPTIC_WEIGHT_SCALE_MIN_E = 0.28
MECH1_PRESYNAPTIC_WEIGHT_SCALE_MIN_I = 0.70
MECH1_PRESYNAPTIC_WEIGHT_SCALE_MIN = 0.52
MECH1_PRESYNAPTIC_WEIGHT_LAYER_EXPONENT = 1.4


# Revision: each MECH1 constant above can be replaced by the
# environment variable NIMG_REV_MECH1_<NAME> (unset = the published value, nothing changes; see revcore/flags.py).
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

SECTION6_DYNAMIC_MECH1_DURING_SIM = True

SECTION6_NETCON_HYSTERESIS_MV = float(os.environ.get("SECTION6_NETCON_HYSTERESIS_MV_OVERRIDE", "15.0"))

SECTION6_NETCON_REFRAC_MS = float(os.environ.get("SECTION6_NETCON_REFRAC_MS_OVERRIDE", "2.0"))
# Revision (NIMG_REV_NET_RELEASE_THRESHOLD_MV; unset = -20 mV as copied): release threshold at the last axonal node, also the
# threshold of the distal-axon output spikes of pyramidal cells
_rev_net_rt = _rev_flags.net_release_threshold()
SECTION6_NETCON_RELEASE_THRESHOLD_MV = -20.0 if _rev_net_rt is None else float(_rev_net_rt)

SECTION6_WEIGHT_DISTANCE_SCALE_UM = float(os.environ.get("SECTION6_WEIGHT_DISTANCE_SCALE_UM_OVERRIDE", "300.0"))
_SECTION6_REFRAC_MECH_LOADED = False


def _ensure_refracdetect_mechanism():
    """Load the compiled RefracDetect NEURON mechanism (idempotent)."""
    global _SECTION6_REFRAC_MECH_LOADED
    if _SECTION6_REFRAC_MECH_LOADED:
        return
    if hasattr(h, "RefracDetect"):
        _SECTION6_REFRAC_MECH_LOADED = True
        return
    import glob
    _mod_dir = os.path.join(_REPO_ROOT, "mod")
    candidates = [
        os.path.join(_mod_dir, "x86_64", "special"),
        os.path.join(_mod_dir, "x86_64", "libnrnmech.so"),
    ]
    candidates += sorted(glob.glob(os.path.join(_mod_dir, "x86_64", "*.nrnmech.dll")))
    candidates += [os.path.join(_mod_dir, "nrnmech.dll")]
    candidates += sorted(glob.glob(os.path.join(_mod_dir, "*.nrnmech.dll")))
    candidates += [
    ]
    for cand in candidates:
        cand = os.path.abspath(cand)
        if os.path.exists(cand):
            try:
                h.nrn_load_dll(cand)
                if hasattr(h, "RefracDetect"):
                    _SECTION6_REFRAC_MECH_LOADED = True
                    print(f"[RefracDetect] loaded mechanism from {cand}")
                    return
            except Exception as e:
                print(f"[RefracDetect] failed to load {cand}: {e}")
    logging.warning(
        "RefracDetect mechanism not found/loaded -- NetCon will fall back to "
        "bare voltage-threshold (pre-fix behaviour, no hysteresis)."
    )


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
    if ISOLATE_DISABLE_ECS_WEIGHT or not ENABLE_MECHANISM1_ECS:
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
    """Calculate dynamic reversal potential based on myelin layers using Nernst equation approach (dynamic for Section_6)
    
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
        post_cell: NEURON cell object (optional, used to determine CA1 layer based on post-synaptic dendrite position)
    
    Returns:
        float: Adjusted reversal potential (mV)
    """
    if ISOLATE_DISABLE_ECS_EREV or not ENABLE_MECHANISM1_ECS:
        return base_e_rev
    normal_layers = 16 if pre_type == 'pyramidal' else 8
    if myelin_layers > normal_layers:
        myelin_layers = normal_layers

    # Determine CA1 layer from synapse position (preferred) with safe fallbacks.
    # IMPORTANT: Section_6 morphology construction may not populate 3D points (h.n3d==0),
    # so z-coordinate inference can fail. In that case, fall back to SECTION_ECS_LAYER_OVERRIDE.
    layer = 'unknown'
    z_coord = None

    if post_cell is not None:
        override = SECTION_ECS_LAYER_OVERRIDE.get(id(post_cell))
        if override in ('SO', 'SP', 'SR', 'SLM'):
            layer = override

    if syn_z_position is not None:
        z_coord = syn_z_position
    elif syn_section is not None and syn_location is not None:
        z_coord = get_section_z_at_rel_position(syn_section, syn_location)

    if z_coord is not None:
        inferred_layer = determine_ca1_layer(z_coord)
        # Revision (NIMG_REV_SYN_LAYER_FROM_Z=1): the synapse position decides the layer; the
        # soma-layer override stays the fallback for sections without 3-D points (baseline: the
        # override always won, i.e. every synapse was assigned the layer of the soma).
        if inferred_layer != 'unknown' and (layer == 'unknown' or _rev_flags.syn_layer_from_z()):
            layer = inferred_layer
    elif post_cell is not None and layer == 'unknown':
        z_coord = get_dendrite_z_coordinate(post_cell)
        if z_coord is None:
            z_coord = get_soma_z_coordinate(post_cell)
        if z_coord is not None:
            inferred = determine_ca1_layer(z_coord)
            if inferred != 'unknown':
                layer = inferred
    elif pre_cell is not None and layer == 'unknown':
        z_coord = get_soma_z_coordinate(pre_cell)
        if z_coord is not None:
            inferred = determine_ca1_layer(z_coord)
            if inferred != 'unknown':
                layer = inferred

    if layer == 'unknown':
        layer = 'SR'
        logging.warning(
            "[Section 6] CA1 layer unresolved for ECS; fallback to SR "
            "(post_cell id=%s, override=%s)",
            id(post_cell) if post_cell is not None else None,
            SECTION_ECS_LAYER_OVERRIDE.get(id(post_cell)) if post_cell is not None else None,
        )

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


def apply_resting_potential_to_cell(cell, v_rest, cell_type='pyramidal'):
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

    # Revision (NIMG_REV_APPLY_VREST=1): in this section ``cell`` is the soma Section itself, which
    # has neither .soma nor .dend, so the two blocks above select nothing and the baseline call
    # changed no section.  Select soma and dendrites of the cell from the registry instead.
    if not sections_to_update and _rev_flags.apply_vrest():
        _rec = _rev_registry.get(cell)
        if _rec is not None:
            _cands = list(_rec.sections)
        else:
            _cands = list(SECTION6_CELL_SECTIONS.get(id(cell), [])) or [cell]
        for _sec in _cands:
            try:
                if 'axon' in _sec.name().lower():
                    continue
            except Exception:
                continue
            sections_to_update.append(_sec)

    # Apply v_rest to all sections with HH mechanism
    for sec in sections_to_update:
        sec.push()
        if hasattr(sec(0.5), 'hh'):
            # Update el_hh (leak reversal potential, which affects resting potential)
            sec.el_hh = v_rest
        elif _rev_ca1.is_converted(sec):
            _rev_ca1.set_rest(sec, v_rest)  # Revision (NIMG_REV_PYR_CHANNELS=ca1): leak reversal is e_pas
        h.pop_section()
    
    logging.debug(f"Applied resting potential {v_rest:.2f} mV to {len(sections_to_update)} sections of {cell_type} cell")


def calculate_dynamic_resting_potential(
    myelin_layers,
    base_v_rest=-70.0,
    cell_type='pyramidal',
    cell=None,
    repeat_index=None,
    z_position=None,
):
    if ISOLATE_DISABLE_ECS_VREST or not ENABLE_MECHANISM1_ECS:
        return base_v_rest
    normal_layers = 16 if cell_type == 'pyramidal' else 8
    if myelin_layers > normal_layers:
        myelin_layers = normal_layers

    leak_depolarization = MECH1_LEAK_DEPOLARIZATION_MAX_MV * (normal_layers - myelin_layers) / normal_layers

    layer = 'unknown'
    if cell is not None:
        override = SECTION_ECS_LAYER_OVERRIDE.get(id(cell))
        if override in ('SO', 'SP', 'SR', 'SLM'):
            layer = override

    if layer == 'unknown' and z_position is not None:
        layer = determine_ca1_layer(z_position)

    if layer == 'unknown' and cell is not None:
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


class Astrocyte:
    def __init__(self, position, health_status=1.0):
        self.position = position
        self.health_status = health_status
        
        # Get parameters
        params = GLIAL_DYNAMICS['astrocyte']
        
        # Calcium dynamics
        self.calcium_level = 0.1  # Baseline calcium level
        self.calcium_oscillation = {
            'phase': (
                float(np.random.uniform(0, 2 * np.pi))
                if ENABLE_BIOLOGICAL_NOISE
                else 0.0
            ),
            'freq': params['calcium_oscillation']['base_freq'],
            'amplitude': params['calcium_oscillation']['amplitude']
        }
        
        # Membrane potential
        self.membrane_potential = -80.0
        self.k_conductance = params['membrane_dynamics']['k_conductance']
        
        # Gap junction connection
        self.gap_junction_partners = []
        self.coupling_strength = params['gap_junction']['coupling_strength']
        
        # ATP-related
        self.atp_level = 0.0
        self.atp_params = params['atp_release']
        
        # History
        self.calcium_history = []
        self.membrane_history = []
        self.atp_history = []
        
    def update_calcium_dynamics(self, dt, current_time):
        """Update calcium dynamics"""
        params = GLIAL_DYNAMICS['astrocyte']['calcium_oscillation']
        
        # Baseline calcium oscillation
        oscillation = params['amplitude'] * np.sin(
            2 * np.pi * self.calcium_oscillation['freq'] * current_time / 1000.0 + 
            self.calcium_oscillation['phase']
        )
        
        noise = (
            float(np.random.normal(0, params['noise_level']))
            if ENABLE_BIOLOGICAL_NOISE
            else 0.0
        )
        
        # Update calcium level
        self.calcium_level = 0.1 + oscillation + noise
        self.calcium_level = np.clip(self.calcium_level, 0.05, 0.3)
        
        return self.calcium_level
    
    def update_gap_junction_coupling(self, dt):
        """Update Gap junction coupling"""
        if not self.gap_junction_partners:
            return 0.0
        
        # Calculate the potential difference with neighbors
        coupling_current = 0.0
        for partner in self.gap_junction_partners:
            if hasattr(partner, 'membrane_potential'):
                voltage_diff = partner.membrane_potential - self.membrane_potential
                coupling_current += self.coupling_strength * voltage_diff
        
        return coupling_current
    
    def update_atp_release(self, dt):
        """Update ATP release"""
        # Determine ATP release based on calcium level
        if self.calcium_level > self.atp_params['threshold']:
            release = self.atp_params['release_rate'] * (self.calcium_level - self.atp_params['threshold'])
            self.atp_level += release * dt
        
        # ATP decay
        decay = self.atp_level / self.atp_params['decay_tau']
        self.atp_level -= decay * dt
        self.atp_level = max(0.0, self.atp_level)
        
        return self.atp_level
    
    def update_membrane_potential(self, dt):
        """Update membrane potential - enhanced version, including richer dynamics"""
        # K+ conductance based on calcium activation
        ca_k_conductance = GLIAL_DYNAMICS['astrocyte']['membrane_dynamics']['ca_activated_k']
        ca_k_current = ca_k_conductance * self.calcium_level * (self.membrane_potential + 85)
        
        # Gap junction current
        gap_current = self.update_gap_junction_coupling(dt)
        
        # Add calcium-dependent membrane potential oscillation
        calcium_oscillation_current = 0.5 * self.calcium_level * np.sin(
            2 * np.pi * self.calcium_oscillation['freq'] * len(self.membrane_history) * dt / 1000.0
        )
        
        noise_current = (
            float(np.random.normal(0, 0.2)) if ENABLE_BIOLOGICAL_NOISE else 0.0
        )
        
        # Add ATP-dependent membrane potential modulation
        atp_modulation = 0.3 * self.atp_level * (self.membrane_potential + 70)
        
        # Add periodic depolarization events (simulating calcium wave) - random version
        calcium_wave_current = 0.0
        if len(self.membrane_history) > 0:
            time_since_start = len(self.membrane_history) * dt
            
            base_period = 45000  # Baseline 45 seconds
            base_duration = 10000  # Baseline 10 seconds
            if ENABLE_BIOLOGICAL_NOISE:
                random_variation = np.random.uniform(-15000, 15000)
                wave_period = max(30000, min(60000, base_period + random_variation))
                duration_variation = np.random.uniform(-2000, 2000)
                wave_duration = max(8000, min(12000, base_duration + duration_variation))
            else:
                wave_period = base_period
                wave_duration = base_duration
            
            # Calculate time within the current cycle
            time_in_cycle = time_since_start % wave_period
            
            # If within the calcium wave time window
            if time_in_cycle < wave_duration:
                base_amplitude = 2.0
                amplitude_variation = (
                    float(np.random.uniform(-0.5, 0.5)) if ENABLE_BIOLOGICAL_NOISE else 0.0
                )
                wave_amplitude = base_amplitude + amplitude_variation
                
                # Gaussian waveform, peak in the center of the duration
                wave_center = wave_duration / 2
                wave_std = wave_duration / 6  # Standard deviation is 1/6 of the duration
                
                envelope = np.exp(-((time_in_cycle - wave_center) ** 2) / (2 * wave_std ** 2))
                
                # Final calcium wave current
                calcium_wave_current = wave_amplitude * envelope
        
        # Membrane potential update
        total_current = -(ca_k_current + gap_current + atp_modulation) + calcium_oscillation_current + noise_current + calcium_wave_current
        capacitance = 1.0  # μF/cm²
        
        dv_dt = total_current / capacitance
        self.membrane_potential += dv_dt * dt
        
        # Expand membrane potential range to make it more realistic
        self.membrane_potential = np.clip(self.membrane_potential, -95, -50)
        
        return self.membrane_potential
    
    def simulate_step(self, dt, current_time):
        """Perform a simulation step"""
        # Update all dynamic processes
        calcium = self.update_calcium_dynamics(dt, current_time)
        membrane = self.update_membrane_potential(dt)
        atp = self.update_atp_release(dt)
        
        # Record history
        self.calcium_history.append(calcium)
        self.membrane_history.append(membrane)
        self.atp_history.append(atp)
        
        return {
            'membrane_potential': membrane,
            'calcium_level': calcium,
            'atp_level': atp
        }

class Oligodendrocyte:
    def __init__(self, position, health_status=1.0):
        self.position = position  # 3D position
        self.health_status = health_status  # Health status (0-1)
        self.myelinated_axons = []  # List of axons myelinated by this cell
        self.calcium_level = 0.0  # Calcium signal level
        self.membrane_potential = -70.0  # Initial membrane potential (mV)
        self.channel_states = {
            'kir': 0.8,  # Open state of inward rectifying potassium channel
            'ka': 0.2,   # A-type potassium channel
            'calcium': 0.1  # Calcium channel
        }
        
    def respond_to_activity(self, nearby_axons, dt):
        """Respond to activity of nearby axons"""
        # Calculate influence of axonal activity
        activity_signal = sum([axon.get_activity_level() for axon in nearby_axons])
        
        # Update calcium level (slow rise, fast decay)
        self.calcium_level += (0.1 * activity_signal - 0.2 * self.calcium_level) * dt
        
        # Update membrane potential (simplified model)
        target_potential = -80.0 + 15.0 * self.calcium_level
        self.membrane_potential += (target_potential - self.membrane_potential) * 0.1 * dt
        
        # Update ion channel states
        self.update_channels(dt)
        
        # Return current state for monitoring
        return {
            'membrane_potential': self.membrane_potential,
            'calcium_level': self.calcium_level
        }
    
    def update_channels(self, dt):
        """Update ion channel states"""
        # Simplified channel dynamics
        self.channel_states['kir'] += ((0.9 if self.membrane_potential < -75 else 0.4) - 
                                      self.channel_states['kir']) * 0.2 * dt
        
        self.channel_states['ka'] += ((0.7 if self.membrane_potential < -60 else 0.1) - 
                                     self.channel_states['ka']) * 0.3 * dt
        
        self.channel_states['calcium'] += ((0.05 + 0.8 * self.calcium_level) - 
                                         self.channel_states['calcium']) * 0.1 * dt
    
    def regulate_myelin(self, dt):
        """Regulate myelin formation and maintenance with enhanced dynamics"""
        params = GLIAL_DYNAMICS['oligodendrocyte']
        
        for axon in self.myelinated_axons:
            # Calculate axon activity level (if any)
            activity_level = getattr(axon, 'activity_level', 0.1)
            
            # Regulate myelin based on calcium level and axonal activity
            formation_signal = (
                self.calcium_level * params['myelin_coupling']['formation_threshold'] +
                activity_level * params['myelin_coupling']['activity_sensitivity']
            ) * self.health_status
            
            # Update myelin parameters
            current_thickness = axon.thickness
            target_thickness = 0.1 + formation_signal * 0.4  # Dynamic target thickness
            
            # Smooth transition
            thickness_change_rate = params['myelin_coupling']['maintenance_factor']
            new_thickness = current_thickness + (target_thickness - current_thickness) * thickness_change_rate * dt
            
            # Calculate corresponding layers and G-ratio (unified layer thickness)
            layer_thickness = 0.015
            min_layers = 2
            max_layers = 16 if axon.cell_type == 'pyramidal' else 8
            # Clamp thickness so that (layers * layer_thickness) matches bounds
            new_thickness = float(np.clip(new_thickness, min_layers * layer_thickness, max_layers * layer_thickness))
            new_layers = int(np.clip(int(round(new_thickness / layer_thickness)), min_layers, max_layers))
            new_g_ratio = axon.section.diam / (axon.section.diam + 2 * new_thickness)
            
            # Update axon myelin parameters
            axon.update_parameters(time_point=None, thickness=new_thickness, 
                                 num_layers=new_layers, g_ratio=new_g_ratio)

    def update_enhanced_membrane_dynamics(self, dt, current_time):
        """Enhanced membrane dynamics update"""
        params = GLIAL_DYNAMICS['oligodendrocyte']['membrane_dynamics']
        ca_params = params['ca_dynamics']
        
        # Update calcium dynamics
        if hasattr(self, 'calcium_target'):
            # Smoothly track target calcium level
            tau_rise = ca_params['tau_rise']
            tau_decay = ca_params['tau_decay']
            
            if self.calcium_target > self.calcium_level:
                # Rising phase
                self.calcium_level += (self.calcium_target - self.calcium_level) / tau_rise * dt
            else:
                # Decay phase
                self.calcium_level += (self.calcium_target - self.calcium_level) / tau_decay * dt
        else:
            # Maintain baseline level
            baseline = ca_params['baseline']
            self.calcium_level += (baseline - self.calcium_level) * 0.1 * dt
        
        # Update ion channel states
        kir_conductance = params['kir_conductance']
        ka_conductance = params['ka_conductance']
        
        # KIR channel (inward rectifying)
        kir_activation = 1.0 / (1.0 + np.exp((self.membrane_potential + 75) / 10.0))
        self.channel_states['kir'] = kir_activation * kir_conductance
        
        # A-type potassium channel
        ka_activation = 1.0 / (1.0 + np.exp(-(self.membrane_potential + 60) / 8.0))
        ka_inactivation = 1.0 / (1.0 + np.exp((self.membrane_potential + 70) / 6.0))
        self.channel_states['ka'] = ka_activation * ka_inactivation * ka_conductance
        
        # Calcium-activated channel
        ca_activation = self.calcium_level / (self.calcium_level + 0.1)
        self.channel_states['calcium'] = ca_activation
        
        # Update membrane potential
        kir_current = self.channel_states['kir'] * (self.membrane_potential + 85)
        ka_current = self.channel_states['ka'] * (self.membrane_potential + 85)
        ca_current = self.channel_states['calcium'] * 0.05 * (self.membrane_potential + 85)
        
        total_current = -(kir_current + ka_current + ca_current)
        
        # Membrane potential update
        capacitance = 1.0
        dv_dt = total_current / capacitance
        self.membrane_potential += dv_dt * dt
        
        # Limit membrane potential range
        self.membrane_potential = np.clip(self.membrane_potential, -85, -50)
        
        return self.membrane_potential

class Microglia:
    """Microglia class - immune cells of the CNS with surveillance and inflammatory functions"""
    
    def __init__(self, position, health_status=1.0, activation_state='resting'):
        self.position = position  # 3D position
        self.health_status = health_status  # Health status (0-1)
        self.activation_state = activation_state  # 'resting', 'activated', 'phagocytic'
        
        # Microglial-specific parameters
        self.surveillance_radius = 15.0  # μm - surveillance territory radius
        self.motility = 1.0  # Process motility factor
        self.phagocytic_capacity = 0.5  # Phagocytic activity level
        
        # Inflammatory markers
        self.cytokine_release = 0.0  # Pro-inflammatory cytokine release
        self.anti_inflammatory = 0.0  # Anti-inflammatory factor release
        
        # Electrophysiological properties
        self.membrane_potential = -70.0  # mV - resting potential
        self.input_resistance = 500.0  # MΩ - high input resistance
        
        # Ion channel properties (simplified)
        self.k_conductance = 0.02  # Inward rectifying K+ channels
        self.na_conductance = 0.001  # Minimal Na+ channels
        self.ca_conductance = 0.005  # Ca2+ channels for activation
        
        # Activation thresholds
        self.activation_threshold = 0.3
        self.deactivation_threshold = 0.1
        
        # Process dynamics
        self.process_extension = 1.0  # Process extension factor
        self.process_retraction = 0.1  # Process retraction rate
        
    def detect_damage_signals(self, nearby_neurons, dt):
        """Detect damage-associated molecular patterns (DAMPs) from nearby neurons"""
        damage_signal = 0.0
        
        for neuron in nearby_neurons:
            # Calculate distance
            distance = np.linalg.norm(np.array(self.position) - np.array(neuron.position))
            
            if distance <= self.surveillance_radius:
                # Detect neuronal stress/damage (simplified model)
                # In real implementation, this would detect ATP, glutamate, etc.
                neuron_stress = max(0, (neuron.membrane_potential + 40) / 40)  # Normalized stress
                distance_factor = 1.0 / (1.0 + distance / 10.0)  # Distance decay
                damage_signal += neuron_stress * distance_factor
        
        return damage_signal
    
    def update_activation_state(self, damage_signal, dt):
        """Update microglial activation state based on environmental signals"""
        if self.activation_state == 'resting':
            if damage_signal > self.activation_threshold:
                self.activation_state = 'activated'
                self.cytokine_release = 0.5
                self.process_extension = 2.0
                
        elif self.activation_state == 'activated':
            if damage_signal > 0.7:  # High damage signal
                self.activation_state = 'phagocytic'
                self.phagocytic_capacity = 1.0
                self.cytokine_release = 1.0
            elif damage_signal < self.deactivation_threshold:
                self.activation_state = 'resting'
                self.cytokine_release *= 0.9  # Gradual decrease
                self.anti_inflammatory = 0.3  # Release anti-inflammatory factors
                
        elif self.activation_state == 'phagocytic':
            if damage_signal < self.deactivation_threshold:
                self.activation_state = 'activated'
                self.phagocytic_capacity *= 0.8
    
    def update_membrane_potential(self, dt):
        """Update microglial membrane potential based on activation state"""
        # Microglia have relatively stable membrane potentials
        # Changes mainly occur during activation
        
        if self.activation_state == 'resting':
            target_potential = -70.0
        elif self.activation_state == 'activated':
            target_potential = -60.0  # Slight depolarization
        else:  # phagocytic
            target_potential = -55.0  # More depolarized
        
        # Simple exponential approach to target
        tau = 50.0  # ms time constant
        self.membrane_potential += (target_potential - self.membrane_potential) * dt / tau
        
        # Add small random fluctuations
        if ENABLE_BIOLOGICAL_NOISE:
            noise = np.random.normal(0, 0.5)
            self.membrane_potential += noise * dt
        
        # Clamp to physiological range
        self.membrane_potential = np.clip(self.membrane_potential, -80, -40)
        
        return self.membrane_potential
    
    def release_factors(self, dt):
        """Release cytokines and other signaling molecules"""
        # Cytokine release depends on activation state
        if self.activation_state == 'activated':
            self.cytokine_release = min(1.0, self.cytokine_release + 0.1 * dt)
        elif self.activation_state == 'phagocytic':
            self.cytokine_release = min(1.5, self.cytokine_release + 0.2 * dt)
        else:  # resting
            self.cytokine_release = max(0.0, self.cytokine_release - 0.05 * dt)
            
        # Anti-inflammatory response
        if self.activation_state == 'resting' and self.cytokine_release < 0.1:
            self.anti_inflammatory = min(0.5, self.anti_inflammatory + 0.05 * dt)
        else:
            self.anti_inflammatory = max(0.0, self.anti_inflammatory - 0.02 * dt)
    
    def simulate_step(self, dt, nearby_neurons=None):
        """Simulate one time step of microglial dynamics"""
        if nearby_neurons is None:
            nearby_neurons = []
            
        # Detect damage signals
        damage_signal = self.detect_damage_signals(nearby_neurons, dt)
        
        # Update activation state
        self.update_activation_state(damage_signal, dt)
        
        # Update membrane potential
        self.update_membrane_potential(dt)
        
        # Update factor release
        self.release_factors(dt)
        
        # Update health status (simplified)
        if self.activation_state == 'phagocytic':
            # Phagocytic activity can be metabolically demanding
            self.health_status = max(0.7, self.health_status - 0.001 * dt)
        else:
            # Gradual recovery
            self.health_status = min(1.0, self.health_status + 0.0005 * dt)
    
    def get_style(self):
        """Return visualization style based on activation state"""
        if self.activation_state == 'resting':
            return {'color': 'green', 'size': 3, 'alpha': 0.6}
        elif self.activation_state == 'activated':
            return {'color': 'orange', 'size': 4, 'alpha': 0.8}
        else:  # phagocytic
            return {'color': 'red', 'size': 5, 'alpha': 1.0}

class OligodendrocytePopulation:
    def __init__(self, initial_count=None, space_bounds=None, simulation_state='normal'):
        """
        Initialize the oligodendrocyte population
        
        Parameters:
        initial_count: Initial cell count, if None, will be calculated based on CELL_RATIOS
        space_bounds: Spatial boundaries
        simulation_state: Simulation state ('normal' or 'csds')
        """
        # Use new spatial bounds if not provided
        if space_bounds is None:
            self.space_bounds = (
                SPATIAL_BOUNDS['dimensions']['x'],
                SPATIAL_BOUNDS['dimensions']['y'], 
                SPATIAL_BOUNDS['dimensions']['z']
            )
        else:
            self.space_bounds = space_bounds
        self.simulation_state = simulation_state
        
        # Get global neuron count from SIMULATION_PARAMS
        neurons_count = SIMULATION_PARAMS.get('num_neurons', 50)  # Use param or default
        
        # If initial count not provided, calculate based on ratios
        if initial_count is None:
            # Get cell ratios for current simulation state
            ratios = CELL_RATIOS.get(simulation_state, CELL_RATIOS['normal'])
            
            # Calculate total cells = neuron count / neuron ratio
            total_cells = neurons_count / ratios['neurons']
            
            # Calculate oligodendrocyte count = total cells * oligodendrocyte ratio
            self.initial_count = int(total_cells * ratios['oligodendrocytes'])
            print(f"Calculated oligodendrocyte count: {self.initial_count} (of ~{int(total_cells)} total cells)")
        else:
            self.initial_count = initial_count
            print(f"Using specified oligodendrocyte count: {self.initial_count}")
        
        self.cells = []
        self.active_cells = []
        self.population_history = {
            'time': [],
            'count': [],
            'health': [],
            'myelin_index': []
        }
        
        # Initialize cells
        self.initialize_cells()
    
    @staticmethod
    def _deterministic_oligo_xyz(index, total):
        total = max(int(total), 1)
        index = int(index) % total
        xr, yr, zr = SPATIAL_BOUNDS['x_range'], SPATIAL_BOUNDS['y_range'], SPATIAL_BOUNDS['z_range']
        nx = max(1, int(np.ceil(total ** (1.0 / 3.0))))
        ny = max(1, int(np.ceil(np.sqrt(total / nx))))
        nz = max(1, int(np.ceil(total / (nx * ny))))
        ix = index % nx
        iy = (index // nx) % ny
        iz = index // (nx * ny)
        x = xr[0] + (ix + 0.5) / nx * (xr[1] - xr[0])
        y = yr[0] + (iy + 0.5) / ny * (yr[1] - yr[0])
        z = zr[0] + (iz + 0.5) / nz * (zr[1] - zr[0])
        return x, y, z
    
    def initialize_cells(self):
        """Initialize the oligodendrocyte cells with random positions and health status."""
        n = self.initial_count
        for i in range(n):
            if ENABLE_BIOLOGICAL_NOISE:
                x = np.random.uniform(SPATIAL_BOUNDS['x_range'][0], SPATIAL_BOUNDS['x_range'][1])
                y = np.random.uniform(SPATIAL_BOUNDS['y_range'][0], SPATIAL_BOUNDS['y_range'][1])
                z = np.random.uniform(SPATIAL_BOUNDS['z_range'][0], SPATIAL_BOUNDS['z_range'][1])
            else:
                x, y, z = self._deterministic_oligo_xyz(i, n)
            cell = Oligodendrocyte([x, y, z])
            self.cells.append(cell)
    
    def update_population(self, myelin_index, time_point, csds_factor=1.0):
        """Update oligodendrocyte population based on myelin index"""
        # Record history data
        self.population_history['time'].append(time_point)
        self.population_history['count'].append(len(self.cells))
        
        # Calculate current average health
        avg_health = np.mean([cell.health_status for cell in self.cells]) if self.cells else 1.0
        self.population_history['health'].append(avg_health)
        self.population_history['myelin_index'].append(myelin_index)
        
        # Get global neuron count from SIMULATION_PARAMS
        neurons_count = SIMULATION_PARAMS.get('num_neurons', 50)
        
        # Calculate base target count using the same ratio calculation as in __init__
        ratios = CELL_RATIOS.get(self.simulation_state, CELL_RATIOS['normal'])
        total_cells = neurons_count / ratios['neurons']
        base_target_count = int(total_cells * ratios['oligodendrocytes'])
        
        # Make target count directly dependent on myelin index
        # Start with less cells at low myelin index, increase to full count at higher index
        target_count = int(base_target_count * (0.5 + 0.5 * myelin_index))
        
        # Ensure at least 2 cells
        target_count = max(2, target_count)
        
        # Apply CSDS factor if needed
        if self.simulation_state == 'csds':
            target_count = int(target_count * csds_factor)
        
        # Only print report every 100ms to reduce output frequency
        should_report = int(time_point) % 100 == 0
        if should_report:
            print(f"Oligodendrocyte update at {time_point}ms:")
            print(f"  Myelin index: {myelin_index:.3f}, Target count: {target_count}")
            print(f"  Current count: {len(self.cells)}, Avg health: {avg_health:.3f}")
        
        # Identify cells to remove (those with low health status)
        cells_to_remove = []
        if ENABLE_BIOLOGICAL_NOISE:
            for i, cell in enumerate(self.cells):
                death_threshold = 0.1 * (1.0 - cell.health_status)
                if np.random.random() < death_threshold:
                    cells_to_remove.append(i)
        
        # Remove cells in reverse order to avoid index shifting
        for i in sorted(cells_to_remove, reverse=True):
            if i < len(self.cells):
                del self.cells[i]
        
        # Adjust population size based on target count and myelin index
        current_count = len(self.cells)
        
        # Initialize cell removal counter, to ensure it's defined in all cases
        cells_to_remove_count = 0
        
        # If we have too many cells, remove some with probability based on myelin_index
        # Lower myelin_index = higher chance of removal
        if current_count > target_count:
            excess = current_count - target_count
            if ENABLE_BIOLOGICAL_NOISE:
                remove_probability = 0.7 * (1.0 - myelin_index)
                indices_to_remove = []
                for i in range(current_count):
                    if np.random.random() < remove_probability and len(indices_to_remove) < excess:
                        indices_to_remove.append(i)
                        cells_to_remove_count += 1
                for i in sorted(indices_to_remove, reverse=True):
                    if i < len(self.cells):
                        del self.cells[i]
            else:
                order = sorted(range(len(self.cells)), key=lambda j: self.cells[j].health_status)
                indices_to_remove = order[:excess]
                cells_to_remove_count = len(indices_to_remove)
                for i in sorted(indices_to_remove, reverse=True):
                    if i < len(self.cells):
                        del self.cells[i]
        
        # Add cells to reach target count with probability based on myelin_index
        add_probability = 0.5 * myelin_index
        cells_to_add = 0
        
        if ENABLE_BIOLOGICAL_NOISE:
            while len(self.cells) < target_count and np.random.random() < add_probability:
                x = np.random.uniform(SPATIAL_BOUNDS['x_range'][0], SPATIAL_BOUNDS['x_range'][1])
                y = np.random.uniform(SPATIAL_BOUNDS['y_range'][0], SPATIAL_BOUNDS['y_range'][1])
                z = np.random.uniform(SPATIAL_BOUNDS['z_range'][0], SPATIAL_BOUNDS['z_range'][1])
                health = 0.7 + 0.3 * myelin_index
                self.cells.append(Oligodendrocyte([x, y, z], health_status=health))
                cells_to_add += 1
                add_probability *= 0.9
        else:
            grid_n = max(target_count, len(self.cells), self.initial_count, 1)
            while len(self.cells) < target_count:
                idx = len(self.cells)
                x, y, z = self._deterministic_oligo_xyz(idx, grid_n)
                health = 0.7 + 0.3 * myelin_index
                self.cells.append(Oligodendrocyte([x, y, z], health_status=health))
                cells_to_add += 1
        
        # Update history record again after changes
        self.population_history['time'].append(time_point)
        self.population_history['count'].append(len(self.cells))
        self.population_history['health'].append(avg_health)
        self.population_history['myelin_index'].append(myelin_index)
        
        # Format the removed count correctly
        removed_count = len(cells_to_remove) + cells_to_remove_count
        
        if should_report:
            print(f"  Updated population: removed {removed_count}, added {cells_to_add}, now {len(self.cells)}")
        return len(self.cells)
    
    def plot_population_history(self, save_path=None, myelin_manager=None):
        """Plot the oligodendrocyte population history with unified time axis and enhanced aesthetics.
        
        Args:
            save_path: Path to save the visualization
            myelin_manager: MyelinDynamics instance for phase markers (optional)
        """
        if not save_path:
            save_path = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations", "oligodendrocyte_history")
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        print(f"Creating oligodendrocyte history plot...")
        print(f"Population history data points: {len(self.population_history.get('time', []))}")
        
        if not self.population_history.get('time') or len(self.population_history['time']) < 2:
            print("❌ Warning: Not enough history data to plot oligodendrocyte history")
            print(f"   Available time points: {self.population_history.get('time', [])}")
            return
        
        # Get total simulation time for unified x-axis
        total_time = SIMULATION_PARAMS.get('total_time', 5000)
        
        # Create a figure with three subplots - increase height and optimize ratios
        fig = plt.figure(figsize=(14, 15), dpi=300)
        gs = GridSpec(3, 1, height_ratios=[1.2, 1.2, 1.4], hspace=0.3, figure=fig)
        
        # Subplot 1: Cell count
        ax1 = fig.add_subplot(gs[0])
        times = np.array(self.population_history['time'])
        counts = np.array(self.population_history['count'])
        
        # Enhanced line plot with gradient effect - ensure background fills entire axis
        ax1.plot(times, counts, color='#2E86AB', linewidth=3, label='Cell Count', alpha=0.9)
        ax1.fill_between(times, counts, 0, alpha=0.3, color='#2E86AB')
        
        # Reference line with better styling
        ax1.axhline(y=self.initial_count, color='#F24236', linestyle='--', alpha=0.8, 
                   linewidth=2, label=f'Initial Count ({self.initial_count})')
        
        # Set unified x-axis limits and y-axis range for proper background fill
        ax1.set_xlim(0, total_time)
        y_max = max(np.max(counts), self.initial_count) * 1.1
        ax1.set_ylim(0, y_max)
        ax1.set_title('Oligodendrocyte Population Dynamics', **NATURE_STYLE['main_title'], pad=20)
        ax1.set_ylabel('Cell Count', **NATURE_STYLE['axis_label'])
        ax1.grid(True, alpha=0.3, linestyle=':', linewidth=0.8)
        # Create legend with custom framealpha
        legend_style = NATURE_STYLE['legend'].copy()
        legend_style['framealpha'] = 0.9
        ax1.legend(**legend_style)
        
        # Add annotations to show max and min values
        if len(counts) > 2:
            max_count = np.max(counts)
            min_count = np.min(counts)
        else:
            max_count = min_count = counts[0] if len(counts) > 0 else self.initial_count
        
        # Subplot 2: Health status
        ax2 = fig.add_subplot(gs[1], sharex=ax1)
        health = np.array(self.population_history['health'])
        
        # Enhanced health status plot - ensure background fills entire axis
        ax2.plot(times, health, color='#A23B72', linewidth=3, label='Avg Health', alpha=0.9)
        ax2.fill_between(times, health, 0, alpha=0.3, color='#A23B72')
        
        # Add health threshold lines
        ax2.axhline(y=0.8, color='#28A745', linestyle=':', alpha=0.6, linewidth=1.5, label='Good Health (0.8)')
        ax2.axhline(y=0.5, color='#FFC107', linestyle=':', alpha=0.6, linewidth=1.5, label='Moderate Health (0.5)')
        
        ax2.set_xlim(0, total_time)
        ax2.set_ylabel('Health Status', **NATURE_STYLE['axis_label'])
        ax2.set_ylim(0, 1.05)
        ax2.grid(True, alpha=0.3, linestyle=':', linewidth=0.8)
        ax2.legend(**legend_style)
        
        # Subplot 3: Myelin index with comparison to reference
        ax3 = fig.add_subplot(gs[2], sharex=ax1)
        myelin_indices = np.array(self.population_history['myelin_index'])
        
        # Plot recorded myelin index - ensure background fills entire axis
        ax3.plot(times, myelin_indices, color='#FF6B35', linewidth=3, 
                label='Population Myelin Index', alpha=0.9, marker='o', markersize=2)
        ax3.fill_between(times, myelin_indices, 0, alpha=0.3, color='#FF6B35')
        
        # Add reference myelin index from myelin_manager for comparison
        if myelin_manager is not None:
            try:
                # Generate reference curve
                ref_times = np.linspace(0, total_time, 500)
                ref_indices = [myelin_manager.get_myelin_index(t) for t in ref_times]
                ax3.plot(ref_times, ref_indices, color='#8B4513', linewidth=2, 
                        linestyle='--', alpha=0.8, label='Reference Myelin Index')
            except Exception as e:
                print(f"Warning: Could not plot reference myelin index: {e}")
        
        ax3.set_xlim(0, total_time)
        ax3.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
        ax3.set_ylabel('Myelin Index', **NATURE_STYLE['axis_label'])
        ax3.set_ylim(0, 1.05)
        ax3.grid(True, alpha=0.3, linestyle=':', linewidth=0.8)
        ax3.legend(**legend_style)
        
        change_count = int(counts[-1] - self.initial_count)
        change_percent = (change_count / self.initial_count * 100) if self.initial_count > 0 else 0
        
        stats_text = (f"Population Statistics\n"
                    f"Initial: {self.initial_count} cells\n"
                    f"Final: {int(counts[-1])} cells\n"
                    f"Range: {int(min_count)} - {int(max_count)} cells\n"
                    f"Change: {change_count:+d} ({change_percent:+.1f}%)\n"
                    f"Health: {np.min(health):.2f} - {np.max(health):.2f}\n"
                    f"Myelin Index: {np.min(myelin_indices):.3f} - {np.max(myelin_indices):.3f}")
        
        # Place statistics box with enhanced styling
        ax1.text(0.98, 0.02, stats_text, transform=ax1.transAxes,
                va='bottom', ha='right', 
                bbox=dict(boxstyle='round,pad=0.8', facecolor='lightblue', alpha=0.9, edgecolor='navy'),
                fontsize=10, fontweight='bold')
        
        # Add phase markers to all subplots
        if myelin_manager is not None:
            try:
                for ax in [ax1, ax2, ax3]:
                    add_phase_markers(ax, myelin_manager)
            except Exception as e:
                print(f"Warning: Could not add phase markers: {e}")
        
        # Enhanced layout and save
        plt.suptitle('Oligodendrocyte Population Dynamics Overview', 
                    fontsize=16, fontweight='bold', y=0.95)
        
        try:
            subplot_names = ['cell_count', 'health_status', 'myelin_index']
            saved_files = save_subplots_and_combined(fig, save_path, subplot_names, dpi=300)
            print(f"✅ Enhanced oligodendrocyte population history saved in dual formats with subplots")
        except Exception as e:
            print(f"❌ Error saving oligodendrocyte history plot: {e}")
        finally:
            plt.close()
    
    def stimulate_cells(self, neurons, dt):
        """Stimulate all oligodendrocytes and collect responses"""
        responses = []
        
        for cell in self.cells:
            # Find nearby neurons
            nearby_axons = self.find_nearby_axons(cell, neurons)
            
            # Cell response
            response = cell.respond_to_activity(nearby_axons, dt)
            responses.append(response)
            
            # Regulate myelin
            cell.regulate_myelin(dt)
        
        return responses
    
    def find_nearby_axons(self, cell, neurons, max_distance=50.0):
        """Find axons nearby the cell"""
        nearby_axons = []
        
        for neuron in neurons:
            if hasattr(neuron, 'axons'):
                for axon in neuron.axons:
                    # Simplified distance calculation (should use 3D distance)
                    distance = np.sqrt(sum((np.array(cell.position) - np.array(axon.position))**2))
                    
                    if distance < max_distance:
                        nearby_axons.append(axon)
        
        return nearby_axons
    
    def visualize_population(self, time_point=None):
        """Visualize the oligodendrocyte population across 5 time points (like myelin_structure).
        
        Args:
            time_point: The current time point for visualization context.
        """
        # Create figure with 5 time-point views in one row + health analysis below with proper alignment
        fig = plt.figure(figsize=(20, 10), dpi=300)
        
        gs = GridSpec(2, 6, height_ratios=[1, 0.8], width_ratios=[1, 1, 1, 1, 1, 0.15], 
                     hspace=0.2, wspace=0.15)
        
        total_time = SIMULATION_PARAMS.get('total_time', 200)
        
        if self.simulation_state == 'csds':
            time_points = [0, total_time * 0.2, total_time * 0.5, total_time * 0.8, total_time]
            phase_names = ['Initial', 'Degradation', 'Minimum', 'Recovery', 'Final']
        else:
            time_points = np.linspace(0, total_time, 5)
            phase_names = ['Early', 'Mid-Early', 'Middle', 'Mid-Late', 'Late']
        
        print(f"Visualizing oligodendrocyte population at time points: {[f'{t:.1f}ms' for t in time_points]}")
        
        for i, (tp, phase_name) in enumerate(zip(time_points, phase_names)):
            ax = fig.add_subplot(gs[0, i])
            
            if hasattr(self, 'population_history') and self.population_history.get('time'):
                times = np.array(self.population_history['time'])
                if len(times) > 0:
                    closest_idx = np.argmin(np.abs(times - tp))
                    time_health = self.population_history['health'][closest_idx]
                    time_count = self.population_history['count'][closest_idx]
                else:
                    time_health = 1.0
                    time_count = len(self.cells)
            else:
                if self.simulation_state == 'csds':
                    if tp <= total_time * 0.2:
                        time_health = 1.0 - tp / (total_time * 0.2) * 0.1
                    elif tp <= total_time * 0.5:
                        time_health = 0.9 - (tp - total_time * 0.2) / (total_time * 0.3) * 0.4
                    elif tp <= total_time * 0.8:
                        time_health = 0.5 + (tp - total_time * 0.5) / (total_time * 0.3) * 0.3
                    else:
                        time_health = 0.8 + (tp - total_time * 0.8) / (total_time * 0.2) * 0.15
                else:
                    time_health = 1.0
                time_count = len(self.cells)
            
            np.random.seed(int(tp))
            n_cells_display = min(int(time_count), len(self.cells))
            
            if n_cells_display > 0:
                x = np.array([cell.position[0] for cell in self.cells[:n_cells_display]])
                y = np.array([cell.position[1] for cell in self.cells[:n_cells_display]])
                
                health_noise = np.random.normal(0, 0.05, n_cells_display)
                simulated_health = np.clip(time_health + health_noise, 0, 1)
                
                scatter = ax.scatter(x, y, c=simulated_health, marker='D', s=50, alpha=0.8, 
                                   cmap='viridis', edgecolors='black', linewidth=1, vmin=0, vmax=1)
                
                stats_text = f'n={n_cells_display}\nHealth={time_health:.2f}'
                ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, va='top', ha='left',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
            else:
                ax.text(0.5, 0.5, 'No cells', ha='center', va='center', 
                       transform=ax.transAxes, fontsize=12, color='gray')
            
            ax.set_title(f'{phase_name}\n(t={tp:.0f}ms)', **NATURE_STYLE['subtitle'])
            ax.set_xlabel('X (μm)', **NATURE_STYLE['axis_label'])
            ax.set_ylabel('Y (μm)', **NATURE_STYLE['axis_label'])
            ax.grid(True, alpha=0.3)
            ax.set_aspect('equal')
            
            if len(self.cells) > 0:
                all_x = [cell.position[0] for cell in self.cells]
                all_y = [cell.position[1] for cell in self.cells]
                ax.set_xlim(min(all_x)-50, max(all_x)+50)
                ax.set_ylim(min(all_y)-50, max(all_y)+50)
        
        ax_health = fig.add_subplot(gs[1, 0:5])
        
        ax_cbar = fig.add_subplot(gs[1, 5])
        sm = plt.cm.ScalarMappable(cmap=plt.cm.viridis, norm=plt.Normalize(0, 1))
        sm.set_array([])
        cbar = plt.colorbar(sm, cax=ax_cbar, orientation='vertical', shrink=0.9)
        cbar.set_label('Health Status', **NATURE_STYLE['axis_label'])
        
        current_health_values = np.array([cell.health_status for cell in self.cells])
        
        # Plot health distribution
        if len(current_health_values) > 0:
            ax_health.hist(current_health_values, bins=20, alpha=0.7, color='green', 
                          edgecolor='darkgreen', linewidth=0.5, density=True)
            ax_health.axvline(current_health_values.mean(), color='red', linestyle='--', 
                             linewidth=2, label=f'Mean: {current_health_values.mean():.2f}')
            ax_health.set_xlabel('Health Status', **NATURE_STYLE['axis_label'])
            ax_health.set_ylabel('Density', **NATURE_STYLE['axis_label'])
            ax_health.set_title('Population Health Distribution', **NATURE_STYLE['subtitle'])
            ax_health.legend(**NATURE_STYLE['legend'])
            ax_health.grid(True, alpha=0.3)
            ax_health.set_xlim(0, 1)
        else:
            ax_health.text(0.5, 0.5, 'No health data', ha='center', va='center', 
                          transform=ax_health.transAxes, fontsize=12, color='gray')
        
        fig.suptitle('Oligodendrocyte Population Time Dynamics', **NATURE_STYLE['main_title'])
        
        plt.tight_layout()
        plt.subplots_adjust(top=0.92)
        
        # Save figure with proper naming - remove time suffix
        save_path = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations", 
                            'oligodendrocyte_population_spatial_distribution')
        
        subplot_names = ['initial_spatial', 'degradation_spatial', 'minimum_spatial', 
                        'recovery_spatial', 'final_spatial', 'health_analysis']
        
        try:
            saved_files = save_subplots_and_combined(fig, save_path, subplot_names, dpi=300)
            print(f"Oligodendrocyte population visualization saved in dual formats with {len(subplot_names)} subplots")
        except Exception as e:
            print(f"❌ Error saving oligodendrocyte population plot: {e}")
        finally:
            plt.close()

def add_parameter_variation(params, repeat_index=None, variation_seed_offset=0):
    """add biological variability to parameters - enhanced version, providing greater variability (from Section_3)

    parameters:
        params: original parameters dictionary or MyelinParameters object
        repeat_index: repeat index for this simulation (used to ensure different variations for each repeat)
        variation_seed_offset: offset for random seed to ensure different variations for pre/post neurons
    returns:
        dictionary with variation parameters
    """
    # check if it is a MyelinParameters object
    try:
        from __main__ import MyelinParameters
        is_myelin_obj = isinstance(params, MyelinParameters)
    except (ImportError, NameError):
        # If MyelinParameters is not available, check by class name
        is_myelin_obj = hasattr(params, 'get_all_parameters') and callable(getattr(params, 'get_all_parameters', None))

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

    if ENABLE_BIOLOGICAL_NOISE and VARIATION_USE_FIXED_SEED and repeat_index is not None:
        unique_seed = (repeat_index * 1000003 + variation_seed_offset * 10007) % (2**31)
        rng = np.random.RandomState(unique_seed)
    elif ENABLE_BIOLOGICAL_NOISE and _REV_STATE.get('network_seed') is not None:
        # Revision: the code as copied drew the +-5 % cell-to-cell variation from an unseeded
        # generator (operating-system entropy), so no run could be repeated.  With a network seed
        # the variation of cell ``variation_seed_offset`` comes from (network seed, 6, cell index).
        rng = np.random.default_rng([int(_REV_STATE['network_seed']), int(_REV_SEED_STAGES['variation']),
                                     int(variation_seed_offset)])
        variation_info['variation_rng_mode'] = 'network_seed'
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
        synapse_weight_var = 1.0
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

        # 10. Cell parameter variation for network-level simulation: ±5%
        # Apply variation to basic cell parameters (gnabar, gkbar, gl, el, etc.)
        _skip_nabar_var = os.environ.get("SECTION6_DISABLE_NABAR_KBAR_VARIATION", "0") == "1"
        _rev_fixed_reversal = _rev_flags.fixed_reversal()
        for param_key in ['gnabar', 'gkbar', 'gl', 'el', 'ena', 'ek', 'L', 'diam']:
            if param_key in varied_params:
                # S5 channel-variation control: consume the same draw even
                # when suppressed, so gl/el, L and diam retain the same noise.
                param_variation = 1 + rng.normal(0, 0.05)
                if _skip_nabar_var and param_key in ('gnabar', 'gkbar'):
                    variation_info['variation_factors'][f'{param_key}_var'] = 1.0
                    continue
                if _rev_fixed_reversal and param_key in ('ena', 'ek'):
                    # Revision (NIMG_REV_FIXED_REVERSAL): drawn but not applied, so the later parameters keep their values
                    variation_info['variation_factors'][f'{param_key}_var'] = 1.0
                    continue
                varied_params[param_key] *= param_variation
                variation_info['variation_factors'][f'{param_key}_var'] = param_variation

    # add variation information to the return dictionary
    varied_params['_variation_info'] = variation_info

    return varied_params


def determine_cell_type(z_position):
    """Determine cell type based on z-axis position (used e.g. for glia when needed).
    Uses unified CA1_LAYER_Z_RANGES (Section_5 and Section_6 consistent)."""
    global_ratios = CELL_RATIOS[SIMULATION_STATE]
    rand_global = np.random.random()
    if rand_global < global_ratios['neurons']:
        z_min, z_max = CA1_LAYER_Z_RANGES['SP']
        if z_min <= z_position < z_max:
            layer_dist = LAYER_CELL_DISTRIBUTION['pyramidal_layer']
        else:
            if CA1_LAYER_Z_RANGES['SO'][0] <= z_position < CA1_LAYER_Z_RANGES['SO'][1]:
                layer_dist = LAYER_CELL_DISTRIBUTION['stratum_oriens']
            elif CA1_LAYER_Z_RANGES['SR'][0] <= z_position < CA1_LAYER_Z_RANGES['SR'][1]:
                layer_dist = LAYER_CELL_DISTRIBUTION['stratum_radiatum']
            else:
                layer_dist = LAYER_CELL_DISTRIBUTION['stratum_lacunosum']
        neuron_total = layer_dist['pyramidal'] + layer_dist['interneuron']
        pyramidal_prob = layer_dist['pyramidal'] / neuron_total
        return 'pyramidal' if np.random.random() < pyramidal_prob else 'interneuron'
    else:
        glial_total = global_ratios['astrocytes'] + global_ratios['oligodendrocytes'] + global_ratios['microglia']
        if glial_total > 1e-12:
            astrocyte_prob = global_ratios['astrocytes'] / glial_total
            oligodendrocyte_prob = global_ratios['oligodendrocytes'] / glial_total
        else:
            return 'astrocyte'
        rand_glial = np.random.random()
        if rand_glial < astrocyte_prob:
            return 'astrocyte'
        elif rand_glial < astrocyte_prob + oligodendrocyte_prob:
            return 'oligodendrocyte'
        else:
            return 'microglia'


def create_ca1_positions(num_cells):
    """Create spatial positions of CA1 cells. SP = pyramidal somata; interneurons in SO/SR/SLM; glia by layer.
    Uses unified CA1_LAYER_Z_RANGES and CA1_LAYER_PROBABILITIES (Section_5 and Section_6 consistent)."""
    positions = np.zeros((num_cells, 3))
    cell_types = []
    global_ratios = CELL_RATIOS[SIMULATION_STATE]
    neuron_ratio = global_ratios['neurons']
    glial_total = (
        global_ratios['astrocytes']
        + global_ratios['oligodendrocytes']
        + global_ratios['microglia']
    )
    if glial_total > 1e-12:
        astrocyte_prob = global_ratios['astrocytes'] / glial_total
        oligodendrocyte_prob = global_ratios['oligodendrocytes'] / glial_total
    else:
        astrocyte_prob = oligodendrocyte_prob = 0.0

    for i in range(num_cells):
        x = np.random.uniform(SPATIAL_BOUNDS['x_range'][0], SPATIAL_BOUNDS['x_range'][1])
        y = np.random.uniform(SPATIAL_BOUNDS['y_range'][0], SPATIAL_BOUNDS['y_range'][1])

        rand_global = np.random.random()
        if rand_global < neuron_ratio:
            # Neuron: pyramidal soma in SP only, interneuron soma in SO/SR/SLM
            if np.random.random() < PYRAMIDAL_RATIO:
                cell_type = 'pyramidal'
                z_min, z_max = CA1_LAYER_Z_RANGES['SP']
                z = np.random.uniform(z_min, z_max)
            else:
                cell_type = 'interneuron'
                layer_name = np.random.choice(list(INTERNEURON_LAYER_PROB.keys()), p=list(INTERNEURON_LAYER_PROB.values()))
                z_min, z_max = CA1_LAYER_Z_RANGES[layer_name]
                z = np.random.uniform(z_min, z_max)
        else:
            # Glia: place by layer thickness (SO 0.25, SP 0.15, SR 0.45, SLM 0.15)
            r = np.random.random()
            if r < 0.25:
                z_min, z_max = CA1_LAYER_Z_RANGES['SO']
            elif r < 0.40:
                z_min, z_max = CA1_LAYER_Z_RANGES['SP']
            elif r < 0.85:
                z_min, z_max = CA1_LAYER_Z_RANGES['SR']
            else:
                z_min, z_max = CA1_LAYER_Z_RANGES['SLM']
            z = np.random.uniform(z_min, z_max)
            g = np.random.random()
            if g < astrocyte_prob:
                cell_type = 'astrocyte'
            elif g < astrocyte_prob + oligodendrocyte_prob:
                cell_type = 'oligodendrocyte'
            else:
                cell_type = 'microglia'

        positions[i] = [x, y, z]
        cell_types.append(cell_type)

    return positions, cell_types

# Add global dictionary at the top of the file, for storing neurons with non-attachable properties
NEURON_VTRACES = {}
NEURON_SOMA_IMEM = {}
NEURON_AXON_VTRACES = {}

def attach_soma_imem_trace(soma):
    try:
        im_vec = h.Vector()
        _rev_rec(im_vec, soma(0.5)._ref_i_membrane_)
        NEURON_SOMA_IMEM[id(soma)] = {'vec': im_vec}
        return True
    except Exception as e:
        logging.warning(f"attach_soma_imem_trace failed: {e}")
        return False

def attach_v_trace(soma):
    """Add membrane potential recording to neurons"""
    try:
        # Create recording vector
        v_vec = h.Vector()
        t_vec = h.Vector()

        # Record
        _rev_rec(t_vec, h._ref_t)
        _rev_rec(v_vec, soma(0.5)._ref_v)

        def limit_voltage_handler():
            """Safer voltage clamping"""
            try:
                # First check if soma exists and is valid
                if soma is None or not h.Section.exists(soma):
                    return

                if not hasattr(soma(0.5), 'v'):
                    return

                v = soma(0.5).v
                if v > 70:
                    soma(0.5).v = 70
                elif v < -90:
                    soma(0.5).v = -90
                elif np.isnan(v):
                    soma(0.5).v = SIMULATION_PARAMS['v_init']

            except:
                pass

        # Add FInitializeHandler to call limit_voltage_handler during initialization
        fih1 = h.FInitializeHandler(limit_voltage_handler)  # Call during initialization

        # Save to global dictionary
        NEURON_VTRACES[id(soma)] = {
            'vec': v_vec,
            't': t_vec,
            'fih1': fih1,
        }

        return True

    except Exception as e:
        print(f"Error attaching recording to {soma.name()}: {e}")
        traceback.print_exc()
        return False

def create_neural_network(num_neurons=300):
    """Create neural network using SWC morphology data, supporting random morphology selection"""
    global GLIAL_INSTANCES, SECTION_ECS_LAYER_OVERRIDE, SECTION6_MECH1_BASE_EL, NEURON_SOMA_IMEM
    
    # Initialize GLIAL_INSTANCES if it doesn't exist
    if GLIAL_INSTANCES is None:
        GLIAL_INSTANCES = {}
    try:
        # Reset per-network layer overrides (avoid stale id reuse).
        SECTION_ECS_LAYER_OVERRIDE = {}
        SECTION6_MECH1_BASE_EL = {}
        NEURON_SOMA_IMEM = {}
        SECTION6_CELL_SECTIONS.clear()
        NEURON_AXON_VTRACES.clear()
        _rev_registry.clear()
        _REV_STATE['network_summary'] = None
        _REV_STATE['_axon_counter'] = 0
        globals()['_SCHAFFER_ECS_DRIVE'] = None
        if ENABLE_REFINED_LFP_IMEM:
            try:
                cv = h.CVode()
                cv.use_fast_imem(1)
                try:
                    cv.active(0)
                except Exception:
                    pass
                logging.debug("Section_6: CVode use_fast_imem before network build (soma imem)")
            except Exception as e:
                logging.warning(f"Section_6: could not enable fast_imem before network build: {e}")
        # Load morphology file library
        morphology_data, morphology_paths = load_morphology_files()

        # Create myelin dynamics manager
        # Revision: the myelin parameters are those of the 'csds' table whatever the cell census (normal networks of the
        # static runs differ only in the census); for SIMULATION_STATE == 'csds' this is the line as it was.
        myelin_manager = MyelinDynamics('csds')

        # Create neurons, record vectors, etc.
        neurons = []
        axons = []
        _rev_reseed('positions')
        positions, cell_types = create_ca1_positions(num_neurons)

        # Get parameters
        cell_params = CELL_PARAMETERS[SIMULATION_STATE]

        # Create neurons
        tracked_pyramidal = False  # Flag to track pyramidal neuron
        tracked_interneuron = False  # Flag to track interneuron

        # Record used morphology files
        used_morphologies = {
            'pyramidal': {},
            'interneuron': {},
            'astrocyte': {},
            'oligodendrocyte': {},
            'microglia': {}
        }

        # Create all neurons
        for i in range(num_neurons):
            _rev_reseed('cell', i)
            cell_type = cell_types[i]

            # Select morphology data based on cell type
            if cell_type in morphology_data and morphology_data[cell_type]:
                # Randomly select a morphology from the corresponding type library
                n_m = len(morphology_data[cell_type])
                idx = random.randrange(n_m)
                swc_data = morphology_data[cell_type][idx]
                morph_file = morphology_paths[cell_type][idx]
                morph_id = os.path.normpath(os.path.abspath(morph_file))
                if morph_id not in used_morphologies[cell_type]:
                    used_morphologies[cell_type][morph_id] = 1
                else:
                    used_morphologies[cell_type][morph_id] += 1
            else:
                # If no morphology data, create simple stick model
                soma = h.Section(name=f'soma_{i}')

                # Set neuron parameters with biological variation (from Section_3)
                base_params = cell_params[cell_type]
                params = add_parameter_variation(base_params, repeat_index=None, variation_seed_offset=i)

                # Configure neuron
                soma.L = params['L']
                soma.diam = params['diam']
                soma.insert('hh')
                soma.gnabar_hh = params['gnabar']
                soma.gkbar_hh = params['gkbar']
                soma.gl_hh = params['gl']
                soma.el_hh = params['el']

                for seg in soma:
                    seg.ena = params['ena']
                    seg.ek = params['ek']

                all_sections = [soma]

            # Create neuron from SWC
            if 'swc_data' in locals():
                soma, all_sections = create_neuron_from_swc(swc_data, f'cell_{i}', pos=positions[i],
                                                              cell_type=cell_type)

                # Set neuron parameters with biological variation (from Section_3)
                base_params = cell_params[cell_type]
                params = add_parameter_variation(base_params, repeat_index=None, variation_seed_offset=i)

                # Configure electrical parameters for all sections
                for sec in all_sections:
                    sec.insert('hh')
                    _is_axon_sec = 'axon' in sec.name().lower()
                    if sec == soma:
                        sec.gnabar_hh = params['gnabar']
                    elif _is_axon_sec:
                        sec.gnabar_hh = params['gnabar'] * _non_soma_na_scale_for(cell_type)
                    else:
                        sec.gnabar_hh = params['gnabar']
                    sec.gkbar_hh = params['gkbar']
                    sec.gl_hh = params['gl']
                    sec.el_hh = params['el']

                    for seg in sec:
                        seg.ena = params['ena']
                        seg.ek = params['ek']

            # Add recording
            if not attach_v_trace(soma):
                print(f"Warning: Failed to attach voltage recording to neuron {i}")

            if (
                ENABLE_REFINED_LFP_IMEM
                and cell_type in ('pyramidal', 'interneuron')
                and position_in_refined_lfp_region(positions[i])
            ):
                attach_soma_imem_trace(soma)

            SECTION_ECS_LAYER_OVERRIDE[id(soma)] = determine_ca1_layer(float(positions[i][2]))

            # Add myelination processing for neurons
            if cell_type in ['pyramidal', 'interneuron']:
                # Track the first pyramidal and interneuron found
                is_tracked = False
                if cell_type == 'pyramidal' and not tracked_pyramidal:
                    is_tracked = True
                    tracked_pyramidal = True
                    print(f"Tracking pyramidal neuron {i}")
                elif cell_type == 'interneuron' and not tracked_interneuron:
                    is_tracked = True
                    tracked_interneuron = True
                    print(f"Tracking interneuron {i}")

                # Use modified add_myelin function, passing morphology
                axon = add_myelin(soma, cell_type, myelin_manager, is_tracked=is_tracked,
                                  morphology_sections=all_sections)
                if axon:
                    axons.append(axon)
                    if cell_type == 'pyramidal':
                        try:
                            _ax_secs = (getattr(axon, 'all_axon_sections', None)
                                        or getattr(axon, 'sections', None) or [])
                            if _ax_secs:
                                _tip = _ax_secs[-1]
                                _axv = h.Vector(); _rev_rec(_axv, _tip(0.5)._ref_v)
                                _axt = h.Vector(); _rev_rec(_axt, h._ref_t)
                                NEURON_AXON_VTRACES[id(soma)] = {'vec': _axv, 't': _axt}
                        except Exception:
                            pass
                
                # Apply dynamic resting potential based on myelin layers (aligned with Section_3/5)
                # CRITICAL: Always set resting potential, even if axon is None or has no layers
                # This ensures neurons start with correct membrane potential before simulation begins
                if axon is not None and hasattr(axon, 'layers'):
                    myelin_layers = axon.layers
                else:
                    # If no axon or no layers, get initial myelin layers from myelin_manager
                    initial_data = myelin_manager.calculate_myelin_parameters(0, cell_type=cell_type, is_tracked_neuron=False)
                    # Section_6 MyelinDynamics returns (thickness, num_layers, g_ratio, adjusted_index);
                    # Section_5-style dict is not used here.
                    if isinstance(initial_data, dict):
                        myelin_layers = initial_data.get('num_layers', 16 if cell_type == 'pyramidal' else 8)
                    else:
                        myelin_layers = initial_data[1]
                
                base_v_rest = params.get('el', -60.0)  # Get base resting potential from params
                v_rest = calculate_dynamic_resting_potential(
                    myelin_layers=myelin_layers,
                    base_v_rest=base_v_rest,
                    cell_type=cell_type,
                    cell=soma
                )
                apply_resting_potential_to_cell(soma, v_rest, cell_type)
                SECTION6_MECH1_BASE_EL[id(soma)] = float(
                    params.get('el', cell_params[cell_type].get('el', -60.0))
                )
                logging.debug(f"Applied initial resting potential {v_rest:.2f} mV to {cell_type} neuron {i} (myelin_layers={myelin_layers})")
                if cell_type == 'pyramidal' and _rev_ca1.active():
                    # Revision (NIMG_REV_PYR_CHANNELS=ca1): CA1 channels of Migliore et al. 1999 instead of hh,
                    # scaled by this cell's variation of gNa and gK (revcore/ca1_channels.py).
                    _ca1_counts = _rev_ca1.convert_cell(
                        h, soma, all_sections, getattr(axon, 'all_axon_sections', None) or [],
                        na_factor=float(params['gnabar']) / float(base_params['gnabar']),
                        k_factor=float(params['gkbar']) / float(base_params['gkbar']))
                    if not _REV_STATE.get('_ca1_reported'):
                        print(f"[REV] CA1 channels, pyramidal cell {i}: {_ca1_counts}")
                        _REV_STATE['_ca1_reported'] = True

            neurons.append(soma)
            try:
                if 'all_sections' in locals() and all_sections:
                    SECTION6_CELL_SECTIONS[id(soma)] = list(all_sections)
            except Exception:
                pass
            
            # Create glial cell instances with morphology sections
            if cell_type == 'astrocyte':
                # Create astrocyte instance
                astrocyte_instance = Astrocyte(positions[i], health_status=1.0)
                # Store morphology sections if available
                astrocyte_instance.morphology_sections = all_sections if 'all_sections' in locals() else None
                # Use global dictionary to store association
                GLIAL_INSTANCES[id(soma)] = astrocyte_instance
                
            elif cell_type == 'oligodendrocyte':
                # Create enhanced oligodendrocyte instance
                oligo_instance = Oligodendrocyte(positions[i], health_status=1.0)
                oligo_instance.calcium_target = 0.15  # Set target calcium level
                # Store morphology sections if available
                oligo_instance.morphology_sections = all_sections if 'all_sections' in locals() else None
                # Use global dictionary to store association
                GLIAL_INSTANCES[id(soma)] = oligo_instance

        # Print morphology usage statistics
        print("\nMorphology usage statistics:")
        for cell_type, usage in used_morphologies.items():
            if usage:
                print(f"  {cell_type.capitalize()}:")
                for morph_path, count in sorted(usage.items(), key=lambda x: (-x[1], os.path.basename(x[0]))):
                    print(f"    {os.path.basename(morph_path)}: used {count} times")

        if not tracked_pyramidal:
            print("Warning: No pyramidal neuron found for tracking!")
        if not tracked_interneuron:
            print("Warning: No interneuron found for tracking!")

        # Create synaptic connections
        print("\nCreating synaptic connections...")
        _rev_reseed('connections')
        connections = create_synaptic_connections(neurons, positions, cell_types, myelin_manager=myelin_manager, axons=axons)

        # Set stimuli
        _rev_reseed('stimuli')
        stim_manager = PoissonStimulusManager(neurons, SIMULATION_PARAMS, cell_types)
        stim_manager.setup_stimuli()

        if ENABLE_SCHAFFER_ECS_DRIVE:
            try:
                drive = install_schaffer_ecs_drive(neurons, cell_types, myelin_manager)
                globals()['_SCHAFFER_ECS_DRIVE'] = drive
                print(f"- Installed Schaffer ECS drive: {len(drive['sites'])} synapses on "
                      f"{drive['n_fibres']['pyramidal']} pyramidal + {drive['n_fibres']['interneuron']} interneuron fibers "
                      f"(rate={SCHAFFER_ECS_RATE_HZ}Hz, w={SCHAFFER_ECS_WEIGHT}, "
                      f"syn/pyr={SCHAFFER_ECS_SYN_PER_PYR})")
            except Exception as e:
                print(f"[WARNING] install_schaffer_ecs_drive failed: {type(e).__name__}: {e}")
                globals()['_SCHAFFER_ECS_DRIVE'] = None

        print("\nNetwork creation completed:")
        print(f"- Created {len(neurons)} neurons")
        print(f"- Created {len(axons)} myelinated axons")
        print(f"- Created {len(connections)} synaptic connections")

        try:
            _REV_STATE['network_summary'] = _rev_network_summary(neurons, positions, cell_types, connections)
            _s = _REV_STATE['network_summary']
            try:
                # parameter values read back from the built sections (run manifest)
                _s['model_probe'] = _rev_model_probe.probe()
            except Exception as _e:
                print(f"[REV] model probe failed: {type(_e).__name__}: {_e}")
            print(f"[REV] network: cells={_s['n_cells']} by type={_s['cell_type_counts']} "
                  f"sections={_s['n_sections']} segments={_s['n_segments']} "
                  f"connections={_s['connection_counts']} structure_sha1={_s['structure_sha1'][:12]}")
        except Exception as _e:
            print(f"[REV] network summary failed: {type(_e).__name__}: {_e}")

        return neurons, axons, positions, cell_types, myelin_manager, stim_manager, connections

    except Exception as e:
        print(f"Error in network creation: {type(e).__name__}")
        traceback.print_exc()
        return None


def _rev_network_summary(neurons, positions, cell_types, connections):
    """Counts and a fingerprint of the network structure (written to the run manifest).

    structure_sha1 covers cell types, soma positions, the reconstruction chosen for every cell
    and the list of (pre, post, type) connections - not the weights or wrap counts."""
    import hashlib
    idx_of = {id(s): i for i, s in enumerate(neurons)}
    counts = {}
    for ct in cell_types:
        counts[ct] = counts.get(ct, 0) + 1
    n_sec = n_seg = 0
    morph = []
    seg_by_type = {}
    chain_pairs = {}
    for i, soma in enumerate(neurons):
        rec = _rev_registry.get(soma)
        secs = rec.all_sections() if rec is not None else list(SECTION6_CELL_SECTIONS.get(id(soma), [soma]))
        ns = sum(int(s.nseg) for s in secs)
        n_sec += len(secs)
        n_seg += ns
        seg_by_type[cell_types[i]] = seg_by_type.get(cell_types[i], 0) + ns
        morph.append(os.path.basename(rec.morph_file) if (rec is not None and rec.morph_file) else '')
        if rec is not None and rec.chain_info:
            chain_pairs.setdefault(cell_types[i], []).append(int(rec.chain_info['n_pairs']))
    conn_counts = {}
    conn_list = []
    for c in connections:
        key = f"{getattr(c, 'pre_cell_type', '?')}->{getattr(c, 'post_cell_type', '?')}"
        conn_counts[key] = conn_counts.get(key, 0) + 1
        conn_list.append((idx_of.get(id(getattr(c, 'pre', None)), -1), idx_of.get(id(getattr(c, 'post', None)), -1),
                          str(getattr(c, 'connection_type', '?'))))
    hsh = hashlib.sha1()
    hsh.update('|'.join(cell_types).encode())
    hsh.update(np.round(np.asarray(positions, dtype=float), 6).tobytes())
    hsh.update('|'.join(morph).encode())
    hsh.update(repr(sorted(conn_list)).encode())
    w = hashlib.sha1()
    try:
        w.update(np.round(np.array([float(c.weight) for c in connections] or [0.0]), 9).tobytes())
        w.update(np.round(np.array([float(c.delay) for c in connections] or [0.0]), 9).tobytes())
        w_hex = w.hexdigest()
    except Exception:
        w_hex = None
    return dict(
        n_cells=len(neurons), cell_type_counts=counts, n_sections=int(n_sec), n_segments=int(n_seg),
        segments_by_cell_type=seg_by_type, connection_counts=conn_counts, n_connections=len(connections),
        morphology_counts={m: morph.count(m) for m in sorted(set(morph)) if m},
        chain_internodes_mean={k: float(np.mean(v)) for k, v in chain_pairs.items()},
        structure_sha1=hsh.hexdigest(), weights_delays_sha1=w_hex,
    )


class SynapticConnection:
    def __init__(self, pre_neuron, post_neuron, connection_type, weight_range=None, delay_range=None, 
                 myelin_manager=None, pre_axon=None, pre_cell_type=None, post_cell_type=None):
        """Initialize synaptic connection
        
        Parameters:
            pre_neuron: Pre-synaptic neuron object
            post_neuron: Post-synaptic neuron object
            connection_type: 'excitatory' or 'inhibitory'
            weight_range: Optional weight range tuple
            delay_range: Optional delay range tuple
            myelin_manager: MyelinDynamics instance (optional, for dynamic reversal potential)
            pre_axon: Pre-synaptic myelinated axon object (optional, for getting myelin layers)"""
        self.pre = pre_neuron
        self.post = post_neuron
        self.connection_type = connection_type
        self.myelin_manager = myelin_manager
        self.pre_axon = pre_axon
        self.pre_cell_type = pre_cell_type if pre_cell_type is not None else (
            'pyramidal' if hasattr(pre_neuron, 'cell_type') and getattr(pre_neuron, 'cell_type', None) == 'pyramidal' else 'interneuron'
        )
        self.post_cell_type = post_cell_type if post_cell_type is not None else (
            'pyramidal' if hasattr(post_neuron, 'cell_type') and getattr(post_neuron, 'cell_type', None) == 'pyramidal' else 'interneuron'
        )
        
        # Use Section_3 synaptic weights based on connection type
        if weight_range is None:
            # Determine connection type from neuron types
            pre_type = self.pre_cell_type
            post_type = self.post_cell_type
            
            # Use Section_3 weights
            if (pre_type, post_type) in SYNAPTIC_WEIGHTS:
                self.weight = SYNAPTIC_WEIGHTS[(pre_type, post_type)]
            else:
                # Fallback to default weights
                if connection_type == 'excitatory':
                    self.weight = 0.005
                elif connection_type == 'inhibitory':
                    self.weight = 0.05
                else:
                    self.weight = 0.01
        else:
            # Use provided weight range
            self.weight = np.random.uniform(weight_range[0], weight_range[1])
        
        # Set default delay range
        if delay_range is None:
            delay_range = (0.5, 5.0)
            
        self.delay = np.random.uniform(delay_range[0], delay_range[1])
        
        # Other attributes
        self.netcon = None
        self.syn = None
        
        # Set synapse
        self.setup_connection()
    
    def setup_connection(self):
        """Set synaptic connection with dynamic reversal potential based on myelin layers"""
        from neuron import h
        
        # Determine post-synaptic target type and position
        # Synapses are built on dendrites (most synapses are on dendrites in SR layer)
        # Use first available dendrite section, or fallback to soma if no dendrite available
        if hasattr(self.post, 'soma'):
            # Composite neuron object
            dend = getattr(self.post, 'dend', None)
            if dend is not None:
                if isinstance(dend, list):
                    if len(dend) > 0:
                        post_section = dend[0]  # Use first dendrite
                        post_loc = 0.5
                    else:
                        post_section = self.post.soma
                        post_loc = 0.5
                else:
                    post_section = dend
                    post_loc = 0.5
            else:
                # Fallback to soma if no dendrite available
                post_section = self.post.soma
                post_loc = 0.5
        else:
            # Direct neuron part
            post_section = self.post
            post_loc = 0.5
        
        # Store synapse location for voltage recording
        self.syn_section = post_section
        self.syn_location = post_loc
        
        pre_type = self.pre_cell_type
        
        # Get myelin layers for dynamic reversal potential calculation
        myelin_layers = None
        if self.pre_axon is not None and hasattr(self.pre_axon, 'layers'):
            myelin_layers = self.pre_axon.layers
        elif self.myelin_manager is not None:
            # Get current myelin parameters from myelin_manager
            myelin_data = self.myelin_manager.calculate_myelin_parameters(0, cell_type=pre_type)
            if isinstance(myelin_data, dict):
                myelin_layers = myelin_data.get('num_layers', None)
            else:
                myelin_layers = myelin_data[1]
        
        # Calculate base reversal potential based on pre-synaptic neuron type (aligned with Section_3/5)
        # Section_3/5 use pre_type to determine base_e_rev: pyramidal = -20 mV, interneuron = -80 mV
        if pre_type == 'pyramidal':
            base_e_rev = 0.0
        else:
            base_e_rev = -80.0
        
        # Calculate dynamic reversal potential if myelin information is available
        if myelin_layers is not None:
            e_rev = calculate_dynamic_reversal_potential(
                myelin_layers=myelin_layers,
                base_e_rev=base_e_rev,
                pre_type=pre_type,
                pre_cell=self.pre,
                post_cell=self.post,
                syn_section=self.syn_section,
                syn_location=self.syn_location,
                repeat_index=globals().get('_ECS_REPEAT_INDEX'),
            )
        else:
            e_rev = base_e_rev  # Use base reversal potential if no myelin info

        w_eff = float(self.weight)
        if myelin_layers is not None:
            w_eff *= _mech1_presynaptic_weight_factor(float(myelin_layers), pre_type)
        
        if pre_type == 'pyramidal':
            self.syn = h.Exp2Syn(post_section(post_loc))
            if PYR2INT_FAST_SYNAPSE and self.post_cell_type == 'interneuron':
                self.syn.tau1 = float(PYR2INT_TAU1_MS)
                self.syn.tau2 = float(PYR2INT_TAU2_MS)
            else:
                self.syn.tau1 = 5.0
                self.syn.tau2 = 12.5
            self.syn.e = e_rev
        else:
            self.syn = h.Exp2Syn(post_section(post_loc))
            self.syn.tau1 = 5.0
            self.syn.tau2 = 35.0
            self.syn.e = e_rev

        pre_section = self.pre.soma if hasattr(self.pre, 'soma') else self.pre
        pre_loc = 0.5
        netcon_threshold = -55.0
        axon_secs = []
        if self.pre_axon is not None and hasattr(self.pre_axon, 'all_axon_sections'):
            axon_secs = [sec for sec in self.pre_axon.all_axon_sections if sec is not None]
        elif hasattr(self.pre, 'axon'):
            try:
                if isinstance(self.pre.axon, list):
                    axon_secs = self.pre.axon
                else:
                    try:
                        axon_secs = list(self.pre.axon)
                    except TypeError:
                        axon_secs = [self.pre.axon]
            except Exception:
                axon_secs = []

        if axon_secs:
            try:
                node_idx = []
                for i, sec in enumerate(axon_secs):
                    try:
                        sec.push()
                        if hasattr(sec(0.5), 'hh') or _rev_ca1.is_converted(sec):  # Revision: CA1 nodes (nax) too
                            node_idx.append(i)
                        h.pop_section()
                    except Exception:
                        try:
                            h.pop_section()
                        except Exception:
                            pass
                if node_idx:
                    src_idx = max(node_idx)
                    pre_section = axon_secs[src_idx]
                    pre_loc = 0.5
                    netcon_threshold = SECTION6_NETCON_RELEASE_THRESHOLD_MV
                else:
                    found_hh = False
                    for back_idx in range(len(axon_secs) - 1, -1, -1):
                        sec = axon_secs[back_idx]
                        try:
                            sec.push()
                            has_hh = hasattr(sec(0.5), 'hh') or _rev_ca1.is_converted(sec)
                            h.pop_section()
                        except Exception:
                            try:
                                h.pop_section()
                            except Exception:
                                has_hh = False
                        if has_hh:
                            pre_section = sec
                            pre_loc = 0.5
                            netcon_threshold = SECTION6_NETCON_RELEASE_THRESHOLD_MV
                            found_hh = True
                            break
                    if not found_hh:
                        if NETCON_ALLOW_SOMA_FALLBACK:
                            logging.warning(
                                "SynapticConnection: no axon HH — using soma NetCon source (fallback enabled)"
                            )
                        else:
                            netcon_threshold = float(NETCON_DISABLE_THRESHOLD_MV)
                            logging.warning(
                                "SynapticConnection: no axon HH — NetCon disabled "
                                "(NETCON_ALLOW_SOMA_FALLBACK=False)"
                            )
            except Exception as e:
                if NETCON_ALLOW_SOMA_FALLBACK:
                    logging.warning(f"SynapticConnection: NetCon fallback soma: {e}")
                else:
                    netcon_threshold = float(NETCON_DISABLE_THRESHOLD_MV)
                    logging.warning(f"SynapticConnection: NetCon disabled: {e}")
        elif not NETCON_ALLOW_SOMA_FALLBACK:
            netcon_threshold = float(NETCON_DISABLE_THRESHOLD_MV)
            logging.warning(
                "SynapticConnection: no axon sections — NetCon disabled (NETCON_ALLOW_SOMA_FALLBACK=False)"
            )

        _ensure_refracdetect_mechanism()
        if hasattr(h, "RefracDetect"):
            self._spike_detector = h.RefracDetect(pre_section(pre_loc))
            self._spike_detector.thresh = netcon_threshold
            self._spike_detector.hyst = SECTION6_NETCON_HYSTERESIS_MV
            self._spike_detector.refrac = SECTION6_NETCON_REFRAC_MS
            self.netcon = h.NetCon(self._spike_detector, self.syn)
        else:
            self._spike_detector = None
            self.netcon = h.NetCon(pre_section(pre_loc)._ref_v, self.syn, sec=pre_section)
            self.netcon.threshold = netcon_threshold
        self.netcon.weight[0] = w_eff * _recurrent_scale(self.pre_cell_type, self.post_cell_type)
        self.netcon.delay = self.delay

    def update_mech1_synaptic_params(self, time_point=None):
        if self.netcon is None or self.syn is None:
            return
        pre_type = self.pre_cell_type
        myelin_layers = None
        if self.pre_axon is not None and hasattr(self.pre_axon, 'layers'):
            myelin_layers = int(self.pre_axon.layers)
        elif self.myelin_manager is not None and time_point is not None:
            myelin_data = self.myelin_manager.calculate_myelin_parameters(
                time_point, cell_type=pre_type, is_tracked_neuron=False)
            if isinstance(myelin_data, dict):
                myelin_layers = myelin_data.get('num_layers')
            else:
                myelin_layers = myelin_data[1]
        if myelin_layers is None:
            return
        if pre_type == 'pyramidal':
            base_e_rev = 0.0
        else:
            base_e_rev = -80.0
        e_rev = calculate_dynamic_reversal_potential(
            myelin_layers=myelin_layers,
            base_e_rev=base_e_rev,
            pre_type=pre_type,
            pre_cell=self.pre,
            post_cell=self.post,
            syn_section=self.syn_section,
            syn_location=self.syn_location,
            repeat_index=globals().get('_ECS_REPEAT_INDEX'),
        )
        self.syn.e = e_rev
        w_scale = _mech1_presynaptic_weight_factor(float(myelin_layers), pre_type)
        try:
            self.netcon.weight[0] = float(self.weight) * w_scale * _recurrent_scale(self.pre_cell_type, self.post_cell_type)
        except Exception:
            pass


def _section6_soma_id_to_axon(neurons, cell_types, axons):
    out = {}
    ax_it = iter(axons or [])
    for soma, ct in zip(neurons, cell_types):
        if ct not in ('pyramidal', 'interneuron'):
            continue
        try:
            out[id(soma)] = next(ax_it)
        except StopIteration:
            break
    return out


def update_section6_mech1_network_state(connections, neurons, cell_types, axons, myelin_manager, time_point):
    if not SECTION6_DYNAMIC_MECH1_DURING_SIM:
        return
    soma_to_axon = _section6_soma_id_to_axon(neurons, cell_types, axons)
    cell_params_state = CELL_PARAMETERS.get(SIMULATION_STATE, CELL_PARAMETERS.get('csds', {}))
    for conn in connections:
        try:
            conn.update_mech1_synaptic_params(time_point)
        except Exception as e:
            logging.debug(f"update_mech1_synaptic_params: {type(e).__name__}: {e}")
    for i, soma in enumerate(neurons):
        ct = cell_types[i]
        if ct not in ('pyramidal', 'interneuron'):
            continue
        ax = soma_to_axon.get(id(soma))
        if ax is not None and hasattr(ax, 'layers'):
            ml = ax.layers
        elif myelin_manager is not None:
            md = myelin_manager.calculate_myelin_parameters(time_point, cell_type=ct, is_tracked_neuron=False)
            if isinstance(md, dict):
                ml = md.get('num_layers', 16 if ct == 'pyramidal' else 8)
            else:
                ml = md[1]
        else:
            continue
        try:
            # Revision (log only): wrap count used for the resting potential and the initial
            # segment of cell i at this update.  It is a separate draw from the phase
            # distribution, not the wrap count of the cell's own axon (``ax.layers`` does not
            # exist; the axon object stores ``num_layers``).
            _REV_STATE.setdefault('_mech1_layers_now', {})[int(i)] = int(ml)
        except Exception:
            pass
        base_el = SECTION6_MECH1_BASE_EL.get(id(soma))
        if base_el is None:
            base_el = float(cell_params_state.get(ct, {}).get('el', -60.0))
        try:
            v_rest = calculate_dynamic_resting_potential(
                myelin_layers=ml,
                base_v_rest=float(base_el),
                cell_type=ct,
                cell=soma,
                repeat_index=globals().get('_ECS_REPEAT_INDEX'),
            )
            apply_resting_potential_to_cell(soma, v_rest, ct)
        except Exception as e:
            logging.debug(f"update_section6_mech1 resting: {type(e).__name__}: {e}")
        secs = SECTION6_CELL_SECTIONS.get(id(soma), [])
        if secs:
            try:
                _apply_s3_ais_to_sections(secs, ct, ml, myelin_manager=myelin_manager)
            except Exception as e:
                logging.debug(f"update_section6 AIS: {type(e).__name__}: {e}")


# ============================================================================
# ============================================================================
def _schaffer_sr_sites_for_soma(soma):
    secs = SECTION6_CELL_SECTIONS.get(id(soma), [])
    sr_sites, apical_sites, dend_sites = [], [], []
    for sec in secs:
        try:
            low = sec.name().lower()
        except Exception:
            continue
        if ('soma' in low) or ('axon' in low) or ('node' in low) or ('myelin' in low):
            continue
        dend_sites.append((sec, 0.5))
        if ('apical' in low) or ('apic' in low):
            apical_sites.append((sec, 0.5))
        z = get_section_z_at_rel_position(sec, 0.5)
        if z is not None and determine_ca1_layer(float(z)) == SCHAFFER_ECS_TARGET_LAYER:
            sr_sites.append((sec, 0.5))
    if sr_sites:
        return sr_sites
    if apical_sites:
        return apical_sites
    if dend_sites:
        return dend_sites
    return [(soma, 0.5)]


def _schaffer_current_layers(myelin_manager, time_point):
    try:
        md = myelin_manager.calculate_myelin_parameters(
            time_point, cell_type='pyramidal', is_tracked_neuron=False)
        if isinstance(md, dict):
            return int(md.get('num_layers', 16))
        return int(md[1])
    except Exception:
        return 16


def install_schaffer_ecs_drive(neurons, cell_types, myelin_manager):
    import random as _random
    rng = _random.Random(int(SCHAFFER_ECS_SEED))
    drive = {'netstims': [], 'netcons': [], 'syns': [], 'sites': [], 'randoms': []}
    interval = 1000.0 / max(float(SCHAFFER_ECS_RATE_HZ), 1e-6)
    total_time = float(SIMULATION_PARAMS.get('total_time', 2000.0))
    number = int(SCHAFFER_ECS_RATE_HZ * total_time / 1000.0 * 3 + 50)
    n_per = max(1, int(SCHAFFER_ECS_SYN_PER_PYR))

    layers0 = _schaffer_current_layers(myelin_manager, 0.0)
    wfac0 = _mech1_presynaptic_weight_factor(float(layers0), 'pyramidal')
    rep = globals().get('_ECS_REPEAT_INDEX')

    # Revision (NIMG_REV_SCHAFFER_TO_INT): feed-forward drive of the interneurons, one fibre each after all pyramidal fibres
    targets = [(s, c) for s, c in zip(neurons, cell_types) if c == 'pyramidal']
    if _rev_flags.schaffer_to_interneurons():
        targets += [(s, c) for s, c in zip(neurons, cell_types) if c == 'interneuron']
    drive['n_fibres'] = {t: sum(1 for _, c in targets if c == t) for t in ('pyramidal', 'interneuron')}
    drive['wscale'] = []   # per synapse, in the order of drive['sites']: NIMG_REV_SCHAFFER_INT_WEIGHT_SCALE for interneurons, else 1
    int_scale = float(_rev_flags.schaffer_int_weight_scale())
    fiber_idx = 0
    for soma, ct in targets:
        wscale = int_scale if ct == 'interneuron' else 1.0
        sites = _schaffer_sr_sites_for_soma(soma)
        if len(sites) >= n_per:
            chosen = rng.sample(sites, n_per)
        else:
            chosen = [rng.choice(sites) for _ in range(n_per)]

        ns = h.NetStim()
        ns.interval = interval
        ns.number = number
        ns.start = float(SCHAFFER_ECS_START_MS)
        ns.noise = float(SCHAFFER_ECS_NOISE)
        try:
            rstream = h.Random()
            rstream.Random123(int(SCHAFFER_ECS_SEED), fiber_idx + 1, 0)
            rstream.negexp(1)
            ns.noiseFromRandom(rstream)
            drive['randoms'].append(rstream)
        except Exception:
            pass
        drive['netstims'].append(ns)

        for sec, loc in chosen:
            syn = h.Exp2Syn(sec(loc))
            syn.tau1 = float(SCHAFFER_ECS_TAU1_MS)
            syn.tau2 = float(SCHAFFER_ECS_TAU2_MS)
            try:
                e_rev = calculate_dynamic_reversal_potential(
                    myelin_layers=int(layers0), base_e_rev=float(SCHAFFER_ECS_BASE_E_REV),
                    pre_type='pyramidal', post_cell=soma, syn_section=sec, syn_location=loc,
                    repeat_index=rep)
            except Exception:
                e_rev = float(SCHAFFER_ECS_BASE_E_REV)
            syn.e = e_rev
            nc = h.NetCon(ns, syn)
            nc.weight[0] = float(SCHAFFER_ECS_WEIGHT) * wfac0 * wscale
            nc.delay = float(SCHAFFER_ECS_DELAY_MS)
            drive['syns'].append(syn)
            drive['netcons'].append(nc)
            drive['sites'].append((syn, nc, soma, sec, loc))
            drive['wscale'].append(wscale)
        fiber_idx += 1
    return drive


def update_schaffer_ecs_drive(myelin_manager, time_point):
    drive = globals().get('_SCHAFFER_ECS_DRIVE')
    if not drive or not drive.get('sites'):
        return
    if not SECTION6_DYNAMIC_MECH1_DURING_SIM:
        return
    layers = _schaffer_current_layers(myelin_manager, time_point)
    _REV_STATE['_schaffer_layers_now'] = int(layers)   # Revision: log only
    wfac = _mech1_presynaptic_weight_factor(float(layers), 'pyramidal')
    rep = globals().get('_ECS_REPEAT_INDEX')
    w_base = float(SCHAFFER_ECS_WEIGHT)
    scales = drive.get('wscale') or [1.0] * len(drive['sites'])
    for (syn, nc, soma, sec, loc), wscale in zip(drive['sites'], scales):
        try:
            syn.e = calculate_dynamic_reversal_potential(
                myelin_layers=int(layers), base_e_rev=float(SCHAFFER_ECS_BASE_E_REV),
                pre_type='pyramidal', post_cell=soma, syn_section=sec, syn_location=loc,
                repeat_index=rep)
            nc.weight[0] = w_base * wfac * wscale
        except Exception:
            pass


def _corr_and_lag(idx_ts, fr_ts, step_ms, max_lag_ms=400.0):
    idx_ts = np.asarray(idx_ts, dtype=float)
    fr_ts = np.asarray(fr_ts, dtype=float)
    if idx_ts.size < 3 or fr_ts.size != idx_ts.size:
        return 0.0, 0.0, 0.0
    denom = (np.std(idx_ts) * np.std(fr_ts) * len(idx_ts))
    pearson = float(np.sum((idx_ts - idx_ts.mean()) * (fr_ts - fr_ts.mean())) / denom) if denom > 1e-12 else 0.0
    max_lag = int(max_lag_ms / step_ms)
    best_r, best_lag = -2.0, 0
    for lag in range(0, max_lag + 1):
        if lag >= len(idx_ts):
            break
        x = idx_ts[: len(idx_ts) - lag]
        y = fr_ts[lag:]
        d = np.std(x) * np.std(y) * len(x)
        if d <= 1e-12:
            continue
        r = float(np.sum((x - x.mean()) * (y - y.mean())) / d)
        if r > best_r:
            best_r, best_lag = r, lag
    return pearson, best_r, best_lag * step_ms


def _export_sim_spike_trains_mat(data_dir, per_cell, src_used, total_time_ms, state_tag):
    try:
        from scipy.io import savemat
    except ImportError:
        print("[sim_spike_export] scipy 不可用，跳过 .mat 导出")
        return None

    def _to_cell_list(spk_lists):
        out = np.empty(len(spk_lists), dtype=object)
        for k, s in enumerate(spk_lists):
            out[k] = np.asarray(s, dtype=float).ravel()
        return out

    mat_path = os.path.join(data_dir, f"sim_spike_trains_{state_tag}.mat")
    payload = {
        'spike_times_pyramidal_ms': _to_cell_list(per_cell.get('pyramidal', [])),
        'spike_times_interneuron_ms': _to_cell_list(per_cell.get('interneuron', [])),
        'n_pyramidal': int(len(per_cell.get('pyramidal', []))),
        'n_interneuron': int(len(per_cell.get('interneuron', []))),
        'total_time_ms': float(total_time_ms),
        'state': str(state_tag),
        'detection_note': (
            'pyramidal: axon distal -20mV if recorded else soma -20mV; '
            'interneuron: soma -20mV; same as fr_vs_myelin_index plots'
        ),
        'source_used_pyramidal': '+'.join(sorted(src_used.get('pyramidal', set()))) or 'soma',
        'source_used_interneuron': '+'.join(sorted(src_used.get('interneuron', set()))) or 'soma',
    }
    try:
        savemat(mat_path, payload, long_field_names=False, do_compression=True)
        print(f"[sim_spike_export] -> {mat_path}")
        return mat_path
    except Exception as e:
        print(f"[sim_spike_export] 失败: {type(e).__name__}: {e}")
        return None


def compute_fr_index_phase_analysis(neurons, cell_types, myelin_manager, total_time,
                                    win_ms=100.0, step_ms=20.0, thr_mV=-20.0, out_dir=None,
                                    prefer_axon=True, axon_thr_mV=-20.0):
    use_axon = bool(prefer_axon) and len(NEURON_AXON_VTRACES) > 0

    per_cell = {'pyramidal': [], 'interneuron': []}
    src_used = {'pyramidal': set(), 'interneuron': set()}
    t_ref = None
    for soma, ct in zip(neurons, cell_types):
        if ct not in per_cell:
            continue
        rec = None
        this_thr = thr_mV
        src = 'soma'
        if ct == 'pyramidal' and use_axon:
            rec = NEURON_AXON_VTRACES.get(id(soma))
            if rec:
                this_thr = axon_thr_mV
                src = 'axon'
        if not rec:
            rec = NEURON_VTRACES.get(id(soma))
            this_thr = thr_mV
            src = 'soma'
        if not rec:
            continue
        v = _neuron_recording_to_numpy(rec.get('vec'))
        tt = _neuron_recording_to_numpy(rec.get('t'))
        if v.size < 2 or tt.size != v.size:
            continue
        if t_ref is None or tt.size > t_ref.size:
            t_ref = tt
        aps = np.asarray(
            _detect_ap_times_ms(tt, v, threshold_mV=this_thr, hysteresis_mV=SECTION6_NETCON_HYSTERESIS_MV,
                                 hard_refrac_ms=SECTION6_NETCON_REFRAC_MS),
            dtype=float,
        )
        per_cell[ct].append(aps)
        src_used[ct].add(src)

    n_pyr = len(per_cell['pyramidal'])
    n_int = len(per_cell['interneuron'])
    if (n_pyr + n_int) == 0 or t_ref is None or len(t_ref) == 0:
        print("[FR-index] 无可用电压记录，跳过 FR(t)~index(t) 分析")
        return None

    total = float(total_time) if total_time else float(t_ref[-1])
    if out_dir is None:
        out_dir = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations")
    os.makedirs(out_dir, exist_ok=True)
    data_dir = os.path.join(CURRENT_RUN_DIR, "data")
    os.makedirs(data_dir, exist_ok=True)

    _export_sim_spike_trains_mat(data_dir, per_cell, src_used, total, SIMULATION_STATE)

    centers = np.arange(win_ms / 2.0, total - win_ms / 2.0 + 1e-9, step_ms)
    if centers.size == 0:
        centers = np.array([total / 2.0])

    try:
        idx_ts = np.array([float(myelin_manager.get_myelin_index(float(c))) for c in centers])
    except Exception:
        idx_ts = np.full_like(centers, np.nan)

    p = total / 5.0

    def _fr_of(spike_lists):
        n = len(spike_lists)
        if n == 0:
            return None, 0, np.array([], dtype=float)
        pooled = np.sort(np.concatenate(spike_lists)) if any(s.size for s in spike_lists) \
            else np.array([], dtype=float)
        fr = np.zeros_like(centers)
        for j, c in enumerate(centers):
            lo, hi = c - win_ms / 2.0, c + win_ms / 2.0
            fr[j] = np.count_nonzero((pooled >= lo) & (pooled < hi)) / n / (win_ms / 1000.0)
        return fr, n, pooled

    groups = {
        'pyramidal':   (per_cell['pyramidal'], 'tab:red'),
        'interneuron': (per_cell['interneuron'], 'tab:green'),
        'all':         (per_cell['pyramidal'] + per_cell['interneuron'], 'tab:purple'),
    }

    results = {}
    csv_rows = ["group,center_ms,fr_hz_per_cell,myelin_index"]
    import matplotlib.pyplot as plt
    for gname, (spk_lists, color) in groups.items():
        fr, n_cells, pooled = _fr_of(spk_lists)
        if fr is None or n_cells == 0:
            print(f"[FR-index] 组 {gname}: 无细胞，跳过")
            continue

        pearson, best_r, best_lag = _corr_and_lag(idx_ts, fr, step_ms)

        def _pm(t0, t1):
            m = (centers >= t0) & (centers < t1)
            return float(np.mean(fr[m])) if np.any(m) else float('nan')
        fr_initial, fr_min, fr_final = _pm(0, p), _pm(2 * p, 3 * p), _pm(4 * p, total)

        unit = 'Hz/cell' if gname == 'all' else (f'Hz/{gname[:3]}')
        png = None
        try:
            fig, ax1 = plt.subplots(figsize=(10, 4.2))
            ax2 = ax1.twinx()
            l1, = ax1.plot(centers, fr, color=color, lw=1.8, label=f'{gname} FR(t)')
            l2, = ax2.plot(centers, idx_ts, color='tab:blue', lw=1.8, ls='--',
                           label='myelin index(t)')
            ax1.set_xlabel('Time (ms)')
            ax1.set_ylabel(f'FR ({unit})', color=color)
            ax2.set_ylabel('myelin index', color='tab:blue')
            ax2.set_ylim(0, 1.05)
            ax1.set_title(f"Section_6 {gname} FR(t) vs myelin index(t) [{SIMULATION_STATE}]\n"
                          f"Pearson r={pearson:.3f}, best xcorr r={best_r:.3f} "
                          f"@ lag={best_lag:.0f} ms (n={n_cells})")
            ax1.legend(handles=[l1, l2], loc='upper right', fontsize=8)
            fig.tight_layout()
            png = os.path.join(out_dir, f"fr_vs_myelin_index_{gname}_{SIMULATION_STATE}.png")
            fig.savefig(png, dpi=130)
            plt.close(fig)
        except Exception as e:
            print(f"[FR-index] 组 {gname} 绘图失败: {type(e).__name__}: {e}")

        try:
            spk_obj = np.empty(len(spk_lists), dtype=object)
            for k, s in enumerate(spk_lists):
                spk_obj[k] = np.asarray(s, dtype=float)
            np.savez(os.path.join(data_dir, f"fr_vs_myelin_index_{gname}_{SIMULATION_STATE}.npz"),
                     centers_ms=centers, fr_hz_per_cell=fr, myelin_index=idx_ts,
                     pooled_spikes_ms=pooled,
                     per_cell_spikes_ms=spk_obj,
                     pearson=pearson, xcorr_r=best_r, lag_ms=best_lag,
                     fr_initial=fr_initial, fr_min=fr_min, fr_final=fr_final,
                     n_cells=n_cells, win_ms=win_ms, step_ms=step_ms,
                     total_ms=total, group=gname,
                     allow_pickle=True)
        except Exception as e:
            print(f"[FR-index] 组 {gname} 存档失败: {type(e).__name__}: {e}")

        for c, f_, ix in zip(centers, fr, idx_ts):
            csv_rows.append(f"{gname},{c:.3f},{f_:.6f},{ix:.6f}")

        src_label = '+'.join(sorted(src_used.get(gname, set()))) or 'mixed' \
            if gname != 'all' else 'pyr/int'
        print(f"[FR-index] [{gname}] n={n_cells} spikes={pooled.size} src={src_label} | "
              f"FR initial={fr_initial:.2f} min={fr_min:.2f} final={fr_final:.2f} {unit} | "
              f"Pearson={pearson:.3f} xcorr r={best_r:.3f} @ lag={best_lag:.0f} ms"
              + (f" -> {os.path.basename(png)}" if png else ""))

        results[gname] = {'centers': centers, 'fr': fr, 'index': idx_ts,
                          'pearson': pearson, 'xcorr_r': best_r, 'lag_ms': best_lag,
                          'n_cells': n_cells, 'png': png,
                          'fr_initial': fr_initial, 'fr_min': fr_min, 'fr_final': fr_final}

    try:
        csv_path = os.path.join(data_dir, f"fr_vs_myelin_index_ALLGROUPS_{SIMULATION_STATE}.csv")
        with open(csv_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(csv_rows))
    except Exception as e:
        print(f"[FR-index] 合并 csv 存档失败: {type(e).__name__}: {e}")

    if not results:
        return None
    out = dict(results)
    if 'pyramidal' in results:
        out.update({k: results['pyramidal'][k]
                    for k in ('centers', 'fr', 'index', 'pearson', 'xcorr_r', 'lag_ms')})
        out['n_pyr'] = results['pyramidal']['n_cells']
        out['png'] = results['pyramidal']['png']
    return out


def _build_spikes_by_type(neurons, cell_types):
    spikes_by_type = {'pyramidal': [], 'interneuron': []}
    for soma, ct in zip(neurons, cell_types):
        if ct not in spikes_by_type:
            continue
        rec = None
        thr = -20.0
        if ct == 'pyramidal' and id(soma) in NEURON_AXON_VTRACES:
            rec = NEURON_AXON_VTRACES.get(id(soma))
            thr = SECTION6_NETCON_RELEASE_THRESHOLD_MV
        if rec is None:
            rec = NEURON_VTRACES.get(id(soma))
            thr = -20.0
        if not rec:
            continue
        v = _neuron_recording_to_numpy(rec.get('vec'))
        tt = _neuron_recording_to_numpy(rec.get('t'))
        if v.size < 2 or tt.size != v.size:
            continue
        aps = _detect_ap_times_ms(tt, v, threshold_mV=thr, hysteresis_mV=SECTION6_NETCON_HYSTERESIS_MV,
                                   hard_refrac_ms=SECTION6_NETCON_REFRAC_MS)
        spikes_by_type[ct].append(np.asarray(aps, dtype=float))
    return spikes_by_type


def _csds_phase_windows(myelin_manager, total_time):
    try:
        pt = myelin_manager.get_phase_times(total_time)
        order = ['initial_phase', 'degradation_phase', 'minimum_phase',
                 'recovery_phase', 'final_phase']
        names = ['initial', 'degradation', 'minimum', 'recovery', 'final']
        windows = []
        acc = 0.0
        for nm, key in zip(names, order):
            d = float(pt.get(key, total_time / 5.0))
            windows.append((nm, acc, acc + d))
            acc += d
        return windows
    except Exception:
        p = float(total_time) / 5.0
        names = ['initial', 'degradation', 'minimum', 'recovery', 'final']
        return [(names[i], i * p, (i + 1) * p) for i in range(5)]


def _run_spike_lfp_metrics_s6(neurons, cell_types, myelin_manager, total_time,
                              t_vec_lfp, noisy_lfp, lfp_channel=0,
                              precomputed_spikes=None):
    import sys as _sys
    repo_root = os.path.join(os.path.dirname(_SECTION6_DIR), "analysis")
    if repo_root not in _sys.path:
        _sys.path.insert(0, repo_root)
    import spike_lfp_metrics as _slm

    if precomputed_spikes is not None:
        spikes_by_type = precomputed_spikes
    else:
        spikes_by_type = _build_spikes_by_type(neurons, cell_types)
    n_pyr = len(spikes_by_type.get('pyramidal', []))
    n_int = len(spikes_by_type.get('interneuron', []))
    print(f"[spike_lfp_metrics] S6 cells: pyr={n_pyr} int={n_int}")

    t_lfp = _neuron_recording_to_numpy(t_vec_lfp) if not isinstance(t_vec_lfp, np.ndarray) else t_vec_lfp
    lfp_arr = np.asarray(noisy_lfp, dtype=float)
    phase_windows = _csds_phase_windows(myelin_manager, total_time)

    return _slm.run_full_spike_lfp_analysis(
        spikes_by_type=spikes_by_type,
        lfp=lfp_arr,
        t_lfp_ms=np.asarray(t_lfp, dtype=float),
        out_fig_dir=os.path.join(CURRENT_RUN_DIR, 'figures', 'visualizations'),
        out_data_dir=os.path.join(CURRENT_RUN_DIR, 'data'),
        state_tag=SIMULATION_STATE,
        lfp_channel=lfp_channel,
        duration_ms=float(total_time),
        phase_windows=phase_windows,
    )


def create_synaptic_connections(neurons, positions, cell_types, myelin_manager=None, axons=None):
    """Create synaptic connections between neurons - fixed version, not modifying neuron objects
    
    Parameters:
        neurons: List of neuron objects
        positions: List of neuron positions
        cell_types: List of cell types
        myelin_manager: MyelinDynamics instance (optional, for dynamic reversal potential)
        axons: List of myelinated axon objects (optional, for getting myelin layers)
    """
    connections = []
    connection_count = 0
    connection_failures = 0
    
    # Create mapping dictionary from neuron ID to position index and axon
    neuron_id_to_index = {}
    for i, neuron in enumerate(neurons):
        neuron_id_to_index[id(neuron)] = i  # Use memory ID as unique identifier
    neuron_id_to_axon = _section6_soma_id_to_axon(neurons, cell_types, axons)

    print(f"Created {len(neurons)} neuron ID mappings, {len(neuron_id_to_axon)} axon mappings")
    
    # Connection parameters - using Section_3 weights
    connectivity_prob = {
        ('pyramidal', 'pyramidal'): 0.35,  # Pyramidal → Pyramidal
        ('pyramidal', 'interneuron'): 0.35,  # Pyramidal → Interneuron
        ('interneuron', 'pyramidal'): 0.50,  # Interneuron → Pyramidal
        ('interneuron', 'interneuron'): 0.40   # Interneuron → Interneuron
    }
    # Revision: NIMG_REV_CONN_BASE_PROBS replaces the base probabilities (Section_6 is run with the Section_5 values)
    _rev_cbp = _rev_flags.conn_base_probs()
    if _rev_cbp is not None:
        connectivity_prob = {('pyramidal', 'pyramidal'): _rev_cbp[0], ('pyramidal', 'interneuron'): _rev_cbp[1],
                             ('interneuron', 'pyramidal'): _rev_cbp[2], ('interneuron', 'interneuron'): _rev_cbp[3]}
        print(f"[REV] base connection probabilities replaced by NIMG_REV_CONN_BASE_PROBS: {connectivity_prob}")
    
    # Synaptic weights from Section_3
    synaptic_weights = SYNAPTIC_WEIGHTS
    
    # Record connection information for later analysis
    connectivity_matrix = np.zeros((len(neurons), len(neurons)))
    
    print(f"\nCreating {len(neurons)} synaptic connections between neurons...")
    
    # Get neuron layer information
    neuron_layers = []
    for pos in positions:
        z = pos[2]
        if z < -250:
            layer = 'so'  # stratum oriens
        elif z < 0:
            layer = 'sp'  # stratum pyramidale
        elif z < 250:
            layer = 'sr'  # stratum radiatum
        else:
            layer = 'slm'  # stratum lacunosum-moleculare
        neuron_layers.append(layer)
    
    # Randomize connection order to avoid bias
    neuron_indices = list(range(len(neurons)))
    random.shuffle(neuron_indices)
    
    for i in neuron_indices:
        pre_neuron = neurons[i]
        pre_type = cell_types[i]
        pre_layer = neuron_layers[i]

        for j in range(len(neurons)):
            if i == j:  # Avoid self-connection
                continue

            post_neuron = neurons[j]
            post_type = cell_types[j]
            post_layer = neuron_layers[j]

            if pre_type not in ('pyramidal', 'interneuron') or post_type not in ('pyramidal', 'interneuron'):
                continue
            
            # Determine connection probability based on neuron type
            conn_key = (pre_type, post_type)
            base_prob = connectivity_prob.get(conn_key, 0.05)  # Default probability is 0.05
            
            # Apply layer-specific rules to adjust probability
            if pre_type == 'pyramidal' and post_type == 'pyramidal':
                # Pyramidal → Pyramidal connections are more likely in the same or adjacent layers
                if pre_layer == post_layer:
                    base_prob *= 1.5
                elif (pre_layer == 'sr' and post_layer == 'sp') or (pre_layer == 'sp' and post_layer == 'sr'):
                    base_prob *= 1.2
            
            # Apply distance attenuation
            distance = np.sqrt(np.sum((np.array(positions[i]) - np.array(positions[j]))**2))
            connection_prob = base_prob * np.exp(-distance / 200)
            # Revision: optional factor for network-size pilots (1.0 = as copied; revcore/flags.py)
            connection_prob *= _rev_flags.net_conn_prob_scale()
            
            # Determine if a connection should be established
            if random.random() < connection_prob:
                try:
                    # Set different parameters based on synapse type
                    connection_type = 'excitatory' if pre_type == 'pyramidal' else 'inhibitory'

                    base_delay = 0.5
                    distance_delay = distance / 1000.0
                    delay_range = (base_delay + distance_delay, base_delay + distance_delay + 2.0)

                    if connection_type == 'excitatory':
                        weight_min_base, weight_max_base = 0.001, 0.05
                    else:
                        weight_min_base, weight_max_base = 0.002, 0.06
                    weight_factor = np.exp(-distance / SECTION6_WEIGHT_DISTANCE_SCALE_UM)
                    weight_range = (weight_min_base * weight_factor, weight_max_base * weight_factor)

                    pre_axon = neuron_id_to_axon.get(id(pre_neuron), None)

                    connection = SynapticConnection(
                        pre_neuron=pre_neuron,
                        post_neuron=post_neuron,
                        connection_type=connection_type,
                        weight_range=weight_range,
                        delay_range=delay_range,
                        myelin_manager=myelin_manager,
                        pre_axon=pre_axon,
                        pre_cell_type=pre_type,
                        post_cell_type=post_type,
                    )
                    
                    # Manually set connection index information for plotting
                    connection.pre_index = i
                    connection.post_index = j
                    connection.type = connection_type  # Ensure type attribute exists
                    
                    connections.append(connection)
                    connectivity_matrix[i, j] = 1
                    connection_count += 1
                    
                    # Debug first few connections
                    if connection_count <= 5:
                        print(f"Connection {connection_count}: Neuron {i}({pre_type})->Neuron {j}({post_type}), "
                              f"Type={connection_type}, Distance={distance:.1f}")
                    
                except Exception as e:
                    print(f"Error creating connection {i}->{j}: {type(e).__name__}: {e}")
                    connection_failures += 1
    
    print(f"Created {connection_count} connections, {connection_failures} failures")
    # Add more debugging information when creating connections
    if connection_count <= 10:  # Increase number of debugging connections
        print(f"Connection {connection_count}: Neuron {i}({pre_type})->Neuron {j}({post_type}), "
            f"Type={connection_type}, Distance={distance:.1f}")
    # Add statistics
    conn_types = {'E->E': 0, 'E->I': 0, 'I->E': 0, 'I->I': 0}
    for i in range(len(neurons)):
        for j in range(len(neurons)):
            if connectivity_matrix[i, j] == 1:
                pre_type = 'E' if cell_types[i] == 'pyramidal' else 'I'
                post_type = 'E' if cell_types[j] == 'pyramidal' else 'I'
                conn_types[f'{pre_type}->{post_type}'] += 1
    
    print(f"Connection types: {conn_types}")
    print(f"Connection density: {connection_count/(len(neurons)*(len(neurons)-1)):.2%}")

    return connections

###############################################################################
# Validate network-related functions
###############################################################################
def validate_network(neurons, neuron_positions, axons=None):
    """
    Validate if the network setup meets basic requirements
    Args:
        neurons: neuron list
        neuron_positions: position array
        axons: myelinated axon list (optional)
    Returns:
        dict: validation results, including status, error information, and basic statistics
    """
    validation_results = {
        'status': True,
        'messages': [],
        'statistics': {}
    }

    if len(neurons) != len(neuron_positions):
        validation_results['status'] = False
        validation_results['messages'].append(
            f"Neuron count mismatch: {len(neurons)} neurons vs {len(neuron_positions)} positions")

    x_range = SPATIAL_BOUNDS['x_range']
    y_range = SPATIAL_BOUNDS['y_range']
    z_range = SPATIAL_BOUNDS['z_range']

    x_pos = neuron_positions[:, 0]
    y_pos = neuron_positions[:, 1]
    z_pos = neuron_positions[:, 2]

    for dim, values, range_bounds in [
        ('X', x_pos, x_range),
        ('Y', y_pos, y_range),
        ('Z', z_pos, z_range)
    ]:
        if np.any(values < range_bounds[0]) or np.any(values > range_bounds[1]):
            validation_results['status'] = False
            validation_results['messages'].append(f"{dim} positions out of range {range_bounds}")
        validation_results['statistics'][f'{dim}_distribution'] = {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values)
        }

    valid_neurons = 0
    for i, neuron in enumerate(neurons):
        try:
            _ = neuron.L
            _ = neuron.diam
            _ = neuron(0.5).ena
            _ = neuron(0.5).ek
            valid_neurons += 1
        except AttributeError:
            validation_results['messages'].append(f"Neuron {i} missing essential parameters")
    validation_results['statistics']['valid_neurons'] = valid_neurons

    if axons is not None:
        myelination_params = {
            'thickness': [axon.thickness for axon in axons if hasattr(axon, 'thickness')],
            'num_layers': [axon.num_layers for axon in axons if hasattr(axon, 'num_layers')],
            'g_ratio': [axon.g_ratio for axon in axons if hasattr(axon, 'g_ratio')]
        }
        validation_results['myelination_parameters'] = {
            param: {
                'values': values,
                'description': f"Range: {min(values):.2f} to {max(values):.2f}, Median: {np.median(values):.2f}"
            } for param, values in myelination_params.items()
        }

    return validation_results

###############################################################################
# 1. Visualization of myelin structure and parameters (split into separate figures)
###############################################################################
def add_phase_markers(ax, myelin_manager):
    try:
        # Get total time from SIMULATION_PARAMS first
        total_time = SIMULATION_PARAMS.get('total_time', 300)
        
        # If myelin_manager has simulation_params, use its value
        if hasattr(myelin_manager, 'simulation_params') and myelin_manager.simulation_params:
            total_time = myelin_manager.simulation_params.get('total_time', total_time)
        
        print(f"Debug: add_phase_markers using total_time = {total_time}ms")
        
        # Get phase times (in milliseconds)
        phase_times = myelin_manager.get_phase_times(total_time)
        
        # Check if current x-axis is in seconds or milliseconds
        x_min, x_max = ax.get_xlim()
        is_seconds_unit = x_max <= 1.0  # If x-axis maximum value <= 1, consider it as seconds
        
        print(f"Debug: Current x-axis range: {x_min:.3f} to {x_max:.3f}, is_seconds_unit: {is_seconds_unit}")
        
        # If x-axis is in seconds, convert time
        time_scale = 1000 if is_seconds_unit else 1
        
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
            start_time = current_time / time_scale
            end_time = (current_time + duration) / time_scale
            ax.axvspan(start_time, end_time, 
                      alpha=0.2, color=colors[i], label=phase.capitalize())
            current_time += duration
        
        # Add legend (outside top right)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        print(f"Debug: Added phase markers from 0 to {current_time/time_scale:.3f}")
        
    except Exception as e:
        print(f"Warning: Could not add phase markers: {type(e).__name__}: {e}")

def plot_myelin_structure_axon(axon, state='normal', cell_type=None):
    """Plot myelin structure of axon with multiple cross-sections"""
    try:
        # Debug Output
        print(f"\n=== Debug: Starting myelin structure visualization ===")
        print(f"Axon type: {cell_type}, state: {state}")
        if hasattr(axon, 'section'):
            print(f"Axon section name: {axon.section.name() if hasattr(axon.section, 'name') else 'unnamed'}")
        
        # First check axon parameters, ensure necessary basic attributes
        if not hasattr(axon, 'section'):
            raise ValueError("Axon object missing 'section' attribute")
        if not hasattr(axon, 'thickness'):
            raise ValueError("Axon object missing 'thickness' attribute")
        if not hasattr(axon, 'num_layers'):
            raise ValueError("Axon object missing 'num_layers' attribute")
        if not hasattr(axon, 'g_ratio'):
            raise ValueError("Axon object missing 'g_ratio' attribute")
            
        # Get myelin_manager
        myelin_manager = None
        if hasattr(axon, 'myelin_manager'):
            myelin_manager = axon.myelin_manager
        else:
            # Create temporary myelin_manager object
            myelin_manager = MyelinDynamics(state)
            print("Created temporary myelin_manager")
        
        # Get correct total time from SIMULATION_PARAMS
        total_time = SIMULATION_PARAMS.get('total_time', 300)
        print(f"Using total_time: {total_time} ms")
        
        # Use myelin_manager to generate real myelin dynamics data
        # Create high-density time points to ensure complete coverage
        num_time_points = max(100, int(total_time))  # At least 100 points, or one point per millisecond
        time_points = np.linspace(0, total_time, num_time_points)
        
        print(f"Generating {num_time_points} time points from 0 to {total_time} ms")
        
        # Use myelin_manager to calculate real myelin parameters
        thickness_values = []
        g_ratio_values = []
        layers_values = []
        
        for t in time_points:
            # Use myelin_manager to calculate real myelin parameters
            thickness, num_layers, g_ratio, _ = myelin_manager.calculate_myelin_parameters(t, cell_type)
            thickness_values.append(thickness)
            g_ratio_values.append(g_ratio)
            layers_values.append(num_layers)
        
        # Create parameter_history
        parameter_history = {
            'time': time_points.tolist(),
            'thickness': thickness_values,
            'g_ratio': g_ratio_values,
            'num_layers': layers_values
        }
        
        print(f"Generated parameter history with {len(time_points)} points")
        print(f"Time range: {time_points[0]:.1f} to {time_points[-1]:.1f} ms")
        print(f"Thickness range: {min(thickness_values):.4f} to {max(thickness_values):.4f} μm")
        print(f"G-ratio range: {min(g_ratio_values):.3f} to {max(g_ratio_values):.3f}")
        
        # Output debugging information
        print(f"Parameter history stats:")
        print(f"  Time points: {len(time_points)}")
        print(f"  Time range: {min(time_points)} to {max(time_points)}")
        print(f"  Thickness points: {len(thickness_values)}")
        print(f"  G-ratio points: {len(g_ratio_values)}")
        print(f"  Layer points: {len(layers_values)}")
        
        # Check if data is sufficient
        if len(time_points) < 2:
            raise ValueError(f"Insufficient time points ({len(time_points)}). Need at least 2 for visualization.")
        
        # Create new layout - 5 cross-sectional figures and 1 time series figure
        fig = plt.figure(figsize=(14, 10), dpi=300)
        
        # Define different phases and relative time points
        phase_names = ['Initial', 'Degradation', 'Minimum', 'Recovery', 'Final']
        
        # Create grid, 5 cross-sectional figures on top, time series figure on bottom
        gs = GridSpec(2, 5, height_ratios=[1, 1.5], hspace=0.3, wspace=0.2)
        
        # Calculate time points for each phase
        if state == 'csds':
            # Get time points for each phase
            phase_times = myelin_manager.get_phase_times(total_time)
            
            # Calculate time points for each phase
            phase_time_points = []
            current_time = 0
            
            # Initial phase midpoint
            phase_time_points.append(current_time + phase_times['initial_phase']/2)
            current_time += phase_times['initial_phase']
            
            # Degradation phase midpoint
            phase_time_points.append(current_time + phase_times['degradation_phase']/2)
            current_time += phase_times['degradation_phase']
            
            # Minimum phase midpoint
            phase_time_points.append(current_time + phase_times['minimum_phase']/2)
            current_time += phase_times['minimum_phase']
            
            # Recovery phase midpoint
            phase_time_points.append(current_time + phase_times['recovery_phase']/2)
            current_time += phase_times['recovery_phase']
            
            # Final phase midpoint
            phase_time_points.append(current_time + (total_time - current_time)/2)
            
            print(f"CSDS phase time points: {[f'{t:.1f}' for t in phase_time_points]}")
        else:
            # Uniformly distributed time points in normal state
            phase_time_points = np.linspace(0, total_time, 5)
            print(f"Normal phase time points: {[f'{t:.1f}' for t in phase_time_points]}")
        
        # Draw 5 cross-sectional figures
        for i, (phase_name, time_point) in enumerate(zip(phase_names, phase_time_points)):
            # Find index of history data closest to current time point
            time_idx = min(range(len(time_points)), key=lambda j: abs(time_points[j] - time_point))
            actual_time = time_points[time_idx]
            
            # Get parameters at current time point
            thickness = thickness_values[time_idx]
            g_ratio = g_ratio_values[time_idx]
            num_layers = int(layers_values[time_idx])
            
            print(f"Phase {i+1} ({phase_name}): t={actual_time:.1f}ms, thickness={thickness:.4f}μm, g_ratio={g_ratio:.3f}, layers={num_layers}")
            
            # Create subplot
            ax = fig.add_subplot(gs[0, i])
            
            # Draw cross-section
            axon_diam = axon.section.diam
            draw_axon_cross_section(ax, axon_diam/2, thickness, num_layers, 
                                  title=f"{phase_name}\n(t={actual_time:.0f}ms)",
                                  axon_section=axon.section, myelinated_axon=axon)
            
            # Add g-ratio annotation
            ax.text(0.5, -1.0, f"G-ratio: {g_ratio:.3f}", transform=ax.transAxes,
                   ha='center', va='center', fontsize=10)
        
        # Create time series figure at bottom
        ax_time = fig.add_subplot(gs[1, :])
        
        # Draw thickness curve
        ax_time.set_xlabel('Time (ms)', fontsize=12)
        ax_time.set_ylabel('Myelin Thickness (μm)', color='blue', fontsize=12)
        thickness_line, = ax_time.plot(time_points, thickness_values, 'b-', linewidth=2)
        ax_time.tick_params(axis='y', labelcolor='blue')
        ax_time.grid(True, linestyle='--', alpha=0.3)
        
        # Create right y-axis to display G-ratio
        ax_gratio = ax_time.twinx()
        ax_gratio.set_ylabel('G-ratio', color='red', fontsize=12)
        gratio_line, = ax_gratio.plot(time_points, g_ratio_values, color='red', linestyle='--', linewidth=2)
        ax_gratio.tick_params(axis='y', labelcolor='red')
        
        # Set x-axis range to ensure complete time display
        ax_time.set_xlim(0, total_time)
        
        # Add legend
        ax_time.legend([thickness_line, gratio_line], ['Thickness', 'G-ratio'], loc='upper left')
        
        # Add phase markers
        add_phase_markers(ax_time, myelin_manager)
        
        # Add vertical lines for phase time points
        for i, time_point in enumerate(phase_time_points):
            ax_time.axvline(x=time_point, color=f'C{i}', linestyle='-', alpha=0.5)
        
        # Set overall title
        cell_type_display = cell_type.capitalize() if cell_type else "Unknown"
        fig.suptitle(f"Myelin Structure Evolution - {cell_type_display} ({state.upper()} state)",
                    fontsize=16, fontweight='bold', y=0.98)
        
        # Adjust layout
        plt.subplots_adjust(
            left=0.1,    # Left margin
            right=0.9,   # Right margin
            bottom=0.1,  # Bottom margin
            top=0.9,     # Top margin
            wspace=0.3,  # Horizontal spacing between subplots
            hspace=0.4   # Vertical spacing between subplots
        )
        
        # Save figure with subplot separation
        cell_type_str = f"_{cell_type}" if cell_type else ""
        save_path = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations", 
                               f'myelin_structure{cell_type_str}_{state}')
        
        subplot_names = ['initial_cross_section', 'degradation_cross_section', 'minimum_cross_section', 
                        'recovery_cross_section', 'final_cross_section', 'time_series']
        
        try:
            svg_path, png_path = save_figure_dual_format(f"{save_path}_combined", dpi=300)
            print(f"Myelin structure visualization saved in dual formats: {os.path.basename(svg_path)}, {os.path.basename(png_path)}")
        except Exception as e:
            print(f"❌ Error saving myelin structure plot: {e}")
        finally:
            plt.close()
        
    except Exception as e:
        print(f"Error in myelin structure visualization: {type(e).__name__}")
        traceback.print_exc()
        return

def draw_axon_cross_section(ax, axon_radius, myelin_thickness, num_layers, title=None, axon_section=None, myelinated_axon=None):
    """Draw axon cross-section with myelin layers"""
    # Debug output
    print(f"\n=== Debug: Drawing axon cross-section ===")
    print(f"Parameters: radius={axon_radius:.4f}μm, thickness={myelin_thickness:.4f}μm, layers={num_layers}")
    
    if myelinated_axon:
        print(f"Axon object: {myelinated_axon.cell_type}, name={myelinated_axon.section.name() if hasattr(myelinated_axon, 'section') else 'unknown'}")
    
    # Parameter validity check
    if myelin_thickness <= 0:
        print("Warning: Myelin thickness is zero or negative.")
    if num_layers <= 0:
        print("Warning: Number of layers is zero or negative.")
    
    # Use original parameter values
    display_axon_radius = axon_radius
    display_total_radius = axon_radius + myelin_thickness
    
    # Initialize layer_thickness with default value to avoid UnboundLocalError
    layer_thickness = 0.0
    if num_layers > 0 and myelin_thickness > 0:
        layer_thickness = myelin_thickness / num_layers
    
    print(f"Using: axon radius={display_axon_radius:.4f}μm, total radius={display_total_radius:.4f}μm")
    
    # Draw myelin layers from outside to inside (to avoid overlapping)
    if num_layers > 0 and myelin_thickness > 0:
        # Use incoming total thickness parameter, not fixed single layer thickness
        # This ensures cross-section figure matches time series figure
        total_thickness = myelin_thickness  # Use incoming total thickness
        print(f"  Drawing {num_layers} myelin layers, total thickness={total_thickness:.6f}μm, each layer={layer_thickness:.6f}μm thick")
        
        # Draw myelin layers from outside to inside
        for i in range(num_layers-1, -1, -1):  # Reverse order, start from outermost layer
            outer_radius = display_axon_radius + (i+1) * layer_thickness
            inner_radius = display_axon_radius + i * layer_thickness
            
            print(f"    Layer {i+1}: inner radius={inner_radius:.6f}μm, outer radius={outer_radius:.6f}μm")
            
            # Alternate colors to distinguish layers
            color = '#B0C4DE' if i % 2 == 0 else '#8899AA'
            
            # Use annulus patch to ensure clear display
            ring = plt.Circle((0, 0), outer_radius, color=color, alpha=0.7, fill=True)
            cutout = plt.Circle((0, 0), inner_radius, color='white', alpha=1.0, fill=True)
            
            # Add to figure
            ax.add_patch(ring)
            ax.add_patch(cutout)
    else:
        print("  Warning: Cannot draw myelin layers with invalid parameters")
    
    # Finally draw axon circle, ensuring it is displayed on top
    print(f"  Drawing axon circle: radius={display_axon_radius:.4f}μm")
    axon_circle = plt.Circle((0, 0), display_axon_radius, color='#FFA07A', alpha=0.8, zorder=10)
    ax.add_artist(axon_circle)
    
    # Set chart properties
    # Calculate actual display range - use safe layer_thickness value
    total_radius = display_axon_radius + max(num_layers * layer_thickness, myelin_thickness)
    padding = 2.0  # Leave some extra space
    max_radius = total_radius * padding

    # Adjust scale bar length based on actual size
    if total_radius < 0.5:
        scale_length = 0.2
    elif total_radius < 1.0:
        scale_length = 0.5
    else:
        scale_length = 1.0

    print(f"  Display range: ±{max_radius:.2f}μm, Scale bar: {scale_length}μm")

    ax.set_xlim(-max_radius, max_radius)
    ax.set_ylim(-max_radius, max_radius)
    ax.set_aspect('equal')
    ax.grid(True, linestyle='--', alpha=0.3)
    
    # Add title
    if title:
        ax.set_title(title, **NATURE_STYLE['subtitle'])
    
    # Add labels
    ax.set_xlabel('μm', **NATURE_STYLE['axis_label'])
    ax.set_ylabel('μm', **NATURE_STYLE['axis_label'])
    
    # Add scale bar (move to bottom right corner of coordinate axis)
    scale_y_position = -max_radius * 0.8  # Move scale bar to 80% of coordinate axis range
    scale_x_end = max_radius * 0.8  # Scale bar end position
    scale_x_start = scale_x_end - 1.0  # Use 1μm scale bar
    ax.plot([scale_x_start, scale_x_end], 
          [scale_y_position, scale_y_position], 'k-', linewidth=2)
    ax.text(scale_x_start + 0.5, scale_y_position+0.2, '1 μm', 
          ha='center', **NATURE_STYLE['annotation'])
    
    # Add legend
    axon_patch = plt.Rectangle((0, 0), 1, 1, color='#FFA07A', alpha=0.8)
    myelin_patch = plt.Rectangle((0, 0), 1, 1, color='#B0C4DE', alpha=0.7)
    ax.legend([axon_patch, myelin_patch], ['Axon', 'Myelin'], 
                loc='upper right', framealpha=0.7)
    
    # Add layer info
    ax.text(0.02, -0.5, f"Total layers: {num_layers}\nLayer thickness: {layer_thickness:.6f}μm", 
           transform=ax.transAxes, 
           va='bottom', ha='left', 
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    print(f"Cross-section drawing complete: axon={display_axon_radius:.4f}μm, total={display_total_radius:.4f}μm")

def plot_myelin_layers_profile(myelinated_axon, state='normal', cell_type='pyramidal'):
    """
    Visualize the myelin layer distribution along the axon, showing the number of myelin layers at different positions.
    """
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    dynamics_params = MYELIN_DYNAMICS[state]
    axon = myelinated_axon.section
    axon_length = axon.L
    x = np.linspace(0, axon_length, int(axon_length))
    layers_profile = []
    
    # Get cell-type specific layer range
    if cell_type == 'pyramidal':
        num_layers_range = dynamics_params.get('num_layers_range_pyramidal', (1, 16))
        max_layers_limit = 16
    else:  # interneuron
        num_layers_range = dynamics_params.get('num_layers_range_interneuron', (1, 8))
        max_layers_limit = 8
    
    for pos in x:
        is_node = (pos % (MYELIN_PARAMETERS[state]['node_length'] + MYELIN_PARAMETERS[state]['internode_length'])) < \
                  MYELIN_PARAMETERS[state]['node_length']
        if is_node:
            layers_profile.append(1)  # Minimum 1 layer, not 0
        else:
            if ENABLE_BIOLOGICAL_NOISE:
                layer_variation = np.random.randint(-dynamics_params['layer_variation'],
                                                    dynamics_params['layer_variation'] + 1)
            else:
                layer_variation = 0
            if state == 'csds':
                base_layers = int(np.mean(num_layers_range))
            else:
                # Use cell-type specific default layers
                if cell_type == 'pyramidal':
                    base_layers = dynamics_params.get('num_layers_pyramidal', 16)
                else:
                    base_layers = dynamics_params.get('num_layers_interneuron', 8)
            layers = base_layers + layer_variation
            layers = max(1, min(layers, max_layers_limit))  # Enforce min=1, max based on cell type
            if state == 'csds':
                min_layers, max_layers = num_layers_range
                layers = max(min_layers, min(layers, max_layers))
            layers_profile.append(layers)
    ax.plot(x, layers_profile, color=NATURE_COLORS['blue'],
            linewidth=NATURE_STYLE['major_line']['linewidth'], label='Myelin Layers')
    ax.set_xlabel('Position along axon (μm)', **NATURE_STYLE['axis_label'])
    ax.set_ylabel('Number of Myelin Layers', **NATURE_STYLE['axis_label'])
    ax.legend(**NATURE_STYLE['legend'])
    plt.title(f'Myelin Layers Profile ({state.upper()} state)', **NATURE_STYLE['main_title'])
    save_folder = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations")
    os.makedirs(save_folder, exist_ok=True)
    save_path = os.path.join(save_folder, f"myelin_layers_profile_{state}")
    svg_path, png_path = save_figure_dual_format(save_path, dpi=300)
    plt.close()

def plot_channel_distribution(myelinated_axon, state='normal'):
    """Visualize the spatial distribution of Na+ and K+ channels on the axon"""
    import traceback
    
    try:
        # Get cell type
        cell_type = getattr(myelinated_axon, 'cell_type', 'unknown')
        
        # Get actual axon length
        axon_length = myelinated_axon.section.L
        print(f"Axon total length: {axon_length}μm")
        
        # Get myelin manager instance to get phase times
        myelin_manager = MyelinDynamics(state)
        
        # Get total simulation time and phase times
        total_time = myelin_manager.simulation_params.get('total_time', 300)
        phase_times = myelin_manager.get_phase_times(total_time)
        
        # Calculate midpoint time for each phase
        phase_midpoints = {}
        current_time = 0
        for phase, duration in phase_times.items():
            mid_time = current_time + duration / 2
            phase_midpoints[phase] = mid_time
            current_time += duration
        
        # Create figure
        fig = plt.figure(figsize=(20, 8), dpi=300)
        
        # Create subplot for each phase
        num_phases = len(phase_midpoints)
        for i, (phase, mid_time) in enumerate(phase_midpoints.items(), 1):
            ax = fig.add_subplot(1, num_phases, i)
            
            # Create sampling points - ensure coverage of entire axon length
            num_points = int(axon_length * 10)  # 10 points per μm
            positions = np.linspace(0, axon_length, num_points)
            
            # Get conductance values
            na_conductances = []
            k_conductances = []
            for pos in positions:
                na_cond, k_cond = myelinated_axon.get_channel_conductance(pos)
                na_conductances.append(na_cond)
                k_conductances.append(k_cond)
            
            # Convert to numpy array for easier manipulation
            na_conductances = np.array(na_conductances)
            k_conductances = np.array(k_conductances)
            
            # Get style settings
            style = myelinated_axon.get_style()
            
            # Draw conductance curves
            ax.plot(positions, na_conductances, color=style['colors']['node'],
                    linewidth=1.0, label='Na+ conductance', alpha=0.8)
            ax.plot(positions, k_conductances, color=style['colors']['paranode'],
                    linewidth=1.0, label='K+ conductance', alpha=0.8)
            
            # Mark different regions
            internode_length = 150  # μm - CNS appropriate value
            node_width = 1.0       # μm
            paranodal_width = 5.0  # μm
            juxtaparanodal_width = 10.0  # μm
            
            # Draw region markers
            for node_pos in np.arange(0, axon_length, internode_length):
                # Nodes
                ax.axvspan(node_pos - node_width/2, node_pos + node_width/2,
                          color=style['colors']['node'], alpha=0.1)
                
                # Paranode regions
                ax.axvspan(node_pos + node_width/2, node_pos + node_width/2 + paranodal_width,
                          color=style['colors']['paranode'], alpha=0.1)
                ax.axvspan(node_pos - node_width/2 - paranodal_width, node_pos - node_width/2,
                          color=style['colors']['paranode'], alpha=0.1)
                
                # Juxtaparanode regions
                ax.axvspan(node_pos + node_width/2 + paranodal_width,
                          node_pos + node_width/2 + paranodal_width + juxtaparanodal_width,
                          color=style['colors']['juxtaparanode'], alpha=0.1)
                ax.axvspan(node_pos - node_width/2 - paranodal_width - juxtaparanodal_width,
                          node_pos - node_width/2 - paranodal_width,
                          color=style['colors']['juxtaparanode'], alpha=0.1)
            
            # Set title and labels
            phase_name = phase.replace('_', ' ').title()
            ax.set_title(f'{phase_name}\n(t = {mid_time:.1f}ms)', fontsize=12, pad=10)
            ax.set_xlabel('Position along axon (μm)', fontsize=10)
            if i == 1:
                ax.set_ylabel('Channel Conductance (S/cm²)', fontsize=10)
            
            # Add legend
            ax.legend(loc='upper right', fontsize=8)
            
            # Set grid
            ax.grid(True, linestyle='--', alpha=0.3)
            
            # Set x-axis range
            ax.set_xlim(0, axon_length)
            
            # Dynamically set y-
            y_max = max(max(na_conductances), max(k_conductances)) * 1.1
            y_min = min(min(na_conductances), min(k_conductances)) * 0.9
            ax.set_ylim(y_min, y_max)
            
            # Print debug information
            print(f"\nPhase: {phase}")
            print(f"Time point: {mid_time:.1f}ms")
            print(f"Na+ conductance range: {np.min(na_conductances):.2f} - {np.max(na_conductances):.2f}")
            print(f"K+ conductance range: {np.min(k_conductances):.2f} - {np.max(k_conductances):.2f}")
            print("-" * 50)
        
        # Adjust layout
        plt.tight_layout()
        
        # Add overall title
        fig.suptitle(f'Channel Distribution - {cell_type.capitalize()} ({state.upper()} state)',
                     y=1.05, fontsize=14, fontweight='bold')
        
        save_folder = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations")
        os.makedirs(save_folder, exist_ok=True)
        save_path = os.path.join(save_folder, 
                                f"channel_distribution_{state}_{cell_type}")
        
        try:
            svg_path, png_path = save_figure_dual_format(f"{save_path}_combined", dpi=300)
            print(f"Channel distribution visualization saved in dual formats: {os.path.basename(svg_path)}, {os.path.basename(png_path)}")
        except Exception as e:
            print(f"❌ Error saving channel distribution plot: {e}")
        finally:
            plt.close()
        
    except Exception as e:
        print(f"Error drawing channel distribution figure: {type(e).__name__}")
        traceback.print_exc()

def plot_conductance_profile(myelinated_axon, state='normal', cell_type=None):
    """Plot ion channel conductance distribution along axon length"""
    if not myelinated_axon or not hasattr(myelinated_axon, 'section'):
        print("Error: Invalid myelinated axon object")
        return
    
    # Handle cell_type attribute
    if cell_type is None:
        if hasattr(myelinated_axon, 'cell_type'):
            cell_type = myelinated_axon.cell_type
        else:
            cell_type = "unknown"
    
    # Get main axon
    axon = myelinated_axon.section
    axon_length = axon.L
    
    # Get parameters from global settings or neuron attributes
    # Avoid hardcoding
    num_points = 500
    positions = np.linspace(0, axon_length, num_points)
    
    # Get internode length and node width from system configuration
    internode_length = getattr(axon, 'internode_length', 150.0)  # CNS appropriate default
    node_width = getattr(axon, 'node_width', 1.0)
    
    # Initialize arrays
    g_na = np.zeros(num_points)
    g_k = np.zeros(num_points)
    g_leak = np.zeros(num_points)
    capacitance = np.zeros(num_points)
    myelin_presence = np.zeros(num_points)
    
    # Get parameters from object
    myelin_thickness = getattr(myelinated_axon, 'thickness', None)
    myelin_layers = getattr(myelinated_axon, 'num_layers', None)
    axon_radius = axon.diam / 2
    
    # Get myelin index, using current system state
    try:
        myelin_manager = MyelinDynamics(state)
        myelin_index = myelin_manager.get_myelin_index()
    except Exception as e:
        print(f"Warning: Unable to get myelin index: {type(e).__name__}, using default value")
        myelin_index = getattr(myelinated_axon, 'myelin_index', 1.0)
    
    params = MYELIN_PARAMETERS.get(state, MYELIN_PARAMETERS['normal'])
    
    # Highlight node positions
    node_positions = np.arange(0, axon_length, internode_length)
    
    # Set conductance values
    for i, pos in enumerate(positions):
        # Check if it is at a node
        is_at_node = False
        for node_pos in node_positions:
            if abs(pos - node_pos) < node_width/2:
                is_at_node = True
                break
        
        if is_at_node:
            g_na[i] = params['node_gnabar'] * 1000
            g_k[i] = params['node_gkbar'] * 1000
            g_leak[i] = params['node_gl'] * 1000
            capacitance[i] = 1.0  # Normal capacitance at nodes
            myelin_presence[i] = 0.0
        else:
            # Calculate capacitance using Quandt-Davis model
            C_m = 1.0  # μF/cm²
            internode_diam = axon.diam
            
            # Ensure using effective values
            effective_myelin_layers = max(1, myelin_layers) if myelin_layers is not None else 1
            effective_myelin_index = max(0.1, myelin_index)
            
            C_i = C_m / (effective_myelin_index * effective_myelin_layers + 1)
            capacitance[i] = C_i
            
            # Calculate leak conductance using Quandt-Davis model
            base_gl = params['myelin_gl']
            g_il = base_gl / (effective_myelin_index * effective_myelin_layers + 1)
            
            g_na[i] = params['myelin_gnabar'] * 1000
            g_k[i] = params['myelin_gkbar'] * 1000
            g_leak[i] = g_il  # Use calculated leak conductance
            myelin_presence[i] = 1.0
    
    # Create figure with 3 subplots
    fig = plt.figure(figsize=(12, 15), dpi=300)
    gs = plt.GridSpec(3, 1, height_ratios=[1, 1, 1])
    ax1 = plt.subplot(gs[0])
    ax2 = plt.subplot(gs[1])
    ax3 = plt.subplot(gs[2])
    
    # Set title
    fig.suptitle(f"Axon Properties with Quandt-Davis Model ({state.upper()} state)", 
                 **NATURE_STYLE['main_title'])
    
    # Plot conductances in first subplot with Nature colors
    ax1.plot(positions, g_na, color=NATURE_COLORS['red'], label='Na+ Conductance', linewidth=2.5, alpha=0.9)
    ax1.plot(positions, g_k, color=NATURE_COLORS['blue'], label='K+ Conductance', linewidth=2.5, alpha=0.9)
    ax1.plot(positions, g_leak, color=NATURE_COLORS['green'], label='Leak Conductance', linewidth=2.0, alpha=0.8)
    
    # Set labels and title for top plot
    ax1.set_ylabel('Conductance (mS/cm²)', **NATURE_STYLE['axis_label'])
    ax1.set_title('Ion Channel Distribution Along Axon', **NATURE_STYLE['subtitle'])
    ax1.grid(True, linestyle='--', alpha=0.3)
    ax1.legend(**NATURE_STYLE['legend'])
    
    # Plot capacitance in second subplot with Nature colors
    ax2.plot(positions, capacitance, color=NATURE_COLORS['purple'], label='Membrane Capacitance', linewidth=2.5, alpha=0.9)
    ax2.set_ylabel('Capacitance (μF/cm²)', **NATURE_STYLE['axis_label'])
    ax2.set_title('Membrane Capacitance Distribution (Quandt-Davis Model)', **NATURE_STYLE['subtitle'])
    ax2.grid(True, linestyle='--', alpha=0.3)
    ax2.legend(**NATURE_STYLE['legend'])
    
    # Highlight Nodes of Ranvier on both plots with better colors
    node_positions = np.arange(0, axon_length, internode_length)
    for i, node_pos in enumerate(node_positions):
        ax1.axvspan(node_pos - node_width/2, node_pos + node_width/2, 
                   color=NATURE_COLORS['orange'], alpha=0.3)
        ax2.axvspan(node_pos - node_width/2, node_pos + node_width/2, 
                   color=NATURE_COLORS['orange'], alpha=0.3)
        
        # Add Node labels to a few nodes only with better styling
        if i < 3 and node_pos < axon_length * 0.7:  # Only label first 3 nodes
            ax1.text(node_pos, max(g_na) * 1.05, 'Node', 
                    ha='center', va='bottom', fontsize=9, fontweight='bold',
                    bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.3', 
                             edgecolor=NATURE_COLORS['orange']))
    
    # Plot myelin presence (as area) in third subplot with better colors
    ax3.fill_between(positions, 0, myelin_presence, color=NATURE_COLORS['blue'], alpha=0.4, label='Myelin Presence')
    
    # Add realistic myelin visualization with Nature colors
    y_center = 0.5
    axon_height = 0.4
    
    # Draw axon base with Nature orange color
    ax3.add_patch(plt.Rectangle((0, y_center - axon_height/2), axon_length, axon_height, 
                               color=NATURE_COLORS['orange'], alpha=0.8, label='Axon'))
    
    # Draw myelin layers on internodal regions with Nature blue
    for node_pos in node_positions:
        if node_pos < axon_length:
            # Skip myelin at nodes
            if node_pos > 0:
                # Draw myelin for the internode before this node
                internode_start = node_pos - internode_length + node_width/2
                internode_end = node_pos - node_width/2
                
                if internode_start >= 0:
                    # Draw myelin layers (top and bottom) with Nature blue
                    ax3.add_patch(plt.Rectangle(
                        (internode_start, y_center + axon_height/2), 
                        internode_end - internode_start, myelin_thickness,
                        color=NATURE_COLORS['blue'], alpha=0.7))
                    
                    ax3.add_patch(plt.Rectangle(
                        (internode_start, y_center - axon_height/2 - myelin_thickness), 
                        internode_end - internode_start, myelin_thickness,
                        color=NATURE_COLORS['blue'], alpha=0.7))
    
    # Draw last segment if needed
    last_node = node_positions[-1]
    if last_node < axon_length - node_width/2:
        internode_start = last_node + node_width/2
        internode_end = axon_length
        
        ax3.add_patch(plt.Rectangle(
            (internode_start, y_center + axon_height/2), 
            internode_end - internode_start, myelin_thickness,
            color=NATURE_COLORS['blue'], alpha=0.7))
        
        ax3.add_patch(plt.Rectangle(
            (internode_start, y_center - axon_height/2 - myelin_thickness), 
            internode_end - internode_start, myelin_thickness,
            color=NATURE_COLORS['blue'], alpha=0.7))
    
    # Set labels and title for bottom plot
    ax3.set_xlabel('Position Along Axon (μm)', **NATURE_STYLE['axis_label'])
    ax3.set_ylabel('Myelin Presence', **NATURE_STYLE['axis_label'])
    ax3.set_title('Myelin Distribution Along Axon', **NATURE_STYLE['subtitle'])
    ax3.grid(True, linestyle='--', alpha=0.3)
    
    # Add legend for the third subplot
    axon_patch = plt.Rectangle((0, 0), 1, 1, color=NATURE_COLORS['orange'], alpha=0.8)
    myelin_patch = plt.Rectangle((0, 0), 1, 1, color=NATURE_COLORS['blue'], alpha=0.7)
    ax3.legend([axon_patch, myelin_patch], ['Axon', 'Myelin'], **NATURE_STYLE['legend'])
    
    # Set appropriate y limits for visual clarity
    ax3.set_ylim(-0.2, 1.2)
    # Set consistent x-axis range for all three subplots, ensuring alignment
    ax1.set_xlim(0, axon_length)
    ax2.set_xlim(0, axon_length)
    ax3.set_xlim(0, axon_length)
    # Add annotation with axon parameters and Quandt-Davis model equations
    info_text = (f"Axon diameter: {axon.diam:.2f}μm\n"
                f"Myelin thickness: {myelinated_axon.thickness:.4f}μm\n"
                f"Myelin layers: {myelinated_axon.num_layers}\n"
                f"G-ratio: {myelinated_axon.g_ratio:.4f}\n"
                f"Internode length: {internode_length:.1f}μm\n"
                f"Node width: {node_width:.1f}μm\n\n"
                f"Quandt-Davis Model Equations:\n"
                f"C_i = (2π·δ_a·d_i·C_m)/(ι_my·w+1)\n"
                f"g(i,l) = (2π·δ_a·d_i·g_i)/(ι_my·w+1)\n"
                f"where:\n"
                f"  δ_a = axon radius ({axon_radius:.2f}μm)\n"
                f"  d_i = internode length ({internode_length:.2f}μm)\n"
                f"  ι_my = myelin index ({myelin_index:.2f})\n"
                f"  w = myelin wraps ({myelin_layers})")
    
    fig.text(0.02, 0.02, info_text, va='bottom', ha='left',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.4),
            fontsize=10)
    
    plt.subplots_adjust(left=0.1, right=0.9, bottom=0.1, top=0.9, wspace=0.3, hspace=0.3)
    
    # Save figure
    save_path = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations", 
                           f'conductance_profile_{cell_type}_{state}.png')
    svg_path, png_path = save_figure_dual_format(save_path, dpi=300)
    plt.close()
    
    print(f"Conductance profile with Quandt-Davis model saved to: {save_path}")

###############################################################################
# 2. Myelin dynamic change diagram (split into separate figures)
###############################################################################
def plot_myelin_thickness_dynamics(myelin_manager):
    """Plot the dynamics of myelin thickness over time"""
    import scipy.io
    
    pyramidal_thickness = []
    interneuron_thickness = []
    time_points = np.linspace(0, SIMULATION_PARAMS['total_time'], 500)
    
    for t in time_points:
        # calculate_myelin_parameters returns a tuple: (thickness, num_layers, g_ratio, adjusted_index)
        pyr_result = myelin_manager.calculate_myelin_parameters(t, 'pyramidal')
        int_result = myelin_manager.calculate_myelin_parameters(t, 'interneuron')
        
        # Unpack tuple, take first element as thickness
        pyramidal_thickness.append(pyr_result[0])  # thickness is the first return value
        interneuron_thickness.append(int_result[0])  # thickness is the first return value
    
    # Save myelin thickness dynamics data
    thickness_data = {
        'time_points': np.array(time_points),
        'pyramidal_thickness': np.array(pyramidal_thickness),
        'interneuron_thickness': np.array(interneuron_thickness),
        'simulation_state': SIMULATION_STATE,
        'phase_info': myelin_manager.get_statistics(),
        'thickness_stats': {
            'pyramidal': {
                'mean': float(np.mean(pyramidal_thickness)),
                'std': float(np.std(pyramidal_thickness)),
                'min': float(np.min(pyramidal_thickness)),
                'max': float(np.max(pyramidal_thickness))
            },
            'interneuron': {
                'mean': float(np.mean(interneuron_thickness)),
                'std': float(np.std(interneuron_thickness)),
                'min': float(np.min(interneuron_thickness)),
                'max': float(np.max(interneuron_thickness))
            }
        }
    }
    data_save_path = os.path.join(CURRENT_RUN_DIR, "data", f"myelin_thickness_dynamics_data_{SIMULATION_STATE}.mat")
    scipy.io.savemat(data_save_path, thickness_data)
    print(f"Myelin thickness dynamics data saved to: {data_save_path}")

    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    
    ax.plot(time_points, pyramidal_thickness, 'o-', label='Pyramidal', 
            color='#FF6B6B', linewidth=2, markersize=4)
    ax.plot(time_points, interneuron_thickness, 's-', label='Interneuron', 
            color='#4ECDC4', linewidth=2, markersize=4)
    
    ax.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
    ax.set_ylabel('Myelin Thickness (μm)', **NATURE_STYLE['axis_label'])
    ax.set_title('Myelin Thickness Dynamics', **NATURE_STYLE['main_title'])
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Set x-axis limit to total_time
    total_time = SIMULATION_PARAMS.get('total_time', 300)
    ax.set_xlim(0, total_time)
    
    # Add phase markers
    add_phase_markers(ax, myelin_manager)
    
    save_path = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations", f'myelin_thickness_dynamics_{SIMULATION_STATE}')
    svg_path, png_path = save_figure_dual_format(save_path, dpi=300)
    print(f"Myelin thickness dynamics saved to: {save_path}")
    plt.close()

def plot_myelin_layer_dynamics(myelin_manager):
    """Plot the dynamics of myelin layers over time"""
    import scipy.io
    
    try:
        # Get data
        history_data = myelin_manager.get_tracked_neuron_data()
        if not history_data:
            print("No tracked neuron data available for layer dynamics visualization")
            return

        # Save myelin layer dynamics data
        layer_dynamics_data = {
            'simulation_state': SIMULATION_STATE,
            'total_time': h.tstop if hasattr(h, 'tstop') else 300,
            'phase_info': myelin_manager.get_statistics() if hasattr(myelin_manager, 'get_statistics') else {},
            'tracked_data': history_data
        }
        
        # Save detailed data for each cell type
        for cell_type in ['pyramidal', 'interneuron']:
            if cell_type in history_data:
                cell_data = history_data[cell_type]
                layer_dynamics_data[f'{cell_type}_detailed'] = {
                    'time_points': cell_data.get('time_points', cell_data.get('time', [])),
                    'num_layers': cell_data.get('num_layers', []),
                    'thickness': cell_data.get('thickness', []),
                    'g_ratio': cell_data.get('g_ratio', [])
                }
        
        data_save_path = os.path.join(CURRENT_RUN_DIR, "data", f"myelin_layer_dynamics_data_{SIMULATION_STATE}.mat")
        scipy.io.savemat(data_save_path, layer_dynamics_data)
        print(f"Myelin layer dynamics data saved to: {data_save_path}")

        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Define color scheme, consistent with other functions
        phase_colors = {
            'initial_phase': '#E8F8F5',      # Light cyan
            'degradation_phase': '#FDEDEC',  # Light red
            'minimum_phase': '#FFE4B5',      # Light orange
            'recovery_phase': '#EBF5FB',     # Light blue
            'final_phase': '#E9F7EF'         # Light green
        }
        
        # Dynamically get total time
        total_time = None
        
        # 1. First try to get total time from simulation_params
        if hasattr(myelin_manager, 'simulation_params') and myelin_manager.simulation_params:
            total_time = myelin_manager.simulation_params.get('total_time')
        
        # 2. If not available, try to get total time from tracked neuron data
        if not total_time:
            for cell_type in ['pyramidal', 'interneuron']:
                if cell_type in history_data:
                    cell_data = history_data[cell_type]
                    time_key = 'time_points' if 'time_points' in cell_data else 'time'
                    if time_key in cell_data and cell_data[time_key]:
                        # Use last time point as total time
                        total_time = max(total_time or 0, cell_data[time_key][-1])
        
        # 3. If all methods fail, use default value
        if not total_time:
            print("Warning: Unable to determine total simulation time, using default 300ms")
            total_time = 300
            
        print(f"Using total time: {total_time}ms")
        
        # Get phase times
        phase_durations = myelin_manager.get_phase_times(total_time)
        
        # Calculate start and end time for each phase
        current_time = 0
        phase_times = {}
        for phase, duration in phase_durations.items():
            start_time = current_time
            end_time = current_time + duration
            phase_times[phase] = (start_time, end_time)
            current_time = end_time
        
        # Draw pyramidal neuron myelin data
        if 'pyramidal' in history_data:
            # Check available keys
            pyr_data = history_data['pyramidal']
            time_key = 'time_points' if 'time_points' in pyr_data else 'time'
            
            if time_key in pyr_data and 'num_layers' in pyr_data:
                time_points = pyr_data[time_key]
                num_layers = pyr_data['num_layers']
                
                if len(time_points) == len(num_layers):
                    # Draw main curve
                    ax1.plot(time_points, num_layers, 'b-', linewidth=2)
                    ax1.set_title('Pyramidal Neuron Myelin Layers', fontsize=14)
                    ax1.set_xlabel('Time (ms)', fontsize=12)
                    ax1.set_ylabel('Number of Layers', fontsize=12)
                    ax1.grid(True, linestyle='--', alpha=0.7)
                    
                    # Set x-axis limit to total_time
                    ax1.set_xlim(0, total_time)
                    
                    # Add phase markers
                    add_phase_markers(ax1, myelin_manager)
                else:
                    ax1.text(0.5, 0.5, "Data length mismatch", 
                             ha='center', va='center', transform=ax1.transAxes)
            else:
                ax1.text(0.5, 0.5, "No layer data available", 
                          ha='center', va='center', transform=ax1.transAxes)
        else:
            ax1.text(0.5, 0.5, "No pyramidal data available", 
                      ha='center', va='center', transform=ax1.transAxes)
        
        # Draw interneuron myelin data
        if 'interneuron' in history_data:
            inter_data = history_data['interneuron']
            time_key = 'time_points' if 'time_points' in inter_data else 'time'
            
            if time_key in inter_data and 'num_layers' in inter_data:
                time_points = inter_data[time_key]
                num_layers = inter_data['num_layers']
                
                if len(time_points) == len(num_layers):
                    # Draw main curve
                    ax2.plot(time_points, num_layers, 'r-', linewidth=2)
                    ax2.set_title('Interneuron Myelin Layers', fontsize=14)
                    ax2.set_xlabel('Time (ms)', fontsize=12)
                    ax2.set_ylabel('Number of Layers', fontsize=12)
                    ax2.grid(True, linestyle='--', alpha=0.7)
                    
                    # Set x-axis limit to total_time
                    ax2.set_xlim(0, total_time)
                    
                    # Add phase markers
                    add_phase_markers(ax2, myelin_manager)
                else:
                    ax2.text(0.5, 0.5, "Data length mismatch", 
                             ha='center', va='center', transform=ax2.transAxes)
            else:
                ax2.text(0.5, 0.5, "No layer data available", 
                          ha='center', va='center', transform=ax2.transAxes)
        else:
            ax2.text(0.5, 0.5, "No interneuron data available", 
                      ha='center', va='center', transform=ax2.transAxes)
        
        # Save figure with subplot separation
        state = myelin_manager.state
        plt.tight_layout()
        save_path = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations", f'myelin_layer_dynamics_{state}')
        
        subplot_names = ['pyramidal_layers', 'interneuron_layers']
        
        try:
            saved_files = save_subplots_and_combined(fig, save_path, subplot_names, dpi=300)
            print(f"Myelin layer dynamics saved in dual formats with {len(subplot_names)} subplots")
        except Exception as e:
            print(f"❌ Error saving myelin layer dynamics plot: {e}")
        finally:
            plt.close()
        
    except Exception as e:
        print(f"Error in myelin layer dynamics visualization: {type(e).__name__}")
        traceback.print_exc()

def plot_g_ratio_dynamics(myelin_manager):
    """Visualize G-ratio dynamics"""
    import scipy.io
    
    try:
        # Get data
        history_data = myelin_manager.get_tracked_neuron_data()
        if not history_data:
            print("No tracked neuron data available for G-ratio dynamics visualization")
            return

        # Save G-ratio dynamics data
        g_ratio_data = {
            'simulation_state': SIMULATION_STATE,
            'total_time': h.tstop if hasattr(h, 'tstop') else 300,
            'phase_info': myelin_manager.get_statistics() if hasattr(myelin_manager, 'get_statistics') else {},
            'tracked_data': history_data
        }
        
        # Save detailed data for each cell type
        for cell_type in ['pyramidal', 'interneuron']:
            if cell_type in history_data:
                cell_data = history_data[cell_type]
                g_ratio_data[f'{cell_type}_g_ratio'] = {
                    'time_points': cell_data.get('time_points', cell_data.get('time', [])),
                    'g_ratio': cell_data.get('g_ratio', []),
                    'stats': {
                        'mean': float(np.mean(cell_data.get('g_ratio', []))) if cell_data.get('g_ratio') else 0,
                        'std': float(np.std(cell_data.get('g_ratio', []))) if cell_data.get('g_ratio') else 0,
                        'min': float(np.min(cell_data.get('g_ratio', []))) if cell_data.get('g_ratio') else 0,
                        'max': float(np.max(cell_data.get('g_ratio', []))) if cell_data.get('g_ratio') else 0
                    }
                }
        
        data_save_path = os.path.join(CURRENT_RUN_DIR, "data", f"g_ratio_dynamics_data_{SIMULATION_STATE}.mat")
        scipy.io.savemat(data_save_path, g_ratio_data)
        print(f"G-ratio dynamics data saved to: {data_save_path}")

        # Create figure with proper height to avoid being too flat
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Draw pyramidal neuron G-ratio data
        if 'pyramidal' in history_data and 'time_points' in history_data['pyramidal'] and 'g_ratio' in history_data['pyramidal']:
            # Check data completeness
            pyr_data = history_data['pyramidal']
            time_points = pyr_data['time_points']
            g_ratio = pyr_data['g_ratio']
            
            if len(time_points) == len(g_ratio):
                # Draw main curve
                ax1.plot(time_points, g_ratio, 'b-', linewidth=2)
                ax1.set_title('Pyramidal Neuron G-Ratio', fontsize=14)
                ax1.set_xlabel('Time (ms)', fontsize=12)
                ax1.set_ylabel('G-Ratio', fontsize=12)
                ax1.grid(True, linestyle='--', alpha=0.7)
                
                # Get total_time for x-axis limit
                total_time = SIMULATION_PARAMS.get('total_time', 300)
                ax1.set_xlim(0, total_time)
                
                # Add phase markers with padding to keep labels inside plot area
                ax1.margins(x=0.1, y=0.1)
                add_phase_markers(ax1, myelin_manager)
                
                # Set y-axis range to reasonable g-ratio range
                ax1.set_ylim(0.75, 1.0)
            else:
                ax1.text(0.5, 0.5, "Data length mismatch", 
                         ha='center', va='center', transform=ax1.transAxes)
        else:
            ax1.text(0.5, 0.5, "No g-ratio data available", 
                      ha='center', va='center', transform=ax1.transAxes)
        
        # Draw interneuron G-ratio data
        if 'interneuron' in history_data and 'time_points' in history_data['interneuron'] and 'g_ratio' in history_data['interneuron']:
            # Check data completeness
            inter_data = history_data['interneuron']
            time_points = inter_data['time_points']
            g_ratio = inter_data['g_ratio']
            
            if len(time_points) == len(g_ratio):
                # Draw main curve
                ax2.plot(time_points, g_ratio, 'r-', linewidth=2)
                ax2.set_title('Interneuron G-Ratio', fontsize=14)
                ax2.set_xlabel('Time (ms)', fontsize=12)
                ax2.set_ylabel('G-Ratio', fontsize=12)
                ax2.grid(True, linestyle='--', alpha=0.7)
                
                # Get total_time for x-axis limit  
                total_time = SIMULATION_PARAMS.get('total_time', 300)
                ax2.set_xlim(0, total_time)
                
                # Add phase markers with padding to keep labels inside plot area
                ax2.margins(x=0.1, y=0.1)
                add_phase_markers(ax2, myelin_manager)
                
                # Set y-axis range to reasonable g-ratio range
                ax2.set_ylim(0.8, 1.0)
            else:
                ax2.text(0.5, 0.5, "Data length mismatch", 
                         ha='center', va='center', transform=ax2.transAxes)
        else:
            ax2.text(0.5, 0.5, "No g-ratio data available", 
                      ha='center', va='center', transform=ax2.transAxes)
            
        # Save figure with subplot separation
        state = myelin_manager.state
        plt.tight_layout(pad=3.0)
        save_path = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations", f'g_ratio_dynamics_{state}')
        
        subplot_names = ['pyramidal_g_ratio', 'interneuron_g_ratio']
        
        try:
            saved_files = save_subplots_and_combined(fig, save_path, subplot_names, dpi=300)
            print(f"G-ratio dynamics saved in dual formats with {len(subplot_names)} subplots")
        except Exception as e:
            print(f"❌ Error saving g-ratio dynamics plot: {e}")
        finally:
            plt.close()
        
    except Exception as e:
        print(f"Error in g-ratio dynamics visualization: {type(e).__name__}")
        traceback.print_exc()

def plot_myelin_index_evolution(myelin_manager):
    """Visualize myelin index evolution over time, using correct time range"""
    import scipy.io
    
    # Use correct total time (ensure consistent with main function)
    total_time = SIMULATION_PARAMS.get('total_time', 500)  # Use 300ms as default value
    
    print(f"Debug: plot_myelin_index_evolution using total_time = {total_time}ms")
    
    # Generate correct time point array, ensuring coverage of entire simulation time
    time_points = np.linspace(0, total_time, 1000)  # Generate 1000 time points
    myelin_indices = []
    
    for t in time_points:
        try:
            index = myelin_manager.get_myelin_index(float(t))
            myelin_indices.append(index)
        except Exception as e:
            print(f"Error calculating myelin index at time {t}: {e}")
            myelin_indices.append(1.0)  # Default value
    
    myelin_indices = np.array(myelin_indices)
    
    print(f"Debug: Generated {len(time_points)} time points from 0 to {total_time}ms")
    print(f"Debug: Myelin index range: {np.min(myelin_indices):.3f} to {np.max(myelin_indices):.3f}")
    
    # Save myelin index evolution data
    index_data = {
        'time_points': np.array(time_points),
        'myelin_indices': myelin_indices,
        'simulation_state': SIMULATION_STATE,
        'total_simulation_time': total_time,
        'phase_info': myelin_manager.get_statistics(),
        'index_stats': {
            'mean': float(np.mean(myelin_indices)),
            'std': float(np.std(myelin_indices)),
            'min': float(np.min(myelin_indices)),
            'max': float(np.max(myelin_indices)),
            'final_value': float(myelin_indices[-1]) if len(myelin_indices) > 0 else 0,
            'initial_value': float(myelin_indices[0]) if len(myelin_indices) > 0 else 0
        }
    }
    data_save_path = os.path.join(CURRENT_RUN_DIR, "data", f"myelin_index_evolution_data_{SIMULATION_STATE}.mat")
    scipy.io.savemat(data_save_path, index_data)
    print(f"Myelin index evolution data saved to: {data_save_path}")

    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
    
    # Draw main curve (convert to milliseconds display, not divided by 1000)
    ax.plot(time_points, myelin_indices, '-', color='#8B4513', 
            linewidth=2, label='Myelin Index', alpha=0.8)
    
    # Add average value lines for key phases
    if myelin_manager.state == 'csds':
        # Need to re-get phase_times to ensure using correct total_time
        phase_times = myelin_manager.get_phase_times(total_time)
        
        initial_end = phase_times['initial_phase']
        degradation_end = initial_end + phase_times['degradation_phase'] 
        minimum_end = degradation_end + phase_times['minimum_phase']
        recovery_end = minimum_end + phase_times['recovery_phase']
        
        print(f"Debug: Phase boundaries - Initial: 0-{initial_end}, Degradation: {initial_end}-{degradation_end}, "
              f"Minimum: {degradation_end}-{minimum_end}, Recovery: {minimum_end}-{recovery_end}, "
              f"Final: {recovery_end}-{total_time}")
        
        # Calculate average values for each phase
        phases = [
            ('Initial', 0, initial_end, '#ADD8E6'),
            ('Degradation', initial_end, degradation_end, '#FFA500'),
            ('Minimum', degradation_end, minimum_end, '#FF6B6B'),
            ('Recovery', minimum_end, recovery_end, '#90EE90'),
            ('Final', recovery_end, total_time, '#DDA0DD')
        ]
        
        for phase_name, start, end, color in phases:
            phase_mask = (time_points >= start) & (time_points < end)
            if np.any(phase_mask):
                phase_mean = np.mean(myelin_indices[phase_mask])
                ax.axhline(y=phase_mean, xmin=start/total_time, xmax=end/total_time, 
                          color=color, linestyle='--', alpha=0.6, linewidth=1.5,
                          label=f'{phase_name} avg: {phase_mean:.3f}')
    
    ax.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])  # Change back to milliseconds display
    ax.set_ylabel('Myelin Index', **NATURE_STYLE['axis_label'])
    ax.set_title('Myelin Index Evolution Over Full Simulation', **NATURE_STYLE['main_title'])
    ax.set_xlim(0, total_time)  # Set to full time range (milliseconds)
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3)
    
    # Add phase markers (will automatically detect time units)
    add_phase_markers(ax, myelin_manager)
    
    ax.legend(fontsize=8, loc='upper right')
    
    save_path = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations", 
                            f'myelin_index_evolution_{SIMULATION_STATE}')
    svg_path, png_path = save_figure_dual_format(save_path, dpi=300)
    print(f"Myelin index evolution saved to: {save_path}")
    plt.close()


def _publication_style_single_line_ax(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.spines['left'].set_linewidth(1.0)
    ax.spines['bottom'].set_linewidth(1.0)
    ax.minorticks_on()
    ax.grid(True, which='major', alpha=0.22, linewidth=0.6, linestyle='-')
    ax.grid(True, which='minor', alpha=0.1, linewidth=0.4, linestyle=':')


def _select_primary_tracked_cell_type(history_data):
    if not history_data or 'error' in history_data:
        return None, None
    for ct in ('pyramidal', 'interneuron'):
        if ct in history_data:
            t = history_data[ct].get('time_points', [])
            if t is not None and len(t) > 0:
                return ct, history_data[ct]
    return None, None


def plot_tracked_myelin_indices_publication_separate(myelin_manager):
    import scipy.io

    history_data = myelin_manager.get_tracked_neuron_data()
    if not history_data or 'error' in history_data:
        print("plot_tracked_myelin_indices_publication_separate: 无追踪数据，跳过。")
        return

    cell_type, d = _select_primary_tracked_cell_type(history_data)
    if d is None:
        print("plot_tracked_myelin_indices_publication_separate: 无锥体/中间神经元追踪序列，跳过。")
        return

    t = np.asarray(d['time_points'], dtype=float)
    phase_idx = np.asarray(d.get('phase_dynamics_index', []), dtype=float)
    qd_idx = np.asarray(d.get('myelin_index', []), dtype=float)

    total_time = float(SIMULATION_PARAMS.get('total_time', t[-1] if len(t) else 500))

    out_dir = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations")
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{SIMULATION_STATE}_{cell_type}"

    npz_path = os.path.join(CURRENT_RUN_DIR, "data", f"myelin_tracked_dual_indices_{tag}.npz")
    os.makedirs(os.path.dirname(npz_path), exist_ok=True)
    scipy.io.savemat(
        npz_path.replace('.npz', '.mat'),
        {
            'time_ms': t,
            'phase_dynamics_index': phase_idx,
            'qd_myelin_index': qd_idx,
            'cell_type': cell_type,
            'simulation_state': SIMULATION_STATE,
        },
    )
    np.savez_compressed(
        npz_path,
        time_ms=t,
        phase_dynamics_index=phase_idx,
        qd_myelin_index=qd_idx,
        cell_type=cell_type,
        simulation_state=SIMULATION_STATE,
    )

    # --- Figure A: phase dynamics index only ---
    if len(t) > 0 and len(phase_idx) == len(t):
        fig, ax = plt.subplots(figsize=(5.6, 4.25), dpi=300)
        ax.plot(t, phase_idx, color='#0072B2', linewidth=1.75, solid_joinstyle='round')
        ax.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
        ax.set_ylabel('Phase dynamics index', **NATURE_STYLE['axis_label'])
        ax.set_title(
            'Myelin phase dynamics index (adjusted index)',
            **NATURE_STYLE['main_title'],
        )
        ax.set_xlim(0, total_time)
        ymin, ymax = float(np.nanmin(phase_idx)), float(np.nanmax(phase_idx))
        pad = max(0.02, (ymax - ymin) * 0.08)
        ax.set_ylim(max(0.0, ymin - pad), min(1.05, ymax + pad))
        _publication_style_single_line_ax(ax)
        fig.tight_layout(pad=0.6)
        base_a = os.path.join(out_dir, f'myelin_phase_dynamics_index_track_{tag}')
        save_figure_dual_format(base_a, dpi=300)
        plt.close(fig)
        print(f"Publication figure (phase dynamics index): {base_a}")
    else:
        print("plot_tracked_myelin_indices_publication_separate: phase_dynamics_index 长度与时间不匹配，跳过图 A。")

    # --- Figure B: Q–D ι_my only ---
    if len(t) > 0 and len(qd_idx) == len(t):
        fig, ax = plt.subplots(figsize=(5.6, 4.25), dpi=300)
        ax.plot(t, qd_idx, color='#D55E00', linewidth=1.75, solid_joinstyle='round')
        ax.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
        ax.set_ylabel(r'$\iota_{\mathrm{my}}$ (Quandt–Davis)', **NATURE_STYLE['axis_label'])
        ax.set_title(
            r'Layer-mapped $\iota_{\mathrm{my}}$ for Quandt–Davis (bounded noise)',
            **NATURE_STYLE['main_title'],
        )
        ax.set_xlim(0, total_time)
        ymin, ymax = float(np.nanmin(qd_idx)), float(np.nanmax(qd_idx))
        pad = max(0.02, (ymax - ymin) * 0.08)
        ax.set_ylim(max(0.05, ymin - pad), min(1.02, ymax + pad))
        _publication_style_single_line_ax(ax)
        fig.tight_layout(pad=0.6)
        base_b = os.path.join(out_dir, f'myelin_qd_index_track_{tag}')
        save_figure_dual_format(base_b, dpi=300)
        plt.close(fig)
        print(f"Publication figure (Q–D index): {base_b}")
    else:
        print("plot_tracked_myelin_indices_publication_separate: myelin_index 长度与时间不匹配，跳过图 B。")


###############################################################################
# 3. Synaptic connectivity and network visualization (split into separate figures)
###############################################################################
def plot_network_connectivity_3d(connections, positions, cell_types, neurons=None):
    """
    Draw 3D network connectivity graph: show only neurons and their connections with morphological structures.
    Excludes glial cells (astrocytes and oligodendrocytes).
    """
    if not connections or len(connections) == 0:
        print("Error: No connection data provided for visualization")
        return

    fig = plt.figure(figsize=(30, 26), dpi=300)  # Increased size to prevent truncation and label cutoff
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=20, azim=45)
    
    # Layer definitions for 500μm total height
    layers = [
        {'name': 'S.L-M', 'z_range': (175, 250), 'color': '#E0E2EF'},
        {'name': 'S.R.', 'z_range': (-50, 175), 'color': '#A6CEE3'},
        {'name': 'S.P.', 'z_range': (-125, -50), 'color': '#F9CED2'},
        {'name': 'S.O.', 'z_range': (-250, -125), 'color': '#FFFFE6'}
    ]
    
    # Set coordinate ranges based on new spatial bounds
    x_min, x_max = SPATIAL_BOUNDS['x_range'][0], SPATIAL_BOUNDS['x_range'][1]
    y_min, y_max = SPATIAL_BOUNDS['y_range'][0], SPATIAL_BOUNDS['y_range'][1]
    z_min, z_max = SPATIAL_BOUNDS['z_range'][0], SPATIAL_BOUNDS['z_range'][1]
    
    # Calculate padding for background fill to match axis limits
    # Use smaller padding to avoid excessive range expansion
    padding_factor_xy = 0.05  # 5% padding for X and Y axes
    padding_factor_z = 0.05  # 5% padding for Z-axis (to get approximately -275 to 275 range)
    x_range = x_max - x_min
    y_range = y_max - y_min
    z_range = z_max - z_min
    x_min_padded = x_min - x_range * padding_factor_xy
    x_max_padded = x_max + x_range * padding_factor_xy
    y_min_padded = y_min - y_range * padding_factor_xy
    y_max_padded = y_max + y_range * padding_factor_xy
    z_min_padded = z_min - z_range * padding_factor_z
    z_max_padded = z_max + z_range * padding_factor_z
    
    # Draw layered background on the ZX plane at the back (Y = y_min)
    # Use padded coordinates to match axis limits and prevent truncation
    y_background = y_min_padded
    for layer in layers:
        z_min_layer, z_max_layer = layer['z_range']
        x_coords = [x_min_padded, x_max_padded, x_max_padded, x_min_padded, x_min_padded]
        y_coords = [y_background] * 5
        z_coords = [z_min_layer, z_min_layer, z_max_layer, z_max_layer, z_min_layer]
        
        ax.plot(x_coords, y_coords, z_coords, color=layer['color'], alpha=0.3, linewidth=2)
        # Fill area
        vertices = [[x_min_padded, y_background, z_min_layer], [x_max_padded, y_background, z_min_layer], 
                   [x_max_padded, y_background, z_max_layer], [x_min_padded, y_background, z_max_layer]]
        ax.add_collection3d(Poly3DCollection([vertices], alpha=0.2, facecolor=layer['color'], edgecolor='none', zorder=1))
    
    # Cell colors - only for neurons
    cell_colors = UNIFIED_CELL_COLORS
    
    # Load morphology data
    try:
        morphology_data, _ = load_morphology_files()
    except:
        morphology_data = {}
        print("Warning: Unable to load morphology data")
    
    # Filter positions and cell_types to include only neurons
    neuron_positions = []
    neuron_cell_types = []
    neuron_indices = []  # Keep track of original indices
    
    for i, (pos, cell_type) in enumerate(zip(positions, cell_types)):
        if cell_type in ['pyramidal', 'interneuron']:  # Only neurons
            neuron_positions.append(pos)
            neuron_cell_types.append(cell_type)
            neuron_indices.append(i)
    
    neuron_positions = np.array(neuron_positions)
    
    # Select neurons near the center for morphology visualization to avoid clipping
    pyramidal_indices = [i for i, ct in enumerate(neuron_cell_types) if ct == 'pyramidal']
    interneuron_indices = [i for i, ct in enumerate(neuron_cell_types) if ct == 'interneuron']
    
    # Calculate center of simulation space
    center_x = (x_min + x_max) / 2
    center_y = (y_min + y_max) / 2
    center_z = (z_min + z_max) / 2
    center_pos = np.array([center_x, center_y, center_z])
    
    # Select pyramidal neuron closest to center
    selected_pyramidal = None
    if pyramidal_indices:
        pyramidal_positions = neuron_positions[pyramidal_indices]
        distances = np.linalg.norm(pyramidal_positions - center_pos, axis=1)
        closest_idx = np.argmin(distances)
        selected_pyramidal = pyramidal_indices[closest_idx]
    
    # Select interneuron closest to center
    selected_interneuron = None
    if interneuron_indices:
        interneuron_positions = neuron_positions[interneuron_indices]
        distances = np.linalg.norm(interneuron_positions - center_pos, axis=1)
        closest_idx = np.argmin(distances)
        selected_interneuron = interneuron_indices[closest_idx]
    
    print(f"Selected neurons for morphology: Pyramidal #{selected_pyramidal}, Interneuron #{selected_interneuron}")
    
    # Draw only neurons
    for i, (pos, cell_type) in enumerate(zip(neuron_positions, neuron_cell_types)):
        x, y, z = pos
        color = cell_colors.get(cell_type, '#888888')
        
        # Draw morphological structures for selected neurons
        if i == selected_pyramidal and 'pyramidal' in morphology_data:
            # Use first morphology file for consistency
            swc_data = morphology_data['pyramidal'][0]
            plot_neuron_morphology_in_network(ax, swc_data, pos, cell_type, scale=1.0)
            # Draw soma
            ax.scatter(x, y, z, c=color, s=120, marker='o', alpha=0.9, edgecolors='black', linewidth=2, zorder=5)
        elif i == selected_interneuron and 'interneuron' in morphology_data:
            # Use first morphology file for consistency
            swc_data = morphology_data['interneuron'][0]
            plot_neuron_morphology_in_network(ax, swc_data, pos, cell_type, scale=1.0)
            # Draw soma
            ax.scatter(x, y, z, c=color, s=120, marker='^', alpha=0.9, edgecolors='black', linewidth=2, zorder=5)
        else:
            # Regular drawing - only neurons
            if cell_type == 'pyramidal':
                ax.scatter(x, y, z, c=color, s=80, marker='o', alpha=0.8, edgecolors='black', linewidth=1, zorder=4)
            elif cell_type == 'interneuron':
                ax.scatter(x, y, z, c=color, s=80, marker='^', alpha=0.8, edgecolors='black', linewidth=1, zorder=4)
    
    # Create mapping from original indices to neuron-only indices
    original_to_neuron_index = {}
    for neuron_idx, original_idx in enumerate(neuron_indices):
        original_to_neuron_index[original_idx] = neuron_idx
    
    # Draw connection lines - only between neurons
    print(f"Drawing connection lines between neurons...")
    connection_colors = {'excitatory': '#FF4444', 'inhibitory': '#4444FF'}
    
    valid_connections = 0
    for i, conn in enumerate(connections):
        try:
            # Use stored indices in connection object first
            if hasattr(conn, 'pre_index') and hasattr(conn, 'post_index'):
                pre_idx_original = conn.pre_index
                post_idx_original = conn.post_index
            elif neurons is not None:
                # Backup method: find neuron positions in list
                pre_idx_original = None
                post_idx_original = None
                for idx, neuron in enumerate(neurons):
                    if neuron is conn.pre:
                        pre_idx_original = idx
                    if neuron is conn.post:
                        post_idx_original = idx
                
                if pre_idx_original is None or post_idx_original is None:
                    continue
            else:
                continue
            
            # Check if both neurons are in our neuron-only list
            if pre_idx_original not in original_to_neuron_index or post_idx_original not in original_to_neuron_index:
                continue  # Skip connections involving glial cells
            
            # Get neuron-only indices
            pre_idx = original_to_neuron_index[pre_idx_original]
            post_idx = original_to_neuron_index[post_idx_original]
            
            # Validate index ranges
            if pre_idx >= len(neuron_positions) or post_idx >= len(neuron_positions) or pre_idx < 0 or post_idx < 0:
                continue
                
            pre_pos = neuron_positions[pre_idx]
            post_pos = neuron_positions[post_idx]
            
            # Determine connection type and color
            conn_type = getattr(conn, 'type', getattr(conn, 'connection_type', 'excitatory'))
            line_color = connection_colors.get(conn_type, '#888888')
            
            # Draw connection line
            ax.plot([pre_pos[0], post_pos[0]], 
                   [pre_pos[1], post_pos[1]], 
                   [pre_pos[2], post_pos[2]], 
                   color=line_color, alpha=0.6, linewidth=1, zorder=3)
            
            valid_connections += 1
            
        except Exception as e:
            if i < 5:  # Only print first few errors
                print(f"Error drawing connection {i}: {e}")
            continue
    
    print(f"Successfully drew {valid_connections} connection lines between neurons")
    
    # Set coordinate axes with padding to prevent truncation at edges
    # Use the same padding_factor and padded coordinates calculated earlier
    ax.set_xlim(x_min_padded, x_max_padded)
    ax.set_ylim(y_min_padded, y_max_padded)
    ax.set_zlim(z_min_padded, z_max_padded)
    
    ax.set_box_aspect(PLOT_BOX_ASPECT)

    # Set axis labels with proper positioning to avoid cutoff
    ax.set_xlabel('X Position (μm)', fontsize=12, labelpad=50)
    ax.set_ylabel('Y Position (μm)', fontsize=12, labelpad=50)
    ax.set_zlabel('Z Position (μm)', fontsize=12, labelpad=70)
    ax.set_title('Hippocampal CA1 3D Neural Network Connectivity (with Morphology)', fontsize=14, fontweight='bold', pad=20)
    
    # Adjust tick parameters to prevent overlap
    # X and Y axes: reduce pad to bring ticks closer to axis
    # Z-axis: increase pad to push ticks away from axis
    ax.tick_params(axis='x', labelsize=10, pad=2)  # Reduced pad to bring ticks closer to axis
    ax.tick_params(axis='y', labelsize=10, pad=2)  # Reduced pad to bring ticks closer to axis
    ax.tick_params(axis='z', labelsize=10, pad=40)  # Increased pad for Z-axis to push ticks further away
    
    # Reduce X-axis and Y-axis tick density to prevent overlap
    # Calculate appropriate interval to show fewer ticks
    x_range = x_max - x_min
    y_range = y_max - y_min
    
    # X-axis ticks - reduce density to prevent overlap, but ensure 0 is included
    if x_range <= 50:
        # For small ranges like [-25, 25], show boundaries and 0
        if x_min < 0 < x_max:
            x_ticks = np.array([x_min, 0, x_max])
        else:
            x_ticks = np.array([x_min, x_max])
    else:
        x_tick_interval = max(20, x_range / 3)  # Show ~3 ticks for larger ranges
        x_ticks = np.arange(np.round(x_min / x_tick_interval) * x_tick_interval, 
                           np.round(x_max / x_tick_interval) * x_tick_interval + x_tick_interval * 0.5, 
                           x_tick_interval)
        x_ticks = x_ticks[(x_ticks >= x_min) & (x_ticks <= x_max)]
        # Ensure 0 is included if in range
        if x_min < 0 < x_max and 0 not in x_ticks:
            x_ticks = np.sort(np.concatenate([x_ticks, [0]]))
    ax.set_xticks(x_ticks)
    
    # Y-axis ticks - reduce density to prevent overlap, but ensure 0 is included
    if y_range <= 50:
        # For small ranges like [-25, 25], show boundaries and 0
        if y_min < 0 < y_max:
            y_ticks = np.array([y_min, 0, y_max])
        else:
            y_ticks = np.array([y_min, y_max])
    else:
        y_tick_interval = max(20, y_range / 3)  # Show ~3 ticks for larger ranges
        y_ticks = np.arange(np.round(y_min / y_tick_interval) * y_tick_interval, 
                           np.round(y_max / y_tick_interval) * y_tick_interval + y_tick_interval * 0.5, 
                           y_tick_interval)
        y_ticks = y_ticks[(y_ticks >= y_min) & (y_ticks <= y_max)]
        # Ensure 0 is included
        if y_min < 0 < y_max and 0 not in y_ticks:
            y_ticks = np.sort(np.concatenate([y_ticks, [0]]))
    ax.set_yticks(y_ticks)
    
    # Add legend - only neurons
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=cell_colors['pyramidal'], 
                   markersize=8, label='Pyramidal Neurons'),
        plt.Line2D([0], [0], marker='^', color='w', markerfacecolor=cell_colors['interneuron'], 
                   markersize=8, label='Interneurons'),
        plt.Line2D([0], [0], color='#FF4444', linewidth=2, label='Excitatory Connections'),
        plt.Line2D([0], [0], color='#4444FF', linewidth=2, label='Inhibitory Connections'),
        plt.Line2D([0], [0], color='#FF6B6B', linewidth=3, label='Neuron Morphology')
    ]
    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0.02, 0.85), fontsize=10)
    
    # Add layer labels (on background plane)
    for layer in layers:
        z_center = sum(layer['z_range']) / 2
        ax.text(x_max_padded * 0.8, y_background, z_center, layer['name'], 
                fontsize=10, fontweight='bold', zorder=2)
    
    # Adjust layout to ensure labels are visible
    plt.tight_layout(pad=3.0)
    save_folder = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations")
    os.makedirs(save_folder, exist_ok=True)
    save_path = os.path.join(save_folder, f"network_connectivity_3d_{SIMULATION_STATE}")
    svg_path, png_path = save_figure_dual_format(save_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    print(f"Neural network connectivity graph saved to: {save_path}")

def plot_neuron_morphology_in_network(ax, swc_data, center_position, cell_type, scale=1.0):
    """
    Draw neuron morphology in network (using lines instead of squares)
    Enhanced for both neurons and glial cells with spatial boundary clipping
    """
    try:
        # Extract SWC data
        x_coords = np.array(swc_data['x']) * scale
        y_coords = np.array(swc_data['y']) * scale
        z_coords = np.array(swc_data['z']) * scale
        types = np.array(swc_data['type'])
        radii = np.array(swc_data['radius']) * scale
        parents = np.array(swc_data['parent'])
        ids = np.array(swc_data['id'])
        
        # Apply coordinate transformation to align neurons with normal CA1 anatomy
        if cell_type == 'pyramidal':
            # For pyramidal neurons: align with normal CA1 anatomy
            # Original SWC data has apical dendrites along Y-axis, need to rotate to Z-axis
            # Rotate 90 degrees around X-axis: (x,y,z) -> (x,-z,y)
            # This makes apical dendrites extend upward (+Z) and basal dendrites extend downward (-Z)
            x_coords, y_coords, z_coords = x_coords, -z_coords, y_coords
        elif cell_type == 'interneuron':
            # For interneurons: keep original orientation or apply slight rotation
            # Interneurons are typically more compact and may not need major rotation
            pass  # Keep original orientation for now
        
        # Move morphology to specified position
        x_coords += center_position[0]
        y_coords += center_position[1]
        z_coords += center_position[2]
        
        # Apply spatial boundary clipping to prevent morphology from extending outside simulation bounds
        x_min, x_max = SPATIAL_BOUNDS['x_range']
        y_min, y_max = SPATIAL_BOUNDS['y_range']
        z_min, z_max = SPATIAL_BOUNDS['z_range']
        
        # Create mask for points within simulation bounds
        within_bounds = (
            (x_coords >= x_min) & (x_coords <= x_max) &
            (y_coords >= y_min) & (y_coords <= y_max) &
            (z_coords >= z_min) & (z_coords <= z_max)
        )
        
        # Clip coordinates to simulation bounds
        x_coords = np.clip(x_coords, x_min, x_max)
        y_coords = np.clip(y_coords, y_min, y_max)
        z_coords = np.clip(z_coords, z_min, z_max)
        
        # Create ID to index mapping
        id_to_index = {id_val: idx for idx, id_val in enumerate(ids)}
        
        # Define color scheme for structure types - adapt for different cell types
        if cell_type in ['astrocyte', 'oligodendrocyte']:
            # High-contrast color scheme for glial cells to ensure visibility
            if cell_type == 'astrocyte':
                type_colors = {
                    1: '#FF0000',  # Soma - bright red
                    2: '#FF8C00',  # Process type 2 - dark orange
                    3: '#32CD32',  # Process type 3 - lime green
                    4: '#1E90FF',  # Process type 4 - dodger blue
                    5: '#FF1493',  # Process type 5 - deep pink
                    6: '#FFD700',  # Process type 6 - gold
                    7: '#00CED1'   # Process type 7 - dark turquoise
                }
            else:  # oligodendrocyte
                type_colors = {
                    1: '#8B0000',  # Soma - dark red
                    2: '#FF4500',  # Process type 2 - orange red
                    3: '#228B22',  # Process type 3 - forest green
                    4: '#0000CD',  # Process type 4 - medium blue
                    5: '#8B008B',  # Process type 5 - dark magenta
                    6: '#DAA520',  # Process type 6 - goldenrod
                    7: '#008B8B'   # Process type 7 - dark cyan
                }
        else:
            # Color scheme based on cell type (following Section_3 style)
            if cell_type == 'pyramidal':
                # Pyramidal neurons - blue color scheme (like pre neurons in Section_3)
                type_colors = {
                    1: '#FFA07A',  # Soma (Section 1 pyramidal)
                    2: '#FFA07A',  # Axon
                    3: '#FFA07A',  # Basal dendrite
                    4: '#FFA07A'   # Apical dendrite
                }
            elif cell_type == 'interneuron':
                # Interneurons - red color scheme (like post neurons in Section_3)
                type_colors = {
                    1: '#D34E36',  # Soma - red (from Section_3)
                    2: '#D34E36',  # Axon - red
                    3: '#D34E36',  # Basal dendrite - red
                    4: '#D34E36'   # Apical dendrite - red
                }
            else:
                # Default color scheme for other cell types
                type_colors = {
                    1: '#FF6B6B',  # Soma - bright red
                    2: '#4ECDC4',  # Axon - cyan green
                    3: '#45B7D1',  # Basal dendrite - bright blue
                    4: '#96CEB4'   # Apical dendrite - bright green
                }
        
        # Count drawn segments for debugging
        segments_drawn = 0
        
        # Draw connection lines with boundary clipping
        for i, (current_id, parent_id) in enumerate(zip(ids, parents)):
            if parent_id != -1 and parent_id in id_to_index:
                parent_idx = id_to_index[parent_id]
                current_idx = i
                
                # Check if both parent and current nodes are within bounds (or at least one is)
                parent_in_bounds = within_bounds[parent_idx] if parent_idx < len(within_bounds) else True
                current_in_bounds = within_bounds[current_idx] if current_idx < len(within_bounds) else True
                
                # Only draw if at least one node is within bounds
                if parent_in_bounds or current_in_bounds:
                    # Select color based on structure type
                    struct_type = types[current_idx]
                    color = type_colors.get(struct_type, '#FF6B6B')
                    
                    # Adjust line width based on radius and cell type
                    if cell_type in ['astrocyte', 'oligodendrocyte']:
                        # Enhanced visibility for glial cells with thicker lines
                        linewidth = max(1.5, min(4.0, radii[current_idx] * 3.0))
                    else:
                        linewidth = max(0.5, min(3.0, radii[current_idx] * 2))
                    
                    # Draw line from parent node to current node with enhanced visibility for glial cells
                    if cell_type in ['astrocyte', 'oligodendrocyte']:
                        alpha = 1.0  # Full opacity for glial cells
                        zorder = 20  # Highest z-order to ensure morphology appears above all scatter points
                    else:
                        alpha = 0.8
                        zorder = 18  # High z-order for neuron morphology, also above scatter points
                    
                    # Apply boundary clipping to line endpoints
                    x_start = np.clip(x_coords[parent_idx], x_min, x_max)
                    y_start = np.clip(y_coords[parent_idx], y_min, y_max)
                    z_start = np.clip(z_coords[parent_idx], z_min, z_max)
                    x_end = np.clip(x_coords[current_idx], x_min, x_max)
                    y_end = np.clip(y_coords[current_idx], y_min, y_max)
                    z_end = np.clip(z_coords[current_idx], z_min, z_max)
                    
                    ax.plot([x_start, x_end],
                           [y_start, y_end],
                           [z_start, z_end],
                           color=color, linewidth=linewidth, alpha=alpha, zorder=zorder)
                    
                    segments_drawn += 1
        
        print(f"Successfully drew {cell_type} morphology (with {len(x_coords)} nodes, {segments_drawn} segments)")
        
        # Additional debug info for glial cells
        if cell_type in ['astrocyte', 'oligodendrocyte']:
            print(f"DEBUG: {cell_type} morphology details:")
            print(f"  - Center position: {center_position}")
            print(f"  - Scale: {scale} (original size)")
            print(f"  - X range: {np.min(x_coords):.1f} to {np.max(x_coords):.1f}")
            print(f"  - Y range: {np.min(y_coords):.1f} to {np.max(y_coords):.1f}")
            print(f"  - Z range: {np.min(z_coords):.1f} to {np.max(z_coords):.1f}")
            print(f"  - Segments drawn with high visibility (alpha=1.0, zorder=20, above all scatter points)")
        
    except Exception as e:
        print(f"Error drawing {cell_type} morphology: {e}")
        import traceback
        traceback.print_exc()
        # Draw simple cross marker if error occurs
        ax.text(center_position[0], center_position[1], center_position[2], 
                f'{cell_type.capitalize()} (morphology loading failed)', fontsize=8)

def plot_single_neuron_morphology(ax, swc_data, center_position, cell_type):
    """
    Draw detailed morphology of a single neuron on given axes (using lines)
    """
    try:
        # Extract SWC data
        x_coords = np.array(swc_data['x'])
        y_coords = np.array(swc_data['y']) 
        z_coords = np.array(swc_data['z'])
        types = np.array(swc_data['type'])
        radii = np.array(swc_data['radius'])
        parents = np.array(swc_data['parent'])
        ids = np.array(swc_data['id'])
        
        # Apply coordinate transformation to align neurons with normal CA1 anatomy
        if cell_type == 'pyramidal':
            # For pyramidal neurons: align with normal CA1 anatomy
            # Original SWC data has apical dendrites along Y-axis, need to rotate to Z-axis
            # Rotate 90 degrees around X-axis: (x,y,z) -> (x,-z,y)
            # This makes apical dendrites extend upward (+Z) and basal dendrites extend downward (-Z)
            x_coords, y_coords, z_coords = x_coords, -z_coords, y_coords
        
        # Move morphology to specified position
        x_coords += center_position[0]
        y_coords += center_position[1]
        z_coords += center_position[2]
        
        # Define color scheme for different structure types
        type_colors = {
            1: '#FF6B6B',  # Soma - red
            2: '#4ECDC4',  # Axon - cyan
            3: '#45B7D1',  # Basal dendrite - blue
            4: '#96CEB4'   # Apical dendrite - green
        }
        
        # Draw soma - using scatter points
        soma_mask = types == 1
        if np.any(soma_mask):
            soma_indices = np.where(soma_mask)[0]
            for idx in soma_indices:
                pos = [x_coords[idx], y_coords[idx], z_coords[idx]]
                radius = radii[idx]
                # Draw soma as large scatter points
                ax.scatter(pos[0], pos[1], pos[2], 
                          c=type_colors[1], s=radius*50, 
                          alpha=0.9, edgecolors='black', linewidth=2)
        
        # Draw dendrites and axon
        for i, (parent_id, point_type_val) in enumerate(zip(parents, types)):
            if point_type_val == 1 or parent_id == -1:  # Skip soma and root nodes
                continue
                
            # Find index of parent node
            parent_indices = np.where(ids == parent_id)[0]
            if len(parent_indices) == 0:
                continue
                
            parent_idx = parent_indices[0]
            
            # Draw line from parent node to current node
            if point_type_val in type_colors:
                linewidth = max(0.5, min(4.0, radii[i] * 3))
                ax.plot([x_coords[parent_idx], x_coords[i]],
                       [y_coords[parent_idx], y_coords[i]],
                       [z_coords[parent_idx], z_coords[i]],
                       color=type_colors[point_type_val], 
                       linewidth=linewidth, 
                       alpha=0.8)
        
        # Set title and labels
        cell_name = 'Pyramidal Neuron' if cell_type == 'pyramidal' else 'Interneuron'
        ax.set_title(f'{cell_name} Morphology', fontsize=14, fontweight='bold')
        ax.set_xlabel('X (μm)')
        ax.set_ylabel('Y (μm)')
        ax.set_zlabel('Z (μm)')
        
        # Set appropriate view
        ax.view_init(elev=20, azim=45)
        
        # Add legend
        legend_elements = [
            plt.Line2D([0], [0], color=type_colors[1], linewidth=3, label='Soma'),
            plt.Line2D([0], [0], color=type_colors[2], linewidth=2, label='Axon'),
            plt.Line2D([0], [0], color=type_colors[3], linewidth=2, label='Basal Dendrite'),
            plt.Line2D([0], [0], color=type_colors[4], linewidth=2, label='Apical Dendrite')
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=8)
        
        # Set coordinate axis range
        all_coords = np.column_stack([x_coords, y_coords, z_coords])
        if len(all_coords) > 0:
            center = np.mean(all_coords, axis=0)
            range_size = 100  # Set display range
            ax.set_xlim(center[0] - range_size, center[0] + range_size)
            ax.set_ylim(center[1] - range_size, center[1] + range_size)
            ax.set_zlim(center[2] - range_size, center[2] + range_size)
        
    except Exception as e:
        print(f"Error drawing single neuron morphology: {type(e).__name__}: {e}")
        # Draw a simple point to represent neuron position if error occurs
        ax.scatter(center_position[0], center_position[1], center_position[2],
                  c='red', s=100, alpha=0.8)
        ax.set_title(f'{cell_type.capitalize()} (Error in morphology)', fontsize=12)

def plot_synaptic_weight_distribution(connections):
    """
    Draw synaptic weight distribution histogram.
    """
    weights = [conn.weight for conn in connections]
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    ax.hist(weights, bins=30, color='#FFA07A', alpha=0.7, edgecolor='black', linewidth=1)
    ax.set_title('Synaptic Weight Distribution', **NATURE_STYLE['main_title'])
    ax.set_xlabel('Weight', **NATURE_STYLE['axis_label'])
    ax.set_ylabel('Count', **NATURE_STYLE['axis_label'])
    save_folder = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations")
    os.makedirs(save_folder, exist_ok=True)
    save_path = os.path.join(save_folder, f"synaptic_weight_distribution_{SIMULATION_STATE}")
    svg_path, png_path = save_figure_dual_format(save_path, dpi=300)
    plt.close()


def plot_layer_connectivity_matrix(connections, positions):
    """Draw connectivity matrix between different layers"""
    # Use unified boundaries to avoid old/new-standard mismatch
    layers = {
        'SO': CA1_LAYER_Z_RANGES['SO'],
        'SP': CA1_LAYER_Z_RANGES['SP'],
        'SR': CA1_LAYER_Z_RANGES['SR'],
        'SLM': CA1_LAYER_Z_RANGES['SLM'],
    }

    # Initialize connectivity matrix
    n_layers = len(layers)
    connectivity_matrix = np.zeros((n_layers, n_layers))

    # Count connections
    for conn in connections:
        try:
            # Extract index from neuron name, adapt to new naming format
            pre_parts = conn.pre.name().split('_')
            post_parts = conn.post.name().split('_')

            # Extract last part as index
            pre_id = int(pre_parts[-1])
            post_id = int(post_parts[-1])

            pre_z = positions[pre_id][2]
            post_z = positions[post_id][2]

            # Find corresponding layer
            pre_layer = next((i for i, (_, (min_z, max_z)) in enumerate(layers.items())
                             if min_z <= pre_z < max_z), None)
            post_layer = next((i for i, (_, (min_z, max_z)) in enumerate(layers.items())
                              if min_z <= post_z < max_z), None)
            
            # Skip if layer not found
            if pre_layer is None or post_layer is None:
                continue

            # Update connectivity matrix
            connectivity_matrix[pre_layer, post_layer] += abs(conn.weight)
        except Exception as e:
            print(f"Warning: Failed to process connection: {type(e).__name__}")
            continue

    # Normalize
    row_sums = connectivity_matrix.sum(axis=1, keepdims=True)
    connectivity_matrix = np.divide(connectivity_matrix, row_sums,
                                    where=row_sums != 0)

    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    im = ax.imshow(connectivity_matrix, cmap='viridis', aspect='equal')

    # Add labels
    layer_names = list(layers.keys())
    ax.set_xticks(np.arange(len(layer_names)))
    ax.set_yticks(np.arange(len(layer_names)))
    ax.set_xticklabels(layer_names)
    ax.set_yticklabels(layer_names)

    # Set title and labels
    ax.set_title('Layer Connectivity Matrix', **NATURE_STYLE['subtitle'])
    ax.set_xlabel('Post-synaptic Layer', **NATURE_STYLE['axis_label'])
    ax.set_ylabel('Pre-synaptic Layer', **NATURE_STYLE['axis_label'])

    # Add colorbar
    plt.colorbar(im)

    # Add values in each cell
    for i in range(len(layer_names)):
        for j in range(len(layer_names)):
            text = ax.text(j, i, f'{connectivity_matrix[i, j]:.2f}',
                           ha="center", va="center", color="w")

    plt.tight_layout()

    save_folder = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations")
    os.makedirs(save_folder, exist_ok=True)
    save_path = os.path.join(save_folder,
                             f'layer_connectivity_matrix_{SIMULATION_STATE}')
    svg_path, png_path = save_figure_dual_format(save_path, dpi=300)
    plt.close()

def plot_weight_distance_relationship(connections, positions):
    """
    Draw scatter plot of connection distance vs. weight.
    """
    distances = []
    weights = []
    for conn in connections:
        try:
            # Extract index from neuron name, adapt to new naming format
            pre_parts = conn.pre.name().split('_')
            post_parts = conn.post.name().split('_')

            # Extract last part as index
            pre_id = int(pre_parts[-1])
            post_id = int(post_parts[-1])

            dist = np.linalg.norm(positions[pre_id] - positions[post_id])
            distances.append(dist)
            weights.append(abs(conn.weight))
        except Exception as e:
            print(f"Warning: Failed to process connection: {type(e).__name__}")
            continue

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    ax.scatter(distances, weights, alpha=0.3, c=NATURE_COLORS["blue"])
    ax.set_title('Weight-Distance Relationship', **NATURE_STYLE['main_title'])
    ax.set_xlabel('Distance (μm)', **NATURE_STYLE['axis_label'])
    ax.set_ylabel('Absolute Weight', **NATURE_STYLE['axis_label'])
    
    # Fix X and Y axis range
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 0.05)  # Adjust y-axis range to 0-0.05
    
    # Create save path, ensure using correct CURRENT_RUN_DIR
    save_folder = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations")
    os.makedirs(save_folder, exist_ok=True)
    save_path = os.path.join(save_folder, f"weight_distance_relationship_{SIMULATION_STATE}")
    svg_path, png_path = save_figure_dual_format(save_path, dpi=300)
    plt.close()

###############################################################################
# 4. Visualization of spatial distribution and network layer statistics (split into separate figures)
###############################################################################
def plot_spatial_distribution(positions, tetrode_positions, cell_types):
    """Visualize 3D spatial distribution of cells and electrodes with morphology"""
    import scipy.io
    
    # Save spatial distribution data
    spatial_data = {
        'cell_positions': positions,
        'cell_types': cell_types,
        'tetrode_positions': tetrode_positions if tetrode_positions is not None else np.array([]),
        'layers': {
            'SLM': {'z_range': [175, 250], 'name': 'Stratum Lacunosum-Moleculare'},
            'SR': {'z_range': [-50, 175], 'name': 'Stratum Radiatum'},
            'SP': {'z_range': [-125, -50], 'name': 'Stratum Pyramidale'},
            'SO': {'z_range': [-250, -125], 'name': 'Stratum Oriens'}
        },
        'space_bounds': {
            'x': SPATIAL_BOUNDS['x_range'], 
            'y': SPATIAL_BOUNDS['y_range'], 
            'z': SPATIAL_BOUNDS['z_range']
        }
    }
    data_save_path = os.path.join(CURRENT_RUN_DIR, "data", f"spatial_distribution_data_{SIMULATION_STATE}.mat")
    scipy.io.savemat(data_save_path, spatial_data)
    print(f"Spatial distribution data saved to: {data_save_path}")

    # Increase figure size significantly to accommodate all labels and prevent truncation
    # Larger figure size ensures X and Y labels are fully visible
    fig = plt.figure(figsize=(16, 14), dpi=300)
    ax = fig.add_subplot(111, projection='3d')
    # Adjust subplot parameters to leave more space for labels (increased margins for X/Y labels)
    plt.subplots_adjust(left=0.15, bottom=0.15, right=0.85, top=0.90)
    
    # Update layer definitions for 500μm total height
    layers = [
        {'name': 'S.L-M', 'z_range': (175, 250), 'color': '#E0E2EF'},
        {'name': 'S.R', 'z_range': (-50, 175), 'color': '#A6CEE3'},
        {'name': 'S.P', 'z_range': (-125, -50), 'color': '#F9CED2'},
        {'name': 'S.O', 'z_range': (-250, -125), 'color': '#FFFFE6'}
    ]
    
    # Set coordinate range based on new spatial bounds
    x_min, x_max = SPATIAL_BOUNDS['x_range'][0], SPATIAL_BOUNDS['x_range'][1]
    y_min, y_max = SPATIAL_BOUNDS['y_range'][0], SPATIAL_BOUNDS['y_range'][1]
    z_min, z_max = SPATIAL_BOUNDS['z_range'][0], SPATIAL_BOUNDS['z_range'][1]
    
    # Calculate padding for background fill to match axis limits
    # Use smaller padding to avoid excessive range expansion
    padding_factor_xy = 0.05  # 5% padding for X and Y axes
    padding_factor_z = 0.05  # 5% padding for Z-axis (to get approximately -275 to 275 range)
    x_range = x_max - x_min
    y_range = y_max - y_min
    z_range = z_max - z_min
    x_min_padded = x_min - x_range * padding_factor_xy
    x_max_padded = x_max + x_range * padding_factor_xy
    y_min_padded = y_min - y_range * padding_factor_xy
    y_max_padded = y_max + y_range * padding_factor_xy
    z_min_padded = z_min - z_range * padding_factor_z
    z_max_padded = z_max + z_range * padding_factor_z
    
    # Fill layered background on ZX plane (Y=-50) first - placed at the end to avoid occlusion
    for layer in layers:
        z_min_layer, z_max_layer = layer['z_range']
        
        # Create layered background fill on ZX plane (single fill at Y-min position)
        # Use padded coordinates to match axis limits and prevent truncation
        x_coords = [x_min_padded, x_max_padded, x_max_padded, x_min_padded]
        z_coords = [z_min_layer, z_min_layer, z_max_layer, z_max_layer]
        y_coords = [y_min_padded, y_min_padded, y_min_padded, y_min_padded]  # Draw on Y-min plane
        
        verts = [list(zip(x_coords, y_coords, z_coords))]
        poly = Poly3DCollection(verts, alpha=0.3, zorder=0)  # Set lowest zorder
        poly.set_facecolor(layer['color'])
        poly.set_edgecolor('black')
        poly.set_linewidth(0.5)
        ax.add_collection3d(poly)
    
    # Load morphology data for visualization
    try:
        morphology_data, _ = load_morphology_files()
    except:
        morphology_data = {}
        print("Warning: Unable to load morphology data for spatial distribution")
    
    # Use unified cell type colors
    cell_colors = UNIFIED_CELL_COLORS
    markers = {
        'pyramidal': 'o',
        'interneuron': '^',
        'astrocyte': 's',
        'oligodendrocyte': 'D',
        'microglia': 'v'
    }
    
    # Debug: Print cell_types distribution
    print(f"DEBUG: Total cells: {len(cell_types)}")
    print(f"DEBUG: Cell types distribution: {dict(zip(*np.unique(cell_types, return_counts=True)))}")
    print(f"DEBUG: Available cell colors keys: {list(cell_colors.keys())}")
    
    # Select one cell of each type for morphology visualization (prefer cells near center)
    selected_cells = {}
    center_pos = np.array([(x_min + x_max) / 2, (y_min + y_max) / 2, (z_min + z_max) / 2])
    
    for ct in cell_colors.keys():
        indices = [i for i, cell_type in enumerate(cell_types) if cell_type == ct]
        if indices:
            # Calculate distances to center for all cells of this type
            ct_positions = positions[indices]
            distances = np.linalg.norm(ct_positions - center_pos, axis=1)
            closest_idx = np.argmin(distances)
            selected_cells[ct] = indices[closest_idx]
            print(f"DEBUG: Selected {ct} cell at index {selected_cells[ct]} (closest to center) for morphology visualization")
        else:
            print(f"DEBUG: No {ct} cells found in cell_types list")
    
    # Draw cells and electrodes, set higher zorder
    for ct in cell_colors.keys():
        mask = np.array(cell_types) == ct
        if np.any(mask):
            # Get positions for this cell type
            ct_positions = positions[mask]
            
            # Draw regular scatter points for all cells of this type
            ax.scatter(ct_positions[:, 0],
                       ct_positions[:, 1],
                       ct_positions[:, 2],
                       c=cell_colors[ct],
                       marker=markers[ct],
                       s=50,
                       label=f'{ct.capitalize()}',
                       alpha=0.8,
                       zorder=20)  # Higher zorder to ensure points appear above background and aren't clipped
            
            # Draw morphology for selected cell if available
            if ct in selected_cells and ct in morphology_data and morphology_data[ct]:
                selected_idx = selected_cells[ct]
                selected_pos = positions[selected_idx]
                # Use first morphology file for consistency
                swc_data = morphology_data[ct][0]
                
                print(f"DEBUG: Attempting to draw morphology for {ct} at index {selected_idx}, position {selected_pos}")
                print(f"DEBUG: Available morphology data keys: {list(morphology_data.keys())}")
                print(f"DEBUG: {ct} morphology data available: {len(morphology_data[ct])} files")
                
                # Use consistent scale for all cell types (original size)
                scale = 1.0  # No scaling - use original morphology size
                
                # Draw morphology with enhanced visibility
                plot_neuron_morphology_in_network(ax, swc_data, selected_pos, ct, scale=scale)
                
                # Highlight the selected cell with larger marker
                # Use moderate zorder so morphology appears on top
                highlight_zorder = 15  # Below morphology layers (18-20) but above regular scatter points
                ax.scatter(selected_pos[0], selected_pos[1], selected_pos[2],
                          c=cell_colors[ct], marker=markers[ct], s=200,  # Large size for visibility
                          alpha=1.0, edgecolors='black', linewidth=3, zorder=highlight_zorder)  # Thick border
                
                print(f"Added morphology visualization for {ct} at position {selected_pos}")
            else:
                if ct in selected_cells:
                    print(f"DEBUG: Failed to draw morphology for {ct} - morphology_data available: {ct in morphology_data}, data exists: {morphology_data.get(ct, None) is not None}")
                else:
                    print(f"DEBUG: No {ct} cells selected for morphology visualization")
    
    # Draw electrode positions
    if tetrode_positions is not None and len(tetrode_positions) > 0:
        ax.scatter(tetrode_positions[:, 0],
                   tetrode_positions[:, 1],
                   tetrode_positions[:, 2],
                   c='red', marker='*', s=200, label='Tetrodes',
                   alpha=1.0, edgecolors='black', linewidth=1, zorder=25)  # Highest zorder for electrodes
    
    # Set axis range with padding to prevent truncation at edges
    # Use the same padding_factor and padded coordinates calculated earlier
    ax.set_xlim(x_min_padded, x_max_padded)
    ax.set_ylim(y_min_padded, y_max_padded)
    ax.set_zlim(z_min_padded, z_max_padded)
    
    ax.set_box_aspect(PLOT_BOX_ASPECT)

    # Set axis labels with proper positioning to avoid cutoff
    # Labels should be further from axis than ticks to prevent truncation
    # Font size set to 7pt as requested
    # Increase labelpad significantly to ensure X and Y labels are visible
    ax.set_xlabel('X Position (μm)', fontsize=7, labelpad=60)  # Increased further to ensure visibility
    ax.set_ylabel('Y Position (μm)', fontsize=7, labelpad=60)  # Increased further to ensure visibility
    # Set Z-axis label - will rotate and mirror after view_init
    ax.set_zlabel('Z Position (μm)', fontsize=7, labelpad=50)  # Increased to ensure visibility
    ax.set_title('Cell Spatial Distribution with Morphology', fontsize=7, fontweight='bold', pad=15)
    
    # Adjust tick parameters
    # X and Y axes: minimal pad to keep ticks very close to axis
    # Z-axis: larger pad to push ticks away from axis
    # Font size set to 7pt as requested
    ax.tick_params(axis='x', labelsize=7, pad=0)  # Minimal pad to keep ticks very close to axis
    ax.tick_params(axis='y', labelsize=7, pad=0)  # Minimal pad to keep ticks very close to axis
    ax.tick_params(axis='z', labelsize=7, pad=30)  # Increased pad to push Z ticks further away
    
    # Reduce X-axis and Y-axis tick density to prevent overlap
    # Calculate appropriate interval to show fewer ticks
    x_range = x_max - x_min
    y_range = y_max - y_min
    
    # X-axis ticks - show -25, 0, 25 for symmetric ranges
    # With adjusted box_aspect, there should be enough space to avoid overlap
    if x_range <= 50:
        # For small ranges like [-25, 25], show boundaries and 0
        if x_min < 0 < x_max:
            x_ticks = np.array([x_min, 0, x_max])
        else:
            x_ticks = np.array([x_min, x_max])
    else:
        x_tick_interval = max(20, x_range / 3)  # Show ~3 ticks for larger ranges
        x_ticks = np.arange(np.round(x_min / x_tick_interval) * x_tick_interval, 
                           np.round(x_max / x_tick_interval) * x_tick_interval + x_tick_interval * 0.5, 
                           x_tick_interval)
        x_ticks = x_ticks[(x_ticks >= x_min) & (x_ticks <= x_max)]
        # Ensure 0 is included if in range
        if x_min < 0 < x_max and 0 not in x_ticks:
            x_ticks = np.sort(np.concatenate([x_ticks, [0]]))
    ax.set_xticks(x_ticks)
    
    # Y-axis ticks - show -25, 0, 25 for symmetric ranges
    # With adjusted box_aspect, there should be enough space to avoid overlap
    if y_range <= 50:
        # For small ranges like [-25, 25], show boundaries and 0
        if y_min < 0 < y_max:
            y_ticks = np.array([y_min, 0, y_max])
        else:
            y_ticks = np.array([y_min, y_max])
    else:
        y_tick_interval = max(20, y_range / 3)  # Show ~3 ticks for larger ranges
        y_ticks = np.arange(np.round(y_min / y_tick_interval) * y_tick_interval, 
                           np.round(y_max / y_tick_interval) * y_tick_interval + y_tick_interval * 0.5, 
                           y_tick_interval)
        y_ticks = y_ticks[(y_ticks >= y_min) & (y_ticks <= y_max)]
        # Ensure 0 is included
        if y_min < 0 < y_max and 0 not in y_ticks:
            y_ticks = np.sort(np.concatenate([y_ticks, [0]]))
    ax.set_yticks(y_ticks)
    
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=7)
    ax.view_init(elev=20, azim=45)
    
    # Force Z-axis label rotation to read from bottom to top and apply horizontal mirror
    # This must be done after view_init and before saving
    # In matplotlib 3D, the Z-axis label rotation is tricky
    # We need to use a workaround: manually set the rotation after drawing
    try:
        # Force a draw to create the label
        fig.canvas.draw_idle()
        # Get the z-axis label
        z_label = ax.zaxis.label
        # Try multiple methods to ensure rotation works
        # For bottom-to-top reading, we need rotation=0 (vertical, reading upward)
        z_label.set_rotation(0)
        # Set rotation mode to anchor for better control
        try:
            z_label.set_rotation_mode('anchor')
        except:
            pass
        # Force the rotation attribute directly
        z_label.rotation = 0
        
        # Apply horizontal mirror (flip) to the label - text should be flipped left-right
        # Method 1: Try to access the underlying Text3D object and apply negative x-scale
        mirror_applied = False
        try:
            # Access the internal _text3d object which is the actual 3D text renderer
            if hasattr(z_label, '_text3d'):
                text3d = z_label._text3d
                # Try to apply negative x-scale for horizontal mirroring
                # First try to access and modify the scale directly
                if hasattr(text3d, '_scale'):
                    scale = getattr(text3d, '_scale', [1, 1, 1])
                    if isinstance(scale, (list, tuple, np.ndarray)):
                        scale = list(scale) if not isinstance(scale, list) else scale
                        if len(scale) >= 1:
                            scale[0] = -abs(scale[0])  # Make x-scale negative for mirroring
                            text3d._scale = scale
                            mirror_applied = True
                            print("Debug: Applied mirror using _scale")
                # Alternative: try to use set_transform with negative x-scale
                if not mirror_applied and hasattr(text3d, 'set_transform'):
                    try:
                        # Get current transform and apply negative x-scale
                        from matplotlib.transforms import Affine2D
                        # Create a transform that scales x by -1 (mirror)
                        mirror_transform = Affine2D().scale(-1, 1)
                        # Try to combine with existing transform
                        current_transform = text3d.get_transform()
                        if current_transform is not None:
                            combined_transform = mirror_transform + current_transform
                            text3d.set_transform(combined_transform)
                        else:
                            text3d.set_transform(mirror_transform)
                        mirror_applied = True
                        print("Debug: Applied mirror using set_transform")
                    except Exception as e:
                        print(f"Debug: set_transform method failed: {e}")
        except Exception as e1:
            print(f"Debug: Method 1 failed: {e1}")
        
        # Method 2: If direct manipulation failed, try to manually recreate label with mirroring
        # Note: This is a workaround - matplotlib 3D doesn't easily support text mirroring
        if not mirror_applied:
            try:
                # Force a full redraw first
                fig.canvas.draw()
                # Try one more time with direct scale manipulation after draw
                if hasattr(z_label, '_text3d'):
                    text3d = z_label._text3d
                    # Try to directly set a negative scale attribute
                    try:
                        # Access the internal rendering attributes
                        if hasattr(text3d, '_scale'):
                            scale = list(text3d._scale) if hasattr(text3d._scale, '__iter__') else [text3d._scale]
                            if len(scale) > 0:
                                scale[0] = -abs(scale[0])
                                text3d._scale = tuple(scale) if isinstance(text3d._scale, tuple) else scale
                                mirror_applied = True
                                print("Debug: Applied mirror using _scale after draw")
                    except:
                        pass
            except Exception as e2:
                print(f"Debug: Method 2 failed: {e2}")
        
        # Method 3: Final fallback - print warning that mirroring may not be fully supported
        if not mirror_applied:
            print("Warning: Could not apply horizontal mirror to Z-axis label. Matplotlib 3D text mirroring has limited support.")
            print("The label may appear normal. Consider using image post-processing for true mirroring if needed.")
        
        # Additional attempt: use the _text3d object if available for rotation
        if hasattr(z_label, '_text3d'):
            z_label._text3d.set_rotation(0)
    except Exception as e:
        print(f"Warning: Could not rotate/mirror Z-axis label: {e}")
        # Fallback: try to access the text object directly
        try:
            ax.zaxis.label.rotation = 0
        except:
            pass
    
    # Adjust layout to ensure labels are visible with more padding
    # Use larger margins to prevent X/Y label truncation
    plt.subplots_adjust(left=0.15, bottom=0.15, right=0.85, top=0.85)
    plt.tight_layout(pad=5.0)
    
    # Save figure first
    save_path = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations", f'spatial_distribution_{SIMULATION_STATE}')
    print(f"DEBUG: Saving spatial distribution to: {save_path}")
    svg_path, png_path = save_figure_dual_format(save_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f"DEBUG: Spatial distribution saved successfully: {svg_path}, {png_path}")
    
    # Apply horizontal mirroring to Z-axis label using image post-processing
    # This is necessary because matplotlib 3D doesn't easily support text mirroring
    # Only attempt if PNG was successfully saved
    if png_path and os.path.exists(png_path):
        try:
            from PIL import Image
            
            # Load the PNG image
            img = Image.open(png_path)
            img_array = np.array(img)
            
            # Handle both RGB and RGBA images
            if len(img_array.shape) == 3:
                height, width = img_array.shape[:2]
            else:
                print(f"Warning: Unexpected image shape: {img_array.shape}")
                raise ValueError(f"Image has unexpected shape: {img_array.shape}")
            
            # Define the region where Z-axis label appears (left side, vertical text)
            # Adjust these values based on the figure layout
            label_left = int(width * 0.05)  # Left 5% of image
            label_right = int(width * 0.15)  # Extend to 15% to capture label
            label_top = int(height * 0.3)   # Start from 30% down
            label_bottom = int(height * 0.7)  # End at 70% down
            
            # Ensure indices are valid
            if label_right > width:
                label_right = width
            if label_bottom > height:
                label_bottom = height
            if label_left < 0:
                label_left = 0
            if label_top < 0:
                label_top = 0
            
            # Extract the label region
            label_region = img_array[label_top:label_bottom, label_left:label_right]
            
            # Horizontally mirror (flip left-right) the label region
            mirrored_region = np.fliplr(label_region)
            
            # Paste the mirrored region back
            img_array[label_top:label_bottom, label_left:label_right] = mirrored_region
            
            # Save the modified image
            mirrored_img = Image.fromarray(img_array)
            mirrored_img.save(png_path, dpi=(300, 300), quality=95)
            print(f"DEBUG: Applied horizontal mirroring to Z-axis label in PNG")
            
        except ImportError as e:
            print(f"Warning: PIL/Pillow not available for image post-processing: {e}")
            print("The Z-axis label may appear normal. Install Pillow with: pip install Pillow")
        except Exception as e:
            print(f"Warning: Could not apply image post-processing for Z-axis label mirroring: {e}")
            import traceback
            traceback.print_exc()
            print("The Z-axis label may appear normal. This is a limitation of matplotlib 3D text rendering.")
    else:
        print(f"Warning: PNG file not found at {png_path}, skipping image post-processing")
    
    plt.close()

def plot_z_distribution(neuron_positions):
    """Visualize neuron distribution on z-axis histogram"""
    import scipy.io
    
    z_positions = neuron_positions[:, 2]
    
    # Use unified CA1 boundaries (must match create_ca1_positions / determine_ca1_layer)
    so_min, so_max = CA1_LAYER_Z_RANGES['SO']
    sp_min, sp_max = CA1_LAYER_Z_RANGES['SP']
    sr_min, sr_max = CA1_LAYER_Z_RANGES['SR']
    slm_min, slm_max = CA1_LAYER_Z_RANGES['SLM']

    # Save Z distribution data
    z_distribution_data = {
        'z_positions': z_positions,
        'z_min': float(np.min(z_positions)),
        'z_max': float(np.max(z_positions)),
        'z_mean': float(np.mean(z_positions)),
        'z_std': float(np.std(z_positions)),
        'layer_boundaries': [so_min, so_max, sp_max, sr_max, slm_max],
        'layer_names': ['SO', 'SP', 'SR', 'SLM']
    }
    data_save_path = os.path.join(CURRENT_RUN_DIR, "data", f"z_distribution_data_{SIMULATION_STATE}.mat")
    scipy.io.savemat(data_save_path, z_distribution_data)
    print(f"Z distribution data saved to: {data_save_path}")

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    ax.hist(z_positions, bins=20, color='#8DA0CB', alpha=0.7, edgecolor='black')
    ax.set_xlabel('Z Position (μm)', **NATURE_STYLE['axis_label'])
    ax.set_ylabel('Count', **NATURE_STYLE['axis_label'])
    ax.set_title('Z-axis Distribution of Neurons', **NATURE_STYLE['main_title'])
    
    # Add layer boundary lines
    layer_boundaries = [so_min, so_max, sp_max, sr_max, slm_max]
    for boundary in layer_boundaries[1:-1]:
        ax.axvline(x=boundary, color='red', linestyle='--', alpha=0.7)
    
    save_path = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations", f'z_distribution_{SIMULATION_STATE}')
    svg_path, png_path = save_figure_dual_format(save_path, dpi=300)
    plt.close()

def plot_cell_type_distribution_by_layer(neuron_positions, cell_types):
    """Visualize cell type distribution in different layers"""
    import scipy.io
    
    # Use unified CA1 boundaries (must match create_ca1_positions / determine_ca1_layer)
    layers = {
        'S.O': CA1_LAYER_Z_RANGES['SO'],
        'S.P': CA1_LAYER_Z_RANGES['SP'],
        'S.R': CA1_LAYER_Z_RANGES['SR'],
        'S.L-M': CA1_LAYER_Z_RANGES['SLM']
    }
    
    # Count cell type distribution in each layer
    layer_cell_counts = {}
    layer_detailed_data = {}
    
    layer_items = list(layers.items())
    for idx, (layer_name, (z_min, z_max)) in enumerate(layer_items):
        # Right-closed on last layer to include upper bound
        if idx == len(layer_items) - 1:
            layer_mask = (neuron_positions[:, 2] >= z_min) & (neuron_positions[:, 2] <= z_max)
        else:
            layer_mask = (neuron_positions[:, 2] >= z_min) & (neuron_positions[:, 2] < z_max)
        layer_cells = np.array(cell_types)[layer_mask]
        layer_positions = neuron_positions[layer_mask]
        
        # Count number of each cell type
        unique_types, counts = np.unique(layer_cells, return_counts=True)
        layer_cell_counts[layer_name] = dict(zip(unique_types, counts))
        
        # Save detailed data
        layer_detailed_data[layer_name] = {
            'cell_types': layer_cells,
            'positions': layer_positions,
            'z_range': [z_min, z_max],
            'cell_count': len(layer_cells)
        }
    
    # Save cell type by layer data
    cell_layer_data = {
        'layer_cell_counts': layer_cell_counts,
        'layer_detailed_data': layer_detailed_data,
        'layer_definitions': layers,
        'total_cells_per_layer': {name: len(data['cell_types']) for name, data in layer_detailed_data.items()}
    }
    data_save_path = os.path.join(CURRENT_RUN_DIR, "data", f"cell_type_layer_data_{SIMULATION_STATE}.mat")
    scipy.io.savemat(data_save_path, cell_layer_data)
    print(f"Cell type by layer data saved to: {data_save_path}")

    # Create stacked bar chart with percentages
    cell_type_names = ['pyramidal', 'interneuron', 'astrocyte', 'oligodendrocyte', 'microglia']
    layer_names = list(layers.keys())
    
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    
    # Calculate percentages for each layer
    bottom = np.zeros(len(layer_names))
    
    for cell_type in cell_type_names:
        percentages = []
        for layer in layer_names:
            count = layer_cell_counts.get(layer, {}).get(cell_type, 0)
            total = sum(layer_cell_counts.get(layer, {}).values())
            percentage = (count / total * 100) if total > 0 else 0
            percentages.append(percentage)
        
        # Use unified cell type colors
        color = UNIFIED_CELL_COLORS.get(cell_type, '#888888')
        ax.bar(layer_names, percentages, bottom=bottom, label=cell_type.capitalize(), 
               color=color, alpha=0.8)
        bottom += percentages
    
    ax.set_xlabel('CA1 Layers', **NATURE_STYLE['axis_label'])
    ax.set_ylabel('Percentage (%)', **NATURE_STYLE['axis_label'])
    ax.set_title('Cell Type Distribution by Layer (Percentage)', **NATURE_STYLE['main_title'])
    ax.set_ylim(0, 100)  # Set y-axis range to 0-100%
    ax.legend()
    
    save_path = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations", f'cell_type_distribution_by_layer_{SIMULATION_STATE}')
    svg_path, png_path = save_figure_dual_format(save_path, dpi=300)
    plt.close()

def plot_cell_density_heatmap(neuron_positions):
    """Visualize cell density heatmap (on XY plane)"""
    import scipy.io
    from scipy.stats import gaussian_kde
    
    # Create grid
    x_min, x_max = SPATIAL_BOUNDS['x_range'][0], SPATIAL_BOUNDS['x_range'][1]
    y_min, y_max = SPATIAL_BOUNDS['y_range'][0], SPATIAL_BOUNDS['y_range'][1]
    xx, yy = np.mgrid[x_min:x_max:50j, y_min:y_max:50j]
    
    # Calculate density
    positions = np.vstack([xx.ravel(), yy.ravel()])
    values = np.vstack([neuron_positions[:, 0], neuron_positions[:, 1]])
    kernel = gaussian_kde(values)
    density = np.reshape(kernel(positions).T, xx.shape)
    
    # Save density heatmap data
    density_data = {
        'density_matrix': density,
        'x_grid': xx,
        'y_grid': yy,
        'x_range': [x_min, x_max],
        'y_range': [y_min, y_max],
        'cell_positions_xy': neuron_positions[:, :2],
        'total_cells': len(neuron_positions)
    }
    data_save_path = os.path.join(CURRENT_RUN_DIR, "data", f"cell_density_data_{SIMULATION_STATE}.mat")
    scipy.io.savemat(data_save_path, density_data)
    print(f"Cell density data saved to: {data_save_path}")

    fig, ax = plt.subplots(figsize=(8, 8), dpi=300)
    
    # Draw density heatmap
    im = ax.imshow(np.rot90(density), cmap='viridis', extent=[x_min, x_max, y_min, y_max], aspect='equal')
    
    # Add cell position points
    ax.scatter(neuron_positions[:, 0], neuron_positions[:, 1], c='white', s=10, alpha=0.6)
    
    ax.set_xlabel('X Position (μm)', **NATURE_STYLE['axis_label'])
    ax.set_ylabel('Y Position (μm)', **NATURE_STYLE['axis_label'])
    ax.set_title('Cell Density Heatmap (XY Plane)', **NATURE_STYLE['main_title'])
    
    # Add colorbar with correct height alignment
    cbar = plt.colorbar(im, ax=ax, label='Density', shrink=0.8)
    
    save_path = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations", f'cell_density_heatmap_{SIMULATION_STATE}')
    svg_path, png_path = save_figure_dual_format(save_path, dpi=300)
    plt.close()

def plot_cell_diameter_distribution(neurons, cell_types):
    """
    Draw KDE plot of cell diameter distribution.
    """
    import scipy.io
    
    # Collect diameter data
    diameter_data = {}
    cell_types_list = ['pyramidal', 'interneuron', 'astrocyte', 'oligodendrocyte', 'microglia']
    
    for ct in cell_types_list:
        diameters = [neuron.diam for neuron, c in zip(neurons, cell_types) if c == ct]
        if diameters:
            diameter_data[ct] = {
                'diameters': np.array(diameters),
                'mean': float(np.mean(diameters)),
                'std': float(np.std(diameters)),
                'min': float(np.min(diameters)),
                'max': float(np.max(diameters)),
                'count': len(diameters)
            }
        else:
            diameter_data[ct] = {
                'diameters': np.array([]),
                'mean': 0, 'std': 0, 'min': 0, 'max': 0, 'count': 0
            }
    
    # Save cell diameter data
    diameter_save_data = {
        'cell_diameter_data': diameter_data,
        'cell_types': cell_types_list,
        'simulation_state': SIMULATION_STATE,
        'total_cells': len(neurons)
    }
    data_save_path = os.path.join(CURRENT_RUN_DIR, 'data', f"cell_diameter_data_{SIMULATION_STATE}.mat")
    os.makedirs(os.path.dirname(data_save_path), exist_ok=True)
    scipy.io.savemat(data_save_path, diameter_save_data)
    print(f"Cell diameter data saved to: {data_save_path}")

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    
    for ct in cell_types_list:
        diameters = diameter_data[ct]['diameters']
        if len(diameters) > 1:  # Need at least 2 data points to perform KDE
            # Check if data has variance
            if np.std(diameters) > 0:
                # Use unified cell type colors
                color = UNIFIED_CELL_COLORS.get(ct, '#888888')
                sns.kdeplot(data=diameters, label=ct.capitalize(),
                            color=color, alpha=0.7, fill=True, ax=ax)
            else:
                # If variance is 0, use bar chart instead of KDE
                color = UNIFIED_CELL_COLORS.get(ct, '#888888')
                ax.axvline(x=diameters[0], color=color, linewidth=3, alpha=0.7, 
                          label=f'{ct.capitalize()} (fixed: {diameters[0]:.1f}μm)')
        elif len(diameters) == 1:
            # If there is only one data point, use vertical line to represent it
            color = UNIFIED_CELL_COLORS.get(ct, '#888888')
            ax.axvline(x=diameters[0], color=color, linewidth=3, alpha=0.7, 
                      label=f'{ct.capitalize()} (single: {diameters[0]:.1f}μm)')
    
    ax.set_title('Cell Diameter Distribution', **NATURE_STYLE['main_title'])
    ax.set_xlabel('Diameter (μm)', **NATURE_STYLE['axis_label'])
    ax.set_ylabel('Density', **NATURE_STYLE['axis_label'])
    ax.legend(fontsize=12, frameon=True)
    ax.grid(True, alpha=0.3)
    
    save_path = os.path.join(CURRENT_RUN_DIR, 'figures', 'visualizations', f"cell_diameter_distribution_{SIMULATION_STATE}")
    svg_path, png_path = save_figure_dual_format(save_path, dpi=300)
    plt.close()

# ====================== Stimulation Parameters ======================
STIM_PARAMETERS = {
    'normal': {
        'pyramidal': {
            'delay': (15.0, 25.0),
            'duration': (0.3, 0.3),
            'amplitude': (6.0, 6.0),
            'poisson_freq': (4.0, 5.0),
            'poisson_enabled': True
        },
        'interneuron': {
            'delay': (15.0, 20.0),
            'duration': (0.3, 0.3),
            'amplitude': (3.0, 3.0),
            'poisson_freq': (12.5, 15.0),
            'poisson_enabled': True
        },
        'astrocyte': {
            'delay': (25.0, 35.0),
            'duration': (0.5, 0.8),
            'amplitude': (0.0015, 0.003),  # Reduce astrocyte stimulation strength
            'poisson_freq': (3.0, 8.0),  # Astrocyte lower frequency
            'poisson_enabled': False  # Default not to use Poisson stimulation for astrocytes
        },
        'oligodendrocyte': {
            'delay': (35.0, 45.0),
            'duration': (0.5, 0.8),
            'amplitude': (0.0015, 0.003),  # Reduce oligodendrocyte stimulation strength
            'poisson_freq': (2.0, 6.0),  # Oligodendrocyte lower frequency
            'poisson_enabled': False  # Default not to use Poisson stimulation for oligodendrocytes
        },
        'microglia': {
            'delay': (40.0, 50.0),
            'duration': (0.5, 0.8),
            'amplitude': (0.0015, 0.003),
            'poisson_freq': (2.0, 6.0),
            'poisson_enabled': False,
        },
    },
    'csds': {
        'pyramidal': {
            'delay': (15.0, 25.0),
            'duration': (0.3, 0.3),
            'amplitude': (6.0, 6.0),
            'poisson_freq': (4.0, 5.0),
            'poisson_enabled': True
        },
        'interneuron': {
            'delay': (15.0, 20.0),
            'duration': (0.3, 0.3),
            'amplitude': (3.0, 3.0),
            'poisson_freq': (12.5, 15.0),
            'poisson_enabled': True
        },
        'astrocyte': {
            'delay': (25.0, 35.0),
            'duration': (0.5, 0.8),
            'amplitude': (0.0015, 0.003),  # Reduce astrocyte stimulation strength
            'poisson_freq': (3.0, 8.0),  # Astrocyte lower frequency
            'poisson_enabled': False  # Default not to use Poisson stimulation for astrocytes
        },
        'oligodendrocyte': {
            'delay': (35.0, 45.0),
            'duration': (0.5, 0.8),
            'amplitude': (0.0015, 0.003),  # Reduce oligodendrocyte stimulation strength
            'poisson_freq': (2.0, 6.0),  # Oligodendrocyte lower frequency
            'poisson_enabled': False  # Default not to use Poisson stimulation for oligodendrocytes
        },
        'microglia': {
            'delay': (40.0, 50.0),
            'duration': (0.5, 0.8),
            'amplitude': (0.0015, 0.003),
            'poisson_freq': (2.0, 6.0),
            'poisson_enabled': False,
        },
    }
}

# ====================== Poisson Stimulation Coverage Control ======================
POISSON_STIM_TARGET_FRACTION = 0.25
POISSON_STIM_MIN_NEURONS = 30
POISSON_USE_FIXED_SCHEDULE = False
POISSON_FIXED_SEED = 424242
POISSON_FIXED_FREQ_PYR_HZ = 9.0
POISSON_FIXED_FREQ_INT_HZ = 27.5
def _load_compute_num_stim_neurons_shared():
    import importlib.util
    here = _ROOT_S6
    for sub in ("Section_5_test", "Section_5"):
        proto_path = os.path.normpath(os.path.join(here, "..", sub, "poisson_stim_protocol.py"))
        if not os.path.isfile(proto_path):
            continue
        try:
            spec = importlib.util.spec_from_file_location(
                "poisson_stim_protocol_s6", proto_path)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            fn = getattr(mod, "compute_num_stim_neurons", None)
            if callable(fn):
                return fn
        except Exception as exc:
            print(f"[Poisson] 跳过 {proto_path}: {type(exc).__name__}: {exc}")
    return None


_compute_num_stim_neurons_shared = _load_compute_num_stim_neurons_shared()


def _poisson_num_stim_neurons(n_eligible: int) -> int:
    if _compute_num_stim_neurons_shared is not None:
        return _compute_num_stim_neurons_shared(n_eligible)
    if n_eligible <= 0:
        return 0
    by_fraction = int(round(POISSON_STIM_TARGET_FRACTION * n_eligible))
    n_stim = max(1, by_fraction) if POISSON_STIM_TARGET_FRACTION > 0 else 0
    if n_eligible > POISSON_STIM_MIN_NEURONS:
        n_stim = max(n_stim, POISSON_STIM_MIN_NEURONS)
    return min(n_eligible, n_stim)


# ====================== Stimulation Manager Class ======================
class PoissonStimulusManager:
    """Manages Poisson process stimulation"""
    def __init__(self, neurons, simulation_params, cell_types=None):
        """Initialize stimulus manager
        
        Args:
            neurons: List of neurons
            simulation_params: Simulation parameter dictionary
            cell_types: Cell type list, one type for each neuron
        """
        self.neurons = neurons
        self.params = simulation_params
        self.state = SIMULATION_STATE
        self.cell_types = cell_types  # Save provided cell type list
        self.stims = []  # For storing all stimulus objects
        self.recordings = {}  # For storing response data

        # Use parameters from STIM_PARAMETERS for current state
        self.stim_parameters = STIM_PARAMETERS[self.state]
        
        # Validate cell_types
        if self.cell_types is None:
            print("Warning: No cell types provided, assuming all neurons are pyramidal")
            self.cell_types = ['pyramidal'] * len(self.neurons)
        elif len(self.cell_types) != len(self.neurons):
            print(f"Warning: cell_types length ({len(self.cell_types)}) does not match neurons length ({len(self.neurons)})")
            # If cell_types length is less than neurons length, use "pyramidal" to fill
            if len(self.cell_types) < len(self.neurons):
                self.cell_types.extend(['pyramidal'] * (len(self.neurons) - len(self.cell_types)))
            else:
                self.cell_types = self.cell_types[:len(self.neurons)]

        print(f"PoissonStimulusManager initialized with state: {self.state}")
        print(f"Available cell types for stimulation: {list(self.stim_parameters.keys())}")

    def _poisson_rng(self):
        return getattr(self, "_rng_poisson", random)

    def generate_stim_times(self, cell_type):
        """Generate stimulation times for specific cell types"""
        rng = self._poisson_rng()
        # Get Poisson frequency of cell type
        if cell_type not in self.stim_parameters:
            print(f"Warning: Cell type '{cell_type}' not in stim_parameters, using 'pyramidal' as default")
            cell_type = 'pyramidal'  # Default cell type
            
        params = self.stim_parameters[cell_type]
        
        # Check if Poisson stimulation is enabled
        if not params.get('poisson_enabled', True):
            # Return single stimulation time
            delay = rng.uniform(params['delay'][0], params['delay'][1])
            return np.array([delay])
        
        if POISSON_USE_FIXED_SCHEDULE:
            if cell_type == 'interneuron':
                freq = float(POISSON_FIXED_FREQ_INT_HZ)
            else:
                freq = float(POISSON_FIXED_FREQ_PYR_HZ)
        else:
            freq = rng.uniform(params['poisson_freq'][0], params['poisson_freq'][1])
        rate_ms = freq / 1000.0  # Convert to event rate per millisecond
        
        # Generate stimulation times
        stim_times = []
        t = 0
        
        # Get total time
        total_time = self.params['total_time']
        
        while t < total_time:
            # Generate exponential distribution of time intervals
            interval = rng.expovariate(rate_ms)
            t += interval
            if t < total_time:
                stim_times.append(t)
        
        print(f"Generated {len(stim_times)} stimuli at {freq:.1f}Hz for {cell_type}")
        
        return np.array(stim_times)

    def setup_stimuli(self):
        if ISOLATE_DISABLE_POISSON_STIM:
            print("[ISOLATE_DISABLE_POISSON_STIM] 跳过 Poisson/IClamp 外源刺激")
            return 0
        if POISSON_USE_FIXED_SCHEDULE:
            import random as _random_mod

            self._rng_poisson = _random_mod.Random(int(POISSON_FIXED_SEED))
            print(
                f"[PoissonStim] 固定序列: seed={POISSON_FIXED_SEED}, "
                f"pyr={POISSON_FIXED_FREQ_PYR_HZ} Hz, int={POISSON_FIXED_FREQ_INT_HZ} Hz"
            )
        else:
            self._rng_poisson = random
        stim_cell_types = ('pyramidal', 'interneuron')
        eligible = [
            i for i in range(len(self.neurons))
            if self.neurons[i] is not None and self.cell_types[i] in stim_cell_types
        ]
        self._poisson_rng().shuffle(eligible)
        num_stim_neurons = _poisson_num_stim_neurons(len(eligible))
        stim_indices = eligible[:num_stim_neurons]
        if len(eligible) > 0:
            coverage = 100.0 * num_stim_neurons / len(eligible)
            print(
                f"[PoissonStim] eligible={len(eligible)}, selected={num_stim_neurons}, "
                f"coverage={coverage:.1f}% (shared protocol Section_5_test/poisson_stim_protocol.py)"
            )

        total_stims = 0
        if not stim_indices:
            print("PoissonStimulusManager: 无锥体/中间神经元可施加外源刺激，跳过 IClamp 配置")
            return 0

        for i in stim_indices:
            neuron = self.neurons[i]
            
            # Skip neurons of None type
            if neuron is None:
                continue

            # Use the cell type passed in
            cell_type = self.cell_types[i]

            # Generate stimulation times
            stim_times = self.generate_stim_times(cell_type)
            if not stim_times.size:
                continue
                
            # Create IClamp for each time point
            neuron_stims = []
            try:
                # Get stimulation parameters for this type of neuron
                params = self.stim_parameters.get(cell_type, self.stim_parameters['pyramidal'])
                
                # Randomly select stimulation parameters
                amplitude = self._poisson_rng().uniform(
                    params['amplitude'][0], params['amplitude'][1]
                )
                duration = self._poisson_rng().uniform(
                    params['duration'][0], params['duration'][1]
                )
                
                for stim_time in stim_times:
                    # Create IClamp and apply to neuron
                    stim = h.IClamp(neuron(0.5))
                    stim.delay = stim_time
                    stim.dur = duration
                    stim.amp = amplitude * POISSON_AMP_SCALE
                    neuron_stims.append(stim)
                
                # Save stimulus objects and recordings
                self.stims.extend(neuron_stims)
                
                # Set recording
                v_vec = h.Vector()
                t_vec = h.Vector()
                _rev_rec(v_vec, neuron(0.5)._ref_v)
                _rev_rec(t_vec, h._ref_t)
                
                self.recordings[i] = {
                    'voltage': v_vec,
                    'time': t_vec,
                    'cell_type': cell_type,
                    'stim_times': stim_times,
                    'amplitude': amplitude,
                    'duration': duration
                }
                
                total_stims += len(neuron_stims)
                if len(neuron_stims) > 0:
                    print(f"Added {len(neuron_stims)} stimuli to neuron {i} ({cell_type}) at {amplitude:.4f}nA for {duration:.2f}ms each")
            
            except Exception as e:
                print(f"Error setting up stimuli for neuron {i}: {type(e).__name__}")
        
        print(f"Total stimulation events planned: {total_stims}")
        return total_stims

def plot_single_neuron_trace(neuron, myelin_manager, dt=None, cell_type=None, neuron_index=None):
    """Plot membrane potential trace of a single neuron"""
    import scipy.io

    # Revision: the callers never passed dt, so the default of 0.05 ms was used for a 0.025-ms
    # simulation: time axis and 'duration_ms' of the stored traces were twice too long and
    # 'sampling_rate' said 20 kHz for 40-kHz data.  The simulation step is used now.
    _rev_dt_default = dt is None
    if dt is None:
        dt = float(SIMULATION_PARAMS['dt'])

    try:
        # Get membrane potential trace
        if id(neuron) in NEURON_VTRACES:
            if hasattr(NEURON_VTRACES[id(neuron)]['vec'], 'to_python'):
                v_trace = np.array(NEURON_VTRACES[id(neuron)]['vec'].to_python())
            else:
                v_trace = np.array(NEURON_VTRACES[id(neuron)]['vec'])
            v_trace = add_minimal_noise(v_trace)

            # Create time vector
            t = np.arange(len(v_trace)) * dt
            
            # Save single neuron record data
            neuron_data = {
                'time_vector': t,
                'voltage_trace': v_trace,
                'neuron_index': neuron_index if neuron_index is not None else -1,
                'cell_type': cell_type if cell_type else 'unknown',
                'dt': dt,
                'duration_ms': float(t[-1]) if len(t) > 0 else 0,
                'sampling_rate': (1000.0 / float(dt)) if _rev_dt_default else 20000.0,
                'synthetic_noise_added': bool(ENABLE_SIGNAL_NOISE),
                'voltage_stats': {
                    'mean': float(np.mean(v_trace)),
                    'std': float(np.std(v_trace)),
                    'min': float(np.min(v_trace)),
                    'max': float(np.max(v_trace)),
                    'resting_potential': float(np.median(v_trace[v_trace < -50])) if len(v_trace[v_trace < -50]) > 0 else SIMULATION_PARAMS['v_init']
                },
                'neuron_properties': {
                    'diameter': float(neuron.diam) if hasattr(neuron, 'diam') else 0,
                    'length': float(neuron.L) if hasattr(neuron, 'L') else 0,
                    'name': neuron.name() if hasattr(neuron, 'name') else 'unknown'
                },
                'simulation_state': SIMULATION_STATE
            }
            
            neuron_name = neuron.name() if hasattr(neuron, 'name') else f'neuron_{neuron_index}'
            data_save_path = os.path.join(CURRENT_RUN_DIR, 'data', f"single_neuron_trace_{neuron_name}_{SIMULATION_STATE}.mat")
            scipy.io.savemat(data_save_path, neuron_data)
            print(f"Single neuron trace data saved to: {data_save_path}")
            
            # Create figure
            fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
            
            ax.plot(t, v_trace, color='black', linewidth=1)
            
            title = f'Membrane Potential - {neuron.name()}' if hasattr(neuron, 'name') else f'Neuron {neuron_index}'
            if cell_type:
                title += f' ({cell_type.capitalize()})'
                
            ax.set_title(title, **NATURE_STYLE['main_title'])
            ax.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
            ax.set_ylabel('Membrane Potential (mV)', **NATURE_STYLE['axis_label'])
            ax.grid(True, alpha=0.3)
            
            # Add phase markers
            if myelin_manager:
                add_phase_markers(ax, myelin_manager)
            
            # Set y-axis range
            ax.set_ylim(-90, 60)
            
            # Save as PNG format (membrane traces isolated from other visualizations)
            membrane_trace_dir = os.path.join(CURRENT_RUN_DIR, 'figures', 'visualizations', 'membrane_trace')
            os.makedirs(membrane_trace_dir, exist_ok=True)
            filename_png = f"single_neuron_trace_{neuron_name}_{SIMULATION_STATE}.png"
            plt.savefig(os.path.join(membrane_trace_dir, filename_png),
                       format='png', bbox_inches='tight', dpi=300)
            
            plt.close()
            
        else:
            print(f"No voltage trace found for neuron {neuron_index}")
            
    except Exception as e:
        print(f"Error plotting neuron trace {neuron_index}: {type(e).__name__}")
        traceback.print_exc()

# ====================== Extracellular LFP Simulation ======================
USE_LFPYKIT_GEOMETRY = os.environ.get("SECTION6_USE_LFPYKIT_GEOMETRY", "1") != "0"


def _rev_rec(vec, ref):
    """Vector.record(ref) at every step as copied; with NIMG_REV_DT (integration step smaller than the output
    interval) at the output interval SIMULATION_PARAMS['dt'] = 0.025 ms, so that stored traces keep their
    sampling whatever the integration step."""
    _d = _rev_flags.output_record_dt(float(SIMULATION_PARAMS['dt']))
    if _d is None:
        vec.record(ref)
    else:
        vec.record(ref, _d)


def _rev_integration_dt():
    """Integration step of the run (ms): NIMG_REV_DT, else SIMULATION_PARAMS['dt'] as copied."""
    return _rev_flags.integration_dt(float(SIMULATION_PARAMS['dt']))


def _rev_set_integrator():
    """NIMG_REV_SECONDORDER (Crank-Nicolson); unset = NEURON default.  Call before h.finitialize."""
    try:
        if _rev_flags.secondorder() is not None:
            h.secondorder = int(_rev_flags.secondorder())
        print(f"[REV] integrator: h.dt = {float(h.dt)} ms, h.secondorder = {int(h.secondorder)}, "
              f"cvode active = {bool(h.CVode().active())}, output interval {float(SIMULATION_PARAMS['dt'])} ms")
    except Exception as _e:
        print(f"[REV] could not set the integrator: {type(_e).__name__}: {_e}")


def _rev_setup_online_lfp(neurons, positions, cell_types):
    """Revision (NIMG_REV_ONLINE_LFP=1): recorder for the line-source potential of every segment.

    Must be called when the model is complete and before h.finitialize.  Segments of every
    cell (soma, dendrites, initial segment, node/internode chain; glia unless
    NIMG_REV_LFP_INCLUDE_GLIA=0) enter with their 3-D coordinates (same rule as Section_5)."""
    rec = _rev_lfp.OnlineLFP(np.asarray(TETRODE_POSITIONS, dtype=float), sigma=0.3,
                             layer_fn=determine_ca1_layer, layer_names=('SO', 'SP', 'SR', 'SLM'))
    for i, soma in enumerate(neurons):
        ct = cell_types[i]
        if ct not in ('pyramidal', 'interneuron') and not _rev_flags.lfp_include_glia():
            continue
        r = _rev_registry.get(soma)
        secs = r.all_sections() if r is not None else list(SECTION6_CELL_SECTIONS.get(id(soma), [soma]))
        rec.add_cell(f'cell_{i}', secs, cell_type=ct, fallback_xyz=positions[i])
    n_steps = int(round(float(SIMULATION_PARAMS['total_time']) / float(SIMULATION_PARAMS['dt'])))
    _every = max(1, int(round(float(SIMULATION_PARAMS['dt']) / _rev_integration_dt())))
    rec.setup(n_steps, float(SIMULATION_PARAMS['dt']), every=_every)
    _REV_STATE['lfp'] = rec
    print(f"[REV] online LFP recorder: {rec.diagnostics}")
    return rec


def _rev_online_lfp_result(positions, electrode_positions):
    """Potential accumulated during the run, in the format of the baseline function."""
    rec = _REV_STATE.get('lfp')
    rec.finish()
    t, lfp_total, by_layer = rec.result()
    lfp_total = np.array(lfp_total, dtype=float)
    try:
        savemat(os.path.join(CURRENT_RUN_DIR, "data", 'lfp_data_' + str(SIMULATION_STATE) + '.mat'), {
            'lfp': lfp_total,
            'lfp_by_layer': np.array(by_layer, dtype=float),
            'lfp_by_layer_names': np.array(['SO', 'SP', 'SR', 'SLM'], dtype=object),
            'time': t,
            'dt': float(SIMULATION_PARAMS['dt']),
            'electrode_positions': electrode_positions,
            'neuron_positions': positions,
            'lfp_source': 'i_membrane_ of every segment, line source (revcore.online_lfp)',
            'lfp_unit': 'uV',
        })
    except Exception as _e:
        print(f"[REV] could not save lfp_data mat: {type(_e).__name__}: {_e}")
    print(f"[REV] online LFP: {lfp_total.shape[1]} samples, diagnostics {rec.diagnostics}")
    return t, lfp_total


def simulate_extracellular_LFP(neurons, positions, electrode_positions, dt=0.05):
    """Calculate LFP signals for a group of neurons using LFPy's RecExtElectrode, including Spikes and PSPs"""
    if _REV_STATE.get('lfp') is not None and _rev_flags.online_lfp():
        # Revision: the potential was accumulated during the run from the transmembrane current
        # of every segment; the soma dV/dt proxy below is the baseline path.
        return _rev_online_lfp_result(positions, electrode_positions)
    tstop = SIMULATION_PARAMS['total_time']

    # Layer-wise accumulation (segment-wise via per-section z_mid approximation)
    layer_names = ['SO', 'SP', 'SR', 'SLM']

    # Get recording length and validate recordings
    print("\nChecking voltage recordings...")
    sample_length = None
    valid_recordings = 0

    # Convert NEURON vectors to Python arrays if needed
    for neuron_id in NEURON_VTRACES:
        if hasattr(NEURON_VTRACES[neuron_id]['vec'], 'to_python'):
            NEURON_VTRACES[neuron_id]['vec'] = NEURON_VTRACES[neuron_id]['vec'].to_python()

    for neuron_id in NEURON_SOMA_IMEM:
        if hasattr(NEURON_SOMA_IMEM[neuron_id]['vec'], 'to_python'):
            NEURON_SOMA_IMEM[neuron_id]['vec'] = NEURON_SOMA_IMEM[neuron_id]['vec'].to_python()

    for neuron in neurons:
        if id(neuron) in NEURON_VTRACES:
            v_trace = NEURON_VTRACES[id(neuron)]['vec']
            if len(v_trace) > 0:
                if sample_length is None:
                    sample_length = len(v_trace)
                valid_recordings += 1

    print("Found " + str(valid_recordings) + " valid recordings out of " + str(len(neurons)) + " neurons")

    if sample_length is None:
        print("No voltage traces found!")
        return None, None

    n_time = sample_length
    t = np.linspace(0, tstop, n_time)

    # Initialize total LFP array
    M = electrode_positions.shape[0]
    lfp_total = np.zeros((M, n_time))
    lfp_by_layer = {ln: np.zeros((M, n_time)) for ln in layer_names}

    _lfp_diag = {
        'n_neurons': len(neurons),
        'skip_no_vtrace': 0,
        'skip_short_vtrace': 0,
        'error_counts': {},
        'success': 0,
        'first_tracebacks': [],
    }

    try:
        def get_section_z_midpoint(sec, z_fallback):
            """Get section midpoint z (global coords); fallback to provided z."""
            try:
                sec.push()
                try:
                    n3d = int(h.n3d())
                    if n3d > 0:
                        mid_idx = n3d // 2
                        return float(h.z3d(mid_idx))
                    return float(z_fallback)
                finally:
                    h.pop_section()
            except Exception:
                # Best-effort fallback to avoid breaking the full LFP run.
                try:
                    h.pop_section()
                except Exception:
                    pass
                return float(z_fallback)

        for i, neuron in enumerate(neurons):
            try:
                if id(neuron) not in NEURON_VTRACES:
                    print("No voltage trace for neuron " + str(i))
                    _lfp_diag['skip_no_vtrace'] += 1
                    continue

                soma_v_trace = add_minimal_noise(np.array(NEURON_VTRACES[id(neuron)]['vec']))
                if len(soma_v_trace) < n_time:
                    print("Voltage trace too short for neuron " + str(i) + ": " + str(len(soma_v_trace)) + " vs " + str(n_time))
                    _lfp_diag['skip_short_vtrace'] += 1
                    continue

                # sections_for_geom order is authoritative: [soma, axon(if any)].
                # Both the lfpykit path and the legacy LFPy.Cell path iterate
                # sections in this exact order so sec_idx lines up identically.
                sections_for_geom = [neuron]
                if hasattr(neuron, 'axon'):
                    sections_for_geom.append(neuron.axon)

                cell = None  # only populated in the legacy LFPy.Cell fallback path

                if USE_LFPYKIT_GEOMETRY:
                    def _sec_endpoints_diam(sec):
                        """Section start/end 3D point (first/last pt3d point) + uniform diam,
                        i.e. treat each NEURON section as ONE line-source segment - matches the
                        legacy LFPy.Cell path's 1-row-per-section convention (nseg=1 sections)."""
                        n3d = int(h.n3d(sec=sec))
                        if n3d >= 2:
                            p0 = (h.x3d(0, sec=sec), h.y3d(0, sec=sec), h.z3d(0, sec=sec))
                            p1 = (h.x3d(n3d - 1, sec=sec), h.y3d(n3d - 1, sec=sec), h.z3d(n3d - 1, sec=sec))
                        else:
                            p0 = (0.0, 0.0, 0.0)
                            p1 = (0.0, 0.0, float(sec.L))
                        return p0, p1, float(sec.diam)

                    soma_p0, soma_p1, _ = _sec_endpoints_diam(neuron)
                    soma_ref = np.array([(soma_p0[0] + soma_p1[0]) / 2.0,
                                         (soma_p0[1] + soma_p1[1]) / 2.0,
                                         (soma_p0[2] + soma_p1[2]) / 2.0])
                    shift = np.array(positions[i], dtype=float) - soma_ref

                    x_segments, y_segments, z_segments, d_segments = [], [], [], []
                    for sec in sections_for_geom:
                        p0, p1, d = _sec_endpoints_diam(sec)
                        x_segments.append([p0[0] + shift[0], p1[0] + shift[0]])
                        y_segments.append([p0[1] + shift[1], p1[1] + shift[1]])
                        z_segments.append([p0[2] + shift[2], p1[2] + shift[2]])
                        d_segments.append(d)

                    cell_geometry = _LFPKitCellGeometry(
                        x=np.array(x_segments), y=np.array(y_segments),
                        z=np.array(z_segments), d=np.array(d_segments),
                    )
                    electrode = _LFPKitRecExtElectrode(
                        cell_geometry,
                        x=electrode_positions[:, 0], y=electrode_positions[:, 1], z=electrode_positions[:, 2],
                        sigma=0.3, method='linesource', n=50,
                    )
                    T = electrode.get_transformation_matrix()
                    n_segments = len(sections_for_geom)
                else:
                    # --- Legacy fallback path (kept intact in case lfpykit path needs to be disabled) ---
                    seclist = h.SectionList()
                    for sec in sections_for_geom:
                        seclist.append(sec=sec)

                    cell = LFPy.Cell(
                        morphology=seclist,
                        dt=dt,
                        tstart=0,
                        tstop=tstop,
                        v_init=SIMULATION_PARAMS['v_init'],
                        delete_sections=False,  # CRITICAL: LFPy's delete_sections-guard isinstance check is
                        # broken on this NEURON build and always evaluates True, so leaving the default
                        # (True) causes NEURON to execute `forall delete_section` on EVERY LFPy.Cell
                        # call, wiping out ALL sections of ALL other neurons in the process (not just this
                        # one). This is what made neuron 0 fail and every other neuron cascade-fail with
                        # "can't access a deleted section".
                    )
                    cell.set_pos(x=positions[i][0], y=positions[i][1], z=positions[i][2])
                    electrode = LFPy.RecExtElectrode(
                        cell=cell,
                        x=electrode_positions[:, 0],
                        y=electrode_positions[:, 1],
                        z=electrode_positions[:, 2],
                        sigma=0.3,
                        method='linesource',
                        n=50,
                    )
                    T = electrode.get_transformation_matrix()
                    n_segments = sum(1 for _ in cell.allseclist)  # Correct section count

                # Initialize imem array (works identically for either geometry path)
                imem = np.zeros((n_segments, n_time))
                segment_layers = ['unknown'] * n_segments

                # Calculate transmembrane current for each compartment
                sec_iter = cell.allseclist if cell is not None else sections_for_geom
                for sec_idx, sec in enumerate(sec_iter):
                    # Determine which voltage recording to use
                    if sec == neuron:  # soma
                        v_trace = soma_v_trace
                        area = sec.L * sec.diam * np.pi
                    elif hasattr(neuron, 'axon') and sec == neuron.axon:  # axon
                        v_trace = soma_v_trace  # Use soma recording temporarily
                        area = sec.L * sec.diam * np.pi
                        if hasattr(neuron.axon, 'myelin'):
                            myelin_factor = neuron.axon.myelin.g_ratio
                            area = area * myelin_factor

                    # Segment-wise layer assignment: use z_mid of each section.
                    # (We approximate segment-layering with per-section midpoint z.)
                    z_mid = get_section_z_midpoint(sec, z_fallback=positions[i][2])
                    layer = determine_ca1_layer(z_mid)
                    if layer == 'unknown':
                        layer = 'SR'  # safe fallback; should not happen if z_fallback exists
                    segment_layers[sec_idx] = layer

                    use_soma_imem = (
                        sec == neuron
                        and id(neuron) in NEURON_SOMA_IMEM
                        and NEURON_SOMA_IMEM[id(neuron)].get('vec') is not None
                    )
                    if use_soma_imem:
                        imem_mA_cm2 = _align_neuron_trace_1d(NEURON_SOMA_IMEM[id(neuron)]['vec'], n_time)
                        imem[sec_idx, :] = imem_mA_cm2 * area * 1e-2
                    else:
                        dv = np.gradient(v_trace, dt)
                        i_mem = -1.0 * dv * area * 1e-8  # Convert to nA
                        imem[sec_idx, :] = i_mem

                    if os.environ.get("SECTION6_LFP_SEGMENT_DIAG", "0") != "0" and i < 5:
                        seg_std = float(np.std(imem[sec_idx, :]))
                        seg_max = float(np.max(np.abs(imem[sec_idx, :])))
                        which = 'soma' if sec == neuron else ('axon' if (hasattr(neuron, 'axon') and sec == neuron.axon) else '?')
                        print(f"[SEG-DIAG] neuron {i} sec={which} use_soma_imem={use_soma_imem} "
                              f"area={area:.4g} imem_std={seg_std:.6g} imem_max_abs={seg_max:.6g}", flush=True)

                    if sec == neuron and hasattr(neuron, 'synapses') and not use_soma_imem:
                        for syn in neuron.synapses:
                            if hasattr(syn, 'i'):
                                i_syn = np.array(syn.i)
                                if len(i_syn) == len(imem[sec_idx, :]):
                                    imem[sec_idx, :] += i_syn * 1e-8

                # T was already computed above (either via lfpykit.CellGeometry/RecExtElectrode,
                # or via the legacy LFPy.Cell/LFPy.RecExtElectrode fallback). LFPy's
                # RecExtElectrode returns V_ex in mV given imem(nA), sigma(S/m), pos(um).
                # Convert mV -> uV: multiply by 1e3 (NOT 1e6, which would assume the
                # transformation output was in V, which it is not).
                lfp_contribution = T @ imem
                lfp_contribution *= 1e3  # Convert mV to uV
                lfp_total += lfp_contribution

                segment_layers_arr = np.array(segment_layers, dtype=object)
                # Add per-layer LFP contributions
                for ln in layer_names:
                    mask = (segment_layers_arr == ln)
                    if not np.any(mask):
                        continue
                    lfp_layer_contribution = T[:, mask] @ imem[mask, :]
                    lfp_layer_contribution *= 1e3  # Convert mV to uV
                    lfp_by_layer[ln] += lfp_layer_contribution

                # Clean up temporary objects (only relevant for legacy LFPy.Cell path)
                if cell is not None:
                    cell.__del__()

                _lfp_diag['success'] += 1
                if _lfp_diag['success'] <= 3:
                    print(f"[LFP-DIAG] neuron {i} OK: imem std={np.std(imem):.6g}, "
                          f"contribution std={np.std(lfp_contribution):.6g}")

            except Exception as e:
                err_name = type(e).__name__
                _lfp_diag['error_counts'][err_name] = _lfp_diag['error_counts'].get(err_name, 0) + 1
                print("Error processing neuron " + str(i) + ": " + str(err_name) + ": " + str(e))
                if len(_lfp_diag['first_tracebacks']) < 5:
                    _lfp_diag['first_tracebacks'].append(
                        f"neuron {i} ({err_name}: {e}):\n" + traceback.format_exc()
                    )
                traceback.print_exc()
                continue

        lfp_std = float(np.std(lfp_total))
        print("=" * 70)
        print(f"[LFP-DIAG] SUMMARY: {_lfp_diag['success']}/{_lfp_diag['n_neurons']} neurons contributed OK, "
              f"{_lfp_diag['skip_no_vtrace']} skipped(no vtrace), "
              f"{_lfp_diag['skip_short_vtrace']} skipped(short vtrace), "
              f"errors={_lfp_diag['error_counts']}")
        print(f"[LFP-DIAG] Final lfp_total std = {lfp_std:.6g} (uV); "
              f"{'*** ALL-ZERO / SUSPICIOUS ***' if lfp_std <= 0 else 'looks non-trivial'}")
        print("=" * 70)
        if lfp_std <= 0 or _lfp_diag['success'] == 0:
            print("[LFP-DIAG][WARNING] raw LFP ended up all-zero (or zero contributors) — "
                  "downstream noisy_lfp will be PURE SYNTHETIC NOISE, not real signal. "
                  "See first_tracebacks in the saved lfp_diagnostics_*.json for root cause.")
            for tb in _lfp_diag['first_tracebacks']:
                print(tb)
        try:
            diag_path = os.path.join(CURRENT_RUN_DIR, "data", f'lfp_diagnostics_{SIMULATION_STATE}.json')
            with open(diag_path, 'w', encoding='utf-8') as f_diag:
                json.dump({
                    'n_neurons': _lfp_diag['n_neurons'],
                    'success': _lfp_diag['success'],
                    'skip_no_vtrace': _lfp_diag['skip_no_vtrace'],
                    'skip_short_vtrace': _lfp_diag['skip_short_vtrace'],
                    'error_counts': _lfp_diag['error_counts'],
                    'lfp_total_std': lfp_std,
                    'first_tracebacks': _lfp_diag['first_tracebacks'],
                }, f_diag, indent=2, ensure_ascii=False)
        except Exception as _diag_e:
            print(f"[LFP-DIAG] Failed to save diagnostics json: {_diag_e}")

        # Save LFP data
        lfp_by_layer_stack = np.stack(
            [lfp_by_layer['SO'], lfp_by_layer['SP'], lfp_by_layer['SR'], lfp_by_layer['SLM']],
            axis=0
        )  # shape: (4, M, n_time)
        savemat(os.path.join(CURRENT_RUN_DIR, "data", 'lfp_data_' + str(SIMULATION_STATE) + '.mat'), {
            'lfp': lfp_total,
            'lfp_by_layer': lfp_by_layer_stack,
            'lfp_by_layer_names': np.array(layer_names, dtype=object),
            'time': t,
            'dt': dt,
            'electrode_positions': electrode_positions,
            'neuron_positions': positions
        })

        return t, lfp_total

    except Exception as e:
        print("Error in LFP calculation: " + str(type(e).__name__))
        traceback.print_exc()
        return None, None

def validate_swc_file(filepath):
    """Validate SWC file format"""
    try:
        with open(filepath, 'r') as f:
            lines = f.readlines()

        # Check if file is empty
        if not lines:
            print("SWC file is empty")
            return False

        # Check data line format
        for i, line in enumerate(lines, 1):
            if line.startswith('#'):
                continue
            parts = line.strip().split()
            if len(parts) != 7:
                print(f"Invalid format at line {i}: expected 7 columns, got {len(parts)}")
                return False

        print("SWC file format validation passed")
        return True

    except Exception as e:
        print(f"Error validating SWC file: {type(e).__name__}")
        return False

def inspect_morphology(morph_path):
    """Examine SWC file neuron morphology structure and return section types"""
    try:
        print(f"Starting morphology file parsing: {morph_path}")
        # Read SWC file
        swc_data = read_swc_file(morph_path)
        print(f"Successfully read SWC file with {len(swc_data)} lines of data")
        
        # Create neuron object
        cell_name = os.path.basename(morph_path).split('.')[0]
        print(f"Creating neuron object: {cell_name}")
        
        # Create cell from SWC data
        soma, all_sections = create_neuron_from_swc(swc_data, cell_name)
        
        if soma is None or not all_sections:
            print("Error: Failed to create valid neuron from SWC data")
            return {}
            
        print(f"Created neuron with {len(all_sections)} sections")
        
        # Process SWC data to get section types
        section_types = {}
        section_count = 0

        # Iterate through all sections
        for sec in all_sections:
            section_count += 1
            sec_name = sec.name()
            sec_type = sec_name.split('[')[0]  # Get section type (remove index)
            sec_type = sec_type.split('_')[0]  # Get the first part (soma, axon, basal, etc.)

            if sec_type not in section_types:
                section_types[sec_type] = []
            section_types[sec_type].append(sec_name)

        print("\n=== Morphology Structure Analysis ===")
        print(f"Total sections: {section_count}")
        print("\nSection types and counts:")

        for sec_type, sections in section_types.items():
            print(f"\n{sec_type}:")
            print(f"  Count: {len(sections)}")
            print("  Examples: ")
            for i, name in enumerate(sections[:3]):
                print(f"    {i + 1}. {name}")
                # Get some properties of this section
                for sec in all_sections:
                    if sec.name() == name:
                        print(f"       - Length: {sec.L:.2f} μm")
                        print(f"       - Diameter: {sec.diam:.2f} μm")
                        print(f"       - Segments: {sec.nseg}")
                        break

        print("Morphology analysis completed")
        return section_types
    except Exception as e:
        print(f"Exception in inspect_morphology function: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        # Return empty dictionary instead of crashing
        return {}

def generate_poisson_spikes(duration, freq_range):
    """
    Generate Poisson spike sequence

    Parameters:
        duration: simulation duration (ms)
        freq_range: frequency range (Hz), e.g. (4, 8)

    Returns:
        Array of spike times (ms)
    """
    freq = np.random.uniform(*freq_range)  # Randomly select frequency
    isi = 1000 / freq  # Average interval (ms)
    spike_times = np.cumsum(np.random.exponential(isi, int(duration / isi * 2)))  # Generate spike times
    return spike_times[spike_times < duration]  # Truncate to simulation duration


def find_available_morphologies(search_paths=None):
    """
    Find available morphology files and classify by type
    
    Returns:
        dict: Dictionary of morphology file paths classified by neuron type
    """
    if search_paths is None:
        # Default search paths
        search_paths = [
            ".",  # Current directory
            "Section_6",  # Section_6 directory
            "./morphology",
            "../morphology", 
            "./data",
            "../data",
            os.path.join(_ROOT_S6, "morphology"),
            os.path.join(_REPO_ROOT, "morphology"),
        ]
    
    # Define morphology files to search for
    morphology_files = {
        'pyramidal': ['c10261.CNG.swc', 'c11471.CNG.swc', 'c20465.CNG.swc'],
        'interneuron': ['BC2_1.CNG.swc', 'BC3_1.CNG.swc']
    }
    
    # Store found morphology file paths
    found_morphologies = {
        'pyramidal': [],
        'interneuron': []
    }
    
    # Search each path
    for path in search_paths:
        for cell_type, filenames in morphology_files.items():
            for filename in filenames:
                full_path = os.path.join(path, filename)
                if os.path.exists(full_path):
                    found_morphologies[cell_type].append(full_path)
                    print(f"Found {cell_type} morphology: {full_path}")
    
    # Check if at least one morphology file was found
    total_found = sum(len(files) for files in found_morphologies.values())
    if total_found == 0:
        print("Warning: No morphology files found")
    else:
        print(f"Found {total_found} morphology files")
    
    return found_morphologies

def generate_background_oscillations_lfpy(duration, dt, electrode_positions):
    """
    Generate multi-frequency background oscillations, using LFPy
    
    Simulate the effect of oscillatory sources from different brain regions (CA3, EC) on the SD rat CA1 electrode.
    
    Parameters:
        duration: simulation duration (ms)
        dt: time step (ms)
        electrode_positions: electrode position array
        
    Returns:
        t_vec: time vector
        lfp_data: LFP signal for each electrode
    """
    t_vec = None
    lfp_accumulated = None
    
    # Save default NEURON settings for restoration
    original_timestep = h.dt
    
    try:
        # Set NEURON global time step
        h.dt = dt
        
        print(f"LFPy parameters:")
        print(f"- dt: {dt}")
        print(f"- duration: {duration}")
        print(f"- electrode number: {electrode_positions.shape[0]}")
        
        # Find all available morphology files
        available_morphologies = find_available_morphologies()
        
        # If no morphology files are found, use default morphology
        if sum(len(files) for files in available_morphologies.values()) == 0:
            morph_path = find_morphology_file('c10261.CNG.swc')
            if morph_path is None:
                print("No morphology files found, using simplified background oscillation model")
                return generate_simple_background_oscillations(duration, dt, electrode_positions)
                
            print(f"Using default morphology file: {morph_path}")
            # Create a dictionary with default morphology
            available_morphologies = {
                'pyramidal': [morph_path],
                'interneuron': [morph_path]
            }

        # Define brain regions to produce oscillations - reduce cell number for stability
        brain_regions = {
            'CA3': {
                'num_cells': 2,  # Originally 6 or 8, reduced for stability
                'distance_range': (800, 1500),
                'direction': [1, 0.5, 0.2],
                'rhythms': {
                    'theta': {'sections': 'apic', 'freq': (4, 8), 'weight': (0.4e-3, 0.6e-3), 'tau': (5, 10), 'num': 8},
                    'gamma': {'sections': 'dend', 'freq': (30, 80), 'weight': (0.3e-3, 0.4e-3), 'tau': (2, 5), 'num': 10},
                    'ripple': {'sections': 'soma', 'freq': (150, 250), 'weight': (0.5e-3, 0.7e-3), 'tau': (1, 2), 'num': 5}
                }
            },
            'EC': {
                'num_cells': 2,  # Originally 6, reduced for stability
                'distance_range': (1200, 2000),
                'direction': [0.2, 1, 0.4],
                'rhythms': {
                    'theta': {'sections': 'apic', 'freq': (4, 8), 'weight': (0.3e-3, 0.5e-3), 'tau': (5, 10), 'num': 6},
                    'gamma': {'sections': 'dend', 'freq': (30, 80), 'weight': (0.2e-3, 0.3e-3), 'tau': (2, 5), 'num': 8}
                }
            },
            'Local_CA1': {
                'num_cells': 2,  # Originally 4, reduced for stability
                'distance_range': (300, 600),
                'direction': [1, 1, 1],
                'rhythms': {
                    'theta': {'sections': 'apic', 'freq': (4, 8), 'weight': (0.2e-3, 0.3e-3), 'tau': (5, 10), 'num': 5},
                    'gamma': {'sections': 'dend', 'freq': (30, 80), 'weight': (0.1e-3, 0.2e-3), 'tau': (2, 5), 'num': 6}
                }
            }
        }
        
        # Calculate electrode array center
        electrode_center = np.mean(electrode_positions, axis=0)
        
        total_cells = sum(region['num_cells'] for region in brain_regions.values())
        print(f"Simulating {total_cells} cells from different brain regions")
        
        # Simulate cells for each brain region
        cells_processed = 0
        
        for region_name, region_config in brain_regions.items():
            print(f"\n=== Simulating {region_name} region, containing {region_config['num_cells']} cells ===")
            
            # Normalize direction vector
            direction = np.array(region_config['direction'])
            direction = direction / np.linalg.norm(direction)
            
            # Create LFP for each cell in the region
            region_lfp = None
            
            # Process one cell at a time to avoid memory issues
            for cell_idx in range(region_config['num_cells']):
                print(f"Creating {region_name} cell {cell_idx+1}/{region_config['num_cells']}")
                
                # Initialize variables
                cell = None
                electrode = None
                synapses = []
                
                try:
                    # Force memory cleanup
                    import gc
                    gc.collect()
                    
                    # Get morphology file for this region
                    if 'interneuron' in region_name.lower():
                        morph_type = 'interneuron'
                    else:
                        morph_type = 'pyramidal'
                        
                    available_morphs = available_morphologies.get(morph_type, [])
                    if not available_morphs:
                        available_morphs = list(itertools.chain(*available_morphologies.values()))
                    
                    if not available_morphs:
                        print(f"Error: No available morphology files")
                        continue
                        
                    morph_path = np.random.choice(available_morphs)
                    print(f"Using morphology file: {os.path.basename(morph_path)}")
                    
                    # Validate SWC file
                    if not validate_swc_file(morph_path):
                        print(f"SWC file validation failed, skipping this cell")
                        continue
                    
                    # Create cell, using simplified parameters
                    cell = LFPy.Cell(
                        morphology=morph_path,
                        passive=True,  # Use passive model for simplified calculation
                        passive_parameters={'g_pas': 1 / 30000, 'e_pas': SIMULATION_PARAMS['v_init']},
                        dt=dt,
                        tstart=0,
                        tstop=duration,
                        nsegs_method='lambda_f',
                        lambda_f=100,  # Can reduce precision for faster speed
                        v_init=SIMULATION_PARAMS['v_init'],
                        verbose=False,
                        delete_sections=False,  # see note above: default True wipes out ALL
                        # sections of ALL neurons currently alive in this NEURON process, not
                        # just this cell's own (pre-existing) sections.
                    )
                    
                    # Set cell position
                    rand_direction = direction + np.random.uniform(-0.3, 0.3, size=3)
                    rand_direction = rand_direction / np.linalg.norm(rand_direction)
                    
                    distance = np.random.uniform(*region_config['distance_range'])
                    
                    pos_x = electrode_center[0] + rand_direction[0] * distance
                    pos_y = electrode_center[1] + rand_direction[1] * distance
                    pos_z = electrode_center[2] + rand_direction[2] * distance
                    
                    cell.set_pos(pos_x, pos_y, pos_z)
                    
                    # Randomly rotate cell
                    cell.set_rotation(x=np.random.uniform(0, 2*np.pi),
                                     y=np.random.uniform(0, 2*np.pi),
                                     z=np.random.uniform(0, 2*np.pi))
                    
                    print(f"{region_name} cell position: [{pos_x:.1f}, {pos_y:.1f}, {pos_z:.1f}] μm")
                    print(f"Distance to electrode center: {distance:.1f} μm")

                    # Apply oscillation configuration for this region
                    rhythm_config = region_config['rhythms']
                    
                    # Use similar base frequencies for cells in the same region
                    base_theta_freq = np.random.uniform(4, 8)
                    base_gamma_freq = np.random.uniform(30, 80)
                    base_ripple_freq = np.random.uniform(150, 250)
                    
                    for rhythm_name, rhythm in rhythm_config.items():
                        print(f"Setting {region_name} {rhythm_name} oscillation")
                        synapse_count = 0
                        
                        for _ in range(rhythm['num']):
                            try:
                                # Ensure the section to be used is available on the cell
                                section_type = rhythm['sections']
                                if section_type == 'dend' and not any('dend' in sec.name() for sec in cell.allseclist):
                                    if 'apic' in [sec.name() for sec in cell.allseclist]:
                                        section_type = 'apic'
                                    elif 'basal' in [sec.name() for sec in cell.allseclist]:
                                        section_type = 'basal'
                                        
                                # Get section index
                                available_idx = cell.get_idx(section=section_type)
                                if len(available_idx) == 0:
                                    print(f"  No {section_type} section found, skipping")
                                    continue

                                # Safely select an index
                                idx = np.random.randint(0, len(available_idx))
                                seg_idx = available_idx[idx]

                                # Get coordinates
                                if isinstance(cell.x[seg_idx], np.ndarray):
                                    x = float(cell.x[seg_idx][0])
                                    y = float(cell.y[seg_idx][0])
                                    z = float(cell.z[seg_idx][0])
                                else:
                                    x = float(cell.x[seg_idx])
                                    y = float(cell.y[seg_idx])
                                    z = float(cell.z[seg_idx])

                                # Create synapse
                                base_weight = np.random.uniform(*rhythm['weight'])
                                tau = float(np.random.uniform(*rhythm['tau']))

                                syn = LFPy.Synapse(
                                    cell,
                                    idx=int(seg_idx),
                                    syntype='ExpSyn',
                                    e=0,
                                    tau=tau,
                                    weight=base_weight
                                )

                                # Use synchronized frequency
                                if rhythm_name == 'theta':
                                    freq_range = (base_theta_freq * 0.95, base_theta_freq * 1.05)
                                elif rhythm_name == 'gamma':
                                    freq_range = (base_gamma_freq * 0.9, base_gamma_freq * 1.1)
                                elif rhythm_name == 'ripple':
                                    freq_range = (base_ripple_freq * 0.95, base_ripple_freq * 1.05)
                                else:
                                    freq_range = rhythm['freq']
                                    
                                # Set input spike times
                                spike_times = generate_poisson_spikes(duration, freq_range)
                                syn.set_spike_times(spike_times)
                                synapses.append(syn)
                                synapse_count += 1

                            except Exception as e:
                                print(f"  Warning: Failed to create synapse: {type(e).__name__}")
                                continue
                            
                        print(f"  Created {synapse_count} synapses for {region_name} {rhythm_name}")

                    # Set electrode - all electrodes are very close to CA1
                    N = np.zeros((electrode_positions.shape[0], 3), dtype=np.float64)
                    N[:, 2] = 1  # All electrodes oriented along z-axis

                    print(f"Setting {len(electrode_positions)} electrodes in CA1")
                    electrode = LFPy.RecExtElectrode(
                        cell=cell,
                        x=electrode_positions[:, 0].astype(np.float64),
                        y=electrode_positions[:, 1].astype(np.float64),
                        z=electrode_positions[:, 2].astype(np.float64),
                        sigma=0.3,  # Tissue conductivity
                        method='linesource',  # Use line source method for stability
                        n=20,
                        N=N,
                        r=5
                    )

                    # Run simulation for single cell
                    print(f"Running simulation for {region_name} cell {cell_idx+1}")
                    cell.simulate(
                        probes=[electrode],
                        rec_imem=True,
                        rec_vmem=False,
                        rec_variables=[]  # Do not record extra variables to save memory
                    )

                    # Process LFP data for this cell
                    cell_lfp = electrode.data.copy()
                    
                    # For distant cells, apply distance-based attenuation
                    if region_name != 'Local_CA1':
                        distance_factor = distance / 1000.0  # Normalized to mm
                        
                        # Additional attenuation for high frequencies
                        if 'gamma' in region_config['rhythms'] or 'ripple' in region_config['rhythms']:
                            # Low-pass filtering effect for distant sources
                            nyquist = 1.0/(2.0*dt/1000.0)  # Nyquist frequency (Hz)
                            cutoff = 100.0 / (1 + distance_factor)  # Adaptive cutoff frequency based on distance
                            b, a = butter(4, cutoff/nyquist, btype='low')
                            
                            # Apply filter to signal for each electrode
                            for e_idx in range(cell_lfp.shape[0]):
                                cell_lfp[e_idx, :] = filtfilt(b, a, cell_lfp[e_idx, :])
                        
                        # Distance-based amplitude attenuation
                        attenuation = 1.0 / (1.0 + distance_factor)
                        cell_lfp *= attenuation
                    
                    # Save time vector
                    if t_vec is None:
                        t_vec = cell.tvec
                        
                    # Accumulate LFP data for all cells
                    if region_lfp is None:
                        region_lfp = cell_lfp
                    else:
                        region_lfp += cell_lfp
                    
                    cells_processed += 1
                    print(f"Completed simulation for {region_name} cell {cell_idx+1}")
                    
                    # Checkpoint: Save after each cell (for long-running simulations)
                    if region_config['num_cells'] > 50:  # Only for large cell counts
                        try:
                            checkpoint_cell_path = os.path.join(CURRENT_RUN_DIR, 'checkpoints', f'checkpoint_cell_{region_name}_{cell_idx+1}.pkl')
                            os.makedirs(os.path.dirname(checkpoint_cell_path), exist_ok=True)
                            import pickle
                            checkpoint_cell_data = {
                                'region_name': region_name,
                                'cell_idx': cell_idx + 1,
                                'cells_processed': cells_processed,
                                'total_cells': region_config['num_cells'],
                                'progress_percent': (cells_processed / region_config['num_cells'] * 100) if region_config['num_cells'] > 0 else 0
                            }
                            with open(checkpoint_cell_path, 'wb') as f:
                                pickle.dump(checkpoint_cell_data, f)
                        except:
                            pass
                    
                except Exception as e:
                    print(f"Error simulating {region_name} cell {cell_idx+1}: {type(e).__name__}")
                    traceback.print_exc()
                    
                    # Checkpoint: Save error state
                    try:
                        checkpoint_error_path = os.path.join(CURRENT_RUN_DIR, 'checkpoints', f'checkpoint_error_{region_name}_cell_{cell_idx+1}.pkl')
                        os.makedirs(os.path.dirname(checkpoint_error_path), exist_ok=True)
                        import pickle
                        checkpoint_error = {
                            'region_name': region_name,
                            'cell_idx': cell_idx + 1,
                            'error': str(e),
                            'timestamp': datetime.now().isoformat()
                        }
                        with open(checkpoint_error_path, 'wb') as f:
                            pickle.dump(checkpoint_error, f)
                    except:
                        pass
                
                finally:
                    # Clean up resources - critical part to prevent memory leaks
                    try:
                        # Clean up synapses
                        for syn in synapses:
                            try:
                                del syn
                            except:
                                pass
                        synapses = []
                        
                        # Clean up electrode
                        if electrode is not None:
                            try:
                                del electrode
                            except:
                                pass
                        
                        # Clean up cell and its sections.
                        # NOTE: this `cell` wraps a synthetic background-region morphology loaded
                        # from morph_path (NOT the real network's `neurons` sections that this same
                        # function also processes elsewhere). Previously this deleted sections via
                        # h.allsec/'forall delete_section', which enumerates EVERY section in the
                        # whole NEURON process -- including the persistent network model's soma/axon
                        # sections passed in as `neurons`. That silently wiped out the real network
                        # after the first background cell was cleaned up, causing every subsequent
                        # electrode/cell to fail with "ReferenceError: can't access a deleted section"
                        # (seclist.append(sec=neuron) at the top of this function). Scope deletion to
                        # only this cell's own sections instead.
                        if cell is not None:
                            try:
                                for sec in list(cell.allseclist):
                                    try:
                                        h.delete_section(sec=sec)
                                    except:
                                        pass
                            except:
                                pass
                            try:
                                del cell
                            except:
                                pass
                            
                        # Force garbage collection
                        gc.collect()
                    except Exception as cleanup_error:
                        print(f"Warning: Error cleaning up resources: {type(cleanup_error).__name__}")
            
            # Add LFP for this region to accumulated LFP
            if region_lfp is not None:
                if lfp_accumulated is None:
                    lfp_accumulated = region_lfp
                else:
                    lfp_accumulated += region_lfp
        
        # If no cells were successfully processed, use simplified model
        if cells_processed == 0 or lfp_accumulated is None:
            print("Warning: No cells were successfully simulated, using simplified background oscillation model")
            return generate_simple_background_oscillations(duration, dt, electrode_positions)
        
        # Scale LFP to reasonable amplitude
        scaled_lfp = lfp_accumulated * 2.0  # Increase amplitude for visibility
        
        # Add electrode-specific slight noise
        final_lfp = scaled_lfp.copy()
        for i in range(final_lfp.shape[0]):
            # Add small unique noise component (5% of signal amplitude)
            noise_level = 0.05 * np.std(final_lfp[i])
            final_lfp[i] += np.random.normal(0, noise_level, final_lfp.shape[1])
        
        print(f"Simulation completed, LFP data shape: {final_lfp.shape}")
        return t_vec, final_lfp

    except Exception as e:
        print(f"LFPy simulation failed: {type(e).__name__}")
        traceback.print_exc()
        return generate_simple_background_oscillations(duration, dt, electrode_positions)
    
    finally:
        # Restore original NEURON settings
        h.dt = original_timestep
        # NOTE: deliberately NOT calling 'forall delete_section' here -- this function
        # receives the real network's persistent `neurons` sections as an argument (used
        # for LFP contribution near the top of this function), and this same function is
        # called again per-electrode. A global delete here previously destroyed those
        # sections after the first call, causing all later calls to fail with
        # "ReferenceError: can't access a deleted section". Only run gc to release any
        # leftover local Python objects.
        try:
            gc.collect()
        except:
            pass

def generate_simple_background_oscillations(duration, dt, electrode_positions):
    """Simple sine wave background oscillation generation method (as backup)"""
    t = np.arange(0, duration, dt)
    n_points = len(t)
    background_lfp = np.zeros((len(electrode_positions), n_points))

    try:
        # 1. Theta oscillation (4-8 Hz)
        theta_freq = np.random.uniform(4, 8)
        theta = np.sin(2 * np.pi * theta_freq * t / 1000)
        theta_amp = np.random.uniform(0.2, 0.5)

        # 2. Gamma oscillation (30-150 Hz)
        gamma_freqs = [40, 80, 120]
        gamma = np.zeros_like(t)
        for freq in gamma_freqs:
            gamma += np.sin(2 * np.pi * freq * t / 1000)
        gamma_amp = np.random.uniform(0.1, 0.3)

        # 3. Sharp wave-ripples (150-300 Hz)
        swr_signal = np.zeros_like(t)
        n_events = int(duration / 200)  # Average one SWR event every 200ms

        for _ in range(n_events):
            start_idx = np.random.randint(0, n_points - int(100 / dt))
            duration_idx = int(np.random.uniform(30, 100) / dt)
            freq = np.random.uniform(150, 300)
            t_ripple = np.arange(duration_idx) * dt
            ripple = np.sin(2 * np.pi * freq * t_ripple / 1000)
            envelope = np.exp(-(t_ripple - np.mean(t_ripple)) ** 2 / (2 * (10 ** 2)))
            if start_idx + duration_idx <= n_points:
                swr_signal[start_idx:start_idx + duration_idx] += 0.3 * ripple * envelope

        # Generate slightly different background signal for each electrode
        for i, pos in enumerate(electrode_positions):
            # Add spatial-dependent phase difference
            phase_shift = 2 * np.pi * np.random.rand()
            theta_shifted = theta_amp * np.sin(2 * np.pi * theta_freq * t / 1000 + phase_shift)
            gamma_shifted = gamma_amp * np.sin(2 * np.pi * np.mean(gamma_freqs) * t / 1000 + phase_shift)

            # Combine all oscillations
            background_lfp[i] = theta_shifted + gamma_shifted + swr_signal

            # Add distance-dependent attenuation
            distance = np.linalg.norm(pos)
            background_lfp[i] /= (1 + distance * 0.1)

    except Exception as e:
        print(f"Error generating background oscillations: {type(e).__name__}")
        traceback.print_exc()

    return t, background_lfp

def add_background_to_lfp(lfp, background):
    """Add background oscillations to LFP signal"""
    # Check if input is None
    if lfp is None or background is None:
        print("Warning: Either LFP or background is None, returning original LFP")
        return lfp if lfp is not None else np.zeros((1, 1))

    try:
        if lfp.shape != background.shape:
            # If shapes don't match, adjust background signal length
            min_len = min(lfp.shape[1], background.shape[1])
            lfp_adjusted = lfp[:, :min_len]
            background_adjusted = background[:, :min_len]
            return lfp_adjusted + background_adjusted
        return lfp + background
    except Exception as e:
        print(f"Error adding background to LFP: {type(e).__name__}")
        return lfp

def generate_synaptic_noise(M, n_time, dt, fs, synaptic_params):
    """
    Generate physiological-like synaptic noise
    Parameters:
    M: Number of electrodes/neurons
    n_time: Number of time points
    dt: Time resolution (ms)
    fs: Sampling rate (Hz)
    synaptic_params: Dictionary containing noise parameters
    """
    # Parameter parsing
    epsp_amp = synaptic_params.get('epsp_amp', 1.5e-3)  # EPSP amplitude (V)
    epsp_tau = synaptic_params.get('epsp_tau', 10.0)  # EPSP decay time constant (ms)
    firing_rate = synaptic_params.get('firing_rate', 50)  # Synaptic event frequency (Hz)
    noise_scale = synaptic_params.get('noise_scale', 0.1)  # Noise scaling factor

    # Generate EPSP template (alpha function)
    t_epsp = np.arange(0, 50, dt)  # 50ms window
    epsp_template = (t_epsp / epsp_tau) * np.exp(-t_epsp / epsp_tau)
    epsp_template /= epsp_template.max()  # Standardization

    synaptic_noise = np.zeros((M, n_time))

    for m in range(M):
        # Generate Poisson event sequence
        event_prob = firing_rate / fs  # Event probability per sample point
        event_train = np.random.rand(n_time) < event_prob
        # Generate EPSP sequence
        epsp_events = event_train * (epsp_amp * (1 + noise_scale * np.random.randn(n_time)))
        # Convolve to generate continuous signal
        noise_signal = convolve(epsp_events, epsp_template, mode='full')[:n_time]
        # Add background noise
        bg_noise = epsp_amp * noise_scale * np.random.randn(n_time)
        synaptic_noise[m, :] = noise_signal + bg_noise
    return synaptic_noise

def add_noise_to_lfp_all(lfp, white_noise_level=0.05, pink_noise_level=0.05, synaptic_noise_level=0.05, gaussian_noise_level=0.05, dt=0.05):
    """Add three types of noise to LFP signal: white noise, 1/f noise (pink noise), and synaptic noise.

    Parameters:
      lfp: Original LFP signal, shape (M, n_time), M is the number of electrodes, n_time is the number of time steps
      white_noise_level: White noise amplitude coefficient (relative to np.std(lfp), see note below)
      pink_noise_level: 1/f noise amplitude coefficient (relative to np.std(lfp))
      synaptic_noise_level: Synaptic noise amplitude coefficient
      dt: Time step (ms), used to calculate frequency for 1/f noise generation
    Returns:
      noisy_lfp: LFP signal with added noise, same shape as lfp"""
    if not _rev_flags.lfp_synth_noise():
        # Revision (NIMG_REV_LFP_SYNTH_NOISE=0, default): no synthetic white / 1-over-f / "synaptic"
        # background is added to the simulated potential.  'noisy_lfp' is kept as a key of the
        # output file for the downstream scripts and is then identical to 'raw_lfp'.
        return np.array(lfp, dtype=float, copy=True)
    M, n_time = lfp.shape
    noisy_lfp = lfp.copy()
    sig_std = float(np.std(lfp))
    if not np.isfinite(sig_std) or sig_std <= 0:
        sig_std = 1e-6  # degenerate all-zero/constant lfp fallback; still add a tiny noise floor

    white_noise = white_noise_level * sig_std * np.random.randn(M, n_time)

    pink_noise = np.zeros((M, n_time))
    for m in range(M):
        wn = np.random.randn(n_time)
        fft_wn = np.fft.rfft(wn)
        freqs = np.fft.rfftfreq(n_time, d=dt)
        # Avoid division by zero for frequency 0
        fft_wn = fft_wn / np.where(freqs == 0, 1, freqs)
        pn = np.fft.irfft(fft_wn, n=n_time)
        # Standardize and scale by pink_noise_level * sig_std
        pn = pink_noise_level * sig_std * pn / np.std(pn)
        pink_noise[m, :] = pn

    # 3. Synaptic noise: Here we use a low-frequency sine wave with a small random perturbation as an example
    fs = 20000  # 20 kHz sampling rate (dt = 0.05 ms)

    synaptic_params = {
        'epsp_amp': 0.6 * sig_std,
        'epsp_tau': 8.0,  # 8ms decay constant
        'firing_rate': 80,  # 80Hz event frequency
        'noise_scale': 0.2  # Event amplitude fluctuation
    }

    synaptic_noise = generate_synaptic_noise(M, n_time, dt=dt, fs=fs, synaptic_params=synaptic_params)
    synaptic_noise = synaptic_noise_level * synaptic_noise
    gaussian_noise = gaussian_noise_level * sig_std * np.random.randn(*lfp.shape)
    # Add all noise
    noisy_lfp += white_noise + pink_noise + synaptic_noise + gaussian_noise

    return noisy_lfp

def plot_extracellular_LFP(t, lfp, myelin_manager, electrode_index=0):
    """Plot extracellular LFP signal"""
    import scipy.io
    
    # Debug information: Print LFP data shape
    print(f"Debug: LFP shape = {lfp.shape}, t shape = {t.shape}, electrode_index = {electrode_index}")
    
    # Check and fix LFP data format
    if lfp.ndim == 1:
        # If it's a 1D array, check length
        if len(lfp) == len(t):
            # Correct signal length, use directly
            lfp_signal = lfp
        elif len(lfp) == 4 and len(t) == 12001:
            # Error: LFP is electrode count instead of time series
            print(f"Error: LFP data has wrong shape {lfp.shape}. Expected ({len(t)}, 4) or (4, {len(t)})")
            print("ERROR: LFP data has wrong shape")
            print("No valid LFP data can be visualized")
            return
        else:
            print(f"ERROR: Unexpected LFP shape {lfp.shape}")
            print("No valid LFP data can be visualized")
            return
    elif lfp.ndim == 2:
        # 2D array: Check if it's (time, electrodes) or (electrodes, time)
        if lfp.shape[0] == len(t):
            # Shape is (time, electrodes)
            if electrode_index < lfp.shape[1]:
                lfp_signal = lfp[:, electrode_index]
            else:
                print(f"ERROR: electrode_index {electrode_index} >= {lfp.shape[1]}")
                print("No valid electrode data can be visualized")
                return
        elif lfp.shape[1] == len(t):
            # Shape is (electrodes, time)
            if electrode_index < lfp.shape[0]:
                lfp_signal = lfp[electrode_index, :]
            else:
                print(f"ERROR: electrode_index {electrode_index} >= {lfp.shape[0]}")
                print("No valid electrode data can be visualized")
                return
        else:
            print(f"ERROR: LFP shape {lfp.shape} doesn't match time vector length {len(t)}")
            print("No valid LFP data can be visualized")
            return
    else:
        print(f"ERROR: LFP has unexpected dimensionality: {lfp.ndim}")
        print("No valid LFP data can be visualized")
        return
    
    # Check final signal length again
    if len(lfp_signal) != len(t):
        print(f"Final check failed: signal length {len(lfp_signal)} != time length {len(t)}")
        min_len = min(len(lfp_signal), len(t))
        lfp_signal = lfp_signal[:min_len]
        t = t[:min_len]
    
    # Save LFP data
    lfp_data = {
        'time_vector': np.array(t),
        'lfp_signal': lfp_signal,
        'electrode_index': electrode_index,
        'sampling_rate': 1000.0 / (t[1] - t[0]) if len(t) > 1 else 20000.0,
        'duration_ms': float(t[-1] - t[0]) if len(t) > 1 else 0,
        'lfp_stats': {
            'mean': float(np.mean(lfp_signal)),
            'std': float(np.std(lfp_signal)),
            'min': float(np.min(lfp_signal)),
            'max': float(np.max(lfp_signal))
        },
        'myelin_state': SIMULATION_STATE
    }
    data_save_path = os.path.join(CURRENT_RUN_DIR, 'data', f"lfp_data_electrode_{electrode_index}_{SIMULATION_STATE}.mat")
    scipy.io.savemat(data_save_path, lfp_data)
    print(f"LFP data saved to: {data_save_path}")

    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
    ax.plot(t, lfp_signal, color='black', linewidth=1)
    ax.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
    ax.set_ylabel('LFP (mV)', **NATURE_STYLE['axis_label'])
    ax.set_title(f'Extracellular LFP - Electrode {electrode_index}', **NATURE_STYLE['main_title'])
    
    # Set x-axis limit to actual data range
    ax.set_xlim(0, SIMULATION_PARAMS.get('total_time', t[-1] if len(t) > 0 else 300))
    
    # Add phase markers
    if myelin_manager:
        add_phase_markers(ax, myelin_manager)
    
    ax.grid(True, alpha=0.3)
    save_path = os.path.join(CURRENT_RUN_DIR, 'figures', 'visualizations', f'extracellular_lfp_electrode_{electrode_index}_{SIMULATION_STATE}')
    svg_path, png_path = save_figure_dual_format(save_path, dpi=300)
    plt.close()

def _get_phase_windows_ms(myelin_manager, total_time_ms):
    """Return ordered phase windows [(name, start_ms, end_ms)]."""
    phase_names = ['Initial', 'Degradation', 'Minimum', 'Recovery', 'Final']
    if myelin_manager is not None and hasattr(myelin_manager, 'get_phase_times'):
        try:
            pt = myelin_manager.get_phase_times(total_time_ms)
            durations = [
                float(pt.get('initial_phase', total_time_ms * 0.2)),
                float(pt.get('degradation_phase', total_time_ms * 0.2)),
                float(pt.get('minimum_phase', total_time_ms * 0.2)),
                float(pt.get('recovery_phase', total_time_ms * 0.2)),
                float(pt.get('final_phase', total_time_ms * 0.2)),
            ]
            s = sum(durations)
            if s <= 0:
                raise ValueError("Invalid phase duration sum")
            if abs(s - total_time_ms) > 1e-6:
                durations[-1] += (total_time_ms - s)
            windows = []
            cur = 0.0
            for name, d in zip(phase_names, durations):
                windows.append((name, cur, cur + max(0.0, d)))
                cur += max(0.0, d)
            return windows
        except Exception:
            pass
    # Fallback: equal split
    step = float(total_time_ms) / 5.0
    return [(phase_names[i], i * step, (i + 1) * step) for i in range(5)]


def _neuron_recording_to_numpy(x):
    """Convert NEURON h.Vector, Python sequence, or ndarray to a 1D float array (robust for plotting/analysis)."""
    if x is None:
        return np.array([], dtype=float)
    if isinstance(x, np.ndarray):
        return np.asarray(x, dtype=float).reshape(-1)
    # NEURON h.Vector: prefer to_python — as_numpy can yield length-1 arrays on some builds.
    if hasattr(x, 'to_python'):
        try:
            arr = np.asarray(x.to_python(), dtype=float).reshape(-1)
            if arr.size > 0:
                return arr
        except Exception:
            pass
    if hasattr(x, 'as_numpy'):
        try:
            arr = np.asarray(x.as_numpy(), dtype=float).reshape(-1)
            if arr.size > 1:
                return arr
        except Exception:
            pass
    try:
        n = len(x)
        if n > 0 and hasattr(x, '__getitem__'):
            return np.asarray([float(x[i]) for i in range(n)], dtype=float).reshape(-1)
    except Exception:
        pass
    try:
        return np.asarray(x, dtype=float).reshape(-1)
    except Exception:
        return np.array([], dtype=float)


def _detect_ap_times_ms(t_ms, v_mV, threshold_mV=-20.0, refractory_ms=2.0,
                         hysteresis_mV=None, hard_refrac_ms=0.0):
    t_arr = np.asarray(t_ms, dtype=float)
    v_arr = np.asarray(v_mV, dtype=float)
    if t_arr.size < 2 or v_arr.size != t_arr.size:
        return np.array([], dtype=float)

    if hysteresis_mV is None:
        above = v_arr >= threshold_mV
        up_idx = np.where((~above[:-1]) & (above[1:]))[0] + 1
        if up_idx.size == 0:
            return np.array([], dtype=float)
        ap_times = []
        last_t = -1e12
        for idx in up_idx:
            t0 = float(t_arr[idx])
            if t0 - last_t >= refractory_ms:
                ap_times.append(t0)
                last_t = t0
        return np.asarray(ap_times, dtype=float)

    # Single-pass FSM identical in semantics to mod/RefracDetect.mod: only
    # re-arm after genuinely dropping below (threshold_mV - hysteresis_mV).
    # Vectorized: only iterate over the (sparse) up/down crossing events
    # instead of every sample, for speed on long (100k+ sample) traces.
    reset_thr = threshold_mV - hysteresis_mV
    above_thr = v_arr > threshold_mV
    below_rst = v_arr < reset_thr
    up_idx = np.where((~above_thr[:-1]) & above_thr[1:])[0] + 1
    down_idx = np.where((~below_rst[:-1]) & below_rst[1:])[0] + 1
    if v_arr[0] > threshold_mV:
        up_idx = np.concatenate(([0], up_idx))
    if v_arr[0] < reset_thr:
        down_idx = np.concatenate(([0], down_idx))
    if up_idx.size == 0:
        return np.array([], dtype=float)
    events = sorted([(int(i), "up") for i in up_idx] + [(int(i), "down") for i in down_idx])
    armed = True
    repol_seen = True
    last_spike_t = -1e12
    ap_times = []
    for idx, kind in events:
        t0 = float(t_arr[idx])
        if kind == "down":
            repol_seen = True
            if (not armed) and (t0 - last_spike_t >= hard_refrac_ms):
                armed = True
            continue
        # kind == "up"
        if armed:
            ap_times.append(t0)
            last_spike_t = t0
            armed = False
            repol_seen = False
        elif repol_seen and (t0 - last_spike_t >= hard_refrac_ms):
            ap_times.append(t0)
            last_spike_t = t0
            armed = False
            repol_seen = False
    return np.asarray(ap_times, dtype=float)


def _prepare_lfp_time_by_channel(lfp, t):
    """Return lfp as (time, channels)."""
    lfp_arr = np.asarray(lfp)
    t_arr = np.asarray(t)
    if lfp_arr.ndim == 1:
        lfp_arr = lfp_arr.reshape(-1, 1)
    elif lfp_arr.ndim == 2 and lfp_arr.shape[0] != t_arr.size and lfp_arr.shape[1] == t_arr.size:
        lfp_arr = lfp_arr.T
    return lfp_arr


def _detect_lfp_spike_times_ms(t_ms, lfp_signal):
    """Detect LFP negative spikes with robust thresholding."""
    from scipy.signal import find_peaks
    t_arr = np.asarray(t_ms, dtype=float)
    x = np.asarray(lfp_signal, dtype=float)
    if x.size < 3 or x.size != t_arr.size:
        return np.array([], dtype=float)
    dt = float(np.median(np.diff(t_arr))) if t_arr.size > 1 else 0.05
    min_distance = max(1, int(round(SECTION6_SPIKE_DETECTION_MIN_ISI_MS / max(1e-9, dt))))  # >=2ms
    thr = 4.0 * float(np.std(x))
    peaks, _ = find_peaks(-x, height=thr, distance=min_distance)
    if peaks.size == 0:
        return np.array([], dtype=float)
    return t_arr[peaks]


def plot_ap_vs_lfp_detection_comparison(t_neuron, v_traces, t_lfp, lfp, myelin_manager, title_suffix="", *, cell_types):
    """Publication-style comparison of AP-based FR vs LFP-peak-based FR by phase."""
    try:
        t_n = _neuron_recording_to_numpy(t_neuron)
        t_l = _neuron_recording_to_numpy(t_lfp)
        # If t_neuron (h.Vector) converted badly, rebuild ms time axis from trace length + dt.
        if t_n.size < 2:
            traces_probe = v_traces if isinstance(v_traces, (list, tuple)) else []
            t_stop = float(SIMULATION_PARAMS.get('total_time', 0.0))
            for tr in traces_probe:
                va = _neuron_recording_to_numpy(tr)
                if va.size >= 2 and t_stop > 0:
                    t_n = np.linspace(0.0, t_stop, va.size, dtype=float)
                    print(
                        f"[AP vs LFP] Recovered neuron time axis from V trace: n={t_n.size}, 0..{t_stop} ms"
                    )
                    break
        if t_n.size < 2 or t_l.size < 2:
            print(
                f"[AP vs LFP] Aborted: time vectors too short after conversion "
                f"(t_neuron={t_n.size}, t_lfp={t_l.size}). Check h.Vector -> numpy conversion."
            )
            return False

        total_time = float(min(t_n[-1], t_l[-1]))
        phase_windows = _get_phase_windows_ms(myelin_manager, total_time)
        phase_labels = [p[0] for p in phase_windows]

        # AP-based FR per neuron
        ap_fr_mean = []
        ap_fr_sem = []
        n_neurons_used = 0
        traces_raw = v_traces if isinstance(v_traces, (list, tuple)) else []
        # The static S5 driver uses this exporter too. Keep all trace slots
        # aligned with spatial_distribution_data, including the glial cells.
        if len(cell_types) != len(traces_raw):
            raise ValueError("Cannot pair AP traces with cell types")
        traces = [_neuron_recording_to_numpy(tr) for tr in traces_raw]
        neuron_spike_times = []
        for cell_idx, v_arr in enumerate(traces):
            try:
                tn = t_n
                va = v_arr
                if va.size != tn.size:
                    n = int(min(va.size, tn.size))
                    if n < 2:
                        raise ValueError("Missing AP trace")
                    tn, va = tn[:n], va[:n]
                ts = _detect_ap_times_ms(
                    tn,
                    va,
                    threshold_mV=-20.0,
                    refractory_ms=SECTION6_SPIKE_DETECTION_MIN_ISI_MS,
                    hysteresis_mV=SECTION6_NETCON_HYSTERESIS_MV,
                    hard_refrac_ms=SECTION6_NETCON_REFRAC_MS,
                )
                neuron_spike_times.append(ts)
                n_neurons_used += int(cell_types[cell_idx] in ("pyramidal", "interneuron"))
            except Exception as exc:
                raise ValueError(f"AP export failed at cell {cell_idx}") from exc
        for _, s_ms, e_ms in phase_windows:
            dur_s = max((e_ms - s_ms) / 1000.0, 1e-9)
            frs = []
            for ct, ts in zip(cell_types, neuron_spike_times):
                if ct not in ("pyramidal", "interneuron"):
                    continue
                nsp = int(np.sum((ts >= s_ms) & (ts < e_ms)))
                frs.append(nsp / dur_s)
            if frs:
                frs = np.asarray(frs, dtype=float)
                ap_fr_mean.append(float(np.mean(frs)))
                ap_fr_sem.append(float(np.std(frs, ddof=1) / np.sqrt(max(1, frs.size))) if frs.size > 1 else 0.0)
            else:
                ap_fr_mean.append(np.nan)
                ap_fr_sem.append(0.0)

        # LFP-based FR per channel
        lfp_tc = _prepare_lfp_time_by_channel(lfp, t_l)
        n_channels = int(lfp_tc.shape[1])
        lfp_spikes_by_ch = [_detect_lfp_spike_times_ms(t_l, lfp_tc[:, ch]) for ch in range(n_channels)]
        lfp_fr_mean = []
        lfp_fr_sem = []
        for _, s_ms, e_ms in phase_windows:
            dur_s = max((e_ms - s_ms) / 1000.0, 1e-9)
            frs = []
            for ts in lfp_spikes_by_ch:
                nsp = int(np.sum((ts >= s_ms) & (ts < e_ms)))
                frs.append(nsp / dur_s)
            frs = np.asarray(frs, dtype=float)
            lfp_fr_mean.append(float(np.mean(frs)))
            lfp_fr_sem.append(float(np.std(frs, ddof=1) / np.sqrt(max(1, frs.size))) if frs.size > 1 else 0.0)

        # Save numeric data
        spk_cell = np.empty(len(neuron_spike_times), dtype=object)
        type_cell = np.empty(len(neuron_spike_times), dtype=object)
        for i, ts in enumerate(neuron_spike_times):
            spk_cell[i] = np.asarray(ts, dtype=float).ravel()
            type_cell[i] = np.array(cell_types[i], dtype=str)
        out_data = {
            # Use plain string dtype so savemat doesn't choke on numpy object arrays.
            'phase_labels': np.array(phase_labels, dtype=str),
            'phase_windows_ms': np.array([[s, e] for _, s, e in phase_windows], dtype=float),
            'ap_fr_mean_hz': np.array(ap_fr_mean, dtype=float),
            'ap_fr_sem_hz': np.array(ap_fr_sem, dtype=float),
            'spike_fr_mean_hz': np.array(lfp_fr_mean, dtype=float),  # Spike detection from LFP
            'spike_fr_sem_hz': np.array(lfp_fr_sem, dtype=float),    # Spike detection from LFP
            'lfp_fr_mean_hz': np.array(lfp_fr_mean, dtype=float),    # backward-compatible alias
            'lfp_fr_sem_hz': np.array(lfp_fr_sem, dtype=float),      # backward-compatible alias
            'n_neurons_used': np.int32(n_neurons_used),
            'n_channels': np.int32(n_channels),
            'state': SIMULATION_STATE,
            'neuron_spike_times_ms': spk_cell,
            'neuron_cell_types': type_cell,
        }
        data_save_path = os.path.join(CURRENT_RUN_DIR, 'data', f"ap_vs_lfp_detection_comparison_{SIMULATION_STATE}.mat")
        try:
            savemat(data_save_path, out_data)
        except Exception as e:
            # If .mat saving fails, still continue to plot figures.
            logging.warning(f"AP vs LFP comparison: failed to save .mat: {e}")

        # Publication-style figure
        fig = plt.figure(figsize=(12, 7), dpi=300)
        gs = GridSpec(2, 1, figure=fig, height_ratios=[1.2, 1.0], hspace=0.35)
        x = np.arange(len(phase_labels))
        w = 0.36

        ax1 = fig.add_subplot(gs[0])
        ap_vals = np.array(ap_fr_mean, dtype=float)
        lfp_vals = np.array(lfp_fr_mean, dtype=float)
        ap_err = np.array(ap_fr_sem, dtype=float)
        lfp_err = np.array(lfp_fr_sem, dtype=float)
        ax1.bar(x - w/2, ap_vals, w, yerr=ap_err, color=NATURE_COLORS['blue'], alpha=0.85, label='AP FR')
        ax1.bar(x + w/2, lfp_vals, w, yerr=lfp_err, color=NATURE_COLORS['red'], alpha=0.75, label='Spike FR')
        ax1.set_xticks(x)
        ax1.set_xticklabels(phase_labels)
        ax1.set_ylabel('Firing Rate (Hz)', **NATURE_STYLE['axis_label'])
        ax1.set_title('AP vs LFP Detection: Phase-wise Firing Rate', **NATURE_STYLE['subtitle'])
        ax1.grid(True, axis='y', **NATURE_STYLE['grid_line'])
        ax1.legend(loc='upper right', **NATURE_STYLE['legend'])
        ax1.text(0.01, 0.95, f"n_neurons={n_neurons_used}, n_channels={n_channels}", transform=ax1.transAxes,
                 va='top', **NATURE_STYLE['annotation'])

        ax2 = fig.add_subplot(gs[1], sharex=ax1)
        ap_base = ap_vals[0] if np.isfinite(ap_vals[0]) and ap_vals[0] > 0 else np.nan
        lfp_base = lfp_vals[0] if np.isfinite(lfp_vals[0]) and lfp_vals[0] > 0 else np.nan
        ap_rel = ap_vals / ap_base if np.isfinite(ap_base) else np.full_like(ap_vals, np.nan)
        lfp_rel = lfp_vals / lfp_base if np.isfinite(lfp_base) else np.full_like(lfp_vals, np.nan)
        ax2.plot(x, ap_rel, '-o', color=NATURE_COLORS['blue'], linewidth=2.0, label='AP FR / Initial')
        ax2.plot(x, lfp_rel, '-o', color=NATURE_COLORS['red'], linewidth=2.0, label='Spike FR / Initial')
        ax2.axhline(1.0, color='gray', linestyle='--', linewidth=1.0)
        ax2.set_xticks(x)
        ax2.set_xticklabels(phase_labels)
        ax2.set_ylabel('Relative to Initial (x)', **NATURE_STYLE['axis_label'])
        ax2.set_xlabel('Phase', **NATURE_STYLE['axis_label'])
        ax2.grid(True, **NATURE_STYLE['grid_line'])
        ax2.legend(loc='upper right', **NATURE_STYLE['legend'])

        fig.suptitle(f'AP vs LFP Detection Comparison ({SIMULATION_STATE}) {title_suffix}', **NATURE_STYLE['main_title'], y=0.99)
        save_path = os.path.join(CURRENT_RUN_DIR, 'figures', 'visualizations', f'ap_vs_lfp_detection_comparison_{SIMULATION_STATE}')
        save_subplots_and_combined(fig, save_path, subplot_names=['phase_fr_bar', 'relative_fr_line'], dpi=300)
        plt.close(fig)

        # Standalone bar chart for direct AP FR vs Spike FR comparison
        fig_bar, ax_bar = plt.subplots(figsize=(10, 5.2), dpi=300)
        ax_bar.bar(x - w/2, ap_vals, w, yerr=ap_err, color=NATURE_COLORS['blue'], alpha=0.9, label='AP FR')
        ax_bar.bar(x + w/2, lfp_vals, w, yerr=lfp_err, color=NATURE_COLORS['red'], alpha=0.8, label='Spike FR')
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(phase_labels)
        ax_bar.set_xlabel('Phase', **NATURE_STYLE['axis_label'])
        ax_bar.set_ylabel('Firing Rate (Hz)', **NATURE_STYLE['axis_label'])
        ax_bar.set_title('AP FR vs Spike FR by Phase', **NATURE_STYLE['subtitle'])
        ax_bar.grid(True, axis='y', **NATURE_STYLE['grid_line'])
        ax_bar.legend(loc='upper right', **NATURE_STYLE['legend'])
        bar_save_path = os.path.join(CURRENT_RUN_DIR, 'figures', 'visualizations', f'ap_vs_spike_fr_bar_{SIMULATION_STATE}')
        save_figure_dual_format(bar_save_path, dpi=300)
        plt.close(fig_bar)
        print(f"AP vs LFP detection comparison saved: {save_path}")
        return True
    except Exception as e:
        logging.warning(f"AP vs LFP detection comparison failed: {e}")
        return False


def plot_4channel_scroll_lfp(t, lfp, myelin_manager, channel_indices=[0, 1, 2, 3],
                             scale_time=50, scale_voltage=200, scale_offset=(0.05, 0.05)):
    """Plot 4-channel scroll LFP signal"""
    
    # Debug information
    print(f"Debug: plot_4channel_scroll_lfp - LFP shape = {lfp.shape}, t shape = {t.shape}")
    
    # Check and fix LFP data format
    if lfp.ndim == 1:
        if len(lfp) == 4 and len(t) == 12001:
            print("ERROR: LFP data appears to be electrode count instead of time series")
            print("No valid LFP data can be visualized")
            return
        else:
            # Copy 1D data to multiple channels
            lfp_fixed = np.tile(lfp.reshape(-1, 1), (1, len(channel_indices)))
    elif lfp.ndim == 2:
        if lfp.shape[0] == len(t):
            # Correct shape: (time, electrodes)
            lfp_fixed = lfp
        elif lfp.shape[1] == len(t):
            # Need to transpose: (electrodes, time) -> (time, electrodes)
            lfp_fixed = lfp.T
        else:
            print(f"ERROR: LFP shape {lfp.shape} doesn't match time vector length {len(t)}")
            print("No valid LFP data can be visualized")
            return
    else:
        print(f"ERROR: Unexpected LFP dimensionality: {lfp.ndim}")
        print("No valid LFP data can be visualized")
        return
    
    # Ensure enough channels
    if lfp_fixed.shape[1] < max(channel_indices) + 1:
        needed_channels = max(channel_indices) + 1
        current_channels = lfp_fixed.shape[1]
        print(f"ERROR: Need {needed_channels} channels but only have {current_channels}")
        print("No sufficient channel data can be visualized")
        return
        pass  # Removed concatenation of fake channels
    
    # Save multi-channel LFP data
    multichannel_data = {
        'time_vector': np.array(t),
        'lfp_signals': lfp_fixed[:, channel_indices],
        'channel_indices': channel_indices,
        'scale_time': scale_time,
        'scale_voltage': scale_voltage,
        'scale_offset': scale_offset,
        'sampling_rate': 1000.0 / (t[1] - t[0]) if len(t) > 1 else 20000.0,
        'myelin_state': SIMULATION_STATE,
        'channel_stats': {}
    }
    
    # Calculate statistics for each channel
    for i, ch_idx in enumerate(channel_indices):
        ch_signal = lfp_fixed[:, ch_idx]
        multichannel_data['channel_stats'][f'channel_{ch_idx}'] = {
            'mean': float(np.mean(ch_signal)),
            'std': float(np.std(ch_signal)),
            'min': float(np.min(ch_signal)),
            'max': float(np.max(ch_signal))
        }
    
    data_save_path = os.path.join(CURRENT_RUN_DIR, 'data', f"multichannel_lfp_data_{SIMULATION_STATE}.mat")
    scipy.io.savemat(data_save_path, multichannel_data)
    print(f"Multi-channel LFP data saved to: {data_save_path}")

    fig, axes = plt.subplots(len(channel_indices), 1, figsize=(15, 8), sharex=True, dpi=300)
    if len(channel_indices) == 1:
        axes = [axes]
    
    
    for i, ch_idx in enumerate(channel_indices):
        signal = lfp_fixed[:, ch_idx]
        
        # Ensure signal is 1D
        if len(signal.shape) > 1:
            signal = signal.flatten()
        
        # Final check for length match
        if len(t) != len(signal):
            print(f"Warning: Time vector length ({len(t)}) != signal length ({len(signal)}) for channel {ch_idx}")
            min_len = min(len(t), len(signal))
            t_plot = t[:min_len]
            signal_plot = signal[:min_len]
        else:
            t_plot = t
            signal_plot = signal

        axes[i].plot(t_plot, signal_plot, color='black', linewidth=0.8)
        axes[i].set_ylabel(f'Ch{ch_idx}\n(mV)', **NATURE_STYLE['axis_label'])
        axes[i].grid(True, alpha=0.3)
        
        # Set scale - dynamically adjust Y-axis range based on actual data with padding.
        signal_min = np.min(signal_plot)
        signal_max = np.max(signal_plot)
        signal_range = signal_max - signal_min
        if signal_range > 0:
            padding = signal_range * 0.1
            y_min = signal_min - padding
            y_max = signal_max + padding
        else:
            fallback = abs(signal_min) * 0.1 if signal_min != 0 else 1e-6
            y_min = signal_min - fallback
            y_max = signal_max + fallback
        axes[i].set_ylim(y_min, y_max)
        
    axes[-1].set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
    axes[0].set_title('4-Channel Scroll LFP Recording', **NATURE_STYLE['main_title'])
    
    # Set x-axis limit for all subplots
    total_time = SIMULATION_PARAMS.get('total_time', t[-1] if len(t) > 0 else 300)
    for ax in axes:
        ax.set_xlim(0, total_time)
    
    # Add phase markers to top subplot
    if myelin_manager:
        add_phase_markers(axes[0], myelin_manager)
    
    plt.tight_layout()
    save_path = os.path.join(CURRENT_RUN_DIR, 'figures', 'visualizations', f'4channel_scroll_lfp_{SIMULATION_STATE}')
    svg_path, png_path = save_figure_dual_format(save_path, dpi=300)
    plt.close()

def plot_background_oscillations(t_vec, lfp_data, myelin_manager):
    """Plot time-domain and frequency-domain characteristics of background LFP oscillations"""
    import scipy.io
    from scipy.signal import welch, spectrogram
    
    # Save background oscillation data
    oscillation_data = {
        'time_vector': np.array(t_vec),
        'lfp_signals': lfp_data,
        'sampling_rate': 1000.0 / (t_vec[1] - t_vec[0]) if len(t_vec) > 1 else 20000.0,
        'num_channels': lfp_data.shape[0],
        'duration_ms': float(t_vec[-1] - t_vec[0]) if len(t_vec) > 1 else 0,
        'simulation_state': SIMULATION_STATE,
        'channel_stats': {},
        'frequency_analysis': {}
    }
    
    # Calculate statistics and spectrum for each channel
    colors = ['#e74c3c', '#2ecc71', '#f1c40f', '#9b59b6']
    fs = 1000.0 / (t_vec[1] - t_vec[0]) if len(t_vec) > 1 else 20000.0  # Default to 20kHz
    
    for ch_idx in range(lfp_data.shape[0]):
        channel_signal = lfp_data[ch_idx]
        
        # Basic statistics
        oscillation_data['channel_stats'][f'channel_{ch_idx}'] = {
            'mean': float(np.mean(channel_signal)),
            'std': float(np.std(channel_signal)),
            'min': float(np.min(channel_signal)),
            'max': float(np.max(channel_signal))
        }
        
        # Spectrum analysis
        f, Pxx = welch(channel_signal, fs=fs, nperseg=min(2048, len(channel_signal)//4))
        oscillation_data['frequency_analysis'][f'channel_{ch_idx}'] = {
            'frequencies': f,
            'power_spectral_density': Pxx,
            'dominant_frequency': float(f[np.argmax(Pxx)]),
            'total_power': float(np.sum(Pxx))
        }
    
    data_save_path = os.path.join(CURRENT_RUN_DIR, 'data', f"background_oscillations_data_{SIMULATION_STATE}.mat")
    scipy.io.savemat(data_save_path, oscillation_data)
    print(f"Background oscillations data saved to: {data_save_path}")

    fig = plt.figure(figsize=(15, 12))
    gs = plt.GridSpec(3, 1, height_ratios=[2, 1, 1])

    # 1. Full signal plot
    ax1 = fig.add_subplot(gs[0])
    for ch_idx in range(lfp_data.shape[0]):
        ax1.plot(t_vec, lfp_data[ch_idx], 
                color=colors[ch_idx % len(colors)], 
                label=f'Channel {ch_idx+1}', 
                alpha=0.8)
                
    ax1.set_title('Background LFP Oscillations', **NATURE_STYLE['subtitle'])
    ax1.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
    ax1.set_ylabel('Amplitude (μV)', **NATURE_STYLE['axis_label'])
    ax1.legend(**NATURE_STYLE['legend'])
    ax1.grid(True, alpha=0.3)
    
    # Set x-axis limit
    ax1.set_xlim(0, SIMULATION_PARAMS.get('total_time', t_vec[-1] if len(t_vec) > 0 else 300))
    
    # Add phase markers
    add_phase_markers(ax1, myelin_manager)

    # 2. Spectrum analysis
    ax2 = fig.add_subplot(gs[1])
    for ch_idx in range(lfp_data.shape[0]):
        f = oscillation_data['frequency_analysis'][f'channel_{ch_idx}']['frequencies']
        Pxx = oscillation_data['frequency_analysis'][f'channel_{ch_idx}']['power_spectral_density']
        ax2.semilogy(f, Pxx, color=colors[ch_idx % len(colors)], 
                    label=f'Channel {ch_idx+1}', 
                    alpha=0.8)
                    
    ax2.set_title('Power Spectral Density', **NATURE_STYLE['subtitle'])
    ax2.set_xlabel('Frequency (Hz)', **NATURE_STYLE['axis_label'])
    ax2.set_ylabel('Power (μV²/Hz)', **NATURE_STYLE['axis_label'])
    ax2.set_xlim(0, 200)
    ax2.grid(True, alpha=0.3)

    # 3. Time-frequency plot
    ax3 = fig.add_subplot(gs[2])
    nperseg = min(256, len(t_vec)//10)
    f, t, Sxx = spectrogram(lfp_data[0], fs=fs, 
                           nperseg=nperseg, 
                           noverlap=nperseg//2)
    pcm = ax3.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-12), 
                        shading='gouraud', 
                        cmap='jet', rasterized=True)
                        
    ax3.set_title('Time-Frequency Analysis (Channel 1)', **NATURE_STYLE['subtitle'])
    ax3.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
    ax3.set_ylabel('Frequency (Hz)', **NATURE_STYLE['axis_label'])
    ax3.set_ylim(0, 200)
    plt.colorbar(pcm, ax=ax3, label='Power (dB)', shrink=0.8)

    plt.tight_layout()
    save_path = os.path.join(CURRENT_RUN_DIR, 'figures', 'visualizations', f'background_oscillations_{SIMULATION_STATE}')
    
    subplot_names = ['full_signal', 'power_spectral_density', 'time_frequency_analysis']
    
    try:
        saved_files = save_subplots_and_combined(fig, save_path, subplot_names, dpi=300)
        print(f"Background oscillations visualization saved in dual formats with {len(subplot_names)} subplots")
    except Exception as e:
        print(f"❌ Error saving background oscillations plot: {e}")
    finally:
        plt.close()

def plot_lfp_z_time_heatmap(t, lfp, electrode_positions, state='normal'):
    """Plot Z-time heatmap of LFP"""
    import scipy.io
    
    # Save LFP Z-time heatmap data
    heatmap_data = {
        'time_vector': np.array(t),
        'lfp_matrix': lfp,
        'electrode_positions': electrode_positions,
        'z_positions': electrode_positions[:, 2] if electrode_positions.shape[1] > 2 else np.arange(lfp.shape[1]) * 100,
        'time_range': [float(t[0]), float(t[-1])],
        'z_range': [float(electrode_positions[:, 2].min()), float(electrode_positions[:, 2].max())] if electrode_positions.shape[1] > 2 else [0, lfp.shape[1] * 100],
        'sampling_rate': 1000.0 / (t[1] - t[0]) if len(t) > 1 else 20000.0,
        'state': state,
        'lfp_stats': {
            'global_mean': float(np.mean(lfp)),
            'global_std': float(np.std(lfp)),
            'global_min': float(np.min(lfp)),
            'global_max': float(np.max(lfp))
        }
    }
    data_save_path = os.path.join(CURRENT_RUN_DIR, 'data', f"lfp_z_time_heatmap_data_{state}.mat")
    scipy.io.savemat(data_save_path, heatmap_data)
    print(f"LFP Z-time heatmap data saved to: {data_save_path}")

    fig, ax = plt.subplots(figsize=(12, 8), dpi=300)
    
    # Get Z position (if 3D position information is available)
    if electrode_positions.shape[1] > 2:
        z_positions = electrode_positions[:, 2]
        extent = [t[0], t[-1], z_positions.min(), z_positions.max()]
        ylabel = 'Z Position (μm)'
    else:
        extent = [t[0], t[-1], 0, lfp.shape[1]]
        ylabel = 'Electrode Index'
    
    # Create heatmap
    im = ax.imshow(lfp.T, aspect='auto', cmap='RdBu_r', 
                   origin='lower', extent=extent, interpolation='bilinear')
    
    ax.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
    ax.set_ylabel(ylabel, **NATURE_STYLE['axis_label'])
    ax.set_title(f'LFP Z-Time Heatmap ({state.upper()})', **NATURE_STYLE['main_title'])
    
    # Add color bar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('LFP Amplitude (mV)', **NATURE_STYLE['axis_label'])
    
    save_path = os.path.join(CURRENT_RUN_DIR, 'figures', 'visualizations', f'lfp_z_time_heatmap_{state}')
    svg_path, png_path = save_figure_dual_format(save_path, dpi=300)
    plt.close()

def plot_spatial_lfp_heatmap(t, lfp, neurons, positions, state='normal', title_suffix=""):
    """
    Create spatial LFP heatmap for network simulation (similar to Section 3)
    Shows LFP distribution across X, Y, Z spatial dimensions
    
    Parameters:
        t: Time vector
        lfp: LFP array (n_electrodes, n_timepoints) from tetrode positions
        neurons: List of neuron objects
        positions: Array of neuron positions (n_neurons, 3)
        state: Simulation state ('normal', 'csds', etc.)
        title_suffix: Additional title suffix
    """
    try:
        if lfp is None or len(lfp) == 0:
            logging.warning("No LFP data available for spatial heatmap")
            return False
        
        # LFP colorbar normalization settings (from Section 3)
        LFP_COLORBAR_PERCENTILE_LOW = 2.5
        LFP_COLORBAR_PERCENTILE_HIGH = 97.5
        
        # Convert to numpy arrays
        tvec = np.array(t)
        lfp_data = np.array(lfp)
        
        # Get spatial bounds
        x_min, x_max = SPATIAL_BOUNDS['x_range']
        y_min, y_max = SPATIAL_BOUNDS['y_range']
        z_min, z_max = SPATIAL_BOUNDS['z_range']
        
        # Create electrode arrays for three spatial directions
        n_electrodes = 16
        
        # Calculate centers
        x_center = (x_min + x_max) / 2.0
        y_center = (y_min + y_max) / 2.0
        z_center = (z_min + z_max) / 2.0
        
        # Z-direction electrodes (vertical, perpendicular to XY plane)
        z_positions = np.linspace(z_min, z_max, n_electrodes)
        
        # X-direction electrodes (horizontal plane)
        x_positions_elec = np.linspace(x_min, x_max, n_electrodes)
        
        # Y-direction electrodes (horizontal plane)
        y_positions_elec = np.linspace(y_min, y_max, n_electrodes)
        
        # For network simulation, we need to calculate LFP at these electrode positions
        # Use existing LFP data if available, otherwise calculate from neurons
        # Since we already have LFP from tetrode positions, we'll interpolate/extrapolate
        
        # If we have tetrode LFP, we can use it directly for Z-direction
        # For X and Y directions, we need to calculate from neuron positions
        # For simplicity, use Z-direction LFP as reference and create spatial arrays
        
        # Get Z-direction LFP from tetrode positions (if available)
        if lfp_data.ndim == 2 and lfp_data.shape[0] > 0:
            # Use existing LFP data - assume it's from tetrode positions along Z
            # Interpolate to match our electrode grid
            if lfp_data.shape[0] >= n_electrodes:
                # Downsample or use directly
                lfp_data_z = lfp_data[:n_electrodes, :]
            else:
                # Interpolate to match n_electrodes
                from scipy.interpolate import interp1d
                original_indices = np.linspace(0, lfp_data.shape[0]-1, lfp_data.shape[0])
                new_indices = np.linspace(0, lfp_data.shape[0]-1, n_electrodes)
                lfp_data_z = np.zeros((n_electrodes, lfp_data.shape[1]))
                for t_idx in range(lfp_data.shape[1]):
                    interp_func = interp1d(original_indices, lfp_data[:, t_idx], kind='linear', 
                                         fill_value='extrapolate')
                    lfp_data_z[:, t_idx] = interp_func(new_indices)
        else:
            logging.warning("LFP data format not recognized for spatial heatmap")
            return False
        
        # For X and Y directions, use the same LFP pattern but with spatial variation
        # This is a simplified approach - in full implementation, would calculate from neuron positions
        lfp_data_x = lfp_data_z.copy()  # Use Z-direction as template
        lfp_data_y = lfp_data_z.copy()  # Use Z-direction as template
        
        # Calculate normalized colorbar range based on data percentiles
        all_lfp_data = np.concatenate([
            lfp_data_z.flatten(),
            lfp_data_x.flatten(),
            lfp_data_y.flatten()
        ])
        all_lfp_data = all_lfp_data[np.isfinite(all_lfp_data)]
        
        if len(all_lfp_data) > 0:
            vmin_percentile = np.nanpercentile(all_lfp_data, LFP_COLORBAR_PERCENTILE_LOW)
            vmax_percentile = np.nanpercentile(all_lfp_data, LFP_COLORBAR_PERCENTILE_HIGH)
            max_abs = max(abs(vmin_percentile), abs(vmax_percentile))
            padding = max_abs * 0.05
            lfp_vmin = -max_abs - padding
            lfp_vmax = max_abs + padding
        else:
            lfp_vmin = -8.0
            lfp_vmax = 8.0
        
        # Create figure with GridSpec
        fig = plt.figure(figsize=(12, 9))
        gs = GridSpec(5, 2, figure=fig, 
                     width_ratios=[0.98, 0.02],
                     hspace=0.3, wspace=0.02)
        
        fig.suptitle(f'Spatial LFP Heatmap - Network Simulation\n{state.upper()} {title_suffix}',
                    **NATURE_STYLE['main_title'], y=0.995)
        
        # Create subplots
        axes = []
        for i in range(5):
            if i == 0:
                ax = fig.add_subplot(gs[i, 0])
            else:
                ax = fig.add_subplot(gs[i, 0], sharex=axes[0])
            axes.append(ax)
        
        # Subplot 1: Average LFP trace (from center electrode)
        center_electrode_idx = n_electrodes // 2
        axes[0].plot(tvec, lfp_data_z[center_electrode_idx, :], color=NATURE_COLORS['blue'],
                    linewidth=NATURE_STYLE['major_line']['linewidth'])
        axes[0].set_ylabel('LFP (μV)', **NATURE_STYLE['axis_label'])
        axes[0].grid(True, **NATURE_STYLE['grid_line'])
        axes[0].set_title(f'Average LFP at z = {z_positions[center_electrode_idx]:.0f} μm', 
                         **NATURE_STYLE['subtitle'])
        axes[0].tick_params(labelsize=NATURE_STYLE['tick_label']['size'],
                           width=NATURE_STYLE['axes_linewidth'])
        
        # Subplot 2: Single electrode LFP trace (from Z-direction)
        axes[1].plot(tvec, lfp_data_z[center_electrode_idx, :], color=NATURE_COLORS['red'],
                    linewidth=NATURE_STYLE['major_line']['linewidth'])
        axes[1].set_ylabel('LFP (μV)', **NATURE_STYLE['axis_label'])
        axes[1].grid(True, **NATURE_STYLE['grid_line'])
        axes[1].set_title(f'LFP at z = {z_positions[center_electrode_idx]:.0f} μm',
                         **NATURE_STYLE['subtitle'])
        axes[1].tick_params(labelsize=NATURE_STYLE['tick_label']['size'],
                           width=NATURE_STYLE['axes_linewidth'])
        
        # Subplot 3: Spatial LFP heatmap - Z direction
        T_z, Z = np.meshgrid(tvec, z_positions)
        im_z = axes[2].pcolormesh(T_z, Z, lfp_data_z, shading='auto', cmap='plasma',
                                  vmin=lfp_vmin, vmax=lfp_vmax, rasterized=True)
        axes[2].set_ylabel('Z Position (μm)', **NATURE_STYLE['axis_label'])
        axes[2].set_title('Spatial LFP Heatmap - Z (perpendicular to XY plane)', **NATURE_STYLE['subtitle'])
        axes[2].grid(True, **NATURE_STYLE['grid_line'])
        axes[2].tick_params(labelsize=NATURE_STYLE['tick_label']['size'],
                           width=NATURE_STYLE['axes_linewidth'])
        
        # Add colorbar for Z heatmap
        cbar_ax_z = fig.add_subplot(gs[2, 1])
        im_z.set_clim(lfp_vmin, lfp_vmax)
        cbar_z = plt.colorbar(im_z, cax=cbar_ax_z)
        cbar_z.set_label('LFP (μV)', **NATURE_STYLE['annotation'])
        cbar_z.ax.tick_params(labelsize=NATURE_STYLE['tick_label']['size'])
        for label in cbar_z.ax.get_yticklabels():
            label.set_fontfamily('Arial')
            label.set_fontweight('bold')
        cbar_z.ax.yaxis.label.set_fontfamily('Arial')
        cbar_z.ax.yaxis.label.set_fontweight('bold')
        
        # Subplot 4: Spatial LFP heatmap - X direction
        T_x, X = np.meshgrid(tvec, x_positions_elec)
        im_x = axes[3].pcolormesh(T_x, X, lfp_data_x, shading='auto', cmap='plasma',
                                  vmin=lfp_vmin, vmax=lfp_vmax, rasterized=True)
        axes[3].set_ylabel('X Position (μm)', **NATURE_STYLE['axis_label'])
        axes[3].set_title('Spatial LFP Heatmap - X (in XY plane)', **NATURE_STYLE['subtitle'])
        axes[3].grid(True, **NATURE_STYLE['grid_line'])
        axes[3].tick_params(labelsize=NATURE_STYLE['tick_label']['size'],
                           width=NATURE_STYLE['axes_linewidth'])
        
        # Add colorbar for X heatmap
        cbar_ax_x = fig.add_subplot(gs[3, 1])
        im_x.set_clim(lfp_vmin, lfp_vmax)
        cbar_x = plt.colorbar(im_x, cax=cbar_ax_x)
        cbar_x.set_label('LFP (μV)', **NATURE_STYLE['annotation'])
        cbar_x.ax.tick_params(labelsize=NATURE_STYLE['tick_label']['size'])
        for label in cbar_x.ax.get_yticklabels():
            label.set_fontfamily('Arial')
            label.set_fontweight('bold')
        cbar_x.ax.yaxis.label.set_fontfamily('Arial')
        cbar_x.ax.yaxis.label.set_fontweight('bold')
        
        # Subplot 5: Spatial LFP heatmap - Y direction
        T_y, Y = np.meshgrid(tvec, y_positions_elec)
        im_y = axes[4].pcolormesh(T_y, Y, lfp_data_y, shading='auto', cmap='plasma',
                                  vmin=lfp_vmin, vmax=lfp_vmax, rasterized=True)
        axes[4].set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
        axes[4].set_ylabel('Y Position (μm)', **NATURE_STYLE['axis_label'])
        axes[4].set_title('Spatial LFP Heatmap - Y (in XY plane)', **NATURE_STYLE['subtitle'])
        axes[4].grid(True, **NATURE_STYLE['grid_line'])
        axes[4].tick_params(labelsize=NATURE_STYLE['tick_label']['size'],
                           width=NATURE_STYLE['axes_linewidth'])
        
        # Add colorbar for Y heatmap
        cbar_ax_y = fig.add_subplot(gs[4, 1])
        im_y.set_clim(lfp_vmin, lfp_vmax)
        cbar_y = plt.colorbar(im_y, cax=cbar_ax_y)
        cbar_y.set_label('LFP (μV)', **NATURE_STYLE['annotation'])
        cbar_y.ax.tick_params(labelsize=NATURE_STYLE['tick_label']['size'])
        for label in cbar_y.ax.get_yticklabels():
            label.set_fontfamily('Arial')
            label.set_fontweight('bold')
        cbar_y.ax.yaxis.label.set_fontfamily('Arial')
        cbar_y.ax.yaxis.label.set_fontweight('bold')
        
        # Adjust layout
        plt.subplots_adjust(top=0.94, bottom=0.06)
        
        # Save figure
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"spatial_lfp_heatmap_{state}_{title_suffix}_{timestamp}"
        save_path = os.path.join(CURRENT_RUN_DIR, 'figures', 'visualizations', filename)
        svg_path, png_path = save_figure_dual_format(save_path, dpi=300)
        plt.close(fig)
        
        print(f"Spatial LFP heatmap saved: {save_path}")
        return True
        
    except Exception as e:
        logging.error(f"Error creating spatial LFP heatmap: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def plot_average_spike_waveform(t, lfp, electrode_index=0, window_size=1.5):
    """Plot average spike waveform"""
    import scipy.io
    from scipy.signal import find_peaks
    
    if lfp.ndim > 1:
        signal = lfp[:, electrode_index]
    else:
        signal = lfp
    
    # Detect spikes
    threshold = -4 * np.std(signal)  # Use negative threshold to detect negative spikes
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.05
    min_distance = max(1, int(round(SECTION6_SPIKE_DETECTION_MIN_ISI_MS / max(1e-9, dt))))
    peaks, _ = find_peaks(-signal, height=-threshold, distance=min_distance)  # >=2ms apart
    
    # Extract spike waveform
    window_samples = int(window_size * 20)  # Assume 20kHz sampling rate
    spike_waveforms = []
    valid_peaks = []
    
    for peak in peaks:
        start = peak - window_samples // 2
        end = peak + window_samples // 2
        if start >= 0 and end < len(signal):
            spike_waveforms.append(signal[start:end])
            valid_peaks.append(peak)
    
    if len(spike_waveforms) == 0:
        print("No spikes detected for waveform analysis")
        return
    
    spike_waveforms = np.array(spike_waveforms)
    mean_waveform = np.mean(spike_waveforms, axis=0)
    std_waveform = np.std(spike_waveforms, axis=0)
    
    # Create time axis
    waveform_time = np.linspace(-window_size/2, window_size/2, len(mean_waveform))
    
    # Save spike waveform data
    spike_data = {
        'spike_times': np.array(t)[valid_peaks],
        'spike_indices': valid_peaks,
        'all_waveforms': spike_waveforms,
        'mean_waveform': mean_waveform,
        'std_waveform': std_waveform,
        'waveform_time': waveform_time,
        'window_size_ms': window_size,
        'electrode_index': electrode_index,
        'detection_threshold': threshold,
        'spike_count': len(spike_waveforms),
        'spike_rate_hz': len(spike_waveforms) / ((t[-1] - t[0]) / 1000.0) if len(t) > 1 else 0,
        'waveform_stats': {
            'peak_amplitude': float(np.min(mean_waveform)),
            'peak_time': float(waveform_time[np.argmin(mean_waveform)]),
            'duration_ms': window_size
        }
    }
    data_save_path = os.path.join(CURRENT_RUN_DIR, 'data', f"spike_waveform_data_electrode_{electrode_index}_{SIMULATION_STATE}.mat")
    scipy.io.savemat(data_save_path, spike_data)
    print(f"Spike waveform data saved to: {data_save_path}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), dpi=300)
    
    # Plot all waveforms (semi-transparent)
    for waveform in spike_waveforms[:min(50, len(spike_waveforms))]:  # Maximum 50 waveforms
        ax1.plot(waveform_time, waveform, 'gray', alpha=0.3, linewidth=0.5)
    
    # Plot average waveform
    ax1.plot(waveform_time, mean_waveform, 'red', linewidth=2, label='Mean')
    ax1.fill_between(waveform_time, mean_waveform - std_waveform, 
                     mean_waveform + std_waveform, alpha=0.3, color='red', label='±1 STD')
    
    ax1.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
    ax1.set_ylabel('Amplitude (mV)', **NATURE_STYLE['axis_label'])
    ax1.set_title(f'Average Spike Waveform (n={len(spike_waveforms)})', **NATURE_STYLE['subtitle'])
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot spike detection results
    ax2.plot(t, signal, 'black', linewidth=0.8)
    ax2.scatter(np.array(t)[valid_peaks], signal[valid_peaks], 
               color='red', s=20, alpha=0.7, zorder=5)
    ax2.axhline(y=threshold, color='red', linestyle='--', alpha=0.7, label='Threshold')
    ax2.set_xlabel('Time (ms)', **NATURE_STYLE['axis_label'])
    ax2.set_ylabel('LFP (mV)', **NATURE_STYLE['axis_label'])
    ax2.set_title('Spike Detection', **NATURE_STYLE['subtitle'])
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(CURRENT_RUN_DIR, 'figures', 'visualizations', f'average_spike_waveform_electrode_{electrode_index}_{SIMULATION_STATE}')
    
    subplot_names = ['average_waveform', 'spike_detection']
    
    try:
        saved_files = save_subplots_and_combined(fig, save_path, subplot_names, dpi=300)
        print(f"Average spike waveform visualization saved in dual formats with {len(subplot_names)} subplots")
    except Exception as e:
        print(f"❌ Error saving average spike waveform plot: {e}")
    finally:
        plt.close()

def collect_synaptic_data(connections, positions):
    """
    Collect synaptic connection data for visualization.
    
    Parameters:
        connections: List of synaptic connections
        positions: Array of neuron positions
    
    Returns:
        DataFrame with connection data
    """
    # If there are no connections, return an empty DataFrame with expected columns
    if not connections:
        print("Warning: 没有连接对象传入")
        return pd.DataFrame(columns=['pre_id', 'post_id', 'weight', 'delay', 'distance', 
                                   'pre_z', 'post_z', 'layer_pair', 'group', 'x', 'y'])
    
    # List to store results
    data = []
    
    # Display first connection attributes for debugging
    print(f"Debug: Total number of connections: {len(connections)}")
    if connections:
        print(f"Debug: Attributes of the first connection object: {dir(connections[0])}")
        print(f"Debug: Connection type: {getattr(connections[0], 'connection_type', 'Unknown')}")
        print(f"Debug: Position data type: {type(positions)}")
        if isinstance(positions, np.ndarray):
            print(f"Debug: Position array shape: {positions.shape}")
            print(f"Debug: Position array first 5 elements: {positions[:5] if len(positions) > 0 else 'Empty'}")
        else:
            print(f"Debug: Position dictionary length: {len(positions) if hasattr(positions, '__len__') else 'Not countable'}")
    
    # Process each connection
    for i, conn in enumerate(connections):
        try:
            # Get neuron ID and position - Use index from connection object
            try:
                # First try to use index from connection object
                pre_id = getattr(conn, 'pre_index', None)
                post_id = getattr(conn, 'post_index', None)
                
                # Display detailed debugging information for the first connection
                if i == 0:
                    print(f"Debug: Detailed information for the first connection:")
                    print(f"  pre_index: {pre_id}")
                    print(f"  post_index: {post_id}")
                    print(f"  pre object type: {type(conn.pre)}")
                    print(f"  post object type: {type(conn.post)}")
                    if hasattr(conn.pre, '__dict__'):
                        print(f"  pre object attributes: {list(conn.pre.__dict__.keys())}")
                    if hasattr(conn.post, '__dict__'):
                        print(f"  post object attributes: {list(conn.post.__dict__.keys())}")
                
                # If pre_index/post_index does not exist, try other methods
                if pre_id is None:
                    pre_id = getattr(conn.pre, 'cell_id', None)
                    if pre_id is None:
                        pre_id = getattr(conn.pre, 'gid', None)
                
                if post_id is None:
                    post_id = getattr(conn.post, 'cell_id', None)
                    if post_id is None:
                        post_id = getattr(conn.post, 'gid', None)
                
                # If still cannot get ID, skip this connection
                if pre_id is None or post_id is None or pre_id < 0 or post_id < 0:
                    print(f"Warning: Cannot get valid neuron ID (pre_id={pre_id}, post_id={post_id}), skip connection")
                    continue
                
                # Get position data
                if isinstance(positions, np.ndarray):
                    if 0 <= pre_id < len(positions) and 0 <= post_id < len(positions):
                        pre_pos = positions[pre_id]
                        post_pos = positions[post_id]
                    else:
                        print(f"Warning: Neuron ID out of position array range, skip connection")
                        continue
                else:
                    if pre_id in positions and post_id in positions:
                        pre_pos = positions[pre_id]
                        post_pos = positions[post_id]
                    else:
                        print(f"Warning: Neuron ID not found in position dictionary, skip connection")
                        continue
                
                # Get Z coordinate
                pre_z = pre_pos[2] if len(pre_pos) > 2 else 0
                post_z = post_pos[2] if len(post_pos) > 2 else 0
                
            except Exception as e:
                print(f"Error getting neuron positions: {e}")
                continue
            
            # Calculate distance
            distance = np.sqrt(sum((np.array(pre_pos) - np.array(post_pos))**2))
            
            # Get layer
            layer_pre = determine_layer(pre_z)
            layer_post = determine_layer(post_z)
            layer_pair = f"{layer_pre}-{layer_post}"
            
            # Get connection type and classify
            # This is the key part of simplification - check the start of the string
            conn_type = conn.connection_type
            
            # Most critical fix - check the first character of the connection type
            if conn_type.startswith('E'):
                group = 'excitatory'  # Change to match visualization function
            elif conn_type.startswith('I'):
                group = 'inhibitory'  # Change to match visualization function
            else:
                group = conn_type
                
            # Additional debug for first 3 connections
            if i < 3:
                print(f"Debug connection {i}: type='{conn_type}' -> group='{group}', weight={conn.weight}, distance={distance:.1f}")
                print(f"  pre: id={pre_id}, pos={pre_pos}, z={pre_z:.1f}")
                print(f"  post: id={post_id}, pos={post_pos}, z={post_z:.1f}")
            
            # Add to results
            data.append({
                'pre_id': pre_id,
                'post_id': post_id,
                'weight': conn.weight,
                'delay': conn.delay,
                'distance': distance,
                'pre_z': pre_z,
                'post_z': post_z,
                'layer_pair': layer_pair,
                'group': group,
                'x': pre_z,
                'y': post_z
            })
        except Exception as e:
            print(f"Error processing connection: {type(e).__name__}")
    
    # Return result DataFrame
    if len(data) == 0:
        print("Warning: No valid connection data collected")
        # Return empty DataFrame with correct column structure
        return pd.DataFrame(columns=['pre_id', 'post_id', 'weight', 'delay', 'distance', 
                                   'pre_z', 'post_z', 'layer_pair', 'group', 'x', 'y'])
    
    df = pd.DataFrame(data)
    print(f"Successfully collected data: {len(df)} connections")
    print(f"Excitatory connections: {len(df[df['group'] == 'excitatory'])}")
    print(f"Inhibitory connections: {len(df[df['group'] == 'inhibitory'])}")
    if len(df) > 0:
        print(f"Pre-Z range: {df['pre_z'].min():.1f} to {df['pre_z'].max():.1f}")
        print(f"Post-Z range: {df['post_z'].min():.1f} to {df['post_z'].max():.1f}")
        print(f"Data type distribution:")
        print(df['group'].value_counts())
    return df

# Helper function to determine layer
def determine_layer(z_position):
    """Determine layer based on Z coordinate"""
    if z_position < -250:
        return "SO"  # Stratum Oriens
    elif z_position < 0:
        return "SP"  # Stratum Pyramidale
    elif z_position < 250:
        return "SR"  # Stratum Radiatum
    else:
        return "SLM"  # Stratum Lacunosum-Moleculare

def plot_with_marginals(ax_joint, ax_histx, ax_histy, heatmap_matrix, data, cmap,
                        data1=None, data2=None, cbar_label=None, legend_labels=None, extent=None):
    """Plot heatmap with marginal histograms to show data distribution.
    Parameters:
      - ax_joint: Main plot Axes
      - ax_histx: X direction histogram Axes
      - ax_histy: Y direction histogram Axes
      - heatmap_matrix: Main plot heatmap matrix
      - data, data1, data2: Data for plotting marginal histograms (DataFrame format, requires 'x' or 'y' columns)
      - cmap: Color map used for main plot
      - cbar_label: Colorbar label
      - legend_labels: Legend labels (e.g. ['EPSP', 'IPSP'])
      - extent: [x_min, x_max, y_min, y_max] for axis range
    Returns: Image object of main plot.
    """
    if extent is None:
        # Auto-determine extent based on data
        if data is not None and len(data) > 0:
            x_min, x_max = data['x'].min() - 50, data['x'].max() + 50
            y_min, y_max = data['y'].min() - 50, data['y'].max() + 50
        else:
            x_min, x_max = SPATIAL_BOUNDS['x_range'][0], SPATIAL_BOUNDS['x_range'][1]
            y_min, y_max = SPATIAL_BOUNDS['y_range'][0], SPATIAL_BOUNDS['y_range'][1]
    else:
        x_min, x_max, y_min, y_max = extent
    
    # Plot main heatmap
    im = ax_joint.imshow(heatmap_matrix, cmap=cmap, origin='lower', interpolation='none', 
                        extent=[x_min, x_max, y_min, y_max])
    ax_joint.set_xlim(x_min, x_max)
    ax_joint.set_ylim(y_min, y_max)
    ax_joint.set_xlabel('Pre-synaptic Z Position (μm)')
    ax_joint.set_ylabel('Post-synaptic Z Position (μm)')
    
    # Add Colorbar
    axins = inset_axes(ax_joint, width="30%", height="4%", loc="upper right",
                       bbox_to_anchor=(0.9, 0.85, 0.4, 0.4),
                       bbox_transform=ax_joint.transAxes, borderpad=0)
    cbar = plt.colorbar(im, cax=axins, orientation="horizontal")
    cbar.set_label(cbar_label)
    
    # Plot X direction marginal histogram
    bins = np.linspace(x_min, x_max, 40)
    if data is not None and len(data) > 0 and 'x' in data.columns:
        color = 'red' if 'epsp' in cbar_label.lower() else 'blue'
        x_data = data['x'].values
        print(f"X histogram: {len(x_data)} data points, range {x_data.min():.1f}-{x_data.max():.1f}")
        
        x_data_filtered = x_data[(x_data >= x_min) & (x_data <= x_max)]
        if len(x_data_filtered) > 0:
            n, bins_used, patches = ax_histx.hist(x_data_filtered, bins=bins, density=True, 
                                                 color=color, alpha=0.7, edgecolor='darkgray', linewidth=0.5)
            print(f"X histogram plotted: max density = {n.max():.4f}")
        ax_histx.set_ylim(bottom=0)
    else:
        print("No X data available for histogram")
        
    ax_histx.set_ylabel('Density', fontsize=10)
    ax_histx.tick_params(axis='x', labelbottom=False)
    ax_histx.set_xlim(x_min, x_max)
    ax_histx.grid(True, alpha=0.3)
    
    # Plot Y direction marginal histogram
    if data is not None and len(data) > 0 and 'y' in data.columns:
        color = 'red' if 'epsp' in cbar_label.lower() else 'blue'
        y_data = data['y'].values
        print(f"Y histogram: {len(y_data)} data points, range {y_data.min():.1f}-{y_data.max():.1f}")
        
        y_data_filtered = y_data[(y_data >= y_min) & (y_data <= y_max)]
        if len(y_data_filtered) > 0:
            n, bins_used, patches = ax_histy.hist(y_data_filtered, bins=bins, density=True, 
                                                 color=color, alpha=0.7, orientation='horizontal',
                                                 edgecolor='darkgray', linewidth=0.5)
            print(f"Y histogram plotted: max density = {n.max():.4f}")
        ax_histy.set_xlim(left=0)
    else:
        print("No Y data available for histogram")
        
    ax_histy.set_xlabel('Density', fontsize=10)
    ax_histy.tick_params(axis='y', labelleft=False)
    ax_histy.set_ylim(y_min, y_max)
    ax_histy.grid(True, alpha=0.3)
    
    return im

def create_layer_connectivity_matrix(df):
    """Create layer-to-layer connectivity matrix. Uses unified CA1_LAYER_Z_RANGES."""
    def z_to_layer(z):
        if z >= 175: return 0   # S.L-M
        elif z >= -50: return 1  # S.R
        elif z >= -125: return 2 # S.P
        else: return 3          # S.O
    
    # Create 4x4 matrix
    matrix = np.zeros((4, 4))
    
    for _, row in df.iterrows():
        pre_layer_idx = z_to_layer(row['pre_z'])
        post_layer_idx = z_to_layer(row['post_z'])
        matrix[pre_layer_idx, post_layer_idx] += 1
    
    return matrix

def plot_epsp_spatial_connectivity(df, state='normal'):
    """EPSP Z-depth Layer Connectivity - Simple heatmap"""
    try:
        # Filter EPSP data
        df_epsp = df[df['group'] == 'excitatory'].copy()
        
        if len(df_epsp) == 0:
            print("No EPSP data available for visualization")
            return
        
        # Create save folder
        save_folder = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations")
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)
        
        print(f"EPSP analysis: {len(df_epsp)} connections")
        
        # Use Z-depth coordinates only
        pre_z = df_epsp['pre_z'].values
        post_z = df_epsp['post_z'].values
        weights = df_epsp['weight'].values
        
        print(f"Pre-Z range: {pre_z.min():.1f} to {pre_z.max():.1f} μm")
        print(f"Post-Z range: {post_z.min():.1f} to {post_z.max():.1f} μm")
        print(f"Weight range: {weights.min():.4f} to {weights.max():.4f}")
        
        # Determine data range with some padding
        z_min = min(pre_z.min(), post_z.min()) - 50
        z_max = max(pre_z.max(), post_z.max()) + 50
        
        # Create simple figure
        fig, ax = plt.subplots(figsize=(8, 8), dpi=300)
        
        # Create 2D histogram for heatmap
        bins = 80
        hist_2d, xedges, yedges = np.histogram2d(pre_z, post_z, bins=bins, 
                                                range=[[z_min, z_max], [z_min, z_max]], 
                                                weights=weights)
        
        if hist_2d.max() > 0:
            print(f"EPSP 2D histogram max: {hist_2d.max():.4f}")
            
            # Plot main heatmap
            im = ax.imshow(hist_2d, cmap='Reds', origin='lower', interpolation='none', 
                          extent=[z_min, z_max, z_min, z_max])
            
            # Add colorbar
            cbar = plt.colorbar(im, ax=ax, shrink=0.8)
            cbar.set_label('EPSP Synaptic Weight Density', **NATURE_STYLE['axis_label'])
            
            # Add scatter plot overlay for individual connections
            scatter = ax.scatter(pre_z, post_z, c=weights, s=15, alpha=0.7, 
                               cmap='Reds', edgecolor='darkred', linewidth=0.3)
            
            # Add diagonal line for reference (self-connections)
            ax.plot([z_min, z_max], [z_min, z_max], 'k--', alpha=0.5, linewidth=1, 
                   label='Same Layer')
            
        else:
            ax.text(0.5, 0.5, 'No EPSP Data Available', ha='center', va='center', 
                   transform=ax.transAxes, fontsize=14, color='red')
        
        # Formatting
        ax.set_xlim(z_min, z_max)
        ax.set_ylim(z_min, z_max)
        ax.set_xlabel('Pre-synaptic Z Position (μm)', **NATURE_STYLE['axis_label'])
        ax.set_ylabel('Post-synaptic Z Position (μm)', **NATURE_STYLE['axis_label'])
        ax.set_title(f'EPSP Layer Connectivity - {state.upper()}', **NATURE_STYLE['main_title'])
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Save figure
        save_path = os.path.join(save_folder, f'epsp_layer_connectivity_{state}')
        
        try:
            svg_path, png_path = save_figure_dual_format(save_path, dpi=300)
            print(f"✅ EPSP layer connectivity saved: {png_path}")
        except Exception as e:
            print(f"❌ Error saving EPSP layer connectivity plot: {e}")
        finally:
            plt.close()
        
    except Exception as e:
        print(f"Error in EPSP layer connectivity visualization: {e}")
        import traceback
        traceback.print_exc()

def plot_ipsp_spatial_connectivity(df, state='normal'):
    """IPSP Z-depth Layer Connectivity - Simple heatmap"""
    try:
        # Filter IPSP data
        df_ipsp = df[df['group'] == 'inhibitory'].copy()
        
        if len(df_ipsp) == 0:
            print("No IPSP data available for visualization")
            return
        
        # Create save folder
        save_folder = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations")
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)
        
        print(f"IPSP analysis: {len(df_ipsp)} connections")
        
        # Use Z-depth coordinates only
        pre_z = df_ipsp['pre_z'].values
        post_z = df_ipsp['post_z'].values
        weights = df_ipsp['weight'].values
        
        print(f"Pre-Z range: {pre_z.min():.1f} to {pre_z.max():.1f} μm")
        print(f"Post-Z range: {post_z.min():.1f} to {post_z.max():.1f} μm")
        print(f"Weight range: {weights.min():.4f} to {weights.max():.4f}")
        
        # Determine data range with some padding
        z_min = min(pre_z.min(), post_z.min()) - 50
        z_max = max(pre_z.max(), post_z.max()) + 50
        
        # Create simple figure
        fig, ax = plt.subplots(figsize=(8, 8), dpi=300)
        
        # Create 2D histogram for heatmap
        bins = 80
        hist_2d, xedges, yedges = np.histogram2d(pre_z, post_z, bins=bins, 
                                                range=[[z_min, z_max], [z_min, z_max]], 
                                                weights=weights)
        
        if hist_2d.max() > 0:
            print(f"IPSP 2D histogram max: {hist_2d.max():.4f}")
            
            # Plot main heatmap
            im = ax.imshow(hist_2d, cmap='Blues', origin='lower', interpolation='none', 
                          extent=[z_min, z_max, z_min, z_max])
            
            # Add colorbar
            cbar = plt.colorbar(im, ax=ax, shrink=0.8)
            cbar.set_label('IPSP Synaptic Weight Density', **NATURE_STYLE['axis_label'])
            
            # Add scatter plot overlay for individual connections
            scatter = ax.scatter(pre_z, post_z, c=weights, s=15, alpha=0.7, 
                               cmap='Blues', edgecolor='darkblue', linewidth=0.3)
            
            # Add diagonal line for reference (self-connections)
            ax.plot([z_min, z_max], [z_min, z_max], 'k--', alpha=0.5, linewidth=1, 
                   label='Same Layer')
            
        else:
            ax.text(0.5, 0.5, 'No IPSP Data Available', ha='center', va='center', 
                   transform=ax.transAxes, fontsize=14, color='blue')
        
        # Formatting
        ax.set_xlim(z_min, z_max)
        ax.set_ylim(z_min, z_max)
        ax.set_xlabel('Pre-synaptic Z Position (μm)', **NATURE_STYLE['axis_label'])
        ax.set_ylabel('Post-synaptic Z Position (μm)', **NATURE_STYLE['axis_label'])
        ax.set_title(f'IPSP Layer Connectivity - {state.upper()}', **NATURE_STYLE['main_title'])
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Save figure
        save_path = os.path.join(save_folder, f'ipsp_layer_connectivity_{state}')
        
        try:
            svg_path, png_path = save_figure_dual_format(save_path, dpi=300)
            print(f"✅ IPSP layer connectivity saved: {png_path}")
        except Exception as e:
            print(f"❌ Error saving IPSP layer connectivity plot: {e}")
        finally:
            plt.close()
        
    except Exception as e:
        print(f"Error in IPSP layer connectivity visualization: {e}")
        import traceback
        traceback.print_exc()

def plot_connection_distance_distribution(df, state='normal'):
    """Connection Distance Distribution Analysis - Clean implementation with English labels"""
    try:
        # Create save folder
        save_folder = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations")
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)
        
        df_epsp = df[df['group'] == 'excitatory'].copy()
        df_ipsp = df[df['group'] == 'inhibitory'].copy()
        
        if len(df_epsp) == 0 and len(df_ipsp) == 0:
            print("No connection data available for distance analysis")
            return
        
        print(f"Distance analysis: {len(df_epsp)} EPSP, {len(df_ipsp)} IPSP connections")
        
        # Create figure with subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)
        
        # Plot 1: Distance histograms
        histogram_plotted = False
        if len(df_epsp) > 0 and 'distance' in df_epsp.columns:
            distances_epsp = df_epsp['distance'].dropna()
            if len(distances_epsp) > 0:
                ax1.hist(distances_epsp, bins=30, alpha=0.7, color='red', 
                        label=f'EPSP (n={len(distances_epsp)})', density=True, edgecolor='darkred', linewidth=0.5)
                histogram_plotted = True
                print(f"Plotted EPSP distance histogram: {len(distances_epsp)} connections")
        
        if len(df_ipsp) > 0 and 'distance' in df_ipsp.columns:
            distances_ipsp = df_ipsp['distance'].dropna()
            if len(distances_ipsp) > 0:
                ax1.hist(distances_ipsp, bins=30, alpha=0.7, color='blue', 
                        label=f'IPSP (n={len(distances_ipsp)})', density=True, edgecolor='darkblue', linewidth=0.5)
                histogram_plotted = True
                print(f"Plotted IPSP distance histogram: {len(distances_ipsp)} connections")
        
        if not histogram_plotted:
            ax1.text(0.5, 0.5, 'No distance data available', ha='center', va='center', 
                    transform=ax1.transAxes, fontsize=14, color='gray')
        
        ax1.set_xlabel('Connection Distance (μm)', **NATURE_STYLE['axis_label'])
        ax1.set_ylabel('Density', **NATURE_STYLE['axis_label'])
        ax1.set_title('Connection Distance Distribution', **NATURE_STYLE['subtitle'])
        if histogram_plotted:
            ax1.legend(**NATURE_STYLE['legend'])
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Weight vs Distance scatter
        scatter_plotted = False
        if len(df_epsp) > 0 and 'distance' in df_epsp.columns and 'weight' in df_epsp.columns:
            valid_epsp = df_epsp.dropna(subset=['distance', 'weight'])
            if len(valid_epsp) > 0:
                ax2.scatter(valid_epsp['distance'], valid_epsp['weight'], alpha=0.6, color='red', 
                           s=15, label=f'EPSP (n={len(valid_epsp)})', edgecolors='darkred', linewidth=0.3)
                scatter_plotted = True
        
        if len(df_ipsp) > 0 and 'distance' in df_ipsp.columns and 'weight' in df_ipsp.columns:
            valid_ipsp = df_ipsp.dropna(subset=['distance', 'weight'])
            if len(valid_ipsp) > 0:
                ax2.scatter(valid_ipsp['distance'], valid_ipsp['weight'], alpha=0.6, color='blue', 
                           s=15, label=f'IPSP (n={len(valid_ipsp)})', edgecolors='darkblue', linewidth=0.3)
                scatter_plotted = True
        
        if not scatter_plotted:
            ax2.text(0.5, 0.5, 'No weight-distance data available', ha='center', va='center', 
                    transform=ax2.transAxes, fontsize=14, color='gray')
        
        ax2.set_xlabel('Connection Distance (μm)', **NATURE_STYLE['axis_label'])
        ax2.set_ylabel('Synaptic Weight', **NATURE_STYLE['axis_label'])
        ax2.set_title('Weight vs Distance Relationship', **NATURE_STYLE['subtitle'])
        if scatter_plotted:
            ax2.legend(**NATURE_STYLE['legend'])
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle(f'Connection Analysis - {state.upper()}', **NATURE_STYLE['main_title'])
        plt.tight_layout()
        
        # Save figure with subplot separation
        save_path = os.path.join(save_folder, f'connection_analysis_{state}')
        subplot_names = ['distance_distribution', 'weight_vs_distance']
        
        try:
            saved_files = save_subplots_and_combined(fig, save_path, subplot_names, dpi=300)
            print(f"✅ Connection analysis saved in dual formats with {len(subplot_names)} subplots")
        except Exception as e:
            print(f"❌ Error saving connection analysis plot: {e}")
        finally:
            plt.close()
        
        # Save data
        analysis_data = {
            'epsp_distances': df_epsp['distance'].values if len(df_epsp) > 0 else np.array([]),
            'epsp_weights': df_epsp['weight'].values if len(df_epsp) > 0 else np.array([]),
            'ipsp_distances': df_ipsp['distance'].values if len(df_ipsp) > 0 else np.array([]),
            'ipsp_weights': df_ipsp['weight'].values if len(df_ipsp) > 0 else np.array([]),
            'epsp_count': len(df_epsp),
            'ipsp_count': len(df_ipsp)
        }
        data_save_path = os.path.join(CURRENT_RUN_DIR, 'data', f'connection_analysis_{state}.mat')
        os.makedirs(os.path.dirname(data_save_path), exist_ok=True)
        scipy.io.savemat(data_save_path, analysis_data)
        
    except Exception as e:
        print(f"Error in connection distance analysis: {e}")
        import traceback
        traceback.print_exc()


def validate_parameters(neurons):
    """Validate neuron parameters"""
    for i, neuron in enumerate(neurons):
        try:
            v = neuron(0.5).v
            if np.isnan(v):
                print(f"Warning: Neuron {i} has NaN voltage")
                return False
            if abs(v) > 1000:
                print(f"Warning: Neuron {i} has extreme voltage: {v}")
                return False
        except Exception as e:
            print(f"Error validating neuron {i}: {type(e).__name__}")
            return False
    return True


class _RevNoCheckpoint(Exception):
    """Revision: leaves the checkpoint block after the trace chunk (no SaveState is written)."""


def _rev_save_wrap_log(axons, neurons, cell_types):
    """Revision: wrap counts applied during the run -> data/rev_wrap_counts_<state>.npz.

    time_ms           (n_updates,)            time of each parameter update
    layers            (n_updates, n_axons)    wrap count of each axon (Quandt-Davis internodes,
                                              nodal gNa boost)
    mech1_layers      (n_updates, n_axons)    wrap count used for the resting potential and the
                                              initial segment of the same cell (separate draw;
                                              -1 = not updated)
    schaffer_layers   (n_updates,)            wrap count used for the ECS factor of the Schaffer
                                              synapses (one draw for the population)
    cell_type         (n_axons,)              'pyramidal' / 'interneuron'
    cell_index        (n_axons,)              index of the cell in the network (0-based)
    """
    log = _REV_STATE.get('wrap_log') or []
    if not log:
        return None
    idx = [i for i, ct in enumerate(cell_types) if ct in ('pyramidal', 'interneuron')][:len(axons)]
    times = np.array([t for t, _ in log], dtype=float)
    layers = np.array([row for _, row in log], dtype=np.int16)
    mech1 = np.full(layers.shape, -1, dtype=np.int16)
    for k, (_, d) in enumerate(_REV_STATE.get('mech1_layer_log') or []):
        if k >= mech1.shape[0]:
            break
        for j, ci in enumerate(idx):
            if ci in d:
                mech1[k, j] = int(d[ci])
    sch = np.array([(-1 if v is None else int(v)) for _, v in (_REV_STATE.get('schaffer_layer_log') or [])],
                   dtype=np.int16)
    path = os.path.join(CURRENT_RUN_DIR, 'data', f'rev_wrap_counts_{SIMULATION_STATE}.npz')
    np.savez_compressed(path, time_ms=times, layers=layers, mech1_layers=mech1, schaffer_layers=sch,
                        cell_type=np.array([cell_types[i] for i in idx]),
                        cell_index=np.array(idx, dtype=np.int32))
    print(f"[REV] wrap counts of {layers.shape[1]} axons at {layers.shape[0]} updates -> {path}")
    return path


def _rev_save_raw_crossings(neurons, cell_types, thr=-20.0, rearm=-35.0):
    """Revision: every action potential at the soma of the neurons and at the axon tip of the pyramidal cells, without
    refractory period or merging (upward crossings of thr, counted again only after v fell below rearm), from the recorded
    traces (NEURON_VTRACES, NEURON_AXON_VTRACES) -> data/rev_raw_crossings_<state>.npz:

    soma_t, axon_t   concatenated times (ms) of all neurons, in the order of cell_index
    soma_n, axon_n   number of crossings per neuron (-1 = no trace; interneurons have no axon-tip trace)
    cell_index, cell_type
    """
    def crossings(t, v):
        above = v > thr
        up = np.where(above[1:] & ~above[:-1])[0] + 1
        out, last = [], None
        for k in up:
            if last is not None and not np.any(v[last:k] < rearm):
                continue
            out.append(float(t[k]))
            last = k
        return out

    idx = [i for i, ct in enumerate(cell_types) if ct in ('pyramidal', 'interneuron')]
    soma_t, soma_n, ax_t, ax_n = [], [], [], []
    for i in idx:
        for store, times, counts in ((NEURON_VTRACES, soma_t, soma_n), (NEURON_AXON_VTRACES, ax_t, ax_n)):
            rec = store.get(id(neurons[i]))
            if rec is None:
                counts.append(-1)
                continue
            t, v = np.asarray(rec['t']), np.asarray(rec['vec'])
            n = min(t.size, v.size)
            c = crossings(t[:n], v[:n])
            times.extend(c)
            counts.append(len(c))
    path = os.path.join(CURRENT_RUN_DIR, 'data', f'rev_raw_crossings_{SIMULATION_STATE}.npz')
    np.savez_compressed(path, soma_t=np.asarray(soma_t, float), soma_n=np.asarray(soma_n, np.int32),
                        axon_t=np.asarray(ax_t, float), axon_n=np.asarray(ax_n, np.int32),
                        cell_index=np.asarray(idx, np.int32), cell_type=np.array([cell_types[i] for i in idx]),
                        thr=thr, rearm=rearm)
    print(f"[REV] raw crossings of {len(idx)} neurons (soma {len(soma_t)}, axon tip {len(ax_t)}) -> {path}")
    return path


# ======================== Time-step resume helpers (NEURON SaveState) ========================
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
        print(f"[WARNING] SaveState save failed: {e}")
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
        print(f"[WARNING] SaveState restore failed: {e}")
        return False


def _save_trace_chunk_npz(chunk_path, t_vec, v_traces, start_idx):
    """Save a segment of recordings (t + all neuron v) into a single NPZ."""
    try:
        t_arr = np.asarray(t_vec)[start_idx:]
        if len(t_arr) == 0:
            return start_idx, False
        v_chunk = []
        for v_vec in v_traces:
            if v_vec is None:
                v_chunk.append(np.full_like(t_arr, np.nan, dtype=np.float32))
            else:
                v_chunk.append(np.asarray(v_vec)[start_idx:].astype(np.float32, copy=False))
        v_chunk = np.vstack(v_chunk) if v_chunk else np.zeros((0, len(t_arr)), dtype=np.float32)
        np.savez(chunk_path, t=t_arr.astype(np.float32, copy=False), v=v_chunk)
        return start_idx + len(t_arr), True
    except Exception as e:
        print(f"[WARNING] Failed to save trace chunk: {e}")
        return start_idx, False


def _load_trace_chunks_npz(chunk_paths):
    """Load and concatenate trace chunks; de-duplicate overlapping boundary samples."""
    t_all = []
    v_all = []
    last_t = None
    for p in chunk_paths:
        try:
            data = np.load(p, allow_pickle=False)
            t = data["t"]
            v = data["v"]
            if last_t is not None and len(t) > 0 and t[0] <= last_t:
                keep = t > last_t
                t = t[keep]
                v = v[:, keep] if v.size else v
            if len(t) == 0:
                continue
            t_all.append(t)
            v_all.append(v)
            last_t = float(t[-1])
        except Exception as e:
            print(f"[WARNING] Failed to load trace chunk {p}: {e}")
    if not t_all:
        return np.array([]), np.array([[]], dtype=np.float32)
    t_full = np.concatenate(t_all, axis=0)
    v_full = np.concatenate(v_all, axis=1) if v_all else np.array([[]], dtype=np.float32)
    return t_full, v_full
# ============================================================================================

def safe_run_simulation(neurons, current_time, next_time):
    """Safe run simulation"""
    try:
        h.continuerun(next_time)
        # Validate results
        for i, neuron in enumerate(neurons[:5]):
            v = neuron(0.5).v
            if np.isnan(v) or abs(v) > 1000:
                raise ValueError(f"Unstable voltage detected in neuron {i}: {v}")
        return True
    except Exception as e:
        print(f"Error during simulation step: {type(e).__name__}")
        return False

def find_morphology_file(filename):
    """Find morphology file, check multiple possible locations"""
    possible_locations = [
        filename,  # Current directory
        os.path.join('.', filename),
        os.path.join('Section_6', filename),  # Section_6 directory
        os.path.join('Section_6', 'neuron_morphologies', 'pyramidal_neuron', filename),
        os.path.join('Section_6', 'neuron_morphologies', 'interneuron', filename),
        os.path.join('Section_6', 'neuron_morphologies', 'astrocyte', filename),
        os.path.join('Section_6', 'neuron_morphologies', 'oligodendrocyte', filename),
        os.path.join('Section_6', 'neuron_morphologies', 'microglia', filename),
        os.path.join('Section_1_Project', filename),
        os.path.join('Section_5_Project', filename),
        os.path.join('..', filename),
        'BC1_1.CNG.swc'  # Backup file
    ]
    
    for path in possible_locations:
        if os.path.exists(path):
            print(f"Found morphology file: {path}")
            return path
    
    print(f"Warning: Morphology file {filename} not found")
    return None

def main():
    """Main function responsible for simulation flow control and result analysis"""
    global simulation_running, CURRENT_RUN_DIR, save_folder
    if hasattr(main, 'simulation_running') and main.simulation_running:
        print("Simulation already running!")
        return None

    main.simulation_running = True
    try:
        if SECTION6_DISABLE_ALL_VARIATION_AND_NOISE:
            np.random.seed(42)
            random.seed(42)
            print("[Section_6] SECTION6_DISABLE_ALL_VARIATION_AND_NOISE: seeds fixed (np.random/random = 42)")

        _s6_seed_override = os.environ.get("SECTION6_RANDOM_SEED_OVERRIDE", "").strip()
        if _s6_seed_override:
            _seed_val = int(_s6_seed_override)
            np.random.seed(_seed_val)
            random.seed(_seed_val)
            print(f"[Section_6] SECTION6_RANDOM_SEED_OVERRIDE: seeds fixed (np.random/random = {_seed_val})")

        # Update the current run's save folder path
        save_folder = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations")
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)

        print(f"\nResults will be saved to: {CURRENT_RUN_DIR}")
        print(f"Visualizations will be saved to: {save_folder}")

        # 1. Initialize settings
        print(f"\nStarting simulation in {SIMULATION_STATE} state...")
        h.load_file('stdrun.hoc')
        # Set simulation temperature (CRITICAL for physiological conduction velocity) - Match Section_3
        h.celsius = 37.0  # 37°C for rat hippocampus (from Section_3)
        # Revision (NIMG_REV_HH_CELSIUS): celsius only enters the hh-family rate factor phi = 3^((celsius - 6.3)/10); 37 gives
        # 0.06-ms action potentials, 15 gives 0.63 ms (run/test_s6_ap_width.py).  Unset = 37 as published.
        h.celsius = _rev_flags.hh_celsius(h.celsius)
        h.dt = _rev_integration_dt()
        h.steps_per_ms = 1 / h.dt
        h.tstop = SIMULATION_PARAMS['total_time']

        # 2. Create network
        results = create_neural_network(num_neurons=SIMULATION_PARAMS['num_neurons'])
        if results is None:
            return None
        neurons, axons, positions, cell_types, myelin_manager, stim_manager, connections = results

        # 2.5 Create and initialize oligodendrocyte population
        print("\nInitializing oligodendrocyte population...")
        # Ensure oligodendrocyte population has complete history recording functionality
        oligo_population = OligodendrocytePopulation(
            simulation_state=SIMULATION_STATE
        )

        # Ensure history recording data structures exist
        if not hasattr(oligo_population, 'population_history'):
            oligo_population.population_history = {
                'time': [],
                'count': [],
                'health': [],
                'myelin_index': []
            }

        # 3. Setup recordings
        print("\nSetting up recordings...")
        v_traces = []
        t_vec = h.Vector()
        _rev_rec(t_vec, h._ref_t)

        for neuron in neurons:
            v_vec = h.Vector()
            _rev_rec(v_vec, neuron(0.5)._ref_v)
            v_traces.append(v_vec)

        _maybe_enable_cvode_fast_imem_for_soma_lfp()

        # Revision: full-compartment line-source recorder (must exist before finitialize)
        _REV_STATE['lfp'] = None
        _rev_lfp_rec = None
        if _rev_flags.online_lfp() and _rev_flags.fixed_import():
            try:
                _rev_lfp_rec = _rev_setup_online_lfp(neurons, positions, cell_types)
            except Exception as _e:
                print(f"[REV] online LFP setup failed: {type(_e).__name__}: {_e}")
                traceback.print_exc()
                raise

        # 4. Run simulation
        print("\nRunning simulation...")
        _rev_reseed('run')
        _REV_STATE['t_wall_sim_start'] = time.time()
        _rev_set_integrator()
        h.finitialize(SIMULATION_PARAMS['v_init'])
        h.fcurrent()
        if _rev_lfp_rec is not None:
            _rev_lfp_rec.sample_initial()

        current_time = 0
        total_time = h.tstop
        _dt_prog = float(SIMULATION_PARAMS.get('dt', 0.05))
        progress_interval = min(100.0, float(total_time)) if total_time > 0 else 100.0
        if progress_interval < _dt_prog:
            progress_interval = _dt_prog
        print(f'Simulation chunk interval: {progress_interval} ms (total_time={total_time} ms)')

        # Record tracked axons
        tracked_pyramidal = next((axon for axon in axons
                                 if getattr(axon, 'cell_type', '') == 'pyramidal'
                                 and getattr(axon, 'is_tracked', False)), None)
        tracked_interneuron = next((axon for axon in axons
                                  if getattr(axon, 'cell_type', '') == 'interneuron'
                                  and getattr(axon, 'is_tracked', False)), None)

        if tracked_pyramidal:
            print(f"\nTracking pyramidal axon: {tracked_pyramidal.section.name()}")
        else:
            print("\nWarning: No tracked pyramidal axon found!")

        if tracked_interneuron:
            print(f"\nTracking interneuron axon: {tracked_interneuron.section.name()}")
        else:
            print("\nWarning: No tracked interneuron axon found!")

        # Store myelin index changes over time
        myelin_indices = []
        time_points = []

        # Record start time for checkpoint timing
        if not hasattr(main, 'start_time'):
            main.start_time = time.time()

        # ---- Time-step resume: load latest checkpoint (if any) ----
        checkpoint_dir = os.path.join(CURRENT_RUN_DIR, 'checkpoints')
        latest_checkpoint_path = os.path.join(checkpoint_dir, 'checkpoint_latest.pkl')
        latest_savestate_path = os.path.join(checkpoint_dir, 'checkpoint_state_latest.bin')
        trace_chunk_dir = os.path.join(checkpoint_dir, 'trace_chunks')
        trace_chunks = []
        trace_next_chunk_idx = 0
        trace_last_idx = 0
        resume_skip_update_once = False

        # Revision: a run continued from a SaveState checkpoint is not the run an uninterrupted
        # integration gives (see NIMG_REV_TIMESTEP_RESUME in revcore/flags.py and
        # run/test_savestate_facts.py).  Default: start again from t = 0 and remove what an
        # interrupted attempt left behind, so that no file of that attempt can be read as a result
        # of this one.
        _rev_resume_on = bool(_rev_flags.timestep_resume())
        _REV_STATE['wrap_log'] = []
        _REV_STATE['mech1_layer_log'] = []
        _REV_STATE['schaffer_layer_log'] = []
        if not _rev_resume_on:
            try:
                import glob as _glob
                _stale = (_glob.glob(os.path.join(checkpoint_dir, 'checkpoint_*.pkl'))
                          + _glob.glob(os.path.join(checkpoint_dir, 'checkpoint_state_*.bin'))
                          + _glob.glob(os.path.join(checkpoint_dir, 'online_lfp_latest.npy*'))
                          + _glob.glob(os.path.join(trace_chunk_dir, 'trace_chunk_*.npz')))
                for _p in _stale:
                    try:
                        os.remove(_p)
                    except OSError:
                        pass
                if _stale:
                    print(f"[REV] {len(_stale)} checkpoint / trace-chunk files of an interrupted attempt "
                          f"removed; this repeat starts from t = 0 (NIMG_REV_TIMESTEP_RESUME=0)")
            except Exception as _e:
                print(f"[REV] could not clean old checkpoints: {type(_e).__name__}: {_e}")

        if (ENABLE_TIMESTEP_RESUME and _rev_resume_on
                and os.path.exists(latest_checkpoint_path) and os.path.exists(latest_savestate_path)):
            try:
                import pickle
                with open(latest_checkpoint_path, 'rb') as f:
                    checkpoint_data = pickle.load(f)
                if checkpoint_data.get('simulation_state') == SIMULATION_STATE and float(checkpoint_data.get('total_time', total_time)) == float(total_time):
                    myelin_indices = checkpoint_data.get('myelin_indices', myelin_indices)
                    time_points = checkpoint_data.get('time_points', time_points)
                    trace_chunks = checkpoint_data.get('trace_chunks', [])
                    trace_next_chunk_idx = int(checkpoint_data.get('trace_next_chunk_idx', len(trace_chunks)))
                    try:
                        if 'oligo_population_history' in checkpoint_data:
                            oligo_population.population_history = checkpoint_data['oligo_population_history']
                        if 'oligo_cells' in checkpoint_data:
                            oligo_population.cells = checkpoint_data['oligo_cells']
                    except Exception:
                        pass
                    try:
                        mm_state = checkpoint_data.get('myelin_manager_state', {})
                        if isinstance(mm_state, dict):
                            if 'tracked_neuron_data' in mm_state and hasattr(myelin_manager, 'tracked_neuron_data'):
                                myelin_manager.tracked_neuron_data = mm_state['tracked_neuron_data']
                            if 'statistics' in mm_state and hasattr(myelin_manager, 'statistics'):
                                myelin_manager.statistics = mm_state['statistics']
                    except Exception:
                        pass

                    if _neuron_savestate_restore(latest_savestate_path):
                        current_time = float(h.t)
                        resume_skip_update_once = True
                        print(f"[RESUME] Restored NEURON state at t={current_time:.1f} ms from latest checkpoint")
                        _REV_STATE['resumed_from_ms'] = float(current_time)
                        if _rev_lfp_rec is not None:
                            _ok_lfp = _rev_lfp_rec.load_partial(
                                os.path.join(checkpoint_dir, 'online_lfp_latest.npy'), current_time)
                            print(f"[RESUME] online LFP buffer restored: {_ok_lfp}")
                            if not _ok_lfp:
                                raise RuntimeError("online LFP buffer missing for resume; restart this repeat from t=0")
            except RuntimeError:
                raise
            except Exception as e:
                print(f"[WARNING] Failed to load latest checkpoint for resume: {e}")

        while current_time < total_time:
            next_time = min(current_time + progress_interval, total_time)

            # Revision: the random streams restart at every parameter update from
            # (network seed, 7, update number): what is drawn at update k (wrap counts, jitter)
            # does not depend on how many numbers earlier updates consumed.
            _rev_update_index = int(round(float(current_time) / float(progress_interval)))
            _rev_reseed('update', _rev_update_index)

            # If resuming from checkpoint, skip the update block once (already applied before saving checkpoint)
            if resume_skip_update_once:
                resume_skip_update_once = False
                if not safe_run_simulation(neurons, current_time, next_time):
                    print("Simulation failed right after resume, attempting to recover...")
                    continue
                current_time = next_time
                continue

            # Add memory and resource management
            try:
                # Force garbage collection to release memory
                import gc
                if int(current_time) % 1000 == 0:  # Clean up every 1000ms
                    gc.collect()
                    
                    # Check memory usage and warn if high
                    try:
                        import psutil
                        mem = psutil.virtual_memory()
                        if mem.percent > 85:
                            print(f"[WARNING] High memory usage: {mem.percent:.1f}% - forcing cleanup")
                            gc.collect()
                            # Close any open matplotlib figures
                            try:
                                import matplotlib.pyplot as plt
                                plt.close('all')
                            except:
                                pass
                    except:
                        pass
                
                time_str = "{:.1f}".format(float(current_time))
                total_time_str = "{:.1f}".format(float(total_time))
                progress_percent = (current_time / total_time * 100) if total_time > 0 else 0
                print(f"Simulation progress: {time_str}/{total_time_str} ms ({progress_percent:.1f}%) — updating myelin parameters")
                sys.stdout.flush()
                
            except Exception as e:
                print("Updating myelin parameters (time display error)...")
                
            myelin_update_count = 0

            # Use myelin_manager to directly get myelin index
            for axon in axons:
                if axon:  # Ensure not None
                    is_tracked = (axon == tracked_pyramidal or axon == tracked_interneuron)
                    cell_type = getattr(axon, 'cell_type', '')
                    if is_tracked:
                        try:
                            time_str = "{:.1f}".format(float(current_time))
                            total_time_str = "{:.1f}".format(float(total_time))
                            progress_percent = (current_time / total_time * 100) if total_time > 0 else 0
                            print(f"\nSimulation progress: {time_str}/{total_time_str} ms ({progress_percent:.1f}%) — updating tracked {cell_type} axon")
                        except Exception:
                            print(f"\nUpdating tracked {cell_type} axon (time display error)...")
                        sys.stdout.flush()
                    try:
                        # Use original function call method
                        update_myelin_parameters(axon, myelin_manager, current_time, is_tracked=is_tracked)
                        myelin_update_count += 1
                    except Exception as e:
                        print(f"Error updating myelin parameters: {type(e).__name__}")

            print(f"Updated {myelin_update_count}/{len(axons)} axons")
            if myelin_update_count != len(axons) and _rev_flags.fixed_axon():
                # Revision: the loop above only prints the exception type; an axon that keeps the
                # parameters of an earlier phase must not go unnoticed.
                raise RuntimeError(f"myelin update failed for {len(axons) - myelin_update_count} of "
                                   f"{len(axons)} axons at t = {current_time} ms")
            # Revision: wrap count of every axon at this update (data/rev_wrap_counts_<state>.npz)
            try:
                _REV_STATE['wrap_log'].append(
                    (float(current_time), [int(getattr(_a, 'num_layers', -1)) for _a in axons]))
            except Exception as _e:
                print(f"[REV] wrap log failed: {type(_e).__name__}: {_e}")
            _REV_STATE['_mech1_layers_now'] = {}
            _REV_STATE['_schaffer_layers_now'] = None

            update_section6_mech1_network_state(
                connections, neurons, cell_types, axons, myelin_manager, current_time)

            if ENABLE_SCHAFFER_ECS_DRIVE:
                try:
                    update_schaffer_ecs_drive(myelin_manager, current_time)
                except Exception as e:
                    logging.debug(f"update_schaffer_ecs_drive: {type(e).__name__}: {e}")
            try:
                _REV_STATE['mech1_layer_log'].append(
                    (float(current_time), dict(_REV_STATE.get('_mech1_layers_now') or {})))
                _REV_STATE['schaffer_layer_log'].append(
                    (float(current_time), _REV_STATE.get('_schaffer_layers_now')))
            except Exception as _e:
                print(f"[REV] layer log failed: {type(_e).__name__}: {_e}")

            # Get current myelin index directly from myelin_manager
            avg_myelin_index = myelin_manager.get_myelin_index(current_time)
            myelin_indices.append(avg_myelin_index)
            time_points.append(current_time)

            # Update oligodendrocyte population - using current myelin index
            try:
                time_str = "{:.1f}".format(float(current_time))
                total_time_str = "{:.1f}".format(float(total_time))
                progress_percent = (current_time / total_time * 100) if total_time > 0 else 0
                myelin_str = "{:.3f}".format(float(avg_myelin_index))
                print(f"Simulation progress: {time_str}/{total_time_str} ms ({progress_percent:.1f}%) — updating oligodendrocyte population (myelin index: {myelin_str})")
                sys.stdout.flush()
            except Exception:
                print("Updating oligodendrocyte population (time display error)...")
                
            csds_factor = 0.7 if SIMULATION_STATE == 'csds' else 1.0
            oligo_population.update_population(
                myelin_index=avg_myelin_index,
                time_point=current_time,
                csds_factor=csds_factor
            )
            
            # Enhanced checkpoint saving mechanism
            # For long simulations (>10000ms), save every 2000ms; for shorter ones, save every 5000ms
            checkpoint_interval = 2000 if total_time > 10000 else 5000
            _rev_ckpt_override = _rev_flags.checkpoint_interval_ms()
            if _rev_ckpt_override is not None:
                checkpoint_interval = max(int(round(_rev_ckpt_override)), int(round(progress_interval)))
            if int(current_time) % checkpoint_interval == 0 and current_time > 0:
                try:
                    checkpoint_data = {
                        'current_time': current_time,
                        'total_time': total_time,
                        'myelin_indices': myelin_indices.copy(),
                        'time_points': time_points.copy(),
                        'simulation_state': SIMULATION_STATE,
                        'progress_percent': (current_time / total_time * 100) if total_time > 0 else 0,
                        'elapsed_time': time.time() - main.start_time if hasattr(main, 'start_time') else 0
                    }
                    # Create checkpoint directory
                    checkpoint_dir = os.path.join(CURRENT_RUN_DIR, 'checkpoints')
                    os.makedirs(checkpoint_dir, exist_ok=True)

                    # Save trace chunk (t + all neuron voltages) for true time-step resume
                    if ENABLE_TIMESTEP_RESUME:
                        try:
                            trace_chunk_dir = os.path.join(checkpoint_dir, 'trace_chunks')
                            os.makedirs(trace_chunk_dir, exist_ok=True)
                            chunk_path = os.path.join(trace_chunk_dir, f"trace_chunk_{trace_next_chunk_idx:04d}.npz")
                            trace_last_idx, ok_chunk = _save_trace_chunk_npz(chunk_path, t_vec, v_traces, trace_last_idx)
                            if ok_chunk:
                                trace_chunks.append(chunk_path)
                                trace_next_chunk_idx += 1
                        except Exception as e:
                            print(f"[WARNING] Failed to save trace chunk: {e}")

                    if ENABLE_TIMESTEP_RESUME and not _rev_resume_on:
                        # Revision: no SaveState / checkpoint pickle when a continued run is not
                        # accepted anyway (NIMG_REV_TIMESTEP_RESUME=0); the trace chunk above is kept.
                        print(f"[CHECKPOINT] trace chunk written at t={current_time}ms "
                              f"({checkpoint_data['progress_percent']:.1f}% complete)")
                        sys.stdout.flush()
                        raise _RevNoCheckpoint()

                    if ENABLE_TIMESTEP_RESUME:
                        # Save NEURON SaveState for true resume
                        try:
                            latest_savestate_path = os.path.join(checkpoint_dir, 'checkpoint_state_latest.bin')
                            _neuron_savestate_save(latest_savestate_path)
                            if _rev_lfp_rec is not None:
                                _rev_lfp_rec.save_partial(os.path.join(checkpoint_dir, 'online_lfp_latest.npy'))
                        except Exception as e:
                            print(f"[WARNING] Failed to save NEURON SaveState: {e}")

                    # Attach extra python-side state to checkpoint_data (best-effort)
                    try:
                        checkpoint_data['trace_chunks'] = trace_chunks
                        checkpoint_data['trace_next_chunk_idx'] = trace_next_chunk_idx
                        checkpoint_data['oligo_population_history'] = getattr(oligo_population, 'population_history', None)
                        checkpoint_data['oligo_cells'] = getattr(oligo_population, 'cells', None)
                        checkpoint_data['myelin_manager_state'] = {
                            'tracked_neuron_data': getattr(myelin_manager, 'tracked_neuron_data', None),
                            'statistics': getattr(myelin_manager, 'statistics', None),
                        }
                    except Exception:
                        pass
                    checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_{int(current_time)}.pkl')
                    import pickle
                    with open(checkpoint_path, 'wb') as f:
                        pickle.dump(checkpoint_data, f)
                    print(f"[CHECKPOINT] Saved at t={current_time}ms ({checkpoint_data['progress_percent']:.1f}% complete)")
                    
                    # Also save a "latest" checkpoint for easy recovery
                    latest_checkpoint_path = os.path.join(checkpoint_dir, 'checkpoint_latest.pkl')
                    with open(latest_checkpoint_path, 'wb') as f:
                        pickle.dump(checkpoint_data, f)
                    
                    # Force memory cleanup after checkpoint
                    import gc
                    gc.collect()
                except _RevNoCheckpoint:
                    pass
                except Exception as e:
                    print(f"[WARNING] Failed to save checkpoint: {e}")
                sys.stdout.flush()

            # Stimulate oligodendrocytes and get responses
            oligo_responses = oligo_population.stimulate_cells(neurons, h.dt)

            # update the glial cell dynamics
            if 'GLIAL_INSTANCES' in globals():
                for neuron in neurons:
                    neuron_id = id(neuron)
                    if neuron_id in GLIAL_INSTANCES:
                        glial_instance = GLIAL_INSTANCES[neuron_id]
                        if isinstance(glial_instance, Astrocyte):
                            glial_instance.simulate_step(h.dt, current_time)
                        elif isinstance(glial_instance, Oligodendrocyte):
                            glial_instance.update_enhanced_membrane_dynamics(h.dt, current_time)

            if not safe_run_simulation(neurons, current_time, next_time):
                if _rev_flags.no_soma_clamp():
                    # Revision: a failed integration chunk ends the run instead of being retried
                    # for ever from the failed state.
                    raise RuntimeError(f"integration failed in chunk {current_time}-{next_time} ms")
                print("Simulation failed, attempting to recover...")
                continue

            current_time = next_time

        _REV_STATE['t_wall_sim_end'] = time.time()
        if _rev_lfp_rec is not None:
            _rev_lfp_rec.finish()

        # Finalize trace chunk (for resume-safe full time series)
        if ENABLE_TIMESTEP_RESUME:
            try:
                checkpoint_dir = os.path.join(CURRENT_RUN_DIR, 'checkpoints')
                trace_chunk_dir = os.path.join(checkpoint_dir, 'trace_chunks')
                os.makedirs(trace_chunk_dir, exist_ok=True)
                chunk_path = os.path.join(trace_chunk_dir, f"trace_chunk_{trace_next_chunk_idx:04d}.npz")
                trace_last_idx, ok_chunk = _save_trace_chunk_npz(chunk_path, t_vec, v_traces, trace_last_idx)
                if ok_chunk:
                    trace_chunks.append(chunk_path)
                    trace_next_chunk_idx += 1
            except Exception as e:
                print(f"[WARNING] Failed to finalize trace chunk: {e}")

        try:
            _rev_save_wrap_log(axons, neurons, cell_types)
        except Exception as _e:
            print(f"[REV] could not save the wrap-count log: {type(_e).__name__}: {_e}")
        try:
            _rev_save_raw_crossings(neurons, cell_types)
        except Exception as _e:
            print(f"[REV] could not save the raw crossings: {type(_e).__name__}: {_e}")

        print("\nAnalyzing and visualizing results...")

        # Network structure and cell distribution visualization
        print("\nVisualizing network structure and cell distribution...")
        try:
            # add resource management, ensure the images are closed correctly
            import matplotlib.pyplot as plt
            
            plot_spatial_distribution(positions, TETRODE_POSITIONS, cell_types)
            plt.close('all')  # close all images to release memory
            
            plot_z_distribution(positions)
            plt.close('all')
            
            plot_cell_type_distribution_by_layer(positions, cell_types)
            plt.close('all')
            
            plot_cell_density_heatmap(positions)
            plt.close('all')
            
            plot_cell_diameter_distribution(neurons, cell_types)
            plt.close('all')
            
            print("Network structure visualization completed")
            sys.stdout.flush()
        except Exception as e:
            print(f"Error in network visualization: {type(e).__name__}")
            plt.close('all')  # ensure the images are closed even if there is an error

        # Network connectivity visualization
        print("\nVisualizing network connectivity...")
        plot_network_connectivity_3d(connections, positions, cell_types)
        plot_synaptic_weight_distribution(connections)
        plot_layer_connectivity_matrix(connections, positions)
        plot_weight_distance_relationship(connections, positions)

        # Oligodendrocyte population visualization
        print("\nVisualizing oligodendrocyte population...")
        oligo_population.visualize_population(time_point=total_time)

        # New: Draw oligodendrocyte count history and health status history
        print("\nVisualizing oligodendrocyte population history...")
        oligo_population.plot_population_history(myelin_manager=myelin_manager)

        # Myelin structure and dynamics visualization
        print("\nVisualizing myelin structure and dynamics...")
        if len(axons) > 0:  # Ensure there are myelinated axons
            # Process pyramidal neurons and interneurons separately
            for cell_type in ['pyramidal', 'interneuron']:
                try:
                    tracked_axon = next((axon for axon in axons
                                       if getattr(axon, 'cell_type', '') == cell_type
                                       and getattr(axon, 'is_tracked', False)), None)
                except StopIteration:
                    tracked_axon = None
                if tracked_axon:
                    # Ensure axon object has cell_type attribute
                    if not hasattr(tracked_axon, 'cell_type'):
                        tracked_axon.cell_type = cell_type

                    print(f"  Visualizing myelin structure for {cell_type} axon")
                    plot_myelin_structure_axon(tracked_axon, state=SIMULATION_STATE, cell_type=cell_type)
                    plot_myelin_layers_profile(tracked_axon, state=SIMULATION_STATE)
                    plot_channel_distribution(tracked_axon, state=SIMULATION_STATE)
                    plot_conductance_profile(tracked_axon, state=SIMULATION_STATE, cell_type=cell_type)

            # Add myelin dynamics visualization function calls
            print("  Visualizing myelin dynamics")
            plot_myelin_thickness_dynamics(myelin_manager)
            plot_myelin_layer_dynamics(myelin_manager)
            plot_g_ratio_dynamics(myelin_manager)
            plot_myelin_index_evolution(myelin_manager)
            plot_tracked_myelin_indices_publication_separate(myelin_manager)

        try:
            print("\n[FR-index] 计算 FR(t) 与 myelin index(t) 的相关/最佳滞后...")
            compute_fr_index_phase_analysis(
                neurons, cell_types, myelin_manager, total_time)
        except Exception as e:
            print(f"[FR-index] 分析失败: {type(e).__name__}: {e}")

        _s6_spike_trains = None
        try:
            _s6_spike_trains = _build_spikes_by_type(neurons, cell_types)
            print(f"[spike_lfp_metrics] pre-extracted spikes: "
                  f"pyr={len(_s6_spike_trains['pyramidal'])} "
                  f"int={len(_s6_spike_trains['interneuron'])}")
        except Exception as e:
            print(f"[spike_lfp_metrics] pre-extract failed: {type(e).__name__}: {e}")

        # Plot membrane potential curves
        # Find cells of each type
        pyramidal_neurons = []
        interneurons = []
        astrocytes = []
        oligodendrocyte_neurons = []
        
        # Collect different types of neurons (all of them, not just 3 per type)
        for i, neuron in enumerate(neurons):
            if i >= len(cell_types):
                break
                
            cell_type = cell_types[i]
            if cell_type == 'pyramidal':
                pyramidal_neurons.append((i, neuron))
            elif cell_type == 'interneuron':
                interneurons.append((i, neuron))
            elif cell_type == 'astrocyte':
                astrocytes.append((i, neuron))
            elif cell_type == 'oligodendrocyte':
                oligodendrocyte_neurons.append((i, neuron))
        
        if not _rev_flags.viz():
            # Revision (NIMG_REV_VIZ=0): no per-cell membrane-potential plots; they write one 16 MB .mat file per cell
            # (8-12 GB per 500-cell run).  Spikes, LFP, manifest and the wrap log are written as before.
            pyramidal_neurons, interneurons, astrocytes, oligodendrocyte_neurons = [], [], [], []

        # Plot pyramidal neurons
        print("\nPlotting Pyramidal Neuron Membrane Potentials:")
        for idx, (i, neuron) in enumerate(pyramidal_neurons):
            try:
                print(f"  Plotting Pyramidal Neuron No.{idx+1} (index {i})")
                plot_single_neuron_trace(neuron, myelin_manager, cell_type="Pyramidal", neuron_index=idx+1)
            except Exception as e:
                print(f"  Error plotting pyramidal neuron {idx+1}: {type(e).__name__}")
            
        # Plot interneurons
        print("\nPlotting Interneuron Membrane Potentials:")
        for idx, (i, neuron) in enumerate(interneurons):
            try:
                print(f"  Plotting Interneuron No.{idx+1} (index {i})")
                plot_single_neuron_trace(neuron, myelin_manager, cell_type="Interneuron", neuron_index=idx+1)
            except Exception as e:
                print(f"  Error plotting interneuron {idx+1}: {type(e).__name__}")
            
        # Plot astrocytes
        print("\nPlotting Astrocyte Membrane Potentials:")
        for idx, (i, neuron) in enumerate(astrocytes):
            try:
                print(f"  Plotting Astrocyte No.{idx+1} (index {i})")
                plot_single_neuron_trace(neuron, myelin_manager, cell_type="Astrocyte", neuron_index=idx+1)
            except Exception as e:
                print(f"  Error plotting astrocyte {idx+1}: {type(e).__name__}")
            
        # Plot oligodendrocytes
        print("\nPlotting Oligodendrocyte Membrane Potentials:")
        for idx, (i, neuron) in enumerate(oligodendrocyte_neurons):
            try:
                print(f"  Plotting Oligodendrocyte No.{idx+1} (index {i})")
                plot_single_neuron_trace(neuron, myelin_manager, cell_type="Oligodendrocyte", neuron_index=idx+1)
            except Exception as e:
                print(f"  Error plotting oligodendrocyte {idx+1}: {type(e).__name__}")

        print(f"Total connections before collection: {len(connections)}")
        # Synaptic connection analysis
        syn_df = collect_synaptic_data(connections, positions)
        # after collect_synaptic_data
        print(f"Rows in synapse dataframe: {len(syn_df)}")

        # add a filter condition check before visualize_synaptic_distribution
        print(f"Debug: syn_df columns = {syn_df.columns.tolist() if hasattr(syn_df, 'columns') else 'No columns'}")
        print(f"Debug: syn_df shape = {syn_df.shape if hasattr(syn_df, 'shape') else 'No shape'}")
        
        if len(syn_df) > 0 and 'group' in syn_df.columns:
            print(f"Connection group types: {syn_df['group'].unique()}")
            print(f"Connection counts by group: {syn_df['group'].value_counts()}")
            
            # new improved visualization
            print("Generating improved EPSP and IPSP spatial connectivity analysis...")
            try:
                plot_epsp_spatial_connectivity(syn_df, state=SIMULATION_STATE)
                print("✓ EPSP spatial connectivity completed")
            except Exception as e:
                print(f"✗ EPSP spatial connectivity failed: {e}")
                import traceback
                traceback.print_exc()
            
            try:
                plot_ipsp_spatial_connectivity(syn_df, state=SIMULATION_STATE)
                print("✓ IPSP spatial connectivity completed")
            except Exception as e:
                print(f"✗ IPSP spatial connectivity failed: {e}")
                import traceback
                traceback.print_exc()
            
            try:
                plot_connection_distance_distribution(syn_df, state=SIMULATION_STATE)
                print("✓ Connection distance distribution completed")
            except Exception as e:
                print(f"✗ Connection distance distribution failed: {e}")
                import traceback
                traceback.print_exc()
            
            try:
                plot_epsp_ipsp_combined_analysis(syn_df, state=SIMULATION_STATE)
                print("✓ Combined analysis completed")
            except Exception as e:
                print(f"✗ Combined analysis failed: {e}")
                import traceback
                traceback.print_exc()
        else:
            print("⚠️ Warning: unable to generate PSP visualization charts")
            if len(syn_df) == 0:
                print("  Reason: no connection data collected")
            elif 'group' not in syn_df.columns:
                print("  Reason: 'group' column is missing in the data")
                print(f"  Available columns: {syn_df.columns.tolist()}")
            print("  Check the connection creation and data collection process")
        print("\nAnalyzing membrane potentials...")
        # analyze_membrane_potential_oscillations(neurons, myelin_manager)
        # LFP analysis
        print("\nGenerating LFP signals...")
        t_vec_lfp, lfp = simulate_extracellular_LFP(neurons, positions, TETRODE_POSITIONS,
                                                       dt=SIMULATION_PARAMS['dt'])

        # Check morphology files and generate background oscillations
        print("\nChecking neuron morphology structure...")
        morph_path = find_morphology_file('c10261.CNG.swc')
        if morph_path is not None:
            try:
                if validate_swc_file(morph_path):  # First validate SWC file
                    print("SWC file validation passed, checking morphology...")
                    section_types = inspect_morphology(morph_path)
                    if section_types:
                        print("\nAvailable synaptic locations:")
                        for sec_type in section_types.keys():
                            print(f"- {sec_type}")
                else:
                    print("SWC file validation failed")
            except Exception as e:
                print(f"Error inspecting morphology: {type(e).__name__}")
                import traceback
                traceback.print_exc()
        else:
            print("Morphology file not found")

        # Process LFP signal, without generating background oscillations
        print("\nProcessing LFP without background oscillations...")
        try:
            # Use original LFP, without adding any background oscillations
            if lfp is not None:
                # Use original LFP, without adding any background oscillations
                lfp_with_background = lfp.copy()  # Use copy to avoid modifying original data

                # Add noise (keeping original noise processing)
                print("Adding noise to LFP...")
                noisy_lfp = add_noise_to_lfp_all(
                    lfp_with_background,
                    white_noise_level=0.12,
                    pink_noise_level=0.15,
                    synaptic_noise_level=0.5,
                    gaussian_noise_level=0.12,
                    dt=SIMULATION_PARAMS['dt']
                )

                # Ensure time vector matches simulation time
                if t_vec_lfp is None:
                    t_vec_lfp = np.arange(0, SIMULATION_PARAMS['total_time'], SIMULATION_PARAMS['dt'])
                else:
                    t_vec_lfp = np.linspace(0, SIMULATION_PARAMS['total_time'], len(t_vec_lfp))

                # Save LFP data
                lfp_data = {
                    'raw_lfp': lfp,  # Original LFP
                    'noisy_lfp': noisy_lfp,  # LFP with added noise
                    'time': t_vec_lfp,  # Time vector
                    'sampling_rate': (1000.0 / float(np.median(np.diff(t_vec_lfp)))) if len(t_vec_lfp) > 1 else (1000.0 / SIMULATION_PARAMS['dt']),
                    'synthetic_noise_added': bool(_rev_flags.lfp_synth_noise()),
                    'lfp_source': ('i_membrane_ of every segment, line source'
                                   if (_REV_STATE.get('lfp') is not None and _rev_flags.online_lfp())
                                   else 'soma dV/dt proxy (baseline)'),
                    'tetrode_positions': TETRODE_POSITIONS,  # Electrode positions
                    'simulation_state': SIMULATION_STATE,  # Simulation state
                    'parameters': {  # Save related parameters (all relative to np.std(raw_lfp), see add_noise_to_lfp_all)
                        'white_noise_level': 0.12,
                        'pink_noise_level': 0.15,
                        'synaptic_noise_level': 0.5,
                        'gaussian_noise_level': 0.12
                    }
                }

                # Save as .mat file
                save_path = os.path.join(CURRENT_RUN_DIR, "data", f'lfp_signals_{SIMULATION_STATE}.mat')
                savemat(save_path, lfp_data)
                print(f"\nLFP signals saved to: {save_path}")
                # Add debug information
                print(f"Debug: Checking LFP data before plotting...")
                print(f"  t_vec_lfp shape: {t_vec_lfp.shape if t_vec_lfp is not None else 'None'}")
                print(f"  noisy_lfp shape: {noisy_lfp.shape if noisy_lfp is not None else 'None'}")

                # Add LFP visualization
                plot_4channel_scroll_lfp(t_vec_lfp, noisy_lfp, myelin_manager,
                                        channel_indices=[0, 1, 2, 3],
                                        scale_time=100,
                                        scale_voltage=200,
                                        scale_offset=(0.05, 0.05))
                try:
                    plot_ap_vs_lfp_detection_comparison(
                        t_neuron=t_vec,
                        v_traces=v_traces,
                        cell_types=cell_types,
                        t_lfp=t_vec_lfp,
                        lfp=noisy_lfp,
                        myelin_manager=myelin_manager,
                        title_suffix="network_simulation"
                    )
                except Exception as e:
                    print(f"Warning: AP vs LFP detection comparison plot failed: {e}")

                # Plot single electrode LFP
                for idx in range(len(TETRODE_POSITIONS)):
                    plot_extracellular_LFP(t_vec_lfp, noisy_lfp, myelin_manager, electrode_index=idx)
                    plot_average_spike_waveform(t_vec_lfp, noisy_lfp, electrode_index=idx, window_size=1.5)
                
                # Plot spatial LFP heatmap (similar to Section 3)
                try:
                    plot_spatial_lfp_heatmap(t_vec_lfp, noisy_lfp, neurons, positions, 
                                           state=SIMULATION_STATE, title_suffix="dynamic_simulation")
                    print("✓ Spatial LFP heatmap completed")
                except Exception as e:
                    print(f"✗ Spatial LFP heatmap failed: {e}")
                    import traceback
                    traceback.print_exc()

                try:
                    if _s6_spike_trains is not None:
                        _spk_save_path = os.path.join(CURRENT_RUN_DIR, "data",
                                                        f'spikes_by_type_{SIMULATION_STATE}.mat')
                        _spk_dict = {}
                        for ct, sl in _s6_spike_trains.items():
                            _spk_dict[f"spikes_{ct}_ms"] = np.asarray(
                                np.concatenate(sl) if len(sl) else np.array([]), dtype=float)
                            _spk_dict[f"n_cells_{ct}"] = np.array([len(sl)])
                            for i, a in enumerate(sl):
                                _spk_dict[f"spikes_percell_{ct}_{i}_ms"] = np.asarray(a, dtype=float)
                        savemat(_spk_save_path, _spk_dict)
                        print(f"[spike_lfp_metrics] raw spikes saved to: {_spk_save_path}")
                except Exception as e:
                    print(f"[spike_lfp_metrics] raw spike save failed: {type(e).__name__}: {e}")

                if SKIP_CLOUD_SPIKE_LFP_METRICS:
                    print("[spike_lfp_metrics] SKIP_CLOUD_SPIKE_LFP_METRICS=1 -- "
                          "指标计算已跳过，改为本地GPU离线计算(spike_lfp_metrics_gpu.py)")
                else:
                    try:
                        _run_spike_lfp_metrics_s6(
                            neurons, cell_types, myelin_manager, total_time,
                            t_vec_lfp, noisy_lfp,
                            precomputed_spikes=_s6_spike_trains)
                    except Exception as e:
                        print(f"[spike_lfp_metrics] S6 analysis failed: {type(e).__name__}: {e}")
                        import traceback
                        traceback.print_exc()
            else:
                print("Warning: Unable to generate LFP signals")
        except Exception as e:
            print(f"Error processing LFP signals: {type(e).__name__}")
            try:
                import traceback
                traceback.print_exc()
            except Exception:
                print("Unable to display full traceback due to encoding issues")

        # Save results
        print("\nSaving simulation results...")
        # If time-step resume was used, reconstruct full traces from saved chunks
        # Revision: with NIMG_REV_SLIM_RESULTS=1 the potentials are not converted to Python lists
        # (about 32 bytes per sample: several GB of memory and a pickle of about 2 GB for a
        # 25-s run of 200 cells); the same samples are in the trace chunks.
        _rev_slim = bool(_rev_flags.slim_results()) and ENABLE_TIMESTEP_RESUME and len(trace_chunks) > 0
        full_time = [] if _rev_slim else list(t_vec)
        full_voltage_traces = None
        if (not _rev_slim) and ENABLE_TIMESTEP_RESUME and isinstance(trace_chunks, list) and len(trace_chunks) > 0:
            try:
                t_full, v_full = _load_trace_chunks_npz(trace_chunks)
                if t_full.size and v_full.size:
                    full_time = [float(x) for x in t_full.tolist()]
                    full_voltage_traces = [v_full[i, :].astype(float).tolist() for i in range(v_full.shape[0])]
                    print(f"[RESUME] Reconstructed full traces from {len(trace_chunks)} chunks")
            except Exception as e:
                print(f"[WARNING] Failed to reconstruct full traces from chunks: {e}")
        # Add checks when saving results
        final_results = {
            'simulation_state': SIMULATION_STATE,
            'parameters': SIMULATION_PARAMS,
            'neurons': {
                'positions': positions,
                'cell_types': cell_types,
                'final_voltages': [],  # Create empty list first
                'voltage_traces': [],
                'time': full_time
            },
            'connections': syn_df.to_dict('list') if hasattr(syn_df, 'to_dict') else {},
            'myelin_data': {
                'statistics': myelin_manager.get_statistics(),
                'tracked_neuron': myelin_manager.get_tracked_neuron_data(),
                'state': myelin_manager.state,
                'num_myelinated_axons': len(axons)
            },
            'oligodendrocyte_data': {  # Add oligodendrocyte data
                'population_history': oligo_population.population_history,
                'final_count': len(oligo_population.cells),
                'initial_count': oligo_population.initial_count
            }
        }

        # Safely get neuron voltages
        for neuron in neurons:
            try:
                if neuron is not None and h.Section.exists(neuron):
                    final_results['neurons']['final_voltages'].append(float(neuron(0.5).v))
                else:
                    final_results['neurons']['final_voltages'].append(None)
            except:
                final_results['neurons']['final_voltages'].append(None)

        # Safely get voltage traces (prefer reconstructed full traces when available)
        if _rev_slim:
            final_results['neurons']['voltage_traces'] = None
            final_results['neurons']['voltage_traces_note'] = (
                'not copied (NIMG_REV_SLIM_RESULTS=1); somatic potentials of all cells: '
                'checkpoints/trace_chunks/trace_chunk_*.npz (keys t, v; float32)')
            final_results['neurons']['time'] = None
        elif full_voltage_traces is not None:
            final_results['neurons']['voltage_traces'] = full_voltage_traces
        else:
            for v_trace in v_traces:
                try:
                    if v_trace is not None:
                        final_results['neurons']['voltage_traces'].append(list(v_trace))
                    else:
                        final_results['neurons']['voltage_traces'].append(None)
                except:
                    final_results['neurons']['voltage_traces'].append(None)

        # Use pickle to save complex dictionary data, replacing np.save
        import pickle
        with open(os.path.join(CURRENT_RUN_DIR, 'simulation_results.pkl'), 'wb') as f:
            pickle.dump(final_results, f)
        print("Results saved successfully using pickle.")

        # Save a simpler numpy-compatible version
        simplified_results = {
            'simulation_state': SIMULATION_STATE,
            'num_neurons': len(neurons),
            'num_connections': len(connections),
            'myelin_indices': np.array(myelin_indices),
            'time_points': np.array(time_points),
            'oligo_count_history': np.array(oligo_population.population_history['count']),
            'oligo_time_history': np.array(oligo_population.population_history['time']),
            'simulation_time': total_time
        }
        np.save(os.path.join(CURRENT_RUN_DIR, 'simulation_summary.npy'), simplified_results)

        return neurons, axons, positions, cell_types, connections, myelin_manager, oligo_population

    except Exception as e:
        try:
            print("\nError in simulation: {}".format(str(e)))
        except:
            print("\nError in simulation: [Encoding error - unable to display]")
        try:
            import traceback
            traceback.print_exc()
        except Exception:
            print("Unable to display full traceback due to encoding issues")
        return None
    finally:
        main.simulation_running = False

def plot_epsp_ipsp_combined_analysis(df, state='normal'):
    """Combined EPSP and IPSP Layer Analysis - Simplified for NEURON simulation"""
    try:
        # Create save folder
        save_folder = os.path.join(CURRENT_RUN_DIR, "figures", "visualizations")
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)
        
        df_epsp = df[df['group'] == 'excitatory'].copy()
        df_ipsp = df[df['group'] == 'inhibitory'].copy()
        
        if len(df_epsp) == 0 and len(df_ipsp) == 0:
            print("No connection data available for combined analysis")
            return
        
        print(f"Combined analysis: {len(df_epsp)} EPSP, {len(df_ipsp)} IPSP connections")
        
        # Calculate combined data range
        all_pre_z = []
        all_post_z = []
        
        if len(df_epsp) > 0:
            all_pre_z.extend(df_epsp['pre_z'].values)
            all_post_z.extend(df_epsp['post_z'].values)
        
        if len(df_ipsp) > 0:
            all_pre_z.extend(df_ipsp['pre_z'].values)
            all_post_z.extend(df_ipsp['post_z'].values)
        
        z_min = min(all_pre_z + all_post_z) - 50
        z_max = max(all_pre_z + all_post_z) + 50
        
        # Create figure with side-by-side plots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), dpi=300)
        
        # EPSP plot
        if len(df_epsp) > 0:
            pre_z_epsp = df_epsp['pre_z'].values
            post_z_epsp = df_epsp['post_z'].values
            weights_epsp = df_epsp['weight'].values
            
            scatter1 = ax1.scatter(pre_z_epsp, post_z_epsp, c=weights_epsp, s=30, alpha=0.7, 
                                 cmap='Reds', edgecolor='darkred', linewidth=0.5)
            ax1.set_title('EPSP Layer Connections', **NATURE_STYLE['subtitle'])
            ax1.plot([z_min, z_max], [z_min, z_max], 'k--', alpha=0.5, linewidth=1)
            plt.colorbar(scatter1, ax=ax1, label='Weight', shrink=0.8)
        else:
            ax1.text(0.5, 0.5, 'No EPSP Data', ha='center', va='center', 
                    transform=ax1.transAxes, fontsize=14)
        
        # IPSP plot
        if len(df_ipsp) > 0:
            pre_z_ipsp = df_ipsp['pre_z'].values
            post_z_ipsp = df_ipsp['post_z'].values
            weights_ipsp = df_ipsp['weight'].values
            
            scatter2 = ax2.scatter(pre_z_ipsp, post_z_ipsp, c=weights_ipsp, s=30, alpha=0.7, 
                                 cmap='Blues', edgecolor='darkblue', linewidth=0.5)
            ax2.set_title('IPSP Layer Connections', **NATURE_STYLE['subtitle'])
            ax2.plot([z_min, z_max], [z_min, z_max], 'k--', alpha=0.5, linewidth=1)
            plt.colorbar(scatter2, ax=ax2, label='Weight', shrink=0.8)
        else:
            ax2.text(0.5, 0.5, 'No IPSP Data', ha='center', va='center', 
                    transform=ax2.transAxes, fontsize=14)
        
        # Common formatting
        for ax in [ax1, ax2]:
            ax.set_xlabel('Pre-synaptic Z Position (μm)', **NATURE_STYLE['axis_label'])
            ax.set_ylabel('Post-synaptic Z Position (μm)', **NATURE_STYLE['axis_label'])
            ax.set_xlim(z_min, z_max)
            ax.set_ylim(z_min, z_max)
            ax.grid(True, alpha=0.3)
            ax.set_aspect('equal')
        
        plt.suptitle(f'EPSP vs IPSP Layer Connectivity - {state.upper()}', **NATURE_STYLE['main_title'])
        plt.tight_layout()
        
        # Save figure
        save_path = os.path.join(save_folder, f'epsp_ipsp_layer_comparison_{state}')
        svg_path, png_path = save_figure_dual_format(save_path, dpi=300)
        plt.close()
        
        print(f"Combined EPSP/IPSP layer analysis saved to: {save_path}")
        
    except Exception as e:
        print(f"Error in combined EPSP/IPSP layer analysis: {e}")
        import traceback
        traceback.print_exc()


def run_cli():
    """Batch entry: one directory per repeat (sim_run_<r>_<state>), task-level resume, run_done.json.

    Revision: this is the former ``if __name__ == "__main__":`` block.  The L0-L3 facade
    ``Section_6_Simulation.py`` called ``main`` instead, which runs a single simulation into
    ``Section_6/`` with no ECS repeat index and without the per-repeat directory / run_done.json
    that the schedulers wait for (Section_5 has the same split and already used run_cli).
    """
    try:
        os.chdir(_REPO_ROOT)
        print(f"[INFO] cwd={_REPO_ROOT}（形态与 Section_1 ECS 路径）")
        # Prefer the compiled RefracDetect path (Linux libnrnmech.so / Windows nrnmech.dll)
        _ensure_refracdetect_mechanism()
        if not _SECTION6_REFRAC_MECH_LOADED:
            try:
                h.nrn_load_dll('nrnmech.dll')
            except Exception:
                pass
        
        # Create different save directories based on simulation state
        script_dir = os.environ.get("SECTION6_RESULTS_ROOT_OVERRIDE", _SECTION6_DIR)
        _results_root = os.path.join(script_dir, f"simulation_results_{SIMULATION_STATE}")
        _resume_dir_env = os.environ.get('S6_RESUME_RESULTS_DIR', '').strip()
        if _resume_dir_env:
            base_output_dir = _resume_dir_env if os.path.isabs(_resume_dir_env) else os.path.join(_results_root, _resume_dir_env)
        elif SECTION6_TIMESTAMP_OUTPUT_SESSION:
            _session_tag = time.strftime("%Y%m%d_%H%M%S")
            base_output_dir = os.path.join(_results_root, f"session_{_session_tag}")
        else:
            base_output_dir = _results_root
        os.makedirs(base_output_dir, exist_ok=True)
        if SECTION6_TIMESTAMP_OUTPUT_SESSION:
            print(f"[OUTPUT] 本次结果目录（带时间戳）: {base_output_dir}")
        
        num_runs = SECTION6_NUM_REPEATS
        if SECTION_ONLY_REPEAT_INDICES is not None:
            _run_idx_list = [i + 1 for i in SECTION_ONLY_REPEAT_INDICES if i < num_runs]
        else:
            _run_idx_list = list(range(1, num_runs + 1))
        
        for run_idx in _run_idx_list:
            # Create unique directory for each run, including state information
            run_dir = os.path.join(base_output_dir, f"sim_run_{run_idx}_{SIMULATION_STATE}")
            
            # Create subdirectories for different types of output
            figures_dir = os.path.join(run_dir, "figures")
            visualizations_dir = os.path.join(figures_dir, "visualizations")
            data_dir = os.path.join(run_dir, "data")
            
            for directory in [run_dir, figures_dir, visualizations_dir, data_dir]:
                os.makedirs(directory, exist_ok=True)
            save_initial_parameter_snapshot(run_dir, run_index=run_idx)

            run_done_path = os.path.join(run_dir, "run_done.json")
            if ENABLE_TASK_RESUME and os.path.exists(run_done_path):
                print(f"\n[RESUME] Run {run_idx}/{num_runs} 已完成，跳过：{run_dir}")
                continue
            
            # Directly modify module-level variables so all saves go to this run's dir (no overwrite across runs)
            globals()['CURRENT_RUN_DIR'] = run_dir
            print(f"DEBUG: CURRENT_RUN_DIR set to: {run_dir}")
            
            print(f"\n\n========== Starting {run_idx}/{num_runs} simulation run ({SIMULATION_STATE.upper()} state) ==========\n")
            print(f"Results will be saved to: {run_dir}")
            
            # Set ECS repeat index so get_layer_specific uses Section_1/Simulation_{run_idx}_{layer}/
            globals()['_ECS_REPEAT_INDEX'] = run_idx - 1  # 0-based; explicit module global to avoid any shadowing
            
            # Check neuron morphology structure
            print("\nChecking neuron morphology structure...")
            morph_path = find_morphology_file('c10261.CNG.swc')
            if morph_path is None:
                print("Morphology file not found, using backup solution")
            else:
                section_types = inspect_morphology(morph_path)
            
            # Revision: seeds of this repeat (network draw and Schaffer input trains), written
            # with code version, switches and environment to run_manifest.json.
            _rev_net_seed = int(_rev_manifest.network_seed_for_repeat(run_idx))
            _rev_sch_seed = int(_rev_manifest.schaffer_seed_for_repeat(run_idx))
            _REV_STATE['network_seed'] = _rev_net_seed
            _REV_STATE['schaffer_seed'] = _rev_sch_seed
            _REV_STATE['network_summary'] = None
            _REV_STATE['resumed_from_ms'] = None
            _REV_STATE['lfp'] = None
            _REV_STATE['t_wall_start'] = time.time()
            _REV_STATE['t_wall_sim_start'] = None
            _REV_STATE['t_wall_sim_end'] = None
            globals()['SCHAFFER_ECS_SEED'] = _rev_sch_seed
            _rev_manifest_path = os.path.join(run_dir, 'run_manifest.json')
            _rev_manifest_base = dict(
                section='Section_6', group=str(SIMULATION_STATE), repeat=int(run_idx),
                section1_simulation=int(run_idx),
                network_seed=_rev_net_seed, schaffer_seed=_rev_sch_seed,
                total_time_ms=float(SIMULATION_PARAMS['total_time']), dt_ms=float(SIMULATION_PARAMS['dt']),
                num_cells=int(SIMULATION_PARAMS['num_neurons']),
                schaffer=dict(rate_hz=float(SCHAFFER_ECS_RATE_HZ), weight_uS=float(SCHAFFER_ECS_WEIGHT),
                              syn_per_pyr=int(SCHAFFER_ECS_SYN_PER_PYR)),
                recurrent_scale={f'{a}->{b}': float(v) for (a, b), v in RECURRENT_WEIGHT_SCALE_BY_TYPE.items()},
            )
            try:
                _rev_manifest.write(_rev_manifest_path, _REPO_ROOT_FOR_REV, status='started', **_rev_manifest_base)
            except Exception as _e:
                print(f"[REV] could not write run manifest: {type(_e).__name__}: {_e}")
            print(f"[REV] repeat {run_idx}: network_seed={_rev_net_seed} schaffer_seed={_rev_sch_seed} "
                  f"switches={_rev_flags.snapshot()}")

            # Start simulation
            print(f"\nStarting CA1 network simulation in {SIMULATION_STATE.upper()} state...")
            results = main()

            try:
                _rev_lfp_now = _REV_STATE.get('lfp')
                _t0w, _t1w = _REV_STATE.get('t_wall_sim_start'), _REV_STATE.get('t_wall_sim_end')
                _rev_manifest.write(
                    _rev_manifest_path, _REPO_ROOT_FOR_REV,
                    status='completed' if results is not None else 'failed',
                    network=_REV_STATE.get('network_summary'),
                    lfp_diagnostics=(dict(_rev_lfp_now.diagnostics) if _rev_lfp_now is not None else None),
                    simulation_state=str(SIMULATION_STATE),
                    wall_seconds_total=float(time.time() - _REV_STATE['t_wall_start']),
                    wall_seconds_integration=(float(_t1w - _t0w) if (_t0w and _t1w) else None),
                    resumed_from_ms=_REV_STATE.get('resumed_from_ms'),
                    **_rev_manifest_base)
            except Exception as _e:
                print(f"[REV] could not update run manifest: {type(_e).__name__}: {_e}")
            _REV_STATE['lfp'] = None
            
            if results is not None:
                print(f"\n{run_idx}th simulation ({SIMULATION_STATE.upper()} state) completed successfully.")
                
                # Save simulation results specific to this run, including state information
                run_results = {
                    'run_index': run_idx,
                    'simulation_state': SIMULATION_STATE,
                    'timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
                    'parameters': SIMULATION_PARAMS,
                    'save_directory': run_dir,
                    'state_specific_directory': base_output_dir,
                    'results_root': _results_root,
                    'timestamped_session': SECTION6_TIMESTAMP_OUTPUT_SESSION,
                }
                
                # Save run_results to json file
                with open(os.path.join(data_dir, 'run_metadata.json'), 'w') as f:
                    json.dump(run_results, f, indent=4)

                try:
                    with open(run_done_path, "w", encoding="utf-8") as f:
                        json.dump(
                            {
                                "status": "completed",
                                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "run_index": run_idx,
                                "simulation_state": SIMULATION_STATE,
                            },
                            f,
                            ensure_ascii=False,
                            indent=2,
                        )
                except Exception as e:
                    print(f"[WARNING] Failed to write run_done.json: {e}")
                
                print(f"Results saved to: {data_dir}")
                print(f"All {SIMULATION_STATE.upper()} state results saved to: {base_output_dir}")
            else:
                print(f"\n{run_idx}th simulation ({SIMULATION_STATE.upper()} state) failed. Please check error message.")
            
            print(f"\n========== {run_idx}/{num_runs}th simulation ({SIMULATION_STATE.upper()}) completed ==========\n")
            
        # Display summary information
        print(f"\nSimulation completion summary:")
        print(f"   State: {SIMULATION_STATE.upper()}")
        print(f"   This batch directory: {base_output_dir}")
        print(f"   State results root (all sessions): {_results_root}")
        print(f"   To switch state, modify SIMULATION_STATE near the top of this file.")
        
    except Exception as e:
        try:
            print(f"\nUnexpected error: {str(e)}")
        except:
            print("\nUnexpected error: [Encoding error - unable to display]")
        try:
            traceback.print_exc()
        except Exception:
            print("Unable to display full traceback due to encoding issues")
        sys.exit(1)


if __name__ == "__main__":
    run_cli()
