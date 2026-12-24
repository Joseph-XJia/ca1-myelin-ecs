#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""python postprocess_visualisation.py --dir Simulation_4_stratum_radiatum"""

from __future__ import annotations

import argparse
from typing import Optional
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
from datetime import datetime

try:
    import scipy.io as sio
    HAS_SCIPY = True
except ImportError:
    sio = None
    HAS_SCIPY = False

# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
SECTION_1 = Path(__file__).resolve().parent

VIS_FONTNAME = 'Arial'
VIS_FONTSIZE = 7
matplotlib.rcParams['font.family'] = VIS_FONTNAME
matplotlib.rcParams['font.size'] = VIS_FONTSIZE
matplotlib.rcParams['font.weight'] = 'bold'

AX_SIZE_CM = 6.0
MARGIN_LEFT_CM = 1.8
MARGIN_RIGHT_CM = 5.0
MARGIN_BOTTOM_CM = 1.6
MARGIN_TOP_CM = 1.2

FIG_OTHER_W_INCH = 5.0
FIG_OTHER_H_INCH = 4.0

PNG_DPI = 600
AX_LINEWIDTH = 0.75

ECS_WIDTH_VMAX = 2000.0   # nm
ECS_WIDTH_CMAP = LinearSegmentedColormap.from_list(
    'ecs_blue_white', [(0.5, 0.6, 0.88), (0.72, 0.82, 0.95), (1.0, 1.0, 1.0)], N=256
)

VELOCITY_VMAX = 1e-2
VELOCITY_SCALE_TO_UM_S = 100.0   # lattice -> equivalent μm/s (inlet scaled to 0.05 μm/s)
VELOCITY_VMAX_PHYSICAL = VELOCITY_VMAX * VELOCITY_SCALE_TO_UM_S
VEL_CMAP = 'plasma'

STREAMLINE_COLOR = '#1f77b4'
STREAMLINE_LW = 0.35
STREAMLINE_DENSITY = 25.0
STREAMLINE_STEP_DIV = 350
BACKGROUND_COLOR = 'white'

PRESSURE_VMIN, PRESSURE_VMAX = 0.30, 0.36
REDUCTION_VMAX = 100.0
ENERGY_FLUX_VMAX = 2.5e-9
ENERGY_DISSIPATION_VMAX = 1.2e-7
SCALE_LINEAR = VELOCITY_SCALE_TO_UM_S          # 100
SCALE_QUADRATIC = VELOCITY_SCALE_TO_UM_S ** 2  # 10000  (KE, dissipation)
SCALE_FLUX = VELOCITY_SCALE_TO_UM_S ** 3       # 1e6    (energy flux: u³ in 2D)
PRESSURE_VMIN_PHYS, PRESSURE_VMAX_PHYS = PRESSURE_VMIN * SCALE_LINEAR, PRESSURE_VMAX * SCALE_LINEAR
ENERGY_FLUX_VMAX_PHYS = ENERGY_FLUX_VMAX * SCALE_FLUX
ENERGY_DISSIPATION_VMAX_PHYS = ENERGY_DISSIPATION_VMAX * SCALE_QUADRATIC
CMAP_KINETIC_ENERGY = CMAP_ENERGY_FLUX = CMAP_ENERGY_DISSIPATION = 'viridis'

AX_FACE_COLOR = [0.94, 0.94, 0.96]

MAT_GLOB = 'simulation_results_mixed_cells_*.mat'


def _parse_mat_timestamp(name: str) -> tuple:
    stem = name.replace('simulation_results_mixed_cells_', '').replace('.mat', '')
    parts = stem.split('_')
    if len(parts) >= 2:
        try:
            return (int(parts[0]), int(parts[1]))
        except ValueError:
            pass
    return (0, 0)


def _get_best_mat(sim_dir: Path) -> Path | None:
    mats = list(sim_dir.glob(MAT_GLOB))
    if not mats:
        return None
    mats.sort(key=lambda p: _parse_mat_timestamp(p.name))
    return mats[-1]


def _safe_arr(m, key, default=None):
    if key not in m:
        return default
    v = m[key]
    if isinstance(v, np.ndarray):
        return np.asarray(v).ravel() if v.size > 1 else np.asarray(v)
    return v


def load_data(sim_dir: Path) -> dict | None:
    out = {}
    mat_path = _get_best_mat(sim_dir)
    if HAS_SCIPY and mat_path is not None:
        try:
            m = sio.loadmat(str(mat_path))
            arr2d_keys = {
                'ux_b', 'uy_b', 'ux_m', 'uy_m', 'obst_bare', 'obst_myelin', 'width_map_nm',
                'ecs_map', 'complete_ecs_map', 'ecs_velocity', 'reduction_map', 'pressure_myelin',
                'vorticity', 'ux_vis', 'uy_vis', 'speed_bare_vis', 'speed_myelin_vis',
                'pe_number', 'reynolds_number', 'ecs_vis', 'rho_m', 'rho_b',
                'kinetic_energy_bare', 'kinetic_energy_myelin', 'energy_flux_bare', 'energy_flux_myelin',
                'dissipation_bare', 'dissipation_myelin',
                'cell_centers', 'soma_centers', 'other_processes_centers',
            }
            for k in list(m.keys()):
                if k.startswith('__'):
                    continue
                v = m[k]
                if isinstance(v, np.ndarray):
                    if v.size == 0:
                        out[k] = v
                    elif v.size == 1 and np.issubdtype(v.dtype, np.number):
                        out[k] = float(v.flat[0]) if v.dtype.kind == 'f' else int(v.flat[0])
                    elif k in arr2d_keys and v.ndim >= 2:
                        out[k] = np.asarray(v)
                    else:
                        out[k] = np.asarray(v).ravel() if v.ndim > 1 else np.asarray(v)
                else:
                    out[k] = v
        except Exception as e:
            print(f'    Load .mat failed: {e}')
            out = {}

    need_flow = ['ux_b', 'uy_b', 'ux_m', 'uy_m', 'obst_bare', 'obst_myelin']
    need_width = ['width_map_nm', 'scale', 'lx', 'ly']
    npz_path = None
    for name in ['results_recovered.npz', 'results.npz']:
        p = sim_dir / name
        if p.exists():
            npz_path = p
            break
    if npz_path is None:
        stamped = sorted(sim_dir.glob('results_*.npz'), key=lambda x: x.stat().st_mtime, reverse=True)
        npz_path = stamped[0] if stamped else None
    if npz_path is not None:
        try:
            with np.load(npz_path, allow_pickle=True) as z:
                for k in z.files:
                    if k in out and out[k] is not None:
                        continue
                    v = np.asarray(z[k])
                    if v.size > 1 and v.ndim >= 2:
                        out[k] = v
                    elif v.size == 1:
                        out[k] = float(v.flat[0]) if v.dtype.kind == 'f' else int(v.flat[0])
                    else:
                        out[k] = v
        except Exception as e:
            print(f'    Load npz failed: {e}')

    has_flow = all(k in out for k in need_flow)
    has_width = all(k in out for k in need_width)
    if not has_flow and not has_width:
        return None

    lx_val = out.get('lx')
    ly_val = out.get('ly')
    if lx_val is not None and ly_val is not None:
        lx_val = int(np.asarray(lx_val).flat[0])
        ly_val = int(np.asarray(ly_val).flat[0])
    elif 'ux_b' in out and isinstance(out['ux_b'], np.ndarray) and out['ux_b'].ndim == 2:
        lx_val, ly_val = out['ux_b'].shape[0], out['ux_b'].shape[1]
        out['lx'], out['ly'] = lx_val, ly_val
    else:
        lx_val = ly_val = None
    arr2d_keys = {
        'ux_b', 'uy_b', 'ux_m', 'uy_m', 'obst_bare', 'obst_myelin', 'width_map_nm',
        'ecs_map', 'complete_ecs_map', 'ecs_velocity', 'reduction_map', 'pressure_myelin',
        'vorticity', 'ux_vis', 'uy_vis', 'speed_bare_vis', 'speed_myelin_vis',
        'pe_number', 'reynolds_number', 'ecs_vis', 'rho_m', 'rho_b',
        'kinetic_energy_bare', 'kinetic_energy_myelin', 'energy_flux_bare', 'energy_flux_myelin',
        'dissipation_bare', 'dissipation_myelin',
    }
    if lx_val is not None and ly_val is not None:
        for k in arr2d_keys:
            if k not in out or not isinstance(out[k], np.ndarray) or out[k].ndim != 2:
                continue
            sh = out[k].shape
            if sh == (ly_val, lx_val) and ly_val != lx_val:
                out[k] = out[k].T
    return out


def _ensure_2d_velocity(data: dict) -> bool:
    lx = data.get('lx')
    ly = data.get('ly')
    if lx is None or ly is None:
        return False
    lx, ly = int(np.asarray(lx).flat[0]), int(np.asarray(ly).flat[0])
    for key in ['ux_b', 'uy_b', 'ux_m', 'uy_m', 'obst_bare', 'obst_myelin']:
        if key not in data:
            return False
        v = data[key]
        if isinstance(v, np.ndarray) and v.size == lx * ly and v.ndim == 1:
            data[key] = v.reshape(lx, ly)
        elif isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[0] == lx and v.shape[1] == ly:
            pass
        else:
            return False
    data['lx'], data['ly'] = lx, ly
    return True


def style_axes(ax, lw=AX_LINEWIDTH):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_linewidth(lw)
    ax.spines['left'].set_linewidth(lw)
    ax.tick_params(width=lw, labelsize=VIS_FONTSIZE)


def new_square_axes():
    fig_w_inch = (AX_SIZE_CM + MARGIN_LEFT_CM + MARGIN_RIGHT_CM) / 2.54
    fig_h_inch = (AX_SIZE_CM + MARGIN_BOTTOM_CM + MARGIN_TOP_CM) / 2.54
    fig = plt.figure(figsize=(fig_w_inch, fig_h_inch), facecolor='white')
    ax = fig.add_axes([
        MARGIN_LEFT_CM / (fig_w_inch * 2.54),
        MARGIN_BOTTOM_CM / (fig_h_inch * 2.54),
        AX_SIZE_CM / (fig_w_inch * 2.54),
        AX_SIZE_CM / (fig_h_inch * 2.54),
    ])
    ax.set_facecolor(AX_FACE_COLOR)
    return fig, ax


def add_colorbar_same_height(fig, ax, im, label: str):
    cb = plt.colorbar(im, ax=ax, pad=0.3, shrink=1.0)
    cb.set_label(label, fontweight='bold', fontsize=VIS_FONTSIZE)
    cb.ax.tick_params(labelsize=VIS_FONTSIZE)
    ax_pos = ax.get_position()
    cb.ax.set_position([
        ax_pos.x1 + 0.3 * (ax_pos.width / fig.get_figwidth()),
        ax_pos.y0,
        0.02,
        ax_pos.height,
    ])
    return cb


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
def plot_ecs_width(data: dict, save_path_base: Path) -> bool:
    if 'width_map_nm' not in data or 'scale' not in data:
        return False
    width_map_nm = np.asarray(data['width_map_nm'])
    if width_map_nm.ndim != 2:
        return False
    lx, ly = width_map_nm.shape[0], width_map_nm.shape[1]
    scale = float(np.asarray(data['scale']).flat[0])
    cell_centers = data.get('cell_centers')
    cell_radii = data.get('cell_radii')
    cell_myelin_radii = data.get('cell_myelin_radii')
    if cell_centers is None:
        cell_centers = np.array([]).reshape(0, 2)
    if cell_radii is None:
        cell_radii = np.array([])
    if cell_myelin_radii is None:
        cell_myelin_radii = np.array([])
    cell_centers = np.asarray(cell_centers)
    cell_radii = np.asarray(cell_radii).ravel()
    cell_myelin_radii = np.asarray(cell_myelin_radii).ravel()

    fig, ax = new_square_axes()
    im = ax.imshow(width_map_nm.T, extent=[0, lx, 0, ly], origin='lower',
                   cmap=ECS_WIDTH_CMAP, aspect='equal', alpha=0.8, vmin=0, vmax=ECS_WIDTH_VMAX)
    ax.set_xlim([0, lx])
    ax.set_ylim([0, ly])
    tick_step = max(100, (lx + ly) // 10)
    ax.set_xticks(np.arange(0, lx + 1, tick_step))
    ax.set_yticks(np.arange(0, ly + 1, tick_step))
    n_cells = len(cell_radii) if hasattr(cell_radii, '__len__') else 0
    if n_cells > 0 and cell_centers.size >= 2:
        cc = np.asarray(cell_centers)
        cr = cell_radii
        cm = cell_myelin_radii
        for k in range(min(n_cells, len(cr), len(cm))):
            r = max(cr[k] / scale, cm[k] / scale)
            if cc.ndim >= 2:
                cx, cy = cc[k, 0], cc[k, 1]
            else:
                cx, cy = cc.flat[k * 2], cc.flat[k * 2 + 1]
            circle = patches.Circle((cy, cx), r, fill=False, edgecolor=(0.5, 0.5, 0.5), linewidth=1)
            ax.add_patch(circle)
    ax.set_xlabel('$x$ (lattice)', fontweight='bold')
    ax.set_ylabel('$y$ (lattice)', fontweight='bold')
    style_axes(ax)
    add_colorbar_same_height(fig, ax, im, 'ECS Width (nm)')
    for ext in ['.png', '.svg', '.pdf']:
        fp = save_path_base.with_suffix(ext)
        fig.savefig(fp, dpi=PNG_DPI, facecolor='white', edgecolor='none')
    plt.close(fig)
    return True


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
def plot_streamlines(ux: np.ndarray, uy: np.ndarray, obst: np.ndarray, title: str,
                     save_path_base: Path, lx: int, ly: int) -> None:
    X = np.arange(1, lx + 1)
    Y = np.arange(1, ly + 1)
    U = ux.T.copy()
    V = uy.T.copy()
    U[obst.T] = np.nan
    V[obst.T] = np.nan

    fig, ax = new_square_axes()
    ax.set_facecolor(BACKGROUND_COLOR)
    step = max(1, min(lx, ly) // STREAMLINE_STEP_DIV)
    sx = np.arange(1, lx + 1, step)
    sy = np.arange(1, ly + 1, step)
    sx, sy = np.meshgrid(sx, sy)
    start_points = np.column_stack([sx.ravel(), sy.ravel()])
    try:
        ax.streamplot(X, Y, U, V, start_points=start_points, density=STREAMLINE_DENSITY,
                      color=STREAMLINE_COLOR, linewidth=STREAMLINE_LW, arrowsize=0.4, arrowstyle='-', minlength=0.1)
    except Exception:
        ax.streamplot(X, Y, U, V, start_points=start_points, density=STREAMLINE_DENSITY,
                      color=STREAMLINE_COLOR, linewidth=STREAMLINE_LW, arrowsize=0.5, minlength=0.1)
    ax.set_xlim([0, lx])
    ax.set_ylim([0, ly])
    ax.set_xlabel('$x$ (lattice)', fontweight='bold')
    ax.set_ylabel('$y$ (lattice)', fontweight='bold')
    ax.set_aspect('equal')
    ax.set_title(title, fontweight='bold')
    tick_step = max(100, (lx + ly) // 10)
    ax.set_xticks(np.arange(0, lx + 1, tick_step))
    ax.set_yticks(np.arange(0, ly + 1, tick_step))
    style_axes(ax)
    for ext in ['.png', '.svg', '.pdf']:
        out = save_path_base.with_suffix(ext)
        fig.savefig(out, dpi=PNG_DPI, facecolor='white', edgecolor='none')
    plt.close(fig)


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
def plot_velocity_magnitude(ux: np.ndarray, uy: np.ndarray, obst: np.ndarray, title: str,
                            save_path_base: Path, lx: int, ly: int) -> bool:
    speed = np.sqrt(ux**2 + uy**2)
    speed[obst] = np.nan
    if not np.any(np.isfinite(speed)):
        return False
    speed_um_s = speed * VELOCITY_SCALE_TO_UM_S
    fig, ax = new_square_axes()
    im = ax.imshow(speed_um_s.T, extent=[0, lx, 0, ly], origin='lower', cmap=VEL_CMAP, aspect='equal', vmin=0, vmax=VELOCITY_VMAX_PHYSICAL)
    ax.set_xlim([0, lx])
    ax.set_ylim([0, ly])
    tick_step = max(100, (lx + ly) // 10)
    ax.set_xticks(np.arange(0, lx + 1, tick_step))
    ax.set_yticks(np.arange(0, ly + 1, tick_step))
    ax.set_xlabel('$x$ (lattice)', fontweight='bold')
    ax.set_ylabel('$y$ (lattice)', fontweight='bold')
    style_axes(ax)
    ax.set_title(title, fontweight='bold')
    add_colorbar_same_height(fig, ax, im, 'Equivalent velocity (μm/s)')
    for ext in ['.png', '.svg', '.pdf']:
        out = save_path_base.with_suffix(ext)
        fig.savefig(out, dpi=PNG_DPI, facecolor='white', edgecolor='none')
    plt.close(fig)
    return True


def _save_fig(fig, save_path_base: Path) -> None:
    for ext in ['.png', '.svg', '.pdf']:
        fp = save_path_base.with_suffix(ext)
        fig.savefig(fp, dpi=PNG_DPI, facecolor='white', edgecolor='none')
    plt.close(fig)


def _tick_step(lx: int, ly: int):
    return max(100, (lx + ly) // 10)


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
def plot_geometry(data: dict, save_path_base: Path, lx: int, ly: int) -> bool:
    obst = data.get('obst_myelin')
    if obst is None or not isinstance(obst, np.ndarray):
        return False
    obst = np.asarray(obst, dtype=bool)
    if obst.shape == (ly, lx):
        obst = obst.T
    elif obst.shape != (lx, ly):
        return False
    if np.all(~obst):
        obst_bare = data.get('obst_bare')
        if obst_bare is not None:
            obst_bare = np.asarray(obst_bare, dtype=bool)
            if obst_bare.shape == (ly, lx):
                obst_bare = obst_bare.T
            if obst_bare.shape == (lx, ly) and np.any(obst_bare):
                obst = obst_bare
    if np.all(~obst):
        return False
    fig, ax = new_square_axes()
    inverted_obst = (~obst.T).astype(float)
    cmap = LinearSegmentedColormap.from_list('geom', [(0, 0, 0), (0.94, 0.94, 0.96)], N=256)
    ax.imshow(inverted_obst, extent=[0, lx, 0, ly], origin='lower', cmap=cmap,
              vmin=0, vmax=1, interpolation='nearest')
    ax.set_xlim([0, lx])
    ax.set_ylim([0, ly])
    ax.set_xticks(np.arange(0, lx + 1, _tick_step(lx, ly)))
    ax.set_yticks(np.arange(0, ly + 1, _tick_step(lx, ly)))
    ax.set_xlabel('$x$ (lattice)', fontweight='bold')
    ax.set_ylabel('$y$ (lattice)', fontweight='bold')
    ax.set_aspect('equal')
    style_axes(ax)
    ax.set_title('Geometry', fontweight='bold')
    _save_fig(fig, save_path_base)
    return True


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
def plot_ecs_velocity(data: dict, save_path_base: Path, lx: int, ly: int, flow_kind: str = 'myelin') -> bool:
    if flow_kind == 'bare':
        ux, uy = data.get('ux_b'), data.get('uy_b')
        obst = data.get('obst_bare')
    else:
        ux, uy = data.get('ux_m'), data.get('uy_m')
        obst = data.get('obst_myelin')
    if ux is None or uy is None or obst is None:
        return False
    ux = np.asarray(ux)
    uy = np.asarray(uy)
    obst = np.asarray(obst, dtype=bool)
    if ux.shape != (lx, ly):
        return False
    ecs_map = ~obst
    speed = np.sqrt(ux**2 + uy**2)
    ecs_vel = speed.copy()
    ecs_vel[~ecs_map] = np.nan
    label = 'MY-' if flow_kind == 'bare' else 'MY+'
    ecs_vel_um_s = ecs_vel * VELOCITY_SCALE_TO_UM_S
    fig, ax = new_square_axes()
    im = ax.imshow(ecs_vel_um_s.T, extent=[0, lx, 0, ly], origin='lower', cmap=VEL_CMAP,
                   aspect='equal', vmin=0, vmax=VELOCITY_VMAX_PHYSICAL)
    ax.set_xlim([0, lx])
    ax.set_ylim([0, ly])
    ax.set_xticks(np.arange(0, lx + 1, _tick_step(lx, ly)))
    ax.set_yticks(np.arange(0, ly + 1, _tick_step(lx, ly)))
    ax.set_xlabel('$x$ (lattice)', fontweight='bold')
    ax.set_ylabel('$y$ (lattice)', fontweight='bold')
    style_axes(ax)
    ax.set_title(f'ECS Velocity - {label}', fontweight='bold')
    add_colorbar_same_height(fig, ax, im, 'Equivalent velocity (μm/s)')
    _save_fig(fig, save_path_base)
    return True


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
def plot_velocity_reduction(data: dict, save_path_base: Path, lx: int, ly: int) -> bool:
    red = data.get('reduction_map')
    if red is None:
        ux_b, uy_b = data.get('ux_b'), data.get('uy_b')
        ux_m, uy_m = data.get('ux_m'), data.get('uy_m')
        obst_bare = data.get('obst_bare')
        obst_myelin = data.get('obst_myelin')
        if any(x is None for x in (ux_b, uy_b, ux_m, uy_m, obst_bare, obst_myelin)):
            return False
        sb = np.sqrt(np.asarray(ux_b)**2 + np.asarray(uy_b)**2)
        sm = np.sqrt(np.asarray(ux_m)**2 + np.asarray(uy_m)**2)
        obst_bare = np.asarray(obst_bare, dtype=bool)
        obst_myelin = np.asarray(obst_myelin, dtype=bool)
        red = np.full((lx, ly), np.nan)
        for i in range(lx):
            for j in range(ly):
                if not obst_bare[i, j] and not obst_myelin[i, j] and sb[i, j] > 1e-6:
                    red[i, j] = (sb[i, j] - sm[i, j]) / sb[i, j] * 100
                elif not obst_bare[i, j] and obst_myelin[i, j]:
                    red[i, j] = 100
    else:
        red = np.asarray(red)
        if red.shape != (lx, ly):
            return False
    fig, ax = new_square_axes()
    im = ax.imshow(red.T, extent=[0, lx, 0, ly], origin='lower', cmap='viridis',
                   aspect='equal', vmin=0, vmax=REDUCTION_VMAX)
    ax.set_xlim([0, lx])
    ax.set_ylim([0, ly])
    ax.set_xticks(np.arange(0, lx + 1, _tick_step(lx, ly)))
    ax.set_yticks(np.arange(0, ly + 1, _tick_step(lx, ly)))
    ax.set_xlabel('$x$ (lattice)', fontweight='bold')
    ax.set_ylabel('$y$ (lattice)', fontweight='bold')
    style_axes(ax)
    ax.set_title('Velocity Reduction (%)', fontweight='bold')
    add_colorbar_same_height(fig, ax, im, 'Reduction (%)')
    _save_fig(fig, save_path_base)
    return True


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
def plot_pressure(data: dict, save_path_base: Path, lx: int, ly: int, flow_kind: str = 'myelin') -> bool:
    label = 'MY-' if flow_kind == 'bare' else 'MY+'
    if flow_kind == 'bare':
        rho, obst = data.get('rho_b'), data.get('obst_bare')
    else:
        rho, obst = data.get('rho_m'), data.get('obst_myelin')
    if obst is None:
        return False
    obst = np.asarray(obst, dtype=bool)
    if rho is not None:
        rho = np.asarray(rho)
        if rho.shape != (lx, ly):
            return False
        cs2 = 1.0 / 3.0
        press = rho * cs2
        press[obst] = np.nan
    elif flow_kind == 'myelin' and data.get('pressure_myelin') is not None:
        press = np.asarray(data['pressure_myelin'])
        if press.shape != (lx, ly):
            return False
        press = press.copy()
        press[obst] = np.nan
    else:
        return False
    press_equiv = press * SCALE_LINEAR
    fig, ax = new_square_axes()
    im = ax.imshow(press_equiv.T, extent=[0, lx, 0, ly], origin='lower', cmap='viridis',
                   aspect='equal', vmin=PRESSURE_VMIN_PHYS, vmax=PRESSURE_VMAX_PHYS)
    ax.set_xlim([0, lx])
    ax.set_ylim([0, ly])
    ax.set_xticks(np.arange(0, lx + 1, _tick_step(lx, ly)))
    ax.set_yticks(np.arange(0, ly + 1, _tick_step(lx, ly)))
    ax.set_xlabel('$x$ (lattice)', fontweight='bold')
    ax.set_ylabel('$y$ (lattice)', fontweight='bold')
    style_axes(ax)
    ax.set_title(f'Pressure Field - {label}', fontweight='bold')
    add_colorbar_same_height(fig, ax, im, 'Equivalent pressure (×100)')
    _save_fig(fig, save_path_base)
    return True


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
def plot_vorticity(data: dict, save_path_base: Path, lx: int, ly: int, flow_kind: str = 'myelin') -> bool:
    if flow_kind == 'bare':
        ux, uy = data.get('ux_b'), data.get('uy_b')
        obst = data.get('obst_bare')
    else:
        ux, uy = data.get('ux_m'), data.get('uy_m')
        obst = data.get('obst_myelin')
    if ux is None or uy is None or obst is None:
        return False
    ux = np.asarray(ux)
    uy = np.asarray(uy)
    obst = np.asarray(obst, dtype=bool)
    if ux.shape != (lx, ly):
        return False
    duy_dx, _ = np.gradient(uy)
    _, dux_dy = np.gradient(ux)
    vort = duy_dx - dux_dy
    vort[obst] = np.nan
    vort[0, :] = np.nan
    label = 'MY-' if flow_kind == 'bare' else 'MY+'
    vmin, vmax = np.nanpercentile(vort, [2, 98])
    if not np.isfinite(vmin):
        vmin, vmax = -1e-5, 1e-5
    fig, ax = new_square_axes()
    try:
        cmap_vort = matplotlib.colormaps['RdBu_r'].copy()
    except (AttributeError, KeyError):
        cmap_vort = plt.cm.get_cmap('RdBu_r').copy()
    cmap_vort.set_bad(color=(0.5, 0.5, 0.5))
    im = ax.imshow(vort.T, extent=[0, lx, 0, ly], origin='lower', cmap=cmap_vort,
                   aspect='equal', vmin=vmin, vmax=vmax)
    ax.set_xlim([0, lx])
    ax.set_ylim([0, ly])
    ax.set_xticks(np.arange(0, lx + 1, _tick_step(lx, ly)))
    ax.set_yticks(np.arange(0, ly + 1, _tick_step(lx, ly)))
    ax.set_xlabel('$x$ (lattice)', fontweight='bold')
    ax.set_ylabel('$y$ (lattice)', fontweight='bold')
    style_axes(ax)
    ax.set_title(f'Vorticity Field - {label}', fontweight='bold')
    add_colorbar_same_height(fig, ax, im, 'Vorticity')
    _save_fig(fig, save_path_base)
    return True


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
def plot_ecs_visualization(data: dict, save_path_base: Path, lx: int, ly: int) -> bool:
    ecs_map = data.get('complete_ecs_map')
    if ecs_map is None:
        ecs_map = data.get('ecs_map')
    if ecs_map is None:
        obst_myelin = data.get('obst_myelin')
        if obst_myelin is None:
            return False
        ecs_map = ~np.asarray(obst_myelin, dtype=bool)
    else:
        ecs_map = np.asarray(ecs_map, dtype=bool)
    if ecs_map.shape != (lx, ly):
        return False
    scale = float(np.asarray(data.get('scale', 1.0)).flat[0])
    fig, ax = new_square_axes()
    ecs_vis = ecs_map.astype(float)
    color_ecs = np.array([230, 255, 230]) / 255.0
    cmap = plt.matplotlib.colors.ListedColormap([[0.3, 0.3, 0.3], color_ecs])
    im = ax.imshow(ecs_vis.T, extent=[0, lx, 0, ly], origin='lower', cmap=cmap, vmin=0, vmax=1, aspect='equal')
    cell_centers = data.get('cell_centers')
    cell_radii = data.get('cell_radii')
    cell_myelin_radii = data.get('cell_myelin_radii')
    if cell_centers is not None and cell_radii is not None:
        cc = np.asarray(cell_centers)
        cr = np.asarray(cell_radii).ravel()
        cm = np.asarray(cell_myelin_radii).ravel() if cell_myelin_radii is not None else cr
        for k in range(min(len(cr), cc.shape[0] if cc.ndim >= 2 else len(cc) // 2)):
            r = max(cr[k] / scale, (cm[k] if k < len(cm) else cr[k]) / scale)
            if cc.ndim >= 2:
                cx, cy = cc[k, 0], cc[k, 1]
            else:
                cx, cy = cc.flat[k * 2], cc.flat[k * 2 + 1]
            circle = patches.Circle((cy, cx), r, fill=False, edgecolor=(0.5, 0.5, 0.5), linewidth=1)
            ax.add_patch(circle)
    ax.set_xlim([0, lx])
    ax.set_ylim([0, ly])
    ax.set_xticks(np.arange(0, lx + 1, _tick_step(lx, ly)))
    ax.set_yticks(np.arange(0, ly + 1, _tick_step(lx, ly)))
    ax.set_xlabel('$x$ (lattice)', fontweight='bold')
    ax.set_ylabel('$y$ (lattice)', fontweight='bold')
    style_axes(ax)
    ax.set_title('ECS Visualization', fontweight='bold')
    cb = plt.colorbar(im, ax=ax, pad=0.3, shrink=1.0, ticks=[0, 1])
    cb.ax.set_yticklabels(['Cell Structures', 'ECS'])
    cb.ax.tick_params(labelsize=VIS_FONTSIZE)
    ax_pos = ax.get_position()
    cb.ax.set_position([ax_pos.x1 + 0.3 * (ax_pos.width / fig.get_figwidth()), ax_pos.y0, 0.02, ax_pos.height])
    _save_fig(fig, save_path_base)
    return True


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
TARGET_GAP_MIN_NM = 38
TARGET_GAP_MAX_NM = 64


def plot_gap_distribution(data: dict, save_path_base: Path) -> bool:
    gaps = data.get('valid_gaps')
    if gaps is not None:
        gaps = np.asarray(gaps).ravel()
    if gaps is None or len(gaps) == 0:
        gaps = data.get('nearest_gaps_nm')
        if gaps is not None:
            gaps = np.asarray(gaps).ravel()
    if gaps is None or len(gaps) == 0:
        return False
    in_target_pct = None
    if data.get('valid_gaps') is not None and np.asarray(data['valid_gaps']).size > 0:
        in_target_pct = data.get('nearest_in_target_full')
    if in_target_pct is None or (isinstance(in_target_pct, float) and np.isnan(in_target_pct)):
        in_target_pct = data.get('in_target', np.nan)
    in_target_pct = float(np.asarray(in_target_pct).flat[0]) if np.asarray(in_target_pct).size > 0 else np.nan
    use_full = data.get('valid_gaps') is not None and np.asarray(data['valid_gaps']).size > 0
    label_main = 'Gap width (Cell Structures, nearest-neighbor)' if use_full else 'Gap width (cells only, nearest-neighbor)'
    median_gap = float(np.median(gaps))
    n_bins = 25
    counts, bin_edges = np.histogram(gaps, bins=n_bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    base = save_path_base.parent / save_path_base.stem
    np.savetxt(f'{base}_raw.csv', gaps.reshape(-1, 1), delimiter=',', header='Gap_width_nm', comments='')
    binned = np.column_stack([bin_centers, counts, bin_edges[:-1], bin_edges[1:]])
    np.savetxt(f'{base}_binned.csv', binned, delimiter=',',
               header='Bin_center_nm,Count,Bin_left_nm,Bin_right_nm', comments='')
    fig, ax = plt.subplots(figsize=(FIG_OTHER_W_INCH, FIG_OTHER_H_INCH))
    ax.hist(gaps, bins=n_bins, color=(0.3, 0.7, 0.3), alpha=0.8, edgecolor='k', linewidth=0.5, label=label_main)
    ax.axvline(median_gap, color='k', linewidth=1.5, linestyle='-', label=f'Median: {median_gap:.1f} nm')
    if not np.isnan(in_target_pct):
        ax.text(0.05, 0.95, f'Target compliance: {in_target_pct:.1f}%',
                transform=ax.transAxes, verticalalignment='top', fontsize=VIS_FONTSIZE, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='w', edgecolor='k'))
    ax.axvline(TARGET_GAP_MIN_NM, color='g', linewidth=1.5, linestyle='--', label=f'Target min: {TARGET_GAP_MIN_NM} nm')
    ax.axvline(TARGET_GAP_MAX_NM, color='r', linewidth=1.5, linestyle='--', label=f'Target max: {TARGET_GAP_MAX_NM} nm')
    ax.set_xlabel('Gap width (nm)', fontweight='bold')
    ax.set_ylabel('Count', fontweight='bold')
    ax.set_title('Gap Distribution (Cell Structures)' if use_full else 'Gap Distribution (cells only)', fontweight='bold')
    ax.legend(loc='upper right', fontsize=VIS_FONTSIZE)
    ax.grid(True)
    style_axes(ax)
    plt.tight_layout()
    _save_fig(fig, save_path_base)
    plt.close(fig)
    return True


def _summary_scalar(data: dict, key: str, default=None):
    v = data.get(key, default)
    if v is None:
        return np.nan if default is None else default
    v = np.asarray(v)
    if v.size == 0:
        return np.nan if default is None else default
    return float(v.flat[0]) if v.dtype.kind == 'f' or np.issubdtype(v.dtype, np.floating) else int(v.flat[0])


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
def plot_geometry_summary(data: dict, save_path_base: Path, lx: int, ly: int) -> bool:
    scale = _summary_scalar(data, 'scale', 1.0)
    num_cells = int(_summary_scalar(data, 'num_cells', 0))
    if num_cells <= 0:
        return False
    num_pyramidal = int(_summary_scalar(data, 'num_pyramidal', 0))
    num_interneuron = int(_summary_scalar(data, 'num_interneuron', 0))
    num_astrocyte = int(_summary_scalar(data, 'num_astrocyte', 0))
    num_oligodendrocyte = int(_summary_scalar(data, 'num_oligodendrocyte', 0))
    myelin_layers_pyr = int(_summary_scalar(data, 'myelin_layers_pyramidal_MYplus', 0))
    myelin_layers_int = int(_summary_scalar(data, 'myelin_layers_interneuron_MYplus', 0))
    myelin_layers_MYminus = int(_summary_scalar(data, 'myelin_layers_MYminus_min', 0))
    total_myelin_thickness_pyr_um = (myelin_layers_pyr * 15) / 1000
    total_myelin_thickness_int_um = (myelin_layers_int * 15) / 1000
    current_layer = str(data.get('current_layer', 'stratum_radiatum'))
    if isinstance(current_layer, np.ndarray):
        current_layer = str(current_layer.flat[0]) if current_layer.size > 0 else 'stratum_radiatum'
    is_pyramidal_layer = (current_layer == 'pyramidal_layer')
    cell_label = 'Cell Processes' if is_pyramidal_layer else 'Total cells'

    porosity_bare = _summary_scalar(data, 'porosity_bare', np.nan)
    porosity_myelin = _summary_scalar(data, 'porosity_myelin', np.nan)
    ecs_fraction = _summary_scalar(data, 'ecs_fraction', np.nan)
    ecs_median = _summary_scalar(data, 'ecs_median', np.nan)
    ecs_in_range = _summary_scalar(data, 'ecs_in_range', np.nan)
    ecs_gap_median = _summary_scalar(data, 'ecs_gap_median', np.nan)
    ecs_gap_in_range = _summary_scalar(data, 'ecs_gap_in_range', np.nan)
    in_target = _summary_scalar(data, 'in_target', np.nan)
    if np.isnan(in_target):
        in_target = _summary_scalar(data, 'nearest_in_target_full', np.nan)

    txt = [
        '\\textbf{Geometry Summary (Mixed Cell Types)}', '',
        f'Domain: {lx*scale:.2f} × {ly*scale:.2f} μm²',
        f'{cell_label}: {num_cells}',
        f'  Pyramidal: {num_pyramidal} ({num_pyramidal/max(1,num_cells)*100:.1f}%)',
        f'  Interneuron: {num_interneuron} ({num_interneuron/max(1,num_cells)*100:.1f}%)',
        f'  Astrocyte: {num_astrocyte} ({num_astrocyte/max(1,num_cells)*100:.1f}%)',
        f'  Oligodendrocyte: {num_oligodendrocyte} ({num_oligodendrocyte/max(1,num_cells)*100:.1f}%)',
        '', 'Myelin model (Paired Sample):',
        f'  MY+ Pyramidal layers: {myelin_layers_pyr}',
        f'  MY+ Interneuron layers: {myelin_layers_int}',
        f'  MY- All axons: {myelin_layers_MYminus} layers (fixed)',
        f'  MY+ Pyramidal thickness: {total_myelin_thickness_pyr_um*1000:.0f} nm',
        f'  MY+ Interneuron thickness: {total_myelin_thickness_int_um*1000:.0f} nm',
        '', 'ECS properties:',
    ]
    if not np.isnan(porosity_bare):
        txt.append(f'  Porosity (MY-): {porosity_bare*100:.1f}%')
    if not np.isnan(porosity_myelin):
        txt.append(f'  Porosity (MY+): {porosity_myelin*100:.1f}%')
    txt.extend([
        f'  Volume fraction: {ecs_fraction*100:.1f}%' if not np.isnan(ecs_fraction) else '  Volume fraction: N/A',
        f'  Traditional width median: {ecs_median:.1f} nm (in-range {ecs_in_range:.1f}%)' if not np.isnan(ecs_median) else '  Traditional width median: N/A',
        f'  Pair gap median: {ecs_gap_median:.1f} nm (in-range {ecs_gap_in_range:.1f}%)' if not np.isnan(ecs_gap_median) else '  Pair gap median: N/A',
        f'  Nearest gaps in target: {in_target:.1f}%' if not np.isnan(in_target) else '  Nearest gaps in target: N/A',
    ])

    fig, ax = plt.subplots(figsize=(FIG_OTHER_W_INCH, FIG_OTHER_H_INCH), facecolor='white')
    ax.axis('off')
    ax.text(0.1, 0.95, '\n'.join(txt), transform=ax.transAxes,
            verticalalignment='top', fontsize=VIS_FONTSIZE, fontweight='bold')
    plt.tight_layout()
    _save_fig(fig, save_path_base)
    plt.close(fig)
    return True


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
def plot_flow_summary(data: dict, save_path_base: Path, lx: int, ly: int) -> bool:
    scale = _summary_scalar(data, 'scale', 1.0)
    mean_vel_bare = _summary_scalar(data, 'mean_vel_bare', np.nan)
    mean_vel_myelin = _summary_scalar(data, 'mean_vel_myelin', np.nan)
    mean_vel_ecs = _summary_scalar(data, 'mean_vel_ecs', np.nan)
    reduction = _summary_scalar(data, 'reduction', np.nan)
    sim_time = _summary_scalar(data, 'sim_time', np.nan)
    in_target = _summary_scalar(data, 'in_target', np.nan)
    if np.isnan(in_target):
        in_target = _summary_scalar(data, 'nearest_in_target_full', np.nan)
    porosity_bare = _summary_scalar(data, 'porosity_bare', np.nan)
    porosity_myelin = _summary_scalar(data, 'porosity_myelin', np.nan)

    mean_bare_um_s = mean_vel_bare * VELOCITY_SCALE_TO_UM_S if not np.isnan(mean_vel_bare) else np.nan
    mean_myelin_um_s = mean_vel_myelin * VELOCITY_SCALE_TO_UM_S if not np.isnan(mean_vel_myelin) else np.nan
    mean_ecs_um_s = mean_vel_ecs * VELOCITY_SCALE_TO_UM_S if not np.isnan(mean_vel_ecs) else np.nan
    txt_flow = [
        '\\textbf{Flow Simulation Summary}', '',
        f'Domain: {lx*scale:.2f} × {ly*scale:.2f} μm²',
        f'Simulation time: {sim_time:.1f} s' if not np.isnan(sim_time) else 'Simulation time: N/A',
        '', '\\textbf{Flow Statistics} (equivalent μm/s, inlet scaled to 0.05 μm/s):',
        f'MY- velocity: {mean_bare_um_s:.4f} μm/s' if not np.isnan(mean_bare_um_s) else 'MY- velocity: N/A',
        f'MY+ velocity: {mean_myelin_um_s:.4f} μm/s' if not np.isnan(mean_myelin_um_s) else 'MY+ velocity: N/A',
        f'ECS velocity: {mean_ecs_um_s:.4f} μm/s' if not np.isnan(mean_ecs_um_s) else 'ECS velocity: N/A',
        f'Reduction: {reduction:.1f}%' if not np.isnan(reduction) else 'Reduction: N/A',
    ]
    if not np.isnan(porosity_bare) or not np.isnan(porosity_myelin):
        p_b = f'{porosity_bare*100:.1f}%' if not np.isnan(porosity_bare) else 'N/A'
        p_m = f'{porosity_myelin*100:.1f}%' if not np.isnan(porosity_myelin) else 'N/A'
        txt_flow.append(f'Porosity (MY-/MY+): {p_b} / {p_m}')
    if 'total_ke_bare' in data:
        txt_flow.extend([
            '', '\\textbf{Energy Statistics (2D Flow Cascade)}:',
            f'Total KE: MY-={data["total_ke_bare"]:.3e}, MY+={data.get("total_ke_myelin", np.nan):.3e}',
            f'Mean KE: MY-={data.get("mean_ke_bare", np.nan):.3e}, MY+={data.get("mean_ke_myelin", np.nan):.3e}, ECS={data.get("mean_ke_ecs", np.nan):.3e}',
            f'Energy reduction: KE={data.get("ke_reduction", np.nan):.1f}%, Flux={data.get("flux_reduction", np.nan):.1f}%',
        ])
    txt_flow.extend([
        '', '\\textbf{Gap Statistics (Nearest)}:',
        f'In target: {in_target:.1f}%' if not np.isnan(in_target) else 'In target: N/A',
        '\\textbf{Stability}:',
        f'Co (MY-/MY+): {data.get("Co_bare", np.nan):.3g} / {data.get("Co_my", np.nan):.3g}, Ma (MY-/MY+): {data.get("Ma_bare", np.nan):.3g} / {data.get("Ma_my", np.nan):.3g}, ω={data.get("omega", np.nan):.4f}, ν={data.get("nu", np.nan):.3g}',
        f'div(u) mean/max (MY-): {data.get("div_b_mean", np.nan):.2e} / {data.get("div_b_max", np.nan):.2e}',
        f'div(u) mean/max (MY+): {data.get("div_m_mean", np.nan):.2e} / {data.get("div_m_max", np.nan):.2e}',
    ])

    fig, ax = plt.subplots(figsize=(FIG_OTHER_W_INCH, FIG_OTHER_H_INCH), facecolor='white')
    ax.axis('off')
    ax.text(0.05, 0.95, '\n'.join(txt_flow), transform=ax.transAxes,
            verticalalignment='top', fontsize=VIS_FONTSIZE, fontweight='bold')
    plt.tight_layout()
    _save_fig(fig, save_path_base)
    plt.close(fig)
    return True


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
def _build_peclet_reynolds_scaled(
    data: dict, lx: int, ly: int, kind: str, flow_kind: str
) -> Optional[np.ndarray]:
    width_map = data.get('width_map_nm')
    if width_map is None:
        return None
    width_map = np.asarray(width_map)
    if width_map.shape != (lx, ly):
        return None
    if flow_kind == 'bare':
        ux, uy = data.get('ux_b'), data.get('uy_b')
        obst = data.get('obst_bare')
    else:
        ux, uy = data.get('ux_m'), data.get('uy_m')
        obst = data.get('obst_myelin')
    if ux is None or uy is None or obst is None:
        return None
    obst = np.asarray(obst, dtype=bool)
    ecs_map = ~obst
    ecs_map[0, :] = False
    speed = np.sqrt(np.asarray(ux) ** 2 + np.asarray(uy) ** 2)
    L = width_map * 1e-9
    L[L < 1e-9] = 1e-9
    scale_vel = (float(np.asarray(data.get('scale', 1.0)).flat[0]) * 1e-6) / 1.0
    if kind == 'peclet':
        D = 1e-9
        arr = (speed * scale_vel) * L / D
    elif kind == 'reynolds':
        nu = 1e-6
        arr = (speed * scale_vel) * L / nu
    else:
        return None
    arr = np.asarray(arr, dtype=float)
    arr[~ecs_map] = np.nan
    arr = arr * SCALE_LINEAR
    return arr


def _peclet_reynolds_shared_range(data: dict, lx: int, ly: int, kind: str):
    a = _build_peclet_reynolds_scaled(data, lx, ly, kind, 'bare')
    b = _build_peclet_reynolds_scaled(data, lx, ly, kind, 'myelin')
    if a is None or b is None:
        return None, None
    valid = np.concatenate([a[~np.isnan(a)], b[~np.isnan(b)]])
    if len(valid) == 0:
        return None, None
    vmin = float(np.nanmin(valid))
    vmax = float(np.percentile(valid, 99))
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        return None, None
    if vmax <= vmin:
        vmax = vmin + max(abs(vmin) * 1e-12, 1e-30)
    return vmin, vmax


def plot_velocity_component(ux_or_uy: np.ndarray, obst: np.ndarray, lx: int, ly: int,
                           title: str, cbar_label: str, save_path_base: Path) -> bool:
    arr = np.asarray(ux_or_uy)
    if arr.shape != (lx, ly):
        return False
    arr = arr.copy()
    arr[obst] = np.nan
    arr_um_s = arr * VELOCITY_SCALE_TO_UM_S
    vmin, vmax = np.nanpercentile(arr_um_s, [2, 98])
    if not np.isfinite(vmin):
        vmin, vmax = -VELOCITY_VMAX_PHYSICAL, VELOCITY_VMAX_PHYSICAL
    v_abs = max(np.abs(vmin), np.abs(vmax), 1e-10)
    vmin, vmax = -v_abs, v_abs
    fig, ax = new_square_axes()
    im = ax.imshow(arr_um_s.T, extent=[0, lx, 0, ly], origin='lower', cmap=VEL_CMAP,
                   aspect='equal', vmin=vmin, vmax=vmax)
    ax.set_xlim([0, lx])
    ax.set_ylim([0, ly])
    ax.set_xticks(np.arange(0, lx + 1, _tick_step(lx, ly)))
    ax.set_yticks(np.arange(0, ly + 1, _tick_step(lx, ly)))
    ax.set_xlabel('$x$ (lattice)', fontweight='bold')
    ax.set_ylabel('$y$ (lattice)', fontweight='bold')
    style_axes(ax)
    ax.set_title(title, fontweight='bold')
    add_colorbar_same_height(fig, ax, im, cbar_label)
    _save_fig(fig, save_path_base)
    return True


def plot_peclet_reynolds(
    data: dict,
    save_path_base: Path,
    lx: int,
    ly: int,
    kind: str,
    flow_kind: str = 'myelin',
    vmin_global: Optional[float] = None,
    vmax_global: Optional[float] = None,
) -> bool:
    arr = _build_peclet_reynolds_scaled(data, lx, ly, kind, flow_kind)
    if arr is None:
        return False
    label = 'MY-' if flow_kind == 'bare' else 'MY+'
    if kind == 'peclet':
        title, cbar_label = f'Equivalent Péclet Number - {label}', 'Pe'
    else:
        title, cbar_label = f'Equivalent Reynolds Number - {label}', 'Re'
    valid = arr[~np.isnan(arr)]
    if len(valid) == 0:
        return False
    if (
        vmin_global is not None
        and vmax_global is not None
        and np.isfinite(vmin_global)
        and np.isfinite(vmax_global)
        and vmax_global > vmin_global
    ):
        vmin_plot, vmax_plot = float(vmin_global), float(vmax_global)
    else:
        vmin_plot = float(np.nanmin(arr))
        vmax_plot = float(np.percentile(valid, 99))
        if vmax_plot <= vmin_plot:
            vmin_plot, vmax_plot = 0.0, 1.0
    fig, ax = new_square_axes()
    im = ax.imshow(arr.T, extent=[0, lx, 0, ly], origin='lower', cmap='plasma',
                   aspect='equal', vmin=vmin_plot, vmax=vmax_plot)
    ax.set_xlim([0, lx])
    ax.set_ylim([0, ly])
    ax.set_xticks(np.arange(0, lx + 1, _tick_step(lx, ly)))
    ax.set_yticks(np.arange(0, ly + 1, _tick_step(lx, ly)))
    ax.set_xlabel('$x$ (lattice)', fontweight='bold')
    ax.set_ylabel('$y$ (lattice)', fontweight='bold')
    style_axes(ax)
    ax.set_title(title, fontweight='bold')
    cb = add_colorbar_same_height(fig, ax, im, cbar_label)
    try:
        mx = max(abs(vmax_plot), abs(vmin_plot))
        if mx > 0 and mx < 1e-2:
            cb.ax.ticklabel_format(style='sci', scilimits=(0, 0), useMathText=True)
    except Exception:
        pass
    _save_fig(fig, save_path_base)
    return True


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
def _energy_vis_and_obst(data: dict, key: str, obst_key: str, lx: int, ly: int):
    arr = data.get(key)
    obst = data.get(obst_key)
    if arr is None or obst is None:
        return None, False
    arr = np.asarray(arr, dtype=float)
    obst = np.asarray(obst, dtype=bool)
    if arr.ndim != 2 or arr.shape != (lx, ly):
        return None, False
    if obst.shape != (lx, ly):
        if obst.size == lx * ly:
            obst = obst.reshape(lx, ly)
        else:
            return None, False
    vis = arr.copy()
    vis[obst] = np.nan
    return vis, True


def _energy_shared_range(data: dict, lx: int, ly: int, field: str):
    if field == 'kinetic_energy':
        keys = ('kinetic_energy_bare', 'kinetic_energy_myelin')
        obst_keys = ('obst_bare', 'obst_myelin')
        default_min, default_max = 0.0, 1.0
    elif field == 'energy_flux':
        keys = ('energy_flux_bare', 'energy_flux_myelin')
        obst_keys = ('obst_bare', 'obst_myelin')
        default_min, default_max = 0.0, ENERGY_FLUX_VMAX
    elif field == 'dissipation':
        keys = ('dissipation_bare', 'dissipation_myelin')
        obst_keys = ('obst_bare', 'obst_myelin')
        default_min, default_max = 0.0, ENERGY_DISSIPATION_VMAX
    else:
        return None, None
    mins, maxs = [], []
    for k, ok in zip(keys, obst_keys):
        vis, ok_ = _energy_vis_and_obst(data, k, ok, lx, ly)
        if not ok_ or vis is None:
            continue
        valid = vis[~np.isnan(vis)]
        if len(valid) == 0:
            continue
        mins.append(float(np.nanmin(valid)))
        maxs.append(float(np.percentile(valid, 99)))
    if not mins or not maxs:
        return None, None
    vmin = min(mins) if field == 'kinetic_energy' else default_min
    vmax = max(maxs)
    if vmax <= vmin:
        vmax = vmin + 1e-10
    return vmin, vmax


def plot_kinetic_energy_field(data: dict, save_path_base: Path, lx: int, ly: int, kind: str = 'myelin',
                             vmin_global: Optional[float] = None, vmax_global: Optional[float] = None) -> bool:
    key = 'kinetic_energy_bare' if kind == 'bare' else 'kinetic_energy_myelin'
    obst_key = 'obst_bare' if kind == 'bare' else 'obst_myelin'
    ke_vis, ok = _energy_vis_and_obst(data, key, obst_key, lx, ly)
    if not ok:
        return False
    ke_equiv = ke_vis * SCALE_QUADRATIC
    if vmin_global is not None and vmax_global is not None and vmax_global > vmin_global:
        ke_min, ke_max = vmin_global * SCALE_QUADRATIC, vmax_global * SCALE_QUADRATIC
    else:
        ke_valid = ke_equiv[~np.isnan(ke_equiv)]
        ke_min = float(np.nanmin(ke_valid)) if len(ke_valid) else 0.0
        ke_max = float(np.percentile(ke_valid, 99)) if len(ke_valid) else 1.0
        if ke_max <= ke_min:
            ke_max = ke_min + 1e-10
    fig, ax = new_square_axes()
    ax.set_facecolor(AX_FACE_COLOR)
    im = ax.imshow(ke_equiv.T, extent=[0, lx, 0, ly], origin='lower',
                   cmap=CMAP_KINETIC_ENERGY, aspect='equal', vmin=ke_min, vmax=ke_max)
    ax.set_xlim([0, lx])
    ax.set_ylim([0, ly])
    ax.set_xticks(np.arange(0, lx + 1, _tick_step(lx, ly)))
    ax.set_yticks(np.arange(0, ly + 1, _tick_step(lx, ly)))
    ax.set_xlabel('$x$ (lattice)', fontweight='bold')
    ax.set_ylabel('$y$ (lattice)', fontweight='bold')
    style_axes(ax)
    ax.set_title(f'Kinetic Energy Field - {"MY-" if kind == "bare" else "MY+"}', fontweight='bold')
    add_colorbar_same_height(fig, ax, im, 'Equivalent KE (×10⁴)')
    _save_fig(fig, save_path_base)
    return True


def plot_energy_flux_field(data: dict, save_path_base: Path, lx: int, ly: int, kind: str = 'myelin',
                          vmin_global: float | None = None, vmax_global: float | None = None) -> bool:
    key = 'energy_flux_bare' if kind == 'bare' else 'energy_flux_myelin'
    obst_key = 'obst_bare' if kind == 'bare' else 'obst_myelin'
    flux_vis, ok = _energy_vis_and_obst(data, key, obst_key, lx, ly)
    if not ok:
        return False
    flux_equiv = flux_vis * SCALE_FLUX
    if vmin_global is not None and vmax_global is not None and vmax_global > vmin_global:
        f_min, f_max = vmin_global * SCALE_FLUX, vmax_global * SCALE_FLUX
    else:
        f_min, f_max = 0.0, ENERGY_FLUX_VMAX_PHYS
    fig, ax = new_square_axes()
    ax.set_facecolor(AX_FACE_COLOR)
    im = ax.imshow(flux_equiv.T, extent=[0, lx, 0, ly], origin='lower',
                   cmap=CMAP_ENERGY_FLUX, aspect='equal', vmin=f_min, vmax=f_max)
    ax.set_xlim([0, lx])
    ax.set_ylim([0, ly])
    ax.set_xticks(np.arange(0, lx + 1, _tick_step(lx, ly)))
    ax.set_yticks(np.arange(0, ly + 1, _tick_step(lx, ly)))
    ax.set_xlabel('$x$ (lattice)', fontweight='bold')
    ax.set_ylabel('$y$ (lattice)', fontweight='bold')
    style_axes(ax)
    ax.set_title(f'Energy Flux Field - {"MY-" if kind == "bare" else "MY+"}', fontweight='bold')
    add_colorbar_same_height(fig, ax, im, 'Equivalent flux (×10⁶)')
    _save_fig(fig, save_path_base)
    return True


def plot_energy_dissipation_field(data: dict, save_path_base: Path, lx: int, ly: int, kind: str = 'myelin',
                                  vmin_global: Optional[float] = None, vmax_global: Optional[float] = None) -> bool:
    key = 'dissipation_bare' if kind == 'bare' else 'dissipation_myelin'
    obst_key = 'obst_bare' if kind == 'bare' else 'obst_myelin'
    diss_vis, ok = _energy_vis_and_obst(data, key, obst_key, lx, ly)
    if not ok:
        return False
    diss_equiv = diss_vis * SCALE_QUADRATIC
    if vmin_global is not None and vmax_global is not None and vmax_global > vmin_global:
        d_min, d_max = vmin_global * SCALE_QUADRATIC, vmax_global * SCALE_QUADRATIC
    else:
        d_min, d_max = 0.0, ENERGY_DISSIPATION_VMAX_PHYS
    fig, ax = new_square_axes()
    ax.set_facecolor(AX_FACE_COLOR)
    im = ax.imshow(diss_equiv.T, extent=[0, lx, 0, ly], origin='lower',
                   cmap=CMAP_ENERGY_DISSIPATION, aspect='equal', vmin=d_min, vmax=d_max)
    ax.set_xlim([0, lx])
    ax.set_ylim([0, ly])
    ax.set_xticks(np.arange(0, lx + 1, _tick_step(lx, ly)))
    ax.set_yticks(np.arange(0, ly + 1, _tick_step(lx, ly)))
    ax.set_xlabel('$x$ (lattice)', fontweight='bold')
    ax.set_ylabel('$y$ (lattice)', fontweight='bold')
    style_axes(ax)
    ax.set_title(f'Energy Dissipation Field - {"MY-" if kind == "bare" else "MY+"}', fontweight='bold')
    add_colorbar_same_height(fig, ax, im, 'Equivalent dissipation (×10⁴)')
    _save_fig(fig, save_path_base)
    return True


COLOR_AXON = (255/255, 160/255, 122/255)
COLOR_MYELIN = (176/255, 196/255, 222/255)


def plot_energy_comparison(data: dict, save_path_base: Path) -> bool:
    keys_bare = ['total_ke_bare', 'mean_ke_bare', 'mean_flux_bare', 'mean_diss_bare']
    keys_myelin = ['total_ke_myelin', 'mean_ke_myelin', 'mean_flux_myelin', 'mean_diss_myelin']
    if not all(k in data for k in keys_bare + keys_myelin):
        return False
    def _scalar(v):
        a = np.asarray(v)
        return float(a.flat[0]) if a.size else 0.0
    scales = [SCALE_QUADRATIC, SCALE_QUADRATIC, SCALE_FLUX, SCALE_QUADRATIC]
    energy_bare = [_scalar(data[k]) * s for k, s in zip(keys_bare, scales)]
    energy_myelin = [_scalar(data[k]) * s for k, s in zip(keys_myelin, scales)]
    energy_types = ['Total KE', 'Mean KE', 'Mean Flux', 'Mean Diss']
    x_pos = np.arange(len(energy_types))
    width = 0.35
    fig, ax = new_square_axes()
    ax.set_facecolor(AX_FACE_COLOR)
    ax.bar(x_pos - width/2, energy_bare, width, facecolor=COLOR_AXON, edgecolor='k', linewidth=0.5, label='MY-')
    ax.bar(x_pos + width/2, energy_myelin, width, facecolor=COLOR_MYELIN, edgecolor='k', linewidth=0.5, label='MY+')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(energy_types)
    ax.set_ylabel('Equivalent (KE/Diss: ×10⁴, Flux: ×10⁶)', fontweight='bold')
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=VIS_FONTSIZE, prop={'weight': 'bold'})
    ax.grid(True)
    style_axes(ax)
    ax.set_title('Energy Comparison', fontweight='bold')
    _save_fig(fig, save_path_base)
    return True


def plot_energy_spectrum(data: dict, save_path_base: Path) -> bool:
    k_spec = data.get('k_spectrum')
    E_spec = data.get('E_spectrum')
    if k_spec is None or E_spec is None:
        return False
    k_spec = np.asarray(k_spec).ravel()
    E_spec = np.asarray(E_spec).ravel()
    if len(k_spec) < 2 or len(k_spec) != len(E_spec):
        return False
    fig, ax = new_square_axes()
    ax.set_facecolor(AX_FACE_COLOR)
    ax.loglog(k_spec, E_spec, 'b-', linewidth=1.5, label='Energy Spectrum')
    k_ref = np.logspace(np.log10(np.min(k_spec)), np.log10(np.max(k_spec)), 100)
    E_ref = E_spec[0] * (k_ref / k_spec[0])**(-5/3)
    ax.loglog(k_ref, E_ref, 'r--', linewidth=1, label='$k^{-5/3}$ (2D inverse cascade)')
    p_spec = data.get('p_spectrum')
    valid_fit = data.get('valid_fit')
    if p_spec is not None and valid_fit is not None:
        valid_fit = np.asarray(valid_fit).ravel()
        if len(valid_fit) == len(k_spec) and np.sum(valid_fit) > 0:
            p_spec = np.asarray(p_spec).ravel()
            k_fit = k_spec[valid_fit]
            log_k_fit = np.log10(k_fit)
            log_E_fit = np.polyval(p_spec, log_k_fit)
            E_fit = 10**log_E_fit
            slope = float(np.asarray(data.get('spectrum_slope', np.nan)).flat[0])
            ax.loglog(k_fit, E_fit, 'g--', linewidth=1, label=f'Fit: α={slope:.2f}')
    ax.set_xlabel('Wavenumber $k$', fontweight='bold')
    ax.set_ylabel('Energy Spectrum $E(k)$', fontweight='bold')
    ax.grid(True)
    ax.legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=VIS_FONTSIZE, prop={'weight': 'bold'})
    style_axes(ax)
    ax.set_title('Energy Spectrum', fontweight='bold')
    _save_fig(fig, save_path_base)
    return True


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
def process_simulation(sim_dir: Path, out_dir: Path, timestamp: str) -> bool:
    data = load_data(sim_dir)
    if data is None:
        print(f'  Skip: no .mat or npz / missing keys')
        return False
    if not _ensure_2d_velocity(data):
        if 'ux_b' in data and data['ux_b'] is not None:
            ux_b = np.asarray(data['ux_b'])
            if ux_b.ndim == 2:
                data['lx'], data['ly'] = ux_b.shape[0], ux_b.shape[1]
                for k in ['uy_b', 'ux_m', 'uy_m', 'obst_bare', 'obst_myelin']:
                    if k in data and isinstance(data[k], np.ndarray) and data[k].ndim == 1 and data[k].size == ux_b.size:
                        data[k] = data[k].reshape(ux_b.shape)
            _ensure_2d_velocity(data)

    ok = False
    lx = data.get('lx')
    ly = data.get('ly')
    if lx is not None and ly is not None:
        lx, ly = int(np.asarray(lx).flat[0]), int(np.asarray(ly).flat[0])
    elif 'ux_b' in data and isinstance(data['ux_b'], np.ndarray) and data['ux_b'].ndim == 2:
        lx, ly = data['ux_b'].shape[0], data['ux_b'].shape[1]
    else:
        lx = ly = 0

    # ECS width
    if 'width_map_nm' in data:
        wmap = np.asarray(data['width_map_nm'])
        if wmap.ndim == 2:
            if plot_ecs_width(data, out_dir / f'ecs_width_map_{timestamp}'):
                print(f'    ecs_width_map_{timestamp}')
                ok = True

    if lx > 0 and ly > 0:
        if plot_geometry_summary(data, out_dir / f'geometry_summary_{timestamp}', lx, ly):
            print(f'    geometry_summary_{timestamp}')
            ok = True
        if plot_flow_summary(data, out_dir / f'flow_summary_{timestamp}', lx, ly):
            print(f'    flow_summary_{timestamp}')
            ok = True

    if 'obst_myelin' in data and lx > 0 and ly > 0:
        if plot_geometry(data, out_dir / f'geometry_{timestamp}', lx, ly):
            print(f'    geometry_{timestamp}')
            ok = True

    # Streamlines MY- / MY+
    if all(k in data for k in ['ux_b', 'uy_b', 'obst_bare', 'ux_m', 'uy_m', 'obst_myelin']) and lx > 0 and ly > 0:
        ux_b = np.asarray(data['ux_b'])
        uy_b = np.asarray(data['uy_b'])
        obst_bare = np.asarray(data['obst_bare'], dtype=bool)
        ux_m = np.asarray(data['ux_m'])
        uy_m = np.asarray(data['uy_m'])
        obst_myelin = np.asarray(data['obst_myelin'], dtype=bool)
        if ux_b.ndim == 2 and ux_b.shape[0] == lx and ux_b.shape[1] == ly:
            plot_streamlines(ux_b, uy_b, obst_bare, 'Streamlines - MY-',
                            out_dir / f'streamlines_MY-__{timestamp}', lx, ly)
            print(f'    streamlines_MY-__{timestamp}')
            plot_streamlines(ux_m, uy_m, obst_myelin, 'Streamlines - MY+',
                            out_dir / f'streamlines_MY+__{timestamp}', lx, ly)
            print(f'    streamlines_MY+__{timestamp}')
            ok = True
            if plot_velocity_magnitude(ux_b, uy_b, obst_bare, 'Velocity magnitude - MY-',
                                       out_dir / f'velocity_magnitude_MY-__{timestamp}', lx, ly):
                print(f'    velocity_magnitude_MY-__{timestamp}')
            if plot_velocity_magnitude(ux_m, uy_m, obst_myelin, 'Velocity magnitude - MY+',
                                       out_dir / f'velocity_magnitude_MY+__{timestamp}', lx, ly):
                print(f'    velocity_magnitude_MY+__{timestamp}')
            if plot_ecs_velocity(data, out_dir / f'ecs_velocity_MY-__{timestamp}', lx, ly, 'bare'):
                print(f'    ecs_velocity_MY-__{timestamp}')
            if plot_ecs_velocity(data, out_dir / f'ecs_velocity_MY+__{timestamp}', lx, ly, 'myelin'):
                print(f'    ecs_velocity_MY+__{timestamp}')
            if plot_velocity_reduction(data, out_dir / f'velocity_reduction_{timestamp}', lx, ly):
                print(f'    velocity_reduction_{timestamp}')
            if plot_pressure(data, out_dir / f'pressure_field_MY-__{timestamp}', lx, ly, 'bare'):
                print(f'    pressure_field_MY-__{timestamp}')
            if plot_pressure(data, out_dir / f'pressure_field_MY+__{timestamp}', lx, ly, 'myelin'):
                print(f'    pressure_field_MY+__{timestamp}')
            if plot_vorticity(data, out_dir / f'vorticity_field_MY-__{timestamp}', lx, ly, 'bare'):
                print(f'    vorticity_field_MY-__{timestamp}')
            if plot_vorticity(data, out_dir / f'vorticity_field_MY+__{timestamp}', lx, ly, 'myelin'):
                print(f'    vorticity_field_MY+__{timestamp}')
            if plot_ecs_visualization(data, out_dir / f'ecs_visualization_{timestamp}', lx, ly):
                print(f'    ecs_visualization_{timestamp}')
            if plot_gap_distribution(data, out_dir / f'gap_distribution_{timestamp}'):
                print(f'    gap_distribution_{timestamp}')
            if plot_velocity_component(ux_b, obst_bare, lx, ly, 'Velocity X-Component - MY-',
                                      '$u_x$ (μm/s)', out_dir / f'velocity_x_component_MY-__{timestamp}'):
                print(f'    velocity_x_component_MY-__{timestamp}')
            if plot_velocity_component(uy_b, obst_bare, lx, ly, 'Velocity Y-Component - MY-',
                                      '$u_y$ (μm/s)', out_dir / f'velocity_y_component_MY-__{timestamp}'):
                print(f'    velocity_y_component_MY-__{timestamp}')
            if plot_velocity_component(ux_m, obst_myelin, lx, ly, 'Velocity X-Component - MY+',
                                      '$u_x$ (μm/s)', out_dir / f'velocity_x_component_MY+__{timestamp}'):
                print(f'    velocity_x_component_MY+__{timestamp}')
            if plot_velocity_component(uy_m, obst_myelin, lx, ly, 'Velocity Y-Component - MY+',
                                      '$u_y$ (μm/s)', out_dir / f'velocity_y_component_MY+__{timestamp}'):
                print(f'    velocity_y_component_MY+__{timestamp}')
            pe_r = _peclet_reynolds_shared_range(data, lx, ly, 'peclet')
            re_r = _peclet_reynolds_shared_range(data, lx, ly, 'reynolds')
            pe_vmin, pe_vmax = pe_r if pe_r[0] is not None else (None, None)
            re_vmin, re_vmax = re_r if re_r[0] is not None else (None, None)
            if plot_peclet_reynolds(
                data, out_dir / f'peclet_number_MY-__{timestamp}', lx, ly, 'peclet', 'bare',
                vmin_global=pe_vmin, vmax_global=pe_vmax,
            ):
                print(f'    peclet_number_MY-__{timestamp}')
            if plot_peclet_reynolds(
                data, out_dir / f'peclet_number_MY+__{timestamp}', lx, ly, 'peclet', 'myelin',
                vmin_global=pe_vmin, vmax_global=pe_vmax,
            ):
                print(f'    peclet_number_MY+__{timestamp}')
            if plot_peclet_reynolds(
                data, out_dir / f'reynolds_number_MY-__{timestamp}', lx, ly, 'reynolds', 'bare',
                vmin_global=re_vmin, vmax_global=re_vmax,
            ):
                print(f'    reynolds_number_MY-__{timestamp}')
            if plot_peclet_reynolds(
                data, out_dir / f'reynolds_number_MY+__{timestamp}', lx, ly, 'reynolds', 'myelin',
                vmin_global=re_vmin, vmax_global=re_vmax,
            ):
                print(f'    reynolds_number_MY+__{timestamp}')
            ke_r = _energy_shared_range(data, lx, ly, 'kinetic_energy')
            flux_r = _energy_shared_range(data, lx, ly, 'energy_flux')
            diss_r = _energy_shared_range(data, lx, ly, 'dissipation')
            ke_vmin, ke_vmax = ke_r if ke_r[0] is not None else (None, None)
            flux_vmin, flux_vmax = flux_r if flux_r[0] is not None else (None, None)
            diss_vmin, diss_vmax = diss_r if diss_r[0] is not None else (None, None)
            if plot_kinetic_energy_field(data, out_dir / f'kinetic_energy_field_MY-__{timestamp}', lx, ly, kind='bare', vmin_global=ke_vmin, vmax_global=ke_vmax):
                print(f'    kinetic_energy_field_MY-__{timestamp}')
            if plot_kinetic_energy_field(data, out_dir / f'kinetic_energy_field_MY+__{timestamp}', lx, ly, kind='myelin', vmin_global=ke_vmin, vmax_global=ke_vmax):
                print(f'    kinetic_energy_field_MY+__{timestamp}')
            if plot_energy_flux_field(data, out_dir / f'energy_flux_field_MY-__{timestamp}', lx, ly, kind='bare', vmin_global=flux_vmin, vmax_global=flux_vmax):
                print(f'    energy_flux_field_MY-__{timestamp}')
            if plot_energy_flux_field(data, out_dir / f'energy_flux_field_MY+__{timestamp}', lx, ly, kind='myelin', vmin_global=flux_vmin, vmax_global=flux_vmax):
                print(f'    energy_flux_field_MY+__{timestamp}')
            if plot_energy_dissipation_field(data, out_dir / f'energy_dissipation_field_MY-__{timestamp}', lx, ly, kind='bare', vmin_global=diss_vmin, vmax_global=diss_vmax):
                print(f'    energy_dissipation_field_MY-__{timestamp}')
            if plot_energy_dissipation_field(data, out_dir / f'energy_dissipation_field_MY+__{timestamp}', lx, ly, kind='myelin', vmin_global=diss_vmin, vmax_global=diss_vmax):
                print(f'    energy_dissipation_field_MY+__{timestamp}')
            if plot_energy_comparison(data, out_dir / f'energy_comparison_{timestamp}'):
                print(f'    energy_comparison_{timestamp}')
            if plot_energy_spectrum(data, out_dir / f'energy_spectrum_{timestamp}'):
                print(f'    energy_spectrum_{timestamp}')

    return ok


def main():
    parser = argparse.ArgumentParser(description='Section 1 可视化后处理（统一尺寸、字号，输出到 _Visualisation 目录）')
    parser.add_argument('--dir', type=str, default=None, help='单个仿真目录名，如 Simulation_4_stratum_radiatum')
    parser.add_argument('--sr-only', action='store_true', help='仅处理 Simulation_*_stratum_radiatum')
    parser.add_argument('--all-layers', action='store_true', help='处理所有 Simulation_*_*')
    args = parser.parse_args()

    base = SECTION_1
    if args.dir:
        sim_dirs = [base / args.dir]
        if not sim_dirs[0].is_dir():
            print(f'Not a directory: {sim_dirs[0]}')
            return
    elif args.all_layers:
        sim_dirs = sorted([d for d in base.glob('Simulation_*_*') if d.is_dir() and len(d.name.split('_')) >= 3 and d.name.split('_')[1].isdigit()])
    else:
        sim_dirs = sorted([d for d in base.glob('Simulation_*_stratum_radiatum') if d.is_dir()])

    if not sim_dirs:
        print('No simulation directories found.')
        return

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    print('Section 1: 可视化后处理（统一尺寸、7pt 字号）')
    print(f'数据来源: 优先 .mat，其次 npz；不覆盖任何原始结果')
    print(f'输出目录: <Simulation_n_<layer>_Visualisation>（与仿真目录同级）')
    print(f'热图/流线: 主图（计算域）{AX_SIZE_CM} cm 方形，colorbar 与主图等高')
    print(f'处理 {len(sim_dirs)} 个目录\n')

    for sim_dir in sim_dirs:
        out_dir = base / f'{sim_dir.name}_Visualisation'
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f'{sim_dir.name} -> {out_dir.name}')
        process_simulation(sim_dir, out_dir, timestamp)
    print('\nDone.')


if __name__ == '__main__':
    main()
