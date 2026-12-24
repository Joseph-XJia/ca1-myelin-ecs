# -*- coding: utf-8 -*-
# Layer: L1_device
# Role: Spatial hash grid, collision checks, LBM divergence stats.
from __future__ import annotations
from s1.l2_pipeline.sim_runtime import *  # noqa: F401,F403

def build_spatial_grid(centers: np.ndarray, radii: np.ndarray, lx: int, ly: int, grid_size: int):
    """Build spatial grid for collision detection"""
    grid_idx = {}
    for i, (cx, cy) in enumerate(centers):
        gx = int(cx / grid_size)
        gy = int(cy / grid_size)
        key = (gx, gy)
        if key not in grid_idx:
            grid_idx[key] = []
        grid_idx[key].append(i)
    return grid_idx

def query_spatial_grid(grid_idx: dict, x: float, y: float, r: float, 
                      lx: int, ly: int, grid_size: int):
    """Query spatial grid for nearby indices"""
    gx_min = max(0, int((x - r) / grid_size))
    gx_max = min(int(lx / grid_size), int((x + r) / grid_size) + 1)
    gy_min = max(0, int((y - r) / grid_size))
    gy_max = min(int(ly / grid_size), int((y + r) / grid_size) + 1)
    
    nearby_indices = []
    for gx in range(gx_min, gx_max):
        for gy in range(gy_min, gy_max):
            key = (gx, gy)
            if key in grid_idx:
                nearby_indices.extend(grid_idx[key])
    return nearby_indices

def fast_collision_check_vectorized(x: float, y: float, r: float, 
                                    centers: np.ndarray, radii: np.ndarray, 
                                    clearance: float, nearby_indices: List[int]):
    """Fast vectorized collision check
    Check if the circle at (x, y) with radius r overlaps with any existing circles.
    
    Parameters:
    -----------
    x, y : float
        Center coordinates of the new circle
    r : float
        Radius of the new circle
    centers : np.ndarray
        Array of existing circle centers [N x 2]
    radii : np.ndarray
        Array of existing circle radii [N]
    clearance : float
        Minimum gap between circles (in lattice units)
    nearby_indices : List[int]
        Indices of nearby circles to check
    
    Returns:
    --------
    bool
        True if no collision (placement is valid), False if collision detected
    """
    if len(nearby_indices) == 0:
        return True
    
    nearby_centers = centers[nearby_indices]
    nearby_radii = radii[nearby_indices]
    
    # Calculate center-to-center distances
    distances = np.sqrt((nearby_centers[:, 0] - x)**2 + (nearby_centers[:, 1] - y)**2)
    
    # CRITICAL FIX: Check if center distance is less than sum of radii + clearance
    # MATLAB: dcc < effR_new + effR_all(k) + min_gap_nm/(1000*scale)
    # Python equivalent: distances < r + nearby_radii + clearance
    # If any distance is too small, there's a collision
    min_required_distance = r + nearby_radii + clearance
    collisions = distances < min_required_distance
    
    # Return True if no collisions detected
    return not np.any(collisions)

def lbm_divergence_stats(ux: np.ndarray, uy: np.ndarray, mask: np.ndarray):
    """Calculate divergence statistics"""
    if not GPU_AVAILABLE:
        ux = np.asarray(ux)
        uy = np.asarray(uy)
        mask = np.asarray(mask)
    else:
        ux = cp.asnumpy(ux) if isinstance(ux, cp.ndarray) else ux
        uy = cp.asnumpy(uy) if isinstance(uy, cp.ndarray) else uy
        mask = cp.asnumpy(mask) if isinstance(mask, cp.ndarray) else mask
    
    # Calculate divergence: div = dux/dx + duy/dy
    dux_dx = np.gradient(ux, axis=0)
    duy_dy = np.gradient(uy, axis=1)
    div = dux_dx + duy_dy
    
    div_fluid = div[mask]
    div_mean = np.mean(np.abs(div_fluid))
    div_max = np.max(np.abs(div_fluid))
    
    return div_mean, div_max


