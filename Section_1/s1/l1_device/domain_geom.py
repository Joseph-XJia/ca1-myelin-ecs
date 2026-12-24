# -*- coding: utf-8 -*-
# Layer: L1_device
# Role: PART1 domain modeling / cell placement geometry.
from __future__ import annotations
from s1.l2_pipeline.sim_runtime import *  # noqa: F401,F403

from s1.l1_device.memory_ckpt import (
    check_memory_threshold, close_all_figures, find_latest_checkpoint_for_simulation,
    find_latest_results_npz, get_cpu_memory_info, get_gpu_memory_info,
    load_checkpoint, print_memory_status, release_cpu_memory, release_gpu_memory,
    save_checkpoint,
)
from s1.l1_device.spatial_grid import (
    build_spatial_grid, fast_collision_check_vectorized, query_spatial_grid,
)
from s1.l1_device.viz_style import (
    get_cell_color, get_edge_color, get_line_width, new_square_axes, save_both, style_axes,
)

def build_domain_modeling(sim_index: int, base_save_dir: Path, scale: float = 0.01, 
                          target_total_cells: int = None, min_total_cells: int = None, 
                          max_total_cells: int = None, checkpoint_dir: Path = None,
                          resume_from_checkpoint: Optional[Tuple[Path, int]] = None):
    """
    PART 1: Domain Modeling
    Complete cell placement, geometry generation, soma/dendrite placement
    
    Parameters:
    -----------
    sim_index : int
        Simulation index
    base_save_dir : Path
        Base directory for saving results
    scale : float, optional
        Grid resolution in μm/lattice (default: 0.01 for 10 nm)
    """
    print('\n' + '='*40)
    print('PART 1: Domain Modeling')
    print('='*40)
    
    # Domain parameters
    domain_size_um = 20.0  # μm (20×20 μm domain)
    # scale is now a parameter (default: 0.01 μm/lattice = 10 nm)
    domain_size_lattice = int(round(domain_size_um / scale))
    lx = domain_size_lattice
    ly = lx
    
    print(f'\n=== DOMAIN PARAMETERS ===')
    print(f'Physical domain: {lx*scale:.2f} x {ly*scale:.2f} um^2')
    print(f'Lattice domain: {lx} × {ly}, Resolution: {scale*1000:.0f} nm/lattice')
    
    # Cell type ratios (CA1 layer)
    # Use global CURRENT_LAYER configuration
    current_layer = CURRENT_LAYER
    layer_distributions = {
        'stratum_oriens': {'pyramidal': 0.55, 'interneuron': 0.25, 'astrocyte': 0.16, 'oligodendrocyte': 0.04},
        'pyramidal_layer': {'pyramidal': 0.60, 'interneuron': 0.20, 'astrocyte': 0.16, 'oligodendrocyte': 0.04},
        'stratum_radiatum': {'pyramidal': 0.50, 'interneuron': 0.25, 'astrocyte': 0.20, 'oligodendrocyte': 0.05},
        'stratum_lacunosum': {'pyramidal': 0.45, 'interneuron': 0.25, 'astrocyte': 0.25, 'oligodendrocyte': 0.05},
    }
    layer_dist = layer_distributions.get(current_layer, layer_distributions['stratum_radiatum'])
    
    # Normalize ratios
    total_layer_ratio = sum(layer_dist.values())
    pyramidal_ratio = layer_dist['pyramidal'] / total_layer_ratio
    interneuron_ratio = layer_dist['interneuron'] / total_layer_ratio
    astrocyte_ratio = layer_dist['astrocyte'] / total_layer_ratio
    oligodendrocyte_ratio = layer_dist['oligodendrocyte'] / total_layer_ratio
    
    print(f'\n=== CELL TYPE CONFIG (Layer weights: {current_layer}) ===')
    print(f'Pyramidal: {pyramidal_ratio*100:.1f}%, Interneuron: {interneuron_ratio*100:.1f}%, '
          f'Astrocyte: {astrocyte_ratio*100:.1f}%, Oligodendrocyte: {oligodendrocyte_ratio*100:.1f}%')
    
    # Myelin parameters (paired sample design)
    myelin_layer_thickness_nm = 15
    myelin_layers_pyramidal_MYplus = 16
    myelin_layers_interneuron_MYplus = 8
    myelin_layers_MYminus_min = 2
    myelin_layers_MYminus_max = 2
    
    total_myelin_thickness_pyramidal_MYplus_um = (myelin_layers_pyramidal_MYplus * myelin_layer_thickness_nm) / 1000
    total_myelin_thickness_interneuron_MYplus_um = (myelin_layers_interneuron_MYplus * myelin_layer_thickness_nm) / 1000
    
    print(f'\n=== MYELIN MODEL (Paired Sample Design) ===')
    print(f'MY+ (Normal): Pyramidal {myelin_layers_pyramidal_MYplus} layers, Interneuron {myelin_layers_interneuron_MYplus} layers')
    print(f'MY- (Low): All axons {myelin_layers_MYminus_min} layers (fixed)')
    print(f'Layer thickness: {myelin_layer_thickness_nm} nm')
    
    # ECS target gap
    min_gap_nm = 38
    max_gap_nm = 64
    target_gap_nm = (min_gap_nm + max_gap_nm) / 2
    print(f'Target ECS gap range: {min_gap_nm}–{max_gap_nm} nm')
    
    min_gap_lattice = min_gap_nm / (1000 * scale)
    max_gap_lattice = max_gap_nm / (1000 * scale)
    
    # Axon parameters
    mean_axon_diameter_um = 0.5
    std_axon_diameter_um = 0.1
    g_ratio = 0.7
    mean_axon_radius_um = mean_axon_diameter_um / 2
    
    # Cell placement parameters
    # CRITICAL: For grid independence test, use fixed target_total_cells=500 to match MATLAB
    # If not provided, use random value in range [400, 600] for normal simulations
    TARGET_TOTAL_RANGE = [400, 600]
    if target_total_cells is None:
        target_total_cells = np.random.randint(TARGET_TOTAL_RANGE[0], TARGET_TOTAL_RANGE[1] + 1)
    
    # SP layer special handling: Reduce cell processes (circles) after soma placement
    # SP layer already has one large soma, so fewer cell processes are needed
    is_pyramidal_layer = (current_layer == 'pyramidal_layer')
    original_target_for_sp = None  # Store original for SP layer max_total_cells calculation
    if is_pyramidal_layer:
        # Reduce target_total_cells for SP layer (cell processes) to 50-60% of normal
        reduction_factor = 0.5 + 0.1 * np.random.rand()  # Random between 0.5-0.6
        original_target_for_sp = target_total_cells
        target_total_cells = max(100, int(round(target_total_cells * reduction_factor)))  # At least 100
        print(f'\n=== SP LAYER SPECIAL SETTING: REDUCED CELL PROCESSES ===')
        print(f'Original target: {original_target_for_sp} → Reduced to: {target_total_cells} (factor: {reduction_factor:.2f})')
        print(f'Reason: SP layer already has large soma, fewer cell processes (circles) needed')
    
    if min_total_cells is None:
        min_total_cells = round(target_total_cells * 0.70)  # 70% minimum (matching MATLAB)
    if max_total_cells is None:
        max_total_cells = 600  # Hard constraint (matching MATLAB)
        # For SP layer, also reduce max_total_cells proportionally
        if is_pyramidal_layer and original_target_for_sp is not None:
            # Reduce max_total_cells by the same proportion
            max_total_cells = max(200, int(round(600 * (target_total_cells / original_target_for_sp))))
    max_attempts = 200000
    ratio_slack = 0.02
    enforce_max_gap = True
    guided_tries = 50
    
    # Ratio ranges for hard quotas
    NEURON_FRAC_RANGE = [0.45, 0.55]
    PYR_FRAC_IN_NEURON_RANGE = [0.80, 0.90]
    ASTRO_FRAC_IN_GLIA_RANGE = [0.70, 0.80]
    MICROGLIA_FRAC_IN_GLIA_RANGE = [0.10, 0.20]
    
    enforce_equal_neuron_glia = True
    
    # Sample ratios for this run
    neuron_frac = NEURON_FRAC_RANGE[0] + np.random.rand() * (NEURON_FRAC_RANGE[1] - NEURON_FRAC_RANGE[0])
    neuron_pyramidal_target = PYR_FRAC_IN_NEURON_RANGE[0] + np.random.rand() * (PYR_FRAC_IN_NEURON_RANGE[1] - PYR_FRAC_IN_NEURON_RANGE[0])
    glia_astro_target = ASTRO_FRAC_IN_GLIA_RANGE[0] + np.random.rand() * (ASTRO_FRAC_IN_GLIA_RANGE[1] - ASTRO_FRAC_IN_GLIA_RANGE[0])
    glia_microglia_target = MICROGLIA_FRAC_IN_GLIA_RANGE[0] + np.random.rand() * (MICROGLIA_FRAC_IN_GLIA_RANGE[1] - MICROGLIA_FRAC_IN_GLIA_RANGE[0])
    
    if glia_astro_target + glia_microglia_target > 1.0:
        glia_microglia_target = 1.0 - glia_astro_target
    
    # Calculate hard quotas
    target_neurons = int(round(neuron_frac * target_total_cells))
    target_glia = target_total_cells - target_neurons
    
    if target_neurons > 0:
        target_pyramidal = max(0, min(target_neurons, int(round(neuron_pyramidal_target * target_neurons))))
        target_interneuron = target_neurons - target_pyramidal
    else:
        target_pyramidal = 0
        target_interneuron = 0
    
    if target_glia > 0:
        target_astrocyte = max(0, min(target_glia, int(round(glia_astro_target * target_glia))))
        target_microglia = max(0, min(target_glia - target_astrocyte, int(round(glia_microglia_target * target_glia))))
        target_oligodendrocyte = target_glia - target_astrocyte - target_microglia
    else:
        target_astrocyte = 0
        target_microglia = 0
        target_oligodendrocyte = 0
    
    print(f'\n=== RANDOMIZED TOTALS/RATIOS THIS RUN ===')
    print(f'target_total_cells = {target_total_cells} (range [{TARGET_TOTAL_RANGE[0]},{TARGET_TOTAL_RANGE[1]}])')
    print(f'Enforced quotas -> Neuron: {target_neurons} (Pyr={target_pyramidal}, Int={target_interneuron}), '
          f'Glia: {target_glia} (Ast={target_astrocyte}, Mic={target_microglia}, Oli={target_oligodendrocyte}), Total: {target_total_cells}')
    
    # Helper function: nm to pixels
    def nm2px(nm):
        return max(1, int(round(nm / (1000 * scale))))
    
    wall_thickness = nm2px(20)
    near_wall_exclude_px = nm2px(40)
    safety_margin_px = nm2px(50)
    
    # Colors
    color_axon = np.array([255, 160, 122]) / 255
    color_myelin_pyramidal = np.array([176, 196, 222]) / 255
    color_myelin_interneuron = np.array([176, 196, 222]) / 255
    color_astrocyte = np.array([138, 113, 151]) / 255
    color_oligodendrocyte = np.array([176, 196, 222]) / 255
    color_microglia = np.array([255, 140, 140]) / 255
    color_axon_interneuron = np.array([255, 255, 224]) / 255
    color_soma = np.array([231, 154, 144]) / 255
    color_other_processes = np.array([214, 214, 214]) / 255
    color_ecs = np.array([230, 255, 230]) / 255
    
    # Data arrays
    cell_centers = []
    cell_types = []
    cell_diameters = []
    cell_myelin_radii = []
    cell_radii = []
    soma_centers = []
    soma_radii = []
    other_processes_centers = []
    other_processes_radii = []
    other_processes_types = []
    
    # Size sampling
    np.random.seed()  # Use random seed
    axon_diameters_um = np.clip(mean_axon_diameter_um + std_axon_diameter_um * np.random.randn(max_attempts), 0.3, 0.7)
    astro_diameters_um = np.clip(0.8 + 0.15 * np.random.randn(max_attempts), 0.6, 1.1)
    oligo_diameters_um = np.clip(0.6 + 0.1 * np.random.randn(max_attempts), 0.4, 0.8)
    microglia_diameters_um = np.clip(0.5 + 0.1 * np.random.randn(max_attempts), 0.3, 0.7)
    
    theta = np.linspace(0, 2*np.pi, 100)
    
    # Layer-specific initial soma placement
    is_pyramidal_layer = (current_layer == 'pyramidal_layer')
    is_soma_sparse_layer = (current_layer in ['stratum_radiatum', 'stratum_lacunosum', 'stratum_oriens'])
    
    # SP layer (Stratum Pyramidale): Place one large soma representing cell body
    # Other layers: Place small somas as before
    if is_pyramidal_layer:
        # SP layer: Place ONE large soma in the center region
        # This represents the cell body of pyramidal/interneuron neurons
        initial_soma_target = 1
        # Soma diameter: μm (matching SD rat CA1 pyramidal/interneuron soma size)
        soma_diameter_um = 12.0 + 3.0 * np.random.rand()  # Random between μm
        reference_soma_radius_um = soma_diameter_um / 2.0  # 6-7.5 μm radius
        print(f'\n=== SP LAYER (Stratum Pyramidale): LARGE SOMA PLACEMENT ===')
        print(f'Placing ONE large soma: diameter={soma_diameter_um:.2f} μm (radius={reference_soma_radius_um:.2f} μm)')
        print(f'This represents the cell body. Cell processes will be placed separately.')
    else:
        # Other layers: Use original logic
        if is_pyramidal_layer:
            initial_soma_target = max(1, int(round(target_neurons * (0.3 + 0.2 * np.random.rand()))))
        elif is_soma_sparse_layer:
            initial_soma_target = 1
        else:
            initial_soma_target = 1
        reference_axon_radius_um = mean_axon_radius_um
        reference_soma_radius_um = reference_axon_radius_um * 1.8
        print(f'\n=== LAYER-SPECIFIC INITIAL SOMA PLACEMENT ===')
        print(f'Current layer: {current_layer}')
        print(f'Placing {initial_soma_target} initial somas')
    
    initial_soma_placed = 0
    
    for soma_init in range(initial_soma_target):
        gap_target_nm_soma_init = min_gap_nm + (max_gap_nm - min_gap_nm) * np.random.rand()
        clearance_um_soma_init = gap_target_nm_soma_init / 1000
        sa_init = 0
        success_init = False
        
        # SP layer: Place large soma in center region (more likely to be in center)
        # Other layers: Random placement as before
        if is_pyramidal_layer:
            # SP layer: Prefer center region for large soma
            center_region_fraction = 0.6  # Use 60% of domain for center region
            margin_center = (1.0 - center_region_fraction) / 2.0
            max_attempts_soma = 5000  # More attempts for large soma
        else:
            max_attempts_soma = 2000
            margin_center = 0.0
        
        while sa_init < max_attempts_soma and not success_init:
            sa_init += 1
            marginS_init = reference_soma_radius_um + 0.05
            if is_pyramidal_layer:
                # SP layer: Prefer center region, but allow some randomness
                if np.random.rand() < 0.7:  # 70% chance to place in center
                    sx_init = (domain_size_um * margin_center) + np.random.rand() * (domain_size_um * center_region_fraction)
                    sy_init = (domain_size_um * margin_center) + np.random.rand() * (domain_size_um * center_region_fraction)
                else:  # 30% chance to place anywhere
                    sx_init = marginS_init + np.random.rand() * (domain_size_um - 2 * marginS_init)
                    sy_init = marginS_init + np.random.rand() * (domain_size_um - 2 * marginS_init)
            else:
                sx_init = marginS_init + np.random.rand() * (domain_size_um - 2 * marginS_init)
                sy_init = marginS_init + np.random.rand() * (domain_size_um - 2 * marginS_init)
            okS_init = True
            
            # CRITICAL: Check collision with cells (cells are placed before initial somas)
            # All circles must maintain 38-64nm gap
            if len(cell_centers) > 0:
                for cell_idx in range(len(cell_centers)):
                    if not okS_init:
                        break
                    # Get effective radius (myelin or cell radius, whichever is larger)
                    er_um = max(cell_myelin_radii[cell_idx], cell_radii[cell_idx])
                    # Convert cell center from lattice units to physical units
                    cx_um = cell_centers[cell_idx][0] * scale
                    cy_um = cell_centers[cell_idx][1] * scale
                    dcc = np.hypot(sx_init - cx_um, sy_init - cy_um)
                    if dcc < reference_soma_radius_um + er_um + clearance_um_soma_init:
                        okS_init = False
                        break
            
            # Check collision with existing somas
            if okS_init and len(soma_centers) > 0:
                for soma_idx_init in range(len(soma_centers)):
                    if not okS_init:
                        break
                    dcc = np.hypot(sx_init - soma_centers[soma_idx_init][0] * scale,
                                  sy_init - soma_centers[soma_idx_init][1] * scale)
                    if dcc < reference_soma_radius_um + soma_radii[soma_idx_init] + clearance_um_soma_init:
                        okS_init = False
            
            # Boundary check
            if okS_init:
                sxl_init = sx_init / scale
                syl_init = sy_init / scale
                srl_init = reference_soma_radius_um / scale
                if (sxl_init - srl_init < 1 or sxl_init + srl_init > lx or
                    syl_init - srl_init < 1 + wall_thickness or syl_init + srl_init > ly - wall_thickness):
                    okS_init = False
            
            if okS_init:
                soma_centers.append([sxl_init, syl_init])
                soma_radii.append(reference_soma_radius_um)
                initial_soma_placed += 1
                success_init = True
    
    print(f'Initial somas placed: {initial_soma_placed} / {initial_soma_target}')
    
    # Try to resume from intermediate checkpoint if available
    # Note: If resuming, we need to rebuild obstacle maps from restored cells before continuing placement
    if resume_from_checkpoint is not None:
        checkpoint_path, checkpoint_cell_count = resume_from_checkpoint
        print(f'\n[RESUME] Attempting to resume domain modeling from {checkpoint_cell_count} cells...')
        checkpoint_data = load_checkpoint(checkpoint_path)
        if checkpoint_data is not None:
            try:
                # Restore cell data
                if 'cell_centers' in checkpoint_data:
                    cell_centers_restored = checkpoint_data['cell_centers']
                    if isinstance(cell_centers_restored, np.ndarray):
                        if cell_centers_restored.size > 0:
                            if cell_centers_restored.ndim == 1:
                                cell_centers = cell_centers_restored.tolist()
                            else:
                                cell_centers = cell_centers_restored.tolist()
                        else:
                            cell_centers = []
                    else:
                        cell_centers = cell_centers_restored if isinstance(cell_centers_restored, list) else []
                
                if 'cell_types' in checkpoint_data:
                    cell_types_restored = checkpoint_data['cell_types']
                    cell_types = cell_types_restored.tolist() if isinstance(cell_types_restored, np.ndarray) else (cell_types_restored if isinstance(cell_types_restored, list) else [])
                
                if 'cell_radii' in checkpoint_data:
                    cell_radii_restored = checkpoint_data['cell_radii']
                    cell_radii = cell_radii_restored.tolist() if isinstance(cell_radii_restored, np.ndarray) else (cell_radii_restored if isinstance(cell_radii_restored, list) else [])
                
                if 'cell_myelin_radii' in checkpoint_data:
                    cell_myelin_radii_restored = checkpoint_data['cell_myelin_radii']
                    cell_myelin_radii = cell_myelin_radii_restored.tolist() if isinstance(cell_myelin_radii_restored, np.ndarray) else (cell_myelin_radii_restored if isinstance(cell_myelin_radii_restored, list) else [])
                
                if 'cell_diameters' in checkpoint_data:
                    cell_diameters_restored = checkpoint_data['cell_diameters']
                    cell_diameters = cell_diameters_restored.tolist() if isinstance(cell_diameters_restored, np.ndarray) else (cell_diameters_restored if isinstance(cell_diameters_restored, list) else [])
                
                if 'soma_centers' in checkpoint_data:
                    soma_centers_restored = checkpoint_data['soma_centers']
                    if isinstance(soma_centers_restored, np.ndarray) and soma_centers_restored.size > 0:
                        if soma_centers_restored.ndim == 1:
                            soma_centers = [soma_centers_restored.tolist()]
                        else:
                            soma_centers = soma_centers_restored.tolist()
                    else:
                        soma_centers = []
                
                if 'soma_radii' in checkpoint_data:
                    soma_radii_restored = checkpoint_data['soma_radii']
                    soma_radii = soma_radii_restored.tolist() if isinstance(soma_radii_restored, np.ndarray) else (soma_radii_restored if isinstance(soma_radii_restored, list) else [])
                
                if 'other_processes_centers' in checkpoint_data:
                    other_processes_centers_restored = checkpoint_data['other_processes_centers']
                    if isinstance(other_processes_centers_restored, np.ndarray) and other_processes_centers_restored.size > 0:
                        if other_processes_centers_restored.ndim == 1:
                            other_processes_centers = [other_processes_centers_restored.tolist()]
                        else:
                            other_processes_centers = other_processes_centers_restored.tolist()
                    else:
                        other_processes_centers = []
                
                if 'other_processes_radii' in checkpoint_data:
                    other_processes_radii_restored = checkpoint_data['other_processes_radii']
                    other_processes_radii = other_processes_radii_restored.tolist() if isinstance(other_processes_radii_restored, np.ndarray) else (other_processes_radii_restored if isinstance(other_processes_radii_restored, list) else [])
                
                if 'other_processes_types' in checkpoint_data:
                    other_processes_types_restored = checkpoint_data['other_processes_types']
                    other_processes_types = other_processes_types_restored.tolist() if isinstance(other_processes_types_restored, np.ndarray) else (other_processes_types_restored if isinstance(other_processes_types_restored, list) else [])
                
                # Restore state variables
                if 'place_try' in checkpoint_data:
                    place_try = int(checkpoint_data['place_try'][0] if isinstance(checkpoint_data['place_try'], np.ndarray) else checkpoint_data['place_try'])
                if 'consecutive_failures' in checkpoint_data:
                    consecutive_failures = int(checkpoint_data['consecutive_failures'][0] if isinstance(checkpoint_data['consecutive_failures'], np.ndarray) else checkpoint_data['consecutive_failures'])
                
                # Restore target (in case it was different)
                if 'target_total_cells' in checkpoint_data:
                    target_total_cells_restored = int(checkpoint_data['target_total_cells'][0] if isinstance(checkpoint_data['target_total_cells'], np.ndarray) else checkpoint_data['target_total_cells'])
                    if target_total_cells_restored != target_total_cells:
                        print(f'[INFO] Restoring target_total_cells from checkpoint: {target_total_cells} -> {target_total_cells_restored}')
                        target_total_cells = target_total_cells_restored
                
                # Rebuild obstacle maps from restored cell positions (will be done later in the code)
                print(f'[OK] Restored {len(cell_types)} cells from checkpoint (target: {target_total_cells})')
                print(f'     Resuming from place_try={place_try}, consecutive_failures={consecutive_failures}')
                
                # Update initial_soma_placed based on restored data
                initial_soma_placed = len(soma_centers)
                
            except Exception as e:
                print(f'[WARNING] Failed to restore from checkpoint: {e}')
                print(f'  Starting from beginning...')
                import traceback
                traceback.print_exc()
        else:
            print(f'[WARNING] Checkpoint file not found or corrupted, starting from beginning...')
    
    # Main cell placement loop
    # For SP layer: cell_centers represent Cell Processes (small circles), not full cells
    # For other layers: cell_centers represent full cells (axons/glia)
    if is_pyramidal_layer:
        print(f'\n=== PLACING CELL PROCESSES (Target: {target_total_cells} cells) ===')
        print('Note: In SP layer, these represent cell processes (dendrites/axons), not full cells.')
        print(f'Large soma (15-20 μm) already placed: {initial_soma_placed} / {initial_soma_target}')
    else:
        print(f'\n=== Starting Cell Creation (Target: {target_total_cells} cells) ===')
    place_try = 0
    progress_interval = max(1, int(round(target_total_cells / 100)))
    last_progress = 0
    consecutive_failures = 0
    max_consecutive_failures = 50000
    adaptive_max_gap_enforced = enforce_max_gap
    
    effR_all_cached = []
    grid_cell_cache = {}
    
    placement_start_time = time.time()
    last_status_time = time.time()
    status_interval = 5.0  # Show status every 5 seconds even if no cells placed
    
    while place_try < max_attempts:
        place_try += 1
        
        # Universal progress display (works regardless of enforce_equal_neuron_glia)
        current_time = time.time()
        current_total = len(cell_types)
        elapsed_time = current_time - placement_start_time
        
        # Show status periodically even if no progress (every 5 seconds or every 1000 attempts)
        if (current_time - last_status_time >= status_interval) or (place_try % 1000 == 0) or (place_try == 1):
            if place_try == 1:
                print(f'Starting cell placement attempts... (Target: {target_total_cells} cells)')
            else:
                cnt_pyr = sum(1 for ct in cell_types if ct == 1)
                cnt_int = sum(1 for ct in cell_types if ct == 2)
                cnt_ast = sum(1 for ct in cell_types if ct == 3)
                cnt_mic = sum(1 for ct in cell_types if ct == 5)
                cnt_oli = sum(1 for ct in cell_types if ct == 4)
                progress_pct = (current_total / target_total_cells) * 100 if target_total_cells > 0 else 0
                if current_total > 0 and elapsed_time > 0:
                    cells_per_sec = current_total / elapsed_time
                    print(f'Status: Attempted {place_try} times | Placed: {current_total}/{target_total_cells} ({progress_pct:.1f}%) | '
                          f'Pyr={cnt_pyr}, Int={cnt_int}, Ast={cnt_ast}, Mic={cnt_mic}, Oli={cnt_oli} | '
                          f'Speed: {cells_per_sec:.2f} cells/sec | Consecutive failures: {consecutive_failures} times')
                else:
                    print(f'状态: 已尝试 {place_try} 次 | 已放置: {current_total}/{target_total_cells} | '
                          f'连续失败: {consecutive_failures} 次 | 运行时间: {elapsed_time:.1f}秒')
            last_status_time = current_time
        
        # Check if quota reached
        if enforce_equal_neuron_glia:
            cnt_pyr = sum(1 for ct in cell_types if ct == 1)
            cnt_int = sum(1 for ct in cell_types if ct == 2)
            cnt_ast = sum(1 for ct in cell_types if ct == 3)
            cnt_mic = sum(1 for ct in cell_types if ct == 5)
            cnt_oli = sum(1 for ct in cell_types if ct == 4)
            current_total = cnt_pyr + cnt_int + cnt_ast + cnt_mic + cnt_oli
            
            # Progress display
            if current_total >= last_progress + progress_interval or place_try == 1:
                elapsed_time = time.time() - placement_start_time
                progress_pct = (current_total / target_total_cells) * 100
                if current_total > 0 and elapsed_time > 0:
                    cells_per_sec = current_total / elapsed_time
                    remaining_cells = target_total_cells - current_total
                    if cells_per_sec > 0:
                        est_time_remaining = remaining_cells / cells_per_sec
                        print(f'Progress: {current_total}/{target_total_cells} ({progress_pct:.1f}%) | '
                              f'Placed: Pyr={cnt_pyr}, Int={cnt_int}, Ast={cnt_ast}, Mic={cnt_mic}, Oli={cnt_oli} | '
                              f'Speed: {cells_per_sec:.1f} cells/sec | Estimated remaining time: {est_time_remaining:.1f} sec')
                    else:
                        print(f'Progress: {current_total}/{target_total_cells} ({progress_pct:.1f}%) | '
                              f'Placed: Pyr={cnt_pyr}, Int={cnt_int}, Ast={cnt_ast}, Mic={cnt_mic}, Oli={cnt_oli}')
                last_progress = current_total
                
                # Save intermediate checkpoint during domain modeling (every 10% progress or every 50 cells)
                if checkpoint_dir is not None and current_total > 0:
                    checkpoint_interval_cells = max(50, int(round(target_total_cells / 10)))  # Every 10% or 50 cells
                    if current_total % checkpoint_interval_cells == 0 or current_total == progress_interval:
                        try:
                            # Build intermediate checkpoint data (only essential arrays, skip large ones)
                            intermediate_checkpoint_data = {
                                'current_total': current_total,
                                'target_total_cells': target_total_cells,
                                'progress_percent': progress_pct,
                                'place_try': place_try,
                                'consecutive_failures': consecutive_failures,
                                'cell_centers': np.array(cell_centers) if len(cell_centers) > 0 else np.array([]).reshape(0, 2),
                                'cell_types': np.array(cell_types) if len(cell_types) > 0 else np.array([]),
                                'cell_radii': np.array(cell_radii) if len(cell_radii) > 0 else np.array([]),
                                'cell_myelin_radii': np.array(cell_myelin_radii) if len(cell_myelin_radii) > 0 else np.array([]),
                                'cell_diameters': np.array(cell_diameters) if len(cell_diameters) > 0 else np.array([]),
                                'soma_centers': np.array(soma_centers) if len(soma_centers) > 0 else np.array([]).reshape(0, 2),
                                'soma_radii': np.array(soma_radii) if len(soma_radii) > 0 else np.array([]),
                                'other_processes_centers': np.array(other_processes_centers) if len(other_processes_centers) > 0 else np.array([]).reshape(0, 2),
                                'other_processes_radii': np.array(other_processes_radii) if len(other_processes_radii) > 0 else np.array([]),
                                'other_processes_types': np.array(other_processes_types) if len(other_processes_types) > 0 else np.array([]),
                                'lx': lx, 'ly': ly, 'scale': scale,
                                'target_pyramidal': target_pyramidal, 'target_interneuron': target_interneuron,
                                'target_astrocyte': target_astrocyte, 'target_microglia': target_microglia,
                                'target_oligodendrocyte': target_oligodendrocyte,
                                'current_layer': current_layer,
                                'is_pyramidal_layer': is_pyramidal_layer,
                                'elapsed_time': elapsed_time,
                            }
                            # Note: We don't save obst_bare/obst_myelin in intermediate checkpoint (too large)
                            # They will be regenerated from cell positions when resuming
                            intermediate_checkpoint_path = checkpoint_dir / f'checkpoint_1_domain_modeling_intermediate_cells_{current_total}'
                            save_checkpoint(intermediate_checkpoint_data, intermediate_checkpoint_path, f'Domain Modeling Intermediate ({current_total} cells)')
                            print(f'[CHECKPOINT] Intermediate checkpoint saved at {current_total} cells ({progress_pct:.1f}%)')
                        except Exception as e:
                            print(f'[WARNING] Failed to save intermediate checkpoint: {e}')
            
            if current_total >= target_total_cells:
                print(f'[OK] Reached target cell count: {target_total_cells}')
                break
        
        # Dynamic ratio lock + quota constraints
        types = [1, 2, 3, 4, 5]  # 1=pyramidal, 2=interneuron, 3=astrocyte, 4=oligodendrocyte, 5=microglia
        microglia_ratio = (target_microglia / max(1, target_glia)) * (target_glia / max(1, target_total_cells))
        probs = [pyramidal_ratio, interneuron_ratio, astrocyte_ratio, oligodendrocyte_ratio, microglia_ratio]
        required = [pyramidal_ratio > 0, interneuron_ratio > 0, astrocyte_ratio > 0, 
                    oligodendrocyte_ratio > 0, target_microglia > 0]
        
        n_now = len(cell_types)
        cnt = [sum(1 for ct in cell_types if ct == t) for t in types]
        allow = [True] * 5
        need = [cnt[i] < (1 if required[i] else 0) for i in range(5)]
        
        if any(need):
            allow = need
        else:
            for t_local in range(5):
                c2 = cnt.copy()
                c2[t_local] += 1
                f2 = [c2[i] / (n_now + 1 + 1e-10) for i in range(5)]
                if t_local < 4 and f2[t_local] > probs[t_local] + ratio_slack:
                    allow[t_local] = False
        
        # Quota hard constraints
        if enforce_equal_neuron_glia:
            cnt_pyr = cnt[0]
            cnt_int = cnt[1]
            cnt_ast = cnt[2]
            cnt_mic = cnt[4]
            cnt_oli = cnt[3]
            cnt_neu = cnt_pyr + cnt_int
            cnt_gli = cnt_ast + cnt_mic + cnt_oli
            
            allow_quota = [True] * 5
            if cnt_neu >= target_neurons:
                allow_quota[0] = False
                allow_quota[1] = False
            if cnt_gli >= target_glia:
                allow_quota[2] = False
                allow_quota[3] = False
                allow_quota[4] = False
            if cnt_pyr >= target_pyramidal:
                allow_quota[0] = False
            if cnt_int >= target_interneuron:
                allow_quota[1] = False
            if cnt_ast >= target_astrocyte:
                allow_quota[2] = False
            if cnt_mic >= target_microglia:
                allow_quota[4] = False
            if cnt_oli >= target_oligodendrocyte:
                allow_quota[3] = False
            
            allow = [allow[i] and allow_quota[i] for i in range(5)]
            if not any(allow):
                allow = allow_quota
        
        if not any(allow):
            allow = [True] * 5
        
        # Select cell type
        allowed_types = [types[i] for i in range(5) if allow[i]]
        allowed_probs = [probs[i] for i in range(5) if allow[i]]
        allowed_probs = np.array(allowed_probs) / sum(allowed_probs)
        
        r = np.random.rand()
        cum = np.cumsum(allowed_probs)
        pick = np.where(r <= cum)[0][0]
        cell_type = allowed_types[pick]
        
        # Geometric parameters
        d = 0
        r_cell_um = 0
        r_my_um = 0
        
        if cell_type == 1:  # pyramidal
            d = axon_diameters_um[place_try - 1]
            r_cell_um = d / 2
            r_my_um = r_cell_um + total_myelin_thickness_pyramidal_MYplus_um
        elif cell_type == 2:  # interneuron
            d = axon_diameters_um[place_try - 1]
            r_cell_um = d / 2
            r_my_um = r_cell_um + total_myelin_thickness_interneuron_MYplus_um
        elif cell_type == 3:  # astrocyte
            d = astro_diameters_um[place_try - 1]
            r_cell_um = d / 2
            r_my_um = 0
        elif cell_type == 4:  # oligodendrocyte
            d = oligo_diameters_um[place_try - 1]
            r_cell_um = d / 2
            r_my_um = 0
        elif cell_type == 5:  # microglia
            d = microglia_diameters_um[place_try - 1]
            r_cell_um = d / 2
            r_my_um = 0
        
        # Store original size for adaptive resizing
        d_original = d
        r_cell_um_original = r_cell_um
        r_my_um_original = r_my_um
        
        # Define size ranges for each cell type (extracted from np.clip parameters in original code)
        # These match the clip ranges: axon[0.3,0.7], astro[0.6,1.1], oligo[0.4,0.8], microglia[0.3,0.7]
        if cell_type == 1 or cell_type == 2:  # pyramidal or interneuron (uses axon_diameters_um)
            d_min = 0.3  # From np.clip(..., 0.3, 0.7)
            d_max = 0.7
        elif cell_type == 3:  # astrocyte (uses astro_diameters_um)
            d_min = 0.6  # From np.clip(..., 0.6, 1.1)
            d_max = 1.1
        elif cell_type == 4:  # oligodendrocyte (uses oligo_diameters_um)
            d_min = 0.4  # From np.clip(..., 0.4, 0.8)
            d_max = 0.8
        elif cell_type == 5:  # microglia (uses microglia_diameters_um)
            d_min = 0.3  # From np.clip(..., 0.3, 0.7)
            d_max = 0.7
        else:
            d_min = d_original
            d_max = d_original
        
        # Helper function to check placement at a given position and size
        def check_placement_at_position(cx, cy, d_current, r_cell_current, r_my_current):
            """Check if a cell can be placed at position (cx, cy) with given size"""
            effR_current = max(r_cell_current / scale, r_my_current / scale)
            margin_current = max(effR_current, safety_margin_px) + safety_margin_px
            ok = True
            
            # Collision check with existing cells
            num_existing = len(cell_centers)
            if num_existing > 0:
                cell_centers_arr = np.array(cell_centers)
                cell_radii_arr = np.array(cell_radii)
                cell_myelin_radii_arr = np.array(cell_myelin_radii)
                effR_all = np.maximum(cell_radii_arr / scale, cell_myelin_radii_arr / scale)
                
                dcc_all = np.hypot(cx - cell_centers_arr[:, 0], cy - cell_centers_arr[:, 1])
                min_required_dist = effR_current + effR_all + min_gap_nm / (1000 * scale)
                if np.any(dcc_all < min_required_dist):
                    ok = False
                else:
                    # Check maximum gap (ring-guided placement if needed)
                    if ok and adaptive_max_gap_enforced:
                        nn_nm = np.min((dcc_all - effR_current - effR_all) * scale * 1000)
                        if nn_nm > max_gap_nm:
                            ok2 = False
                            if len(cell_centers_arr) <= 100:
                                density_radius = 5.0 / scale
                                cell_coords = cell_centers_arr
                                dist_matrix = np.sqrt(np.sum((cell_coords[:, np.newaxis, :] - cell_coords[np.newaxis, :, :])**2, axis=2))
                                local_densities = np.sum(dist_matrix < density_radius, axis=1) - 1
                                sparse_indices = np.argsort(local_densities)
                                num_sparse_to_try = min(10, len(sparse_indices))
                                sparse_candidates = sparse_indices[:num_sparse_to_try]
                            else:
                                sparse_candidates = np.array([], dtype=int)
                            
                            current_guided_tries = guided_tries
                            for g in range(current_guided_tries):
                                if ok2:
                                    break
                                if g <= current_guided_tries / 2 and len(sparse_candidates) > 0:
                                    pick_idx = np.random.randint(len(sparse_candidates))
                                    pick = sparse_candidates[pick_idx]
                                else:
                                    pick = np.random.randint(len(cell_centers_arr))
                                
                                gap_nm = min_gap_nm + (max_gap_nm - min_gap_nm) * np.random.rand()
                                d_target = effR_current + effR_all[pick] + gap_nm / (1000 * scale)
                                ang = 2 * np.pi * np.random.rand()
                                cx2 = cell_centers_arr[pick, 0] + d_target * np.cos(ang)
                                cy2 = cell_centers_arr[pick, 1] + d_target * np.sin(ang)
                                
                                if cx2 <= margin_current or cx2 >= lx - margin_current or cy2 <= margin_current or cy2 >= ly - margin_current:
                                    continue
                                
                                dcc2_all = np.hypot(cx2 - cell_centers_arr[:, 0], cy2 - cell_centers_arr[:, 1])
                                min_required_dist2 = effR_current + effR_all + min_gap_nm / (1000 * scale)
                                if np.any(dcc2_all < min_required_dist2):
                                    ok3 = False
                                else:
                                    ok3 = True
                                    nn2 = np.min((dcc2_all - effR_current - effR_all) * scale * 1000)
                                
                                if ok3 and nn2 <= max_gap_nm:
                                    cx = cx2
                                    cy = cy2
                                    ok2 = True
                                    break
                            
                            if not ok2:
                                ok = False
            
            # Check gap with existing soma/dendrite
            if ok and len(soma_centers) > 0:
                soma_centers_arr = np.array(soma_centers) if isinstance(soma_centers, list) else soma_centers
                soma_radii_arr = np.array(soma_radii) if isinstance(soma_radii, list) else soma_radii
                dcc_soma = np.hypot(cx - soma_centers_arr[:, 0], cy - soma_centers_arr[:, 1])
                soma_rl_all = soma_radii_arr / scale
                min_required_dist_soma = effR_current + soma_rl_all + min_gap_lattice
                if np.any(dcc_soma < min_required_dist_soma):
                    ok = False
            
            if ok and len(other_processes_centers) > 0:
                dendrite_centers_arr = np.array(other_processes_centers) if isinstance(other_processes_centers, list) else other_processes_centers
                dendrite_radii_arr = np.array(other_processes_radii) if isinstance(other_processes_radii, list) else other_processes_radii
                dcc_dend = np.hypot(cx - dendrite_centers_arr[:, 0], cy - dendrite_centers_arr[:, 1])
                den_rl_all = dendrite_radii_arr / scale
                min_required_dist_dend = effR_current + den_rl_all + min_gap_lattice
                if np.any(dcc_dend < min_required_dist_dend):
                    ok = False
            
            # Boundary check
            if ok:
                if (cx - effR_current < 1 or cx + effR_current > lx or
                    cy - effR_current < 1 + wall_thickness or cy + effR_current > ly - wall_thickness):
                    ok = False
            
            return ok, cx, cy
        
        # Placement attempt with adaptive size adjustment
        placed = False
        max_size_adjustments = 100  # Maximum number of size reductions
        size_reduction_factor = 0.95  # Reduce by 5% each time
        
        # Use fixed attempt count per cell process (matching Grid_Independent_Test.py: 20000)
        for attempt in range(20000):
            
            # Random position
            effR_new = max(r_cell_um / scale, r_my_um / scale)
            margin = max(effR_new, safety_margin_px) + safety_margin_px
            cx = margin + np.random.rand() * (lx - 2 * margin)
            cy = margin + np.random.rand() * (ly - 2 * margin)
            
            # Try original size first
            ok, cx_final, cy_final = check_placement_at_position(cx, cy, d_original, r_cell_um_original, r_my_um_original)
            
            if ok:
                # Original size works, place it
                cell_centers.append([cx_final, cy_final])
                cell_types.append(cell_type)
                cell_diameters.append(d_original)
                cell_myelin_radii.append(r_my_um_original)
                cell_radii.append(r_cell_um_original)
                placed = True
                break
            
            # Original size failed, try adaptive resizing (same position)
            d_current = d_original
            r_cell_current = r_cell_um_original
            r_my_current = r_my_um_original
            size_adjusted = False
            
            for size_attempt in range(max_size_adjustments):
                # Reduce size by 5%
                d_current = d_current * size_reduction_factor
                
                # Check if we've reached minimum
                if d_current < d_min:
                    # Use minimum size
                    d_current = d_min
                    r_cell_current = d_current / 2
                    # Recalculate myelin radius if needed
                    if cell_type == 1:  # pyramidal
                        r_my_current = r_cell_current + total_myelin_thickness_pyramidal_MYplus_um
                    elif cell_type == 2:  # interneuron
                        r_my_current = r_cell_current + total_myelin_thickness_interneuron_MYplus_um
                    else:
                        r_my_current = 0
                    
                    # Try with minimum size
                    ok, cx_final, cy_final = check_placement_at_position(cx, cy, d_current, r_cell_current, r_my_current)
                    if ok:
                        cell_centers.append([cx_final, cy_final])
                        cell_types.append(cell_type)
                        cell_diameters.append(d_current)
                        cell_myelin_radii.append(r_my_current)
                        cell_radii.append(r_cell_current)
                        placed = True
                        size_adjusted = True
                        break
                    else:
                        # Minimum size also failed, give up on this position
                        break
                else:
                    # Still above minimum, recalculate radii
                    r_cell_current = d_current / 2
                    if cell_type == 1:  # pyramidal
                        r_my_current = r_cell_current + total_myelin_thickness_pyramidal_MYplus_um
                    elif cell_type == 2:  # interneuron
                        r_my_current = r_cell_current + total_myelin_thickness_interneuron_MYplus_um
                    else:
                        r_my_current = 0
                    
                    # Try with reduced size
                    ok, cx_final, cy_final = check_placement_at_position(cx, cy, d_current, r_cell_current, r_my_current)
                    if ok:
                        cell_centers.append([cx_final, cy_final])
                        cell_types.append(cell_type)
                        cell_diameters.append(d_current)
                        cell_myelin_radii.append(r_my_current)
                        cell_radii.append(r_cell_current)
                        placed = True
                        size_adjusted = True
                        break
            
            if placed:
                break
            
            # If we reach here, this position failed even with size adjustment
            # Continue to next position (next iteration of the for loop)
        
        if not placed:
            consecutive_failures += 1
            current_total = len(cell_centers)
            completion_ratio = current_total / target_total_cells
            
            # Report progress every 5 failures when stuck (for debugging, matching Grid_Independent_Test.py)
            if consecutive_failures > 0 and consecutive_failures % 5 == 0:
                # Calculate counts for debugging
                cnt_pyr_debug = sum(1 for ct in cell_types if ct == 1)
                cnt_int_debug = sum(1 for ct in cell_types if ct == 2)
                cnt_ast_debug = sum(1 for ct in cell_types if ct == 3)
                cnt_mic_debug = sum(1 for ct in cell_types if ct == 5)
                cnt_oli_debug = sum(1 for ct in cell_types if ct == 4)
                print(f'[DEBUG] Consecutive failures: {consecutive_failures} | Current: {current_total}/{target_total_cells} ({completion_ratio*100:.1f}%) | '
                      f'Pyr:{cnt_pyr_debug} Int:{cnt_int_debug} Ast:{cnt_ast_debug} Mic:{cnt_mic_debug} Oli:{cnt_oli_debug}')
            
            # CRITICAL: Check exit conditions immediately (matching Grid_Independent_Test.py exactly)
            # This prevents the script from appearing stuck when placement becomes difficult
            if current_total >= min_total_cells:
                # Immediate exit checks (don't wait for 1000-failure checkpoint)
                if (completion_ratio >= 0.75 and consecutive_failures >= 250) or \
                   (completion_ratio >= 0.80 and consecutive_failures >= 250) or \
                   (completion_ratio >= 0.90 and consecutive_failures >= 250) or \
                   (consecutive_failures >= 2500 and completion_ratio >= 0.70):
                    if completion_ratio >= 0.75 and consecutive_failures >= 500:
                        print(f'Reached 75% of target with {consecutive_failures} consecutive failures, exiting early to avoid infinite loop')
                    elif completion_ratio >= 0.80 and consecutive_failures >= 250:
                        print(f'Reached 80% of target with {consecutive_failures} consecutive failures, exiting early to avoid infinite loop')
                    elif completion_ratio >= 0.90 and consecutive_failures >= 250:
                        print(f'Reached 90% of target with {consecutive_failures} consecutive failures, exiting early to avoid infinite loop')
                    elif consecutive_failures >= 2500:
                        print(f'Reached 70% completion (sufficient) with {consecutive_failures} consecutive failures, forcing exit')
                    print(f'Current count: {current_total}/{target_total_cells} ({completion_ratio*100:.1f}%)')
                break
                
                # Check every 500 failures - for progress tracking (matching Grid_Independent_Test.py)
                if consecutive_failures % 500 == 0:
                    print(f'[WARNING] {consecutive_failures} consecutive placement attempts failed, current count: {current_total}/{target_total_cells} ({completion_ratio*100:.1f}%)')
                    print(f'Quota status - Pyr:{cnt_pyr}/{target_pyramidal}, Int:{cnt_int}/{target_interneuron}, '
                          f'Ast:{cnt_ast}/{target_astrocyte}, Mic:{cnt_mic}/{target_microglia}, Oli:{cnt_oli}/{target_oligodendrocyte}')
                    
                    # If reached 70% and consecutive failures >= 1500, exit early
                    if completion_ratio >= 0.70 and consecutive_failures >= 1500:
                        print(f'Reached 70% of target (sufficient) with {consecutive_failures} consecutive failures, exiting early')
                        print(f'Current count: {current_total}/{target_total_cells} ({completion_ratio*100:.1f}%)')
                        break
                    
                    # If reached 75% and consecutive failures >= 1000, exit early
                    if completion_ratio >= 0.75 and consecutive_failures >= 1000:
                        print(f'Reached 75% of target with {consecutive_failures} consecutive failures, exiting early to avoid infinite loop')
                        print(f'Current count: {current_total}/{target_total_cells} ({completion_ratio*100:.1f}%)')
                        break
                    
                    # If reached 90% and consecutive failures >= 500, exit early
                    if completion_ratio >= 0.90 and consecutive_failures >= 500:
                        print(f'Reached 90% of target with {consecutive_failures} consecutive failures, exiting early to avoid infinite loop')
                        print(f'Current count: {current_total}/{target_total_cells} ({completion_ratio*100:.1f}%)')
                        break
                    
                    # If consecutive failures >= 5000, force exit (regardless of completion, but at least 70%)
                    if consecutive_failures >= 5000:
                        if completion_ratio >= 0.70:
                            print(f'Reached 70% completion (sufficient) with {consecutive_failures} consecutive failures, forcing exit')
                        else:
                            print(f'[CRITICAL] {consecutive_failures} consecutive placement attempts failed, forcing exit')
                        print(f'Current count: {current_total}/{target_total_cells} ({completion_ratio*100:.1f}%)')
                        break
        else:
            # Placement successful, reset consecutive failure counter (matching Grid_Independent_Test.py)
            consecutive_failures = 0
        
        if len(cell_centers) >= max_total_cells:
            print(f'[OK] Reached maximum cell count: {max_total_cells}')
            break
    
    # Statistics
    total_time = time.time() - placement_start_time
    num_cells = len(cell_centers)
    num_pyramidal = sum(1 for ct in cell_types if ct == 1)
    num_interneuron = sum(1 for ct in cell_types if ct == 2)
    num_astrocyte = sum(1 for ct in cell_types if ct == 3)
    num_microglia = sum(1 for ct in cell_types if ct == 5)
    num_oligodendrocyte = sum(1 for ct in cell_types if ct == 4)
    
    # Determine label based on layer type
    is_pyramidal_layer = (current_layer == 'pyramidal_layer')
    cell_label = 'Cell Processes' if is_pyramidal_layer else 'Total cells'
    
    print(f'\n=== CELL PLACEMENT SUMMARY ===')
    print(f'{cell_label}: {num_cells} | Pyr:{num_pyramidal} Int:{num_interneuron} Ast:{num_astrocyte} Mic:{num_microglia} Oli:{num_oligodendrocyte}')
    if total_time > 0 and num_cells > 0:
        print(f'Total time: {total_time:.2f} sec | Average speed: {num_cells/total_time:.2f} cells/sec | Total attempts: {place_try}')
    
    # Place somas and dendrites for neurons (after cell placement)
    # Matching MATLAB code exactly: Section_1_Simulation_Grid_Independent_Test.m lines 742-830
    print('\n=== PLACING SOMAS AND DENDRITES FOR NEURONS ===')
    if num_cells > 0:
        neuron_idx = [i for i in range(num_cells) if cell_types[i] == 1 or cell_types[i] == 2]
        print(f'Found {len(neuron_idx)} neurons (pyramidal + interneuron)')
        
        for ii, k in enumerate(neuron_idx):
            if ii % 50 == 0:
                print(f'Processing neuron {ii+1}/{len(neuron_idx)}...')
            
            r_cell_um = cell_radii[k]
            # Soma placement (soma radius = 1.8 * cell radius) - matching MATLAB line 749
            soma_r_um = r_cell_um * 1.8
            
            # Try to place soma - matching MATLAB lines 750-785
            soma_placed = False
            for sa in range(800):  # Max 800 attempts - matching MATLAB line 750
                marginS = soma_r_um + 0.05  # 50 nm margin - matching MATLAB line 751
                sx = marginS + np.random.rand() * (domain_size_um - 2 * marginS)  # matching MATLAB line 752
                sy = marginS + np.random.rand() * (domain_size_um - 2 * marginS)  # matching MATLAB line 753
                okS = True
                
                # Check collision with cells - matching MATLAB lines 755-758
                for kk in range(num_cells):
                    if not okS:
                        break
                    # MATLAB: dcc = hypot(sx-cell_centers(kk,1)*scale, sy-cell_centers(kk,2)*scale)
                    # cell_centers is in lattice units, need to convert to physical units
                    dcc = np.hypot(sx - cell_centers[kk][0] * scale, sy - cell_centers[kk][1] * scale)
                    er_um = max(cell_myelin_radii[kk], cell_radii[kk])
                    # MATLAB: if dcc < soma_r_um + er + 0.30, okS=false; break; end % 300 nm
                    if dcc < soma_r_um + er_um + 0.30:  # 300 nm gap - matching MATLAB line 758
                        okS = False
                        break
                
                # Check collision with existing somas - matching MATLAB lines 760-764
                if okS and len(soma_centers) > 0:
                    for kk in range(len(soma_centers)):
                        if not okS:
                            break
                        # MATLAB: dcc = hypot(sx-soma_centers(kk,1)*scale, sy-soma_centers(kk,2)*scale)
                        dcc = np.hypot(sx - soma_centers[kk][0] * scale, sy - soma_centers[kk][1] * scale)
                        # MATLAB: if dcc < soma_r_um + soma_radii(kk) + 0.30, okS=false; break; end % 300 nm
                        if dcc < soma_r_um + soma_radii[kk] + 0.30:  # 300 nm gap - matching MATLAB line 763
                            okS = False
                            break
                
                # Check collision with existing dendrites - matching MATLAB lines 766-770
                if okS and len(other_processes_centers) > 0:
                    for kk in range(len(other_processes_centers)):
                        if not okS:
                            break
                        # MATLAB: dcc = hypot(sx-dendrite_centers(kk,1)*scale, sy-dendrite_centers(kk,2)*scale)
                        dcc = np.hypot(sx - other_processes_centers[kk][0] * scale, 
                                      sy - other_processes_centers[kk][1] * scale)
                        # MATLAB: if dcc < soma_r_um + dendrite_radii(kk) + 0.25, okS=false; break; end % 250 nm
                        if dcc < soma_r_um + other_processes_radii[kk] + 0.25:  # 250 nm gap - matching MATLAB line 769
                            okS = False
                            break
                
                # Boundary check - matching MATLAB lines 772-778
                if okS:
                    sxl = sx / scale
                    syl = sy / scale
                    srl = soma_r_um / scale
                    # MATLAB: if sxl - srl < 1 || sxl + srl > lx || ...
                    if (sxl - srl < 1 or sxl + srl > lx or
                        syl - srl < 1 + wall_thickness or syl + srl > ly - wall_thickness):
                        okS = False
                
                if okS:
                    soma_centers.append([sxl, syl])
                    soma_radii.append(soma_r_um)
                    soma_placed = True
                    break
            
            # Dendrite placement (2-4 dendrites per neuron) - matching MATLAB lines 787-828
            if soma_placed:
                nd = np.random.randint(2, 5)  # 2-4 dendrites - matching MATLAB line 788: randi([2,4])
                for ddd in range(nd):
                    dr_um = r_cell_um * 0.6  # Dendrite radius = 0.6 * cell radius - matching MATLAB line 790
                    
                    for da in range(500):  # Max 500 attempts per dendrite - matching MATLAB line 791
                        marginD = dr_um + 0.05  # 50 nm margin - matching MATLAB line 792
                        dx = marginD + np.random.rand() * (domain_size_um - 2 * marginD)  # matching MATLAB line 793
                        dy = marginD + np.random.rand() * (domain_size_um - 2 * marginD)  # matching MATLAB line 794
                        okD = True
                        
                        # Check collision with cells - matching MATLAB lines 796-799
                        for kk in range(num_cells):
                            if not okD:
                                break
                            # MATLAB: dcc = hypot(dx-cell_centers(kk,1)*scale, dy-cell_centers(kk,2)*scale)
                            dcc = np.hypot(dx - cell_centers[kk][0] * scale, dy - cell_centers[kk][1] * scale)
                            er_um = max(cell_myelin_radii[kk], cell_radii[kk])
                            # MATLAB: if dcc < dr_um + er + 0.25, okD=false; break; end % 250 nm
                            if dcc < dr_um + er_um + 0.25:  # 250 nm gap - matching MATLAB line 799
                                okD = False
                                break
                        
                        # Check collision with somas - matching MATLAB lines 801-805
                        if okD and len(soma_centers) > 0:
                            for kk in range(len(soma_centers)):
                                if not okD:
                                    break
                                # MATLAB: dcc = hypot(dx-soma_centers(kk,1)*scale, dy-soma_centers(kk,2)*scale)
                                dcc = np.hypot(dx - soma_centers[kk][0] * scale, dy - soma_centers[kk][1] * scale)
                                # MATLAB: if dcc < dr_um + soma_radii(kk) + 0.25, okD=false; break; end % 250 nm
                                if dcc < dr_um + soma_radii[kk] + 0.25:  # 250 nm gap - matching MATLAB line 804
                                    okD = False
                                    break
                        
                        # Check collision with existing dendrites - matching MATLAB lines 807-811
                        if okD and len(other_processes_centers) > 0:
                            for kk in range(len(other_processes_centers)):
                                if not okD:
                                    break
                                # MATLAB: dcc = hypot(dx-dendrite_centers(kk,1)*scale, dy-dendrite_centers(kk,2)*scale)
                                dcc = np.hypot(dx - other_processes_centers[kk][0] * scale, 
                                              dy - other_processes_centers[kk][1] * scale)
                                # MATLAB: if dcc < dr_um + dendrite_radii(kk) + 0.20, okD=false; break; end % 200 nm
                                if dcc < dr_um + other_processes_radii[kk] + 0.20:  # 200 nm gap - matching MATLAB line 810
                                    okD = False
                                    break
                        
                        # Boundary check - matching MATLAB lines 813-819
                        if okD:
                            dxl = dx / scale
                            dyl = dy / scale
                            drl = dr_um / scale
                            # MATLAB: if dxl - drl < 1 || dxl + drl > lx || ...
                            if (dxl - drl < 1 or dxl + drl > lx or
                                dyl - drl < 1 + wall_thickness or dyl + drl > ly - wall_thickness):
                                okD = False
                        
                        if okD:
                            other_processes_centers.append([dxl, dyl])
                            other_processes_radii.append(dr_um)
                            other_processes_types.append(cell_types[k])
                            break
    
    print(f'Soma placement complete: {len(soma_centers)} somas placed')
    print(f'Dendrite placement complete: {len(other_processes_centers)} dendrites placed')
    
    # Build geometry masks
    print('\nCreating geometry...')
    # Check meshgrid order and coordinate system
    DEBUG_LOG_PATH = Path(__file__).parent / '.cursor' / 'debug.log'
    import json
    def log_debug(session_id, run_id, hypothesis_id, location, message, data):
        try:
            with open(DEBUG_LOG_PATH, 'a', encoding='utf-8') as f:
                log_entry = {
                    'sessionId': session_id,
                    'runId': run_id,
                    'hypothesisId': hypothesis_id,
                    'location': location,
                    'message': message,
                    'data': {k: (float(v) if isinstance(v, (np.integer, np.floating)) else v) for k, v in data.items()},
                    'timestamp': time.time()
                }
                f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')
        except Exception:
            pass
    # #endregion
    
    # CRITICAL: Match MATLAB's [y, x] = meshgrid(1:ly, 1:lx)
    # MATLAB: meshgrid(1:ly, 1:lx) returns [X, Y] where:
    #   X is ly×lx (columns vary: 1,2,...,lx) - this is the FIRST output
    #   Y is ly×lx (rows vary: 1,2,...,ly) - this is the SECOND output
    #   Assignment [y, x] = [X, Y] means: y = X (first output, columns vary), x = Y (second output, rows vary)
    #   So: y is ly×lx (columns vary, x-coordinate), x is ly×lx (rows vary, y-coordinate)
    # Python: np.meshgrid(np.arange(1, ly+1), np.arange(1, lx+1), indexing='xy') returns [Y, X] where:
    #   Y is ly×lx (rows vary: 1,2,...,ly) - this is the FIRST output
    #   X is ly×lx (columns vary: 1,2,...,lx) - this is the SECOND output
    # To match MATLAB: y should be X (second output, columns vary), x should be Y (first output, rows vary)
    Y_mesh, X_mesh = np.meshgrid(np.arange(1, ly + 1), np.arange(1, lx + 1), indexing='xy')
    y = X_mesh  # y is ly×lx (columns vary, x-coordinate) - matching MATLAB's first output
    x = Y_mesh  # x is ly×lx (rows vary, y-coordinate) - matching MATLAB's second output
    
    # Log meshgrid outputs
    if num_cells > 0:
        log_debug('debug-session', 'run1', 'A', 'geometry:1137', 'Meshgrid outputs',
            {'lx': lx, 'ly': ly, 'x_shape': str(x.shape), 'y_shape': str(y.shape),
             'x_min': float(x.min()), 'x_max': float(x.max()), 'y_min': float(y.min()), 'y_max': float(y.max()),
             'x_sample': [float(x[0, 0]), float(x[ly-1, 0]), float(x[0, lx-1]), float(x[ly-1, lx-1])],
             'y_sample': [float(y[0, 0]), float(y[ly-1, 0]), float(y[0, lx-1]), float(y[ly-1, lx-1])]})
    # #endregion
    
    obst_bare = np.zeros((lx, ly), dtype=bool)
    obst_myelin = np.zeros((lx, ly), dtype=bool)
    
    # Build obstacles for MY- (low myelin) and MY+ (normal myelin)
    # Note: cell_centers are in lattice units, stored as [x, y] pairs
    # MATLAB: cell_centers(k,1) is x-coordinate, cell_centers(k,2) is y-coordinate
    # Log first few cell centers before distance calculation
    if num_cells > 0:
        first_cell = cell_centers[0] if isinstance(cell_centers, list) else cell_centers[0, :]
        log_debug('debug-session', 'run1', 'B', 'geometry:1150', 'First cell center',
            {'cell_0_x': float(first_cell[0]), 'cell_0_y': float(first_cell[1]),
             'num_cells': num_cells, 'lx': lx, 'ly': ly})
    # #endregion
    
    for k in range(num_cells):
        # Ensure correct indexing: cell_centers[k] is [x, y] in lattice units
        cx = cell_centers[k][0] if isinstance(cell_centers, list) else cell_centers[k, 0]
        cy = cell_centers[k][1] if isinstance(cell_centers, list) else cell_centers[k, 1]
        
        # Log distance calculation for first cell
        if k == 0:
            log_debug('debug-session', 'run1', 'C', 'geometry:1156', 'Distance calculation for cell 0',
                {'cx': float(cx), 'cy': float(cy), 'x_shape': str(x.shape), 'y_shape': str(y.shape),
                 'x_min': float(x.min()), 'x_max': float(x.max()), 'y_min': float(y.min()), 'y_max': float(y.max())})
        # #endregion
        
        # MATLAB: dist = hypot(x - cell_centers(k,1), y - cell_centers(k,2))
        #   where x is ly×lx (rows vary, y-coordinate), y is ly×lx (columns vary, x-coordinate)
        #   In MATLAB: [y, x] = meshgrid(1:ly, 1:lx) means:
        #     y = X (columns vary, x-coordinate matrix)
        #     x = Y (rows vary, y-coordinate matrix)
        #   So: dist = hypot(Y - cy, X - cx) = hypot(x - cy, y - cx)
        #   But wait: MATLAB's hypot(x - cx, y - cy) where:
        #     x is y-coord matrix (Y), y is x-coord matrix (X)
        #     So: dist = hypot(Y - cx, X - cy) = hypot(x - cx, y - cy)
        #   CRITICAL FIX: x is Y_mesh (y-coord), y is X_mesh (x-coord)
        #     So correct formula: dist = hypot(y - cx, x - cy) = hypot(X_mesh - cx, Y_mesh - cy)
        dist = np.hypot(y - cx, x - cy)  # FIXED: y is x-coord matrix, x is y-coord matrix
        # dist is ly×lx, but obst_bare is lx×ly
        # MATLAB handles this automatically with column-major storage
        # Python: we need to transpose dist from ly×lx to lx×ly (column-major order)
        dist_reshaped = dist.T  # Transpose: ly×lx -> lx×ly (matching MATLAB's column-major behavior)
        
        # Log distance values after calculation
        if k == 0:
            log_debug('debug-session', 'run1', 'D', 'geometry:1169', 'Distance after calculation',
                {'dist_shape': str(dist.shape), 'dist_reshaped_shape': str(dist_reshaped.shape),
                 'dist_min': float(dist.min()), 'dist_max': float(dist.max()),
                 'dist_reshaped_min': float(dist_reshaped.min()), 'dist_reshaped_max': float(dist_reshaped.max()),
                 'dist_at_center': float(dist[int(cy)-1, int(cx)-1]) if int(cy) <= ly and int(cx) <= lx else np.nan})
        # #endregion
        
        r_cell_l = cell_radii[k] / scale
        
        # MY+ uses stored myelin radius
        r_my_MYplus_l = cell_myelin_radii[k] / scale
        
        # MY- uses fixed 2 layers
        if cell_types[k] in [1, 2]:  # Only for neurons
            myelin_layers_MYminus = myelin_layers_MYminus_min
            total_myelin_thickness_MYminus_um = (myelin_layers_MYminus * myelin_layer_thickness_nm) / 1000
            r_my_MYminus_l = (cell_radii[k] + total_myelin_thickness_MYminus_um) / scale
        else:
            r_my_MYminus_l = r_cell_l
        
        # dist_reshaped is lx×ly, obst_bare is lx×ly - dimensions match
        obst_bare |= (dist_reshaped <= r_my_MYminus_l)
        obst_myelin |= (dist_reshaped <= max(r_cell_l, r_my_MYplus_l))
    
    # Add walls
    # Log obstacle counts before and after walls
    log_debug('debug-session', 'run1', 'E', 'geometry:1187', 'Obstacles before walls',
        {'obst_bare_count': int(np.sum(obst_bare)), 'obst_myelin_count': int(np.sum(obst_myelin)),
         'obst_bare_shape': str(obst_bare.shape), 'obst_myelin_shape': str(obst_myelin.shape),
         'wall_thickness': wall_thickness, 'ly': ly})
    # #endregion
    
    obst_bare[:, :wall_thickness] = True
    obst_bare[:, ly-wall_thickness:] = True
    obst_myelin[:, :wall_thickness] = True
    obst_myelin[:, ly-wall_thickness:] = True
    
    # Log obstacle counts after walls
    log_debug('debug-session', 'run1', 'E', 'geometry:1191', 'Obstacles after walls',
        {'obst_bare_count': int(np.sum(obst_bare)), 'obst_myelin_count': int(np.sum(obst_myelin))})
    # #endregion
    
    # Add somas and other processes as obstacles
    include_soma_dend_as_obstacles = True
    if include_soma_dend_as_obstacles:
        obst_extra = np.zeros((lx, ly), dtype=bool)
        
        # Somata
        # Use same coordinate system: x is ly×lx (y-coord), y is ly×lx (x-coord)
        # CRITICAL FIX: Match cell distance calculation - y is x-coord matrix, x is y-coord matrix
        for k in range(len(soma_centers)):
            distS = np.hypot(y - soma_centers[k][0], x - soma_centers[k][1])  # FIXED: y is x-coord, x is y-coord
            # distS is ly×lx, reshape to lx×ly to match obst_extra
            distS_reshaped = distS.T
            obst_extra |= (distS_reshaped <= soma_radii[k] / scale)
        
        # Other processes
        # CRITICAL FIX: Match cell distance calculation - y is x-coord matrix, x is y-coord matrix
        for k in range(len(other_processes_centers)):
            distD = np.hypot(y - other_processes_centers[k][0], x - other_processes_centers[k][1])  # FIXED: y is x-coord, x is y-coord
            # distD is ly×lx, reshape to lx×ly to match obst_extra
            distD_reshaped = distD.T
            obst_extra |= (distD_reshaped <= other_processes_radii[k] / scale)
        
        obst_bare |= obst_extra
        obst_myelin |= obst_extra
    
    ecs_map = ~obst_myelin
    
    # Complete ECS map (excluding soma/dend)
    complete_ecs_map = ecs_map.copy()
    # CRITICAL FIX: Match cell distance calculation - y is x-coord matrix, x is y-coord matrix
    for k in range(len(soma_centers)):
        dist = np.hypot(y - soma_centers[k][0], x - soma_centers[k][1])  # FIXED: y is x-coord, x is y-coord
        # dist is ly×lx, reshape to lx×ly to match complete_ecs_map
        dist_reshaped = dist.T
        complete_ecs_map &= (dist_reshaped > soma_radii[k] / scale)
    for k in range(len(other_processes_centers)):
        dist = np.hypot(y - other_processes_centers[k][0], x - other_processes_centers[k][1])  # FIXED: y is x-coord, x is y-coord
        # dist is ly×lx, reshape to lx×ly to match complete_ecs_map
        dist_reshaped = dist.T
        complete_ecs_map &= (dist_reshaped > other_processes_radii[k] / scale)
    complete_ecs_map[:, :wall_thickness] = False
    complete_ecs_map[:, ly-wall_thickness:] = False
    
    # ECS statistics
    dist_transform = ndimage.distance_transform_edt(~obst_myelin)
    ecs_points = np.where(ecs_map)
    if len(ecs_points[0]) > 0:
        ecs_widths_nm = dist_transform[ecs_points] * scale * 1000 * 2
        ecs_mean = np.mean(ecs_widths_nm)
        ecs_median = np.median(ecs_widths_nm)
        ecs_in_range = np.mean((ecs_widths_nm >= min_gap_nm) & (ecs_widths_nm <= max_gap_nm)) * 100
    else:
        ecs_widths_nm = np.array([])
        ecs_mean = np.nan
        ecs_median = np.nan
        ecs_in_range = np.nan
    
    # Pairwise gap statistics
    ecs_gap_widths_nm = []
    if num_cells > 1:
        for i in range(num_cells - 1):
            for j in range(i + 1, num_cells):
                r1 = max(cell_myelin_radii[i] / scale, cell_radii[i] / scale)
                r2 = max(cell_myelin_radii[j] / scale, cell_radii[j] / scale)
                dcc = np.hypot(cell_centers[i][0] - cell_centers[j][0],
                              cell_centers[i][1] - cell_centers[j][1])
                gnm = (dcc - r1 - r2) * scale * 1000
                if gnm > 0:
                    ecs_gap_widths_nm.append(gnm)
    
    if len(ecs_gap_widths_nm) > 0:
        ecs_gap_mean = np.mean(ecs_gap_widths_nm)
        ecs_gap_median = np.median(ecs_gap_widths_nm)
        ecs_gap_in_range = np.mean((np.array(ecs_gap_widths_nm) >= min_gap_nm) & 
                                   (np.array(ecs_gap_widths_nm) <= max_gap_nm)) * 100
    else:
        ecs_gap_mean = np.nan
        ecs_gap_median = np.nan
        ecs_gap_in_range = np.nan
    
    # Detailed gap analysis (nearest neighbor gaps)
    print('\n=== GAP ANALYSIS ===')
    
    # 1. Cell-to-cell gaps (most important, controlled)
    cell_to_cell_gaps = []
    if num_cells > 1:
        for i in range(num_cells):
            min_gap = np.inf
            for j in range(num_cells):
                if i == j:
                    continue
                r1 = max(cell_myelin_radii[i] / scale, cell_radii[i] / scale)
                r2 = max(cell_myelin_radii[j] / scale, cell_radii[j] / scale)
                dcc = np.hypot(cell_centers[i][0] - cell_centers[j][0],
                              cell_centers[i][1] - cell_centers[j][1])
                gap_nm = (dcc - r1 - r2) * scale * 1000
                if gap_nm > 0 and gap_nm < min_gap:
                    min_gap = gap_nm
            if min_gap < np.inf:
                cell_to_cell_gaps.append(min_gap)
    
    # 2. Nearest gaps for cells only
    nearest_gaps_nm = []
    if num_cells > 1:
        for i in range(num_cells):
            min_gap = np.inf
            for j in range(num_cells):
                if i == j:
                    continue
                r1 = max(cell_myelin_radii[i] / scale, cell_radii[i] / scale)
                r2 = max(cell_myelin_radii[j] / scale, cell_radii[j] / scale)
                dcc = np.hypot(cell_centers[i][0] - cell_centers[j][0],
                              cell_centers[i][1] - cell_centers[j][1])
                gap_nm = (dcc - r1 - r2) * scale * 1000
                if gap_nm > 0 and gap_nm < min_gap:
                    min_gap = gap_nm
            if min_gap < np.inf:
                nearest_gaps_nm.append(min_gap)
    
    # 3. Cell-related gaps (cells + soma)
    cell_related_gaps = []
    all_centers_list = []
    all_effR_list = []
    
    # Add cells
    for i in range(num_cells):
        all_centers_list.append(cell_centers[i])
        all_effR_list.append(max(cell_myelin_radii[i] / scale, cell_radii[i] / scale))
    
    # Add somas
    num_soma = len(soma_centers)
    for i in range(num_soma):
        all_centers_list.append(soma_centers[i])
        all_effR_list.append(soma_radii[i] / scale)
    
    num_cells_only = num_cells
    num_entities = len(all_centers_list)
    
    if num_entities > 1:
        for i in range(num_cells_only):
            min_gap = np.inf
            for j in range(num_entities):
                if i == j:
                    continue
                dcc = np.hypot(all_centers_list[i][0] - all_centers_list[j][0],
                              all_centers_list[i][1] - all_centers_list[j][1])
                gap_nm = (dcc - all_effR_list[i] - all_effR_list[j]) * scale * 1000
                if gap_nm > 0 and gap_nm < min_gap:
                    min_gap = gap_nm
            if min_gap < np.inf:
                cell_related_gaps.append(min_gap)
    
    # 4. Process-only gaps
    process_gaps = []
    num_processes = len(other_processes_centers)
    if num_processes > 1:
        process_start_idx = num_cells_only + num_soma
        for i in range(num_processes):
            min_gap = np.inf
            proc_idx_i = process_start_idx + i
            for j in range(num_processes):
                if i == j:
                    continue
                proc_idx_j = process_start_idx + j
                dcc = np.hypot(other_processes_centers[i][0] - other_processes_centers[j][0],
                              other_processes_centers[i][1] - other_processes_centers[j][1])
                gap_nm = (dcc - other_processes_radii[i] / scale - other_processes_radii[j] / scale) * scale * 1000
                if gap_nm > 0 and gap_nm < min_gap:
                    min_gap = gap_nm
            if min_gap < np.inf:
                process_gaps.append(min_gap)
    
    # 5. Full geometry gaps (all entities)
    valid_gaps = []
    all_centers_full = all_centers_list.copy()
    all_effR_full = all_effR_list.copy()
    
    # Add other processes
    for i in range(num_processes):
        all_centers_full.append(other_processes_centers[i])
        all_effR_full.append(other_processes_radii[i] / scale)
    
    num_entities_full = len(all_centers_full)
    if num_entities_full > 1:
        nearest_gaps_full_nm = np.full(num_entities_full, np.inf)
        for i in range(num_entities_full):
            min_gap = np.inf
            for j in range(num_entities_full):
                if i == j:
                    continue
                dcc = np.hypot(all_centers_full[i][0] - all_centers_full[j][0],
                              all_centers_full[i][1] - all_centers_full[j][1])
                gap_nm = (dcc - all_effR_full[i] - all_effR_full[j]) * scale * 1000
                if gap_nm > 0 and gap_nm < min_gap:
                    min_gap = gap_nm
            if min_gap < np.inf:
                nearest_gaps_full_nm[i] = min_gap
        
        valid_gaps = nearest_gaps_full_nm[nearest_gaps_full_nm < np.inf].tolist()
    
    # Calculate in_target percentages
    if len(nearest_gaps_nm) > 0:
        in_target = np.mean((np.array(nearest_gaps_nm) >= min_gap_nm) & 
                            (np.array(nearest_gaps_nm) <= max_gap_nm)) * 100
    else:
        in_target = np.nan
    
    if len(cell_to_cell_gaps) > 0:
        cell_to_cell_in_target = np.mean((np.array(cell_to_cell_gaps) >= min_gap_nm) & 
                                        (np.array(cell_to_cell_gaps) <= max_gap_nm)) * 100
    else:
        cell_to_cell_in_target = np.nan
    
    if len(cell_related_gaps) > 0:
        cell_in_target = np.mean((np.array(cell_related_gaps) >= min_gap_nm) & 
                                 (np.array(cell_related_gaps) <= max_gap_nm)) * 100
    else:
        cell_in_target = np.nan
    
    if len(valid_gaps) > 0:
        nearest_in_target_full = np.mean((np.array(valid_gaps) >= min_gap_nm) & 
                                        (np.array(valid_gaps) <= max_gap_nm)) * 100
    else:
        nearest_in_target_full = np.nan
    
    print(f'Cell-to-cell gaps: {len(cell_to_cell_gaps)} gaps, in target: {cell_to_cell_in_target:.1f}%')
    print(f'Nearest gaps (cells only): {len(nearest_gaps_nm)} gaps, in target: {in_target:.1f}%')
    if len(valid_gaps) > 0:
        print(f'Full geometry gaps: {len(valid_gaps)} gaps, in target: {nearest_in_target_full:.1f}%')
    
    bbRegion_bare = np.where(obst_bare)
    bbRegion_myelin = np.where(obst_myelin)
    
    porosity_bare = np.mean(~obst_bare)
    porosity_myelin = np.mean(~obst_myelin)
    ecs_fraction = np.mean(ecs_map)
    
    # Log final geometry statistics
    log_debug('debug-session', 'run1', 'F', 'geometry:1478', 'Final geometry statistics',
        {'porosity_bare': float(porosity_bare), 'porosity_myelin': float(porosity_myelin),
         'ecs_fraction': float(ecs_fraction), 'num_cells': num_cells,
         'obst_bare_final_count': int(np.sum(obst_bare)), 'obst_myelin_final_count': int(np.sum(obst_myelin))})
    # #endregion
    
    print(f'\n=== GEOMETRY RESULTS ===')
    print(f'Porosity(bare)={porosity_bare*100:.1f}%, Porosity(myelin)={porosity_myelin*100:.1f}%, ECS fraction={ecs_fraction*100:.1f}%')
    
    # Save ECS volume data for Section 3-6
    # Calculate ECS volume factor: volume_factor = porosity_bare / porosity_myelin
    # This represents how much ECS volume increases when going from high myelin (normal) to low myelin (demyelinated)
    # Example: if porosity_bare=0.25, porosity_myelin=0.20, then volume_factor = 1.25 (25% increase)
    if porosity_myelin > 0:
        ecs_volume_factor = porosity_bare / porosity_myelin
    else:
        ecs_volume_factor = 1.0  # Default if no myelin porosity
    
    # Save to JSON file for Section 3-6 to read
    ecs_volume_data = {
        'myelin_layers_low': myelin_layers_MYminus_min,  # Low myelin (2 layers)
        'myelin_layers_high_pyramidal': myelin_layers_pyramidal_MYplus,  # High myelin for pyramidal (16 layers)
        'myelin_layers_high_interneuron': myelin_layers_interneuron_MYplus,  # High myelin for interneuron (8 layers)
        'porosity_bare': float(porosity_bare),  # Low myelin porosity
        'porosity_myelin': float(porosity_myelin),  # High myelin porosity
        'ecs_fraction_bare': float(ecs_fraction),  # ECS fraction for low myelin
        'ecs_volume_factor': float(ecs_volume_factor),  # Volume increase factor
        'current_layer': current_layer,  # CA1 layer name
        'timestamp': datetime.now().strftime('%Y%m%d_%H%M%S'),
        'section1_sim_index': int(sim_index),
    }
    
    # Save to per-run folder: Simulation_{sim_index}_{layer}/ecs_volume_data.json
    # No overwrite: each run keeps its own file so Section 3~6 can use run i's data for repeat i
    save_dir = base_save_dir / f'Simulation_{sim_index}_{current_layer}'
    save_dir.mkdir(parents=True, exist_ok=True)
    ecs_data_file = save_dir / 'ecs_volume_data.json'
    try:
        with open(ecs_data_file, 'w', encoding='utf-8') as f:
            json.dump({current_layer: ecs_volume_data}, f, indent=2, ensure_ascii=False)
        print(f'[OK] ECS volume data saved to: {ecs_data_file.relative_to(base_save_dir)} (Simulation {sim_index}, no overwrite)')
        print(f'     Layer: {current_layer}, Volume factor: {ecs_volume_factor:.4f}')
    except Exception as e:
        print(f'[WARNING] Failed to save ECS volume data: {e}')
    
    return {
        'lx': lx,
        'ly': ly,
        'scale': scale,
        'wall_thickness': wall_thickness,
        'cell_centers': np.array(cell_centers),
        'cell_types': np.array(cell_types),
        'cell_diameters': np.array(cell_diameters),
        'cell_myelin_radii': np.array(cell_myelin_radii),
        'cell_radii': np.array(cell_radii),
        'soma_centers': np.array(soma_centers) if soma_centers else np.array([]).reshape(0, 2),
        'soma_radii': np.array(soma_radii) if soma_radii else np.array([]),
        'other_processes_centers': np.array(other_processes_centers) if other_processes_centers else np.array([]).reshape(0, 2),
        'other_processes_radii': np.array(other_processes_radii) if other_processes_radii else np.array([]),
        'other_processes_types': np.array(other_processes_types) if other_processes_types else np.array([]),
        'obst_bare': obst_bare,
        'obst_myelin': obst_myelin,
        'ecs_map': ecs_map,
        'complete_ecs_map': complete_ecs_map,
        'bbRegion_bare': bbRegion_bare,
        'bbRegion_myelin': bbRegion_myelin,
        'porosity_bare': porosity_bare,
        'porosity_myelin': porosity_myelin,
        'ecs_fraction': ecs_fraction,
        'ecs_mean': ecs_mean,
        'ecs_median': ecs_median,
        'ecs_in_range': ecs_in_range,
        'ecs_gap_mean': ecs_gap_mean,
        'ecs_gap_median': ecs_gap_median,
        'ecs_gap_in_range': ecs_gap_in_range,
        'nearest_gaps_nm': np.array(nearest_gaps_nm) if nearest_gaps_nm else np.array([]),
        'cell_to_cell_gaps': np.array(cell_to_cell_gaps) if cell_to_cell_gaps else np.array([]),
        'cell_related_gaps': np.array(cell_related_gaps) if cell_related_gaps else np.array([]),
        'process_gaps': np.array(process_gaps) if process_gaps else np.array([]),
        'valid_gaps': np.array(valid_gaps) if valid_gaps else np.array([]),
        'in_target': in_target,
        'cell_to_cell_in_target': cell_to_cell_in_target,
        'cell_in_target': cell_in_target,
        'nearest_in_target_full': nearest_in_target_full,
        'num_cells': num_cells,
        'num_pyramidal': num_pyramidal,
        'num_interneuron': num_interneuron,
        'num_astrocyte': num_astrocyte,
        'num_microglia': num_microglia,
        'num_oligodendrocyte': num_oligodendrocyte,
        'myelin_layers_pyramidal_MYplus': myelin_layers_pyramidal_MYplus,
        'myelin_layers_interneuron_MYplus': myelin_layers_interneuron_MYplus,
        'myelin_layers_MYminus_min': myelin_layers_MYminus_min,
        'current_layer': current_layer,
        'is_pyramidal_layer': is_pyramidal_layer,  # Store flag for visualization
        'domain_size_um': domain_size_um,  # For Section 2 to read (μm)
        'colors': {
            'axon': color_axon,
            'myelin_pyramidal': color_myelin_pyramidal,
            'myelin_interneuron': color_myelin_interneuron,
            'astrocyte': color_astrocyte,
            'oligodendrocyte': color_oligodendrocyte,
            'microglia': color_microglia,
            'axon_interneuron': color_axon_interneuron,
            'soma': color_soma,
            'other_processes': color_other_processes,
            'ecs': color_ecs,
        },
        'theta': theta,
    }


