# Parameters and random seeds

Values of version 2.0.0, as in Section 2 and Appendices A–D of the paper. The corresponding switches are in `configs/`.

## Part 1. Geometry and flow

| Parameter | Value |
|---|---|
| Section | 20 × 20 µm per sublayer (SO, SP, SR, SLM), 8 geometries each |
| Coarse processes, diameter (µm), truncated normal | neuronal 0.5 ± 0.1 (0.3–0.7); astrocytic 0.8 ± 0.15 (0.6–1.1); oligodendrocytic 0.6 ± 0.1 (0.4–0.8); microglial 0.5 ± 0.1 (0.3–0.7) |
| Placement weights, pyramidal/interneuron/astrocyte/oligodendrocyte (%) | SO 55/25/16/4; SP 60/20/16/4; SR 50/25/20/5; SLM 45/25/25/5 |
| Myelin | 15 nm per wrap; MY+ 16 (pyramidal) and 8 (interneuron) wraps; MY− 2 wraps |
| Fine processes | discs of 300, 200, 150 and 100 nm diameter, largest first; nominal gap 20 nm (38 nm in the sensitivity analysis) |
| Lattice | D2Q9, 5 nm spacing (4000 × 4000 nodes); geometry drawn at 10 nm |
| Collision | two-relaxation-time; ω⁺ = 0.5; Λ = 3/16; lattice viscosity 0.5 |
| Boundaries | halfway bounce-back at solids and at the upper and lower walls; periodic along x (array axis 0), including same-batch fine-process placement |
| Driving | body force for a centre-line speed of 10⁻³ (lattice units) in an empty channel |
| Convergence | checked every 2000 steps; mean speed 10⁻⁷, velocity field 10⁻⁶, change between checks 10⁻⁶; three consecutive checks |
| Averages | exclude 0.5 µm along the upper and lower walls |

## Part 2. Diffusion and glutamate release

| Parameter | Value |
|---|---|
| Closure problem | periodic; graph Laplacian + 10⁻⁹ I, algebraic multigrid with conjugate gradients, relative residual ≤ 10⁻⁸. Flux summed over oriented pore-pore edges / total grid area. x = axis 0, y = axis 1 |
| Free diffusivity D_free | 0.5 µm² ms⁻¹ |
| Breakthrough distance | 19.96 µm |
| Release model | cylinders of 150 nm radius and 300 nm height; cleft 20 nm; outer boundaries at 3 µm |
| Release | 3,000 molecules at t = 0 within 12.5 nm of the centre |
| Medium outside the cleft (α, D*/D_free) | averages over the 32 geometries without walls, read unrounded from the homogenisation results (20 nm: MY+ 0.200, 0.416; MY− 0.436, 0.508) |
| Uptake κ_up | first order, rate α(MY+)/α per ms |
| Receptor rates κ_on (mM⁻¹ ms⁻¹), κ_off (ms⁻¹) | AMPA 1.1, 0.19; NMDA 0.072, 0.0066; GABA_A 5, 0.18 |
| Time steps | 0.00002, 0.0002, 0.002, 0.01 and 0.05 ms up to 0.002, 0.05, 1, 10 and 50 ms |
| Grid in the cleft | 10 nm radial, 2.5 nm axial |

## Parts 3–6. Electrical model

| Parameter | Pyramidal | Interneuron |
|---|---|---|
| Myelin index ι | N/16 | 0.0625 + 0.15625 (N − 2) |
| Internodal capacitance and leak | C_m/(ιN + 1), g/(ιN + 1); C_m = 1 µF cm⁻² | same |
| Bare internodal leak (S cm⁻²) | 3 × 10⁻⁴ | 3 × 10⁻⁵ |
| Internodal length | 80 × axon diameter, rescaled by fibre diameter; upper limit 80√d × wrap factor | 30 × axon diameter, same rules |
| Wrap factor | 0.85, 0.90, 0.95 at 2, 4, 6 wraps; 0.85 at other counts below 8; 1.0 from 8 | same |
| Nodal sodium conductance (S cm⁻²) | 0.12 × 2.5 = 0.30 | 0.75 × 1.3 = 0.975 |
| Nodal and initial-segment potassium (S cm⁻²) | 0.3 | 0.3 |
| Somatodendritic sodium, potassium (S cm⁻²) | 1.2, 0.35 | 0.75, 0.3 |
| Initial segment | 30 µm | 30 µm |
| Axial resistivity | 35.4 Ω cm (100 in a sensitivity analysis) | same |
| Channel kinetics | Hodgkin–Huxley rates at 15 °C | same |
| Somatic event (upward crossing) | −20 mV | −20 mV |
| First and last node for conduction time; terminal output | 0 mV | 0 mV |
| Terminal release in baseline runs | 0 mV | 0 mV |

| Synapse | Excitatory | Inhibitory |
|---|---|---|
| Time constants τ₁, τ₂ (ms) | 5.0, 12.5 | 5.0, 35.0 |
| Reversal potential (mV) | 0 | −80 |
| Weight factor W = W_min + (1 − W_min)(N/N_max)^1.4 | W_min = 0.28 | W_min = 0.70 |
| Largest shift of the reversal potential | −6 mV | +10 mV |

Normalised dilution η_n = min(max((1 − 1/φ)/0.6, 0), 1), with the volume factor φ from `data/periodic_x_v2/gap_20nm/`. The resting potential shifts by −3 mV × η_n
(potassium term) and by 4 mV × (N_max − N)/N_max (leak term).

Two-cell peak conductances: P-P 0.02 × 0.554688, P-I 0.002 × 7.3717, I-P 0.2 × 0.9017 and I-I 0.2 × 10.3963 µS.
Presynaptic P/I: c20465 / DL43j_LK; postsynaptic P/I: c10261 / TF35. The P-P scale targets the original
4.69 mV at 16 wraps without parameter variation. A postsynaptic AP is not a PSP. The explicit `threshold_*`
arms change the pair's terminal release criterion by presynaptic cell class, not the somatic or velocity criteria.

| Two-cell protocol | Static (Part 3) | Changing myelin (Part 4) |
|---|---|---|
| Duration | 500 ms | 5 phases of 500 ms |
| Stimuli | analyse [50, 150) ms only; later pair and train excluded from the first-stimulus measurements | pulse at +100 ms, pair at +250 and +258 ms of each phase when its analysis window fits |
| Current | 0.3 ms; 6.0 nA (pyramidal), 3.0 nA (interneuron) | same |
| Integrator | CVODE, default tolerances | Crank–Nicolson, 0.00625 ms |
| Myelin update | none | every 10 ms, held from +100 to +400 ms of each phase |
| Wrap counts | presynaptic P: 2, 3, 4, 5, 6, 8, 10, 12, 14, 16; I: 2–8. Postsynaptic axons at the same relative level (see below); without `--bilateral` they stay at 16/8 | both cells: index 1 → 0.125 (0.0625) → 1 |

Part 3 (`--bilateral`, `NIMG_REV_S3_POST_MYELIN=matched_fraction`):
at each presynaptic count `n`, set `u = (n − 2)/(Npre,max − 2)` and `Npost = 2 + round(u × (Npost,max − 2))`.
The endpoints are 2 and 16 for P, 2 and 8 for I. Like-type pairs have equal counts. In the order of the baseline
presynaptic grids above, P→I gives 2, 2, 3, 3, 4, 5, 5, 6, 7, 8 postsynaptic wraps; I→P gives 2, 4, 7, 9, 11, 14, 16.
Counts stay fixed during each 500 ms run. This is structural matching, not a sampling of the Part 4 time course.
Each cell's own count sets its axon and resting-potential mapping. Synaptic weight and reversal-potential mapping
remain indexed by the presynaptic count. Both static designs share the same full-wrap calibration, repeat seeds,
geometries and threshold controls. The actual counts are in `cells.pre.myelin_layers` and `cells.post.myelin_layers`.

The paired amplitude refers to the same pre-single-pulse reference as the single PSP. Only deviations of the
specified polarity enter the amplitude. The signed extremum is also saved. Peak latency is measured from the
presynaptic somatic upcrossing, without subtracting synaptic delay. Continuous trajectories and held states are distinct.

## Parts 5 and 6. Networks

| Parameter | Value |
|---|---|
| Cells and domain | 500 cells in 20 × 20 × 500 µm; reconstructed soma and dendrites, axon chain along the main reconstructed path, not all collaterals |
| Composition, neurons/astrocytes/oligodendrocytes/microglia (%) | G1 55/24/16/5; G2 50/28/14/8 |
| Base connection probability P-P, P-I, I-P, I-I | 0.6, 0.6, 0.8, 0.6, multiplied by 0.4 |
| Length constants | connection probability 200 µm; weight 300 µm |
| Recurrent weight multipliers | P-P 0, P-I 1, I-P 1, I-I 0 |
| Schaffer input | Poisson, 5 Hz per cell, pyramidal cells and interneurons, 6 sites of 0.8 µS; τ 0.5 and 5 ms; delay 0.5 ms. Deletion controls reduce the original six sites to four or five on pyramidal cells only |
| Local contacts | Soma midpoint; weights sampled uniformly from 0.001–0.05 µS (E) or 0.002–0.06 µS (I) before distance, type and myelin factors; P-I time constants 0.5/5 ms |
| Refractory interval in synaptic transmission | 2 ms |
| Integration | Crank–Nicolson, 0.00625 ms; stored every 0.025 ms |
| Myelin state | redrawn every 100 ms; High 10–16 and 5–8 wraps, Low 2–3 and 2 wraps (pyramidal, interneuron) |
| Dynamic network | 5 phases of 5 s; wrap count follows the index continuously in degradation and recovery |
| Field potential | line source, 0.3 S m⁻¹, four contacts |
| Variation between cells | 5% coefficient of variation for selected channel parameters; sodium and potassium reversal potentials, somatic axial resistance (35.4 Ω cm) and capacitance (1 µF/cm²) fixed |

Each intrinsic axon, its local outgoing contacts and its soma/AIS updates share that axon's actual wrap count.
The external Schaffer input retains its own draw. The voltage hysteresis is 15 mV: re-arm below −35 mV (soma)
or −15 mV (terminal). Raw crossings have no refractory time. For network rate statistics, the 3 ms last-kept
counting rule is separate from the 2 ms live refractory interval. The first 200 ms of a record are excluded.
Phase statistics filter each window independently; continuous traces are used for transition diagnostics and the display spectrogram.

## Random seeds

| Simulation | Seed |
|---|---|
| Coarse geometries | not recorded; masks in `data/coarse_geometry/` |
| Packing | 20261213 + 1000 × gap (nm) + 10 × geometry (1–8) + sublayer (0–3, SO to SLM) |
| Two-cell models | NumPy seed sequence (180900 + repeat, 6, 0) presynaptic and (180900 + repeat, 6, 1) postsynaptic |
| Networks | network 180900 + repeat; Schaffer input 917300 + repeat |
| Flow, homogenisation, release model | no random numbers |

## Software

NEURON 9.0.1, LFPy 2.3.5, LFPykit 0.5.1, NumPy 2.2.6, SciPy 1.15.1, pandas 2.2.3, scikit-learn 1.6.1, scikit-image 0.25.2, PyAMG 5.2.1,
Matplotlib 3.10.0, CuPy 13.6.0; Python 3.10.12 and 3.12.
