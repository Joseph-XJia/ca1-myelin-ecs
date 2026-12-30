# Myelin, extracellular space and hippocampal CA1 network function

Simulation, analysis and plotting code for

> Jia X, Zeng C, Liu L, Gao T, Bi J, Zeng Z, Liang L, Qi C, Lin F, Cheng F. *Myelin governs hippocampal network function through the
> extracellular space it occupies, not only the axons it insulates.* Manuscript under review.

The study links six models: flow through packed two-dimensional sections of CA1 neuropil, diffusion through the same sections, single
synapses at fixed and at changing myelin thickness, and 500-cell networks at fixed and at changing myelin thickness.

**Version 2.0.0 is the code of the current manuscript.** Version 1.0.0 belongs to an earlier set of simulations with other event thresholds,
geometries and morphologies; results of the two versions must not be pooled. `CHANGELOG.md` lists the differences.

## Contents

| Folder | Part of the paper | What it holds |
|---|---|---|
| `Section_1/` | 1, flow | packing with fine processes, lattice Boltzmann solver (TRT, D2Q9), flow statistics, grid test |
| `Section_2/` | 2, diffusion | pore-scale homogenisation, channel widths, grid test, explicit glutamate release–diffusion–uptake model |
| `Section_3/` | 3, synapses | two-cell NEURON model with fixed myelin |
| `Section_4/` | 4, synapses | two-cell NEURON model with changing myelin |
| `Section_6/` | 5 and 6, networks | 500-cell network. Part 5 holds the myelin state of this program fixed; Part 6 lets it change |
| `revcore/`, `mod/` | 3–6 | code shared by the NEURON models (morphology import, axon construction, online field potential, switches, run manifests) and the spike detector |
| `configs/`, `run/` | 3–6 | the settings of every production run; the scripts that start and verify them, and the tests |
| `analysis/` | 3–6 | shared spike, field-potential and nonlinear metrics; scripts for the numbers quoted in the text |
| `figures/` | 1–6 | statistics and figure panels, by section (`S1`–`S6`) |
| `data/coarse_geometry/` | 1, 2 | the 32 pairs of coarse-process masks (8 per CA1 sublayer, with the full and with the thinned sheath) |
| `data/periodic_x_v2/` | 3–6 | ECS volume fractions of the 32 packed pairs, for both nominal gaps; input of the synaptic mapping |
| `data/morphologies/` | 3–6 | catalogue and download script of the 18 reconstructions: four in the two-cell models, 14 in the networks |
| `data/extracellular_fraction/` | tests | volume fractions of version 1, kept only because a test checks that they are refused |

`PARAMETERS.md` lists all parameters and random seeds.

The folder names follow the program (`Section_N`), the paper speaks of Parts 1–6. In the network program, the composition G1 is called
`normal` and G2 `csds`.

## Installation

Python 3.10 or 3.12 was used. On Linux:

```bash
pip install -r requirements.txt
cd mod && nrnivmodl . && cd ..                   # compiles RefracDetect.mod (creates mod/x86_64)
python data/morphologies/fetch_morphologies.py   # downloads the 18 reconstructions and checks them against the catalogue
```

The lattice Boltzmann solver needs an NVIDIA graphics processor and CuPy (`pip install cupy-cuda12x==13.6.0`). Everything else runs on a CPU.

The reconstructions are not part of this repository. They belong to the laboratories that deposited them; `data/morphologies/morphologies.csv`
lists each file with its archive, reference and checksum. All neurons, astrocytes and microglia were reconstructed in rat CA1. The three
oligodendroglial cells are precursor cells from the hippocampus (recorded in CA1 stratum radiatum according to the
[source study](https://pmc.ncbi.nlm.nih.gov/articles/PMC3800458/)), not mature oligodendrocytes. The Schaffer input is a spike generator, not a
CA3 reconstruction.

## Running the simulations

### Part 1: flow

```bash
python Section_1/pack_fine_processes.py --src data/coarse_geometry --out results/geometry --gap-nm 20
python Section_1/pack_fine_processes.py --src data/coarse_geometry --out results/geometry --gap-nm 38
python Section_1/lbm_trt.py --base results/geometry/gap20 --case dense20_1_stratum_oriens --no-courtesy \
    --drive force --uref 0.001 --omega-plus 0.5 --dtype float64 --check-interval 2000 \
    --tol-conv 1e-7 --tol-resid 1e-6 --tol-trend 1e-6 --max-steps 12000000 \
    --out results/flow/frcD20_1_stratum_oriens.json --save-fields results/flow/frcD20_1_stratum_oriens_fields.npz
python Section_1/lbm_trt.py --base . --case poiseuille:64:32 --drive force --no-courtesy --out poiseuille.json   # analytic check
```

Repeat the solver command for the eight geometries, the four sublayers and both gaps (64 paired runs). Every run stops only when both
conditions meet all three convergence criteria; otherwise it reports an error and saves no field. The packing is reproducible, and its volume
fractions are those in `data/periodic_x_v2/`, which the electrical models read. `run/install_geometry.py results/geometry` checks a new packing
and installs its volume fractions when that folder is absent.

Grid test (Appendix D.1): run the case `dense20_1_stratum_radiatum` with `--crop 1500,2500,1500,2500 --upsample 1` (2 and 4 with
`--check-interval 8000` and `32000`), save as `frcD20sub_1_stratum_radiatum_x1.json` (`x2`, `x4`), then
`python Section_1/grid_convergence.py FOLDER` prints the observed order, the extrapolated limit and the grid convergence index.

### Part 2: diffusion and glutamate release

```bash
mkdir -p results/homogenisation
# Repeat these two commands for each gap, geometry and sublayer.
python Section_2/homog_dense.py results/geometry/gap20/homog_dense20_1_stratum_oriens.npz results/homogenisation/dense20_1_stratum_oriens.json
python Section_2/s2_metrics32.py Section_2 results/geometry/gap20/homog_dense20_1_stratum_oriens.npz results/homogenisation/geom_dense20_1_stratum_oriens.json
python Section_2/grid_convergence.py results/geometry/gap20/dense20_1_stratum_radiatum.npz results/homogenisation/grid_convergence.json
python Section_2/explicit_glutamate_cleft.py          # needs all 64 results above (or S2_RESULTS); writes to Section_2/release_model_results/
```

### Parts 3–6: synapses and networks

`run/launch.py` starts every electrical run with the settings of `configs/`. Do not call the programs in `Section_3/`, `Section_4/` and
`Section_6/` directly: without the switches of `configs/`, they do not reproduce the paper.

```bash
python run/launch.py --list                                            # parts and arms
python run/preflight.py                                                # checks sources, inputs and settings
python run/test_end_to_end.py results/checks_01 --workers 5            # small validation runs; writes results/checks_01/passed.json
python run/launch.py static baseline --repeat 1 --bilateral --smoke --conn P-P --wraps 4,16 --out results/manual      # a quick look

# one production run of each part (repeat 1-8); add --dry-run to see the command only
P="--production --test-proof results/checks_01/passed.json --out results"
python run/launch.py static baseline --repeat 1 --bilateral $P         # Part 3
python run/launch.py changing baseline --repeat 1 $P                   # Part 4
python run/launch.py network G1_high --repeat 1 $P                     # Part 5
python run/launch.py network dynamic --repeat 1 $P                     # Part 6
python run/run_pairs_extra.py results/pairs_extra --workers 24         # Part 3: counts next to the boundary, other temperatures
```

Part 3 of the paper uses `--bilateral`: the myelin of the postsynaptic axon follows that of the presynaptic axon at the same relative level.
Without this option, the postsynaptic axon keeps its full wrap count; those runs go to another folder and are not part of the paper.

A finished run has a `verified.json`. The launcher does not write into an existing folder, removes inherited model settings from the
environment, and records settings, seeds, and hashes of code and inputs with every run. A 500-cell run took between half a day and several days
on one core, and up to about 21 GB of memory for 25 s of simulated time. A two-cell condition takes about 5 s (Part 3).

### Tests

```bash
python run/test_flags.py            # switches refuse values they cannot interpret
python run/test_protocol.py         # thresholds, seeds, volume fractions and arms of the protocol
python run/test_geometry.py         # length and area of the imported morphologies against the SWC files
python run/test_pair_cell.py        # construction of the two-cell models
python run/test_lfp_single_cell.py  # field potential against LFPy
python Section_2/homog32.py --selftest
```

## Statistics and figures

The scripts in `figures/` read the results and write statistics and single panels; the panels were assembled by hand. Input and output
folders are given as arguments or environment variables, described at the top of each script. The main entry points are:

| Figures | Script |
|---|---|
| Fig. 1, Supplementary Fig. 1 | `Section_1/flow_statistics.py`, `figures/S1/run_fig1*.py`, `run_rev_fig1d_area.py`, `run_rev_panels.py`, `run_rev_supp1_panels.py` |
| Fig. 2, Supplementary Figs. 3 and 4 | `figures/S2/build_dense_csv.py`, `apply_skel_widths.py`, `run_rev_panels.py`, `supp_fig9_explicit_panels.py` |
| Fig. 3, Supplementary Fig. 5 | `figures/S3/s3_paired_stats.py`, `figure3b_combo_epsp.py`, `figure3f_waveforms_combined.py`, `run_rev_panels.py` |
| Fig. 4, Supplementary Figs. 2 and 6 | `run/summarize_s4.py`, `figures/S4/figure4_build.py`, `fig4bc_combined.py`, `draw_supp4.py`, `run_rev_supp7_*.py`, `figures/S1/run_rev_supp7_geometry.py` |
| Fig. 5, Supplementary Figs. 7 and 8 | `figures/S5/prepare_static.py`, `static_auxiliary.py`, `static_sensitivity.py`, `mixed_static.py`, `run_rev_panels.py`, `supp8_panels.py` |
| Fig. 6, Supplementary Fig. 9 | `figures/S6/phase_edge_check.py`, `s6c_compute.py`, `s6c_stats.py`, `s6c_panels.py`; `analysis/schaffer_input_by_phase.py`, `figures/S6/fig6i_supp9h_panels.py` |

Some script names and comments keep the section and figure numbers of earlier versions of the manuscript. `figures/hooks/` gives the panels the labels and text sizes of
the published figures: put it on `PYTHONPATH` before running a panel script (see `figures/hooks/sitecustomize.py`).

## Reproducibility

- `simulation_code.sha256` lists the simulation programs, shared modules, settings and launchers that produced the results of the paper, with their
  checksums (`sha256sum -c simulation_code.sha256`). Parts 1, 2, 4, 5 and 6 were computed with an otherwise identical state of these files that
  lacked the bilateral option of Part 3; the option touches the two-cell program of Part 3, the switches and the launcher with its checks only.
- The random seeds of the packing, the two-cell models and the networks are fixed (see `PARAMETERS.md`). The same run gave the same results on
  different machines: flow fields on two kinds of graphics processor, and spike times on Linux and Windows.
- The coarse geometries were generated without a recorded seed (`Section_1/s1/l1_device/domain_geom.py`). They cannot be regenerated, so the
  masks themselves are included.
- The two-cell conditions of Part 3 do not depend on the order in which they are computed: 40 conditions repeated one by one gave the potentials
  of the full scan to within 10⁻⁵ mV.
- The spatial potential maps of the two-cell programs (Fig. 4b) average over 20 random points on each electrode contact, without a fixed
  seed. They differ slightly between runs. No statistic uses them.
- The pilot networks of 200, 500 and 1,000 cells mentioned in Appendix C.5 were run with an earlier parameter set. Their settings and results are not
  part of this repository.
- The figure scripts expect the folder layout of the original analyses and may need their input paths set by hand.
- The simulation programs contain older options that the paper does not use. The switches in `configs/` select the published settings;
  `revcore/flags.py` documents all of them. The option `NIMG_REV_PYR_CHANNELS=ca1` needs channel files that are not included.
- Some comments and log messages are in Chinese.

## Licence and citation

Copyright (c) 2026 Xin Jia, MIT licence (`LICENSE`). Third-party software and data keep their own licences (`THIRD_PARTY.md`). Please cite the paper
and this repository (`CITATION.cff`). All versions are archived on Zenodo: https://doi.org/10.5281/zenodo.25589049
