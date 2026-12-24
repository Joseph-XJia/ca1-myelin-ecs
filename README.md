# Myelin, extracellular space and hippocampal CA1 network function

Simulation, analysis and plotting code for

> Jia X, Zeng C, Liu L, Gao T, Bi J, Zeng Z, Liang L, Qi C, Lin F, Cheng F. *Myelin governs hippocampal network function through the
> extracellular space it occupies, not only the axons it insulates.* Manuscript under review.

The study links six models: flow through packed two-dimensional sections of CA1 neuropil, diffusion through the same sections, single
synapses at fixed and at changing myelin thickness, and 500-cell networks at fixed and at changing myelin thickness.

## Contents

| Folder | Part of the paper | What it holds |
|---|---|---|
| `Section_1/` | 1, flow | packing with fine processes, lattice Boltzmann solver (TRT, D2Q9), flow statistics, grid test |
| `Section_2/` | 2, diffusion | pore-scale homogenisation, channel widths, explicit glutamate release–diffusion–uptake model |
| `Section_3/` | 3, synapses | two-cell NEURON model with fixed myelin |
| `Section_4/` | 4, synapses | two-cell NEURON model with changing myelin |
| `Section_6/` | 5 and 6, networks | 500-cell network. Part 5 holds the myelin state of this program fixed; Part 6 lets it change |
| `revcore/`, `mod/` | 3–6 | code shared by the NEURON models (morphology import, axon construction, online field potential, switches, run manifests) and the spike detector |
| `configs/`, `run/` | 3–6 | the settings of every production run; the scripts that start them, and the tests |
| `analysis/` | 3–6 | shared spike, field-potential and nonlinear metrics; scripts for the numbers quoted in the text |
| `figures/` | 1–6 | statistics and figure panels, by section (`S1`–`S6`) |
| `data/coarse_geometry/` | 1, 2 | the 32 pairs of coarse-process masks (8 per CA1 sublayer, with and without the myelin removed) |
| `data/extracellular_fraction/` | 3–6 | extracellular volume fractions of the packed geometries (20 and 38 nm gap), read by the NEURON models |
| `data/morphologies/` | 3–6 | list of the 20 reconstructed cells and the script that downloads them |

`PARAMETERS.md` lists all parameters and random seeds.

The folder names follow the program (`Section_N`), the paper speaks of Parts 1–6. In the network program, the composition G1 is called
`normal` and G2 `csds`.

## Installation

Python 3.10 or 3.12 was used. On Linux:

```bash
pip install -r requirements.txt
cd mod && nrnivmodl . && cd ..          # compiles RefracDetect.mod (creates mod/x86_64)
python data/morphologies/fetch_morphologies.py   # downloads the 20 reconstructions from NeuroMorpho.Org and checks them
```

The lattice Boltzmann solver needs an NVIDIA graphics processor and CuPy (`pip install cupy-cuda12x==13.6.0`). Everything else runs on a CPU.

The reconstructions are not part of this repository. They belong to the laboratories that deposited them; `data/morphologies/morphologies.csv`
lists each file with its archive, reference and checksum.

## Running the simulations

### Part 1: flow

```bash
python Section_1/pack_fine_processes.py --src data/coarse_geometry --out results/geometry --gap-nm 20
python Section_1/lbm_trt.py --base results/geometry/gap20 --case dense20_1_stratum_oriens --no-courtesy \
    --drive force --uref 0.001 --omega-plus 0.5 --dtype float64 --check-interval 2000 \
    --tol-conv 1e-7 --tol-resid 1e-6 --tol-trend 1e-6 --max-steps 12000000 \
    --out results/flow/frcD20_1_stratum_oriens.json --save-fields results/flow/frcD20_1_stratum_oriens_fields.npz
python Section_1/lbm_trt.py --base . --case poiseuille:64:32 --drive force --no-courtesy --out poiseuille.json   # analytic check
```

`--case` takes `dense20_<geometry 1-8>_<stratum_oriens | pyramidal_layer | stratum_radiatum | stratum_lacunosum>`. One geometry pair needs
1.3 to 6.9 million steps.

### Part 2: diffusion and glutamate release

```bash
python Section_2/homog_dense.py results/geometry/gap20/homog_dense20_1_stratum_oriens.npz results/homogenisation/1_stratum_oriens.json
python Section_2/explicit_glutamate_cleft.py          # writes to Section_2/release_model_results/
```

### Parts 3–6: synapses and networks

`run/launch.py` starts any production run with the settings stored in `configs/`.

```bash
python run/launch.py --list                                         # every program and arm
python run/launch.py static  baseline --repeat 1 --out results      # Part 3, all four connections and wrap counts
python run/launch.py static  baseline --repeat 1 --conn P-P --wraps 4,16 --out results
python run/launch.py changing baseline --repeat 1 --out results     # Part 4
python run/launch.py network G1_high --repeat 1 --out results       # Part 5, 500 cells, 5 s
python run/launch.py network dynamic --repeat 1 --out results       # Part 6, 500 cells, 25 s
python run/launch.py network G1_high --repeat 1 --cells 40 --ms 300 --out results   # quick test
```

`--dry-run` prints the full command without running it. Each run writes a manifest with its switches, seeds and software versions.
A 500-cell run took between half a day and several days on one core, and up to about 21 GB of memory for 25 s of simulated time.

### Tests

```bash
python run/test_flags.py            # switches refuse values they cannot interpret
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
| Fig. 1, Supplementary Fig. 1 | `figures/S1/run_rev_panels.py`, `figures/S1/run_rev_supp1_panels.py`, `figures/S1/run_fig1*.py` |
| Fig. 2, Supplementary Figs. 3 and 4 | `figures/S2/run_rev_panels.py`, `figures/S2/supp_fig9_explicit_panels.py` |
| Fig. 3, Supplementary Fig. 5 | `figures/S3/run_rev_panels.py`, `figures/S3/s3_paired_stats.py` |
| Fig. 4, Supplementary Figs. 2 and 6 | `figures/S4/run_rev_panels.py`, `figures/S4/run_rev_supp7_*.py`, `figures/S1/run_rev_supp7_geometry.py` |
| Fig. 5, Supplementary Figs. 7 and 8 | `figures/S5/prepare_static.py`, `static_auxiliary.py`, `static_sensitivity.py`, `mixed_static.py`, `run_rev_panels.py` |
| Fig. 6, Supplementary Fig. 9 | `figures/S6/phase_edge_check.py`, `s6c_compute.py`, `s6c_stats.py`, `s6c_panels.py` |

Some script names keep the figure numbers of the first version of the manuscript.

## Reproducibility

- The random seeds of the packing, the two-cell models and the networks are fixed (see `PARAMETERS.md`). The same network run gave the same
  spike times on different machines.
- The coarse geometries were generated without a recorded seed (`Section_1/s1/l1_device/domain_geom.py`). They cannot be regenerated, so the
  masks themselves are included.
- The static two-cell program uses an adaptive integrator whose steps depend on the conditions computed before in the same process. A
  condition run alone therefore differs slightly from the same condition in a full batch (P-P potential at 16 wraps: 4.645 against 4.618 mV).
- The spatial potential maps of the two-cell programs (Fig. 4b) average over 20 random points on each electrode contact, without a fixed
  seed. They differ slightly between runs (by at most about 2 % of their range, measured with the static program). No statistic uses them.
- The figure scripts expect the folder layout of the original analyses and may need their input paths set by hand.
- The simulation programs contain older options that the paper does not use. The switches in `configs/` select the published settings;
  `revcore/flags.py` documents all of them. Running a program without these switches does not reproduce the paper. The option
  `NIMG_REV_PYR_CHANNELS=ca1` needs channel files that are not included.
- Some log messages are in Chinese.

## Licence and citation

Copyright (c) 2026 Xin Jia, MIT licence (`LICENSE`). Third-party software and data keep their own licences (`THIRD_PARTY.md`). Please cite the paper and this
repository (`CITATION.cff`). Version 1.0.0 is archived on Zenodo: https://doi.org/10.5281/zenodo.25589050
