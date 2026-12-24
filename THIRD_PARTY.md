# Third-party software and data

The MIT licence of this repository covers our own code only. It does not include any third-party code.

| Component | Used for | Licence |
|---|---|---|
| NEURON | electrophysiology | BSD 3-Clause |
| LFPy | tests of the field potential | GPL-3.0 |
| LFPykit | line-source field potential | MIT |
| NumPy, SciPy, pandas, scikit-learn, scikit-image | numerics and analysis | BSD 3-Clause |
| PyAMG | homogenisation | MIT |
| Matplotlib | figures | Matplotlib licence (PSF based) |
| CuPy | lattice Boltzmann solver | MIT |

Programs that import LFPy are subject to the GPL when they are distributed together with it. LFPy is not distributed here.

**Neuronal and glial reconstructions.** The 20 SWC files come from NeuroMorpho.Org and are not redistributed. `data/morphologies/morphologies.csv` gives the
archive and the reference of each file; please cite the original publications when you use them. `fetch_morphologies.py` in the same folder downloads the files
and compares their checksums.
