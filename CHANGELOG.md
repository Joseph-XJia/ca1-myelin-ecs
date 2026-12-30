# Changes

## 2.0.0 (30 December 2026)

All simulations of the paper were repeated with this version. Do not combine its results with those of version 1.0.0.

**Events and thresholds**
- Transmitter release and the arrival time for conduction velocity: upward crossing of 0 mV at the terminal node, in the two-cell models and in the
  networks (version 1: −20 mV). Somatic events: −20 mV. The detectors re-arm 15 mV below their threshold.
- The release thresholds of the sensitivity analysis are −38/−32, −34/−28, −30/−24, −20/−20 and −10/−10 mV.

**Geometry, flow and diffusion**
- Fine processes are packed with periodic distances along x, and the packing stops if a process is clipped or overlaps. All 64 sections were packed
  again; their volume fractions are in `data/periodic_x_v2/`.
- The flow solver requires all three convergence criteria in both conditions and saves no field otherwise.
- The homogenisation sums the flux over oriented pore–pore edges; tortuosity and diffusivity are reported per axis with x as the flow direction.
- The release model reads the unrounded volume fractions and diffusivities of the homogenisation.
- Grid tests of both solvers report the grid convergence index (ASME V&V 20).

**Two-cell models**
- Part 3: the myelin of both axons changes (`--bilateral`), the postsynaptic axon at the same relative level as the presynaptic one. Each condition is
  independent of the conditions computed before it.
- The presynaptic pyramidal cell is c20465 and the postsynaptic one c10261. The two CA3 reconstructions of version 1 (c10861, c11471) are no longer used.
- The P-P conductance was calibrated again (scale 0.554688; version 1: 0.723).
- `run/run_pairs_extra.py`: wrap counts next to the conduction boundary, and temperatures from 10 to 37 °C.

**Networks**
- One draw of the wrap count per axon and update sets its conduction, its outgoing local synapses and the resting potential of the cell. The external
  Schaffer input keeps its own draw.
- `analysis/schaffer_input_by_phase.py` regenerates the Schaffer trains from the seeds and compares input and output of the continuous networks.

**Running and checking**
- `run/launch.py` is the only entry point of the electrical runs. `run/preflight.py`, `run/test_end_to_end.py`, `run/test_protocol.py` and
  `run/verify_outputs.py` check sources, inputs, settings and results.

## 1.0.0 (24 December 2026)

First public version.
