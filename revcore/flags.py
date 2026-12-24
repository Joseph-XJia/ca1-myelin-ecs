# -*- coding: utf-8 -*-
"""Environment switches for the corrected code paths.

Every switch defaults to the corrected behaviour.  Setting a switch to 0 gives
back the behaviour of the code as it was copied on 2026- (baseline commit),
so that old and new can be compared on the same network.

NIMG_REV_FIXED_IMPORT       1  SWC import: one section per unbranched path, real
                               lengths, 3-D points, d_lambda nseg.  All neurons
                               carry their full morphology (ball-and-stick and
                               the spatial hybrid are ignored).
NIMG_REV_FIXED_AXON         1  reconstructed initial segment + node/internode
                               chain along the reconstructed main axon; output
                               synapses and pyramidal spike counting at the last
                               node.  Requires NIMG_REV_FIXED_IMPORT=1.
NIMG_REV_ONLINE_LFP         1  extracellular potential from i_membrane_ of every
                               segment (line source), accumulated during the run.
NIMG_REV_LFP_SYNTH_NOISE    0  1 = add the synthetic white/pink/"synaptic" noise
                               to the stored noisy_lfp as the old Section_5 code
                               did.  0 = noisy_lfp is identical to raw_lfp.
NIMG_REV_APPLY_VREST        1  apply the myelin/ECS dependent resting-potential
                               shift to the cell (the old Section_5/6 call was a
                               silent no-op).  0 = keep the no-op.
NIMG_REV_SYN_LAYER_FROM_Z   1  ECS layer of a synapse is taken from the synapse
                               position; 0 = soma layer of the postsynaptic cell
                               (old behaviour, forced because sections had no 3-D
                               points).
NIMG_REV_AIS_LENGTH_UM      30 length of the reconstructed axon kept as initial
                               segment (um).
NIMG_REV_D_LAMBDA           0.1  d_lambda (at NIMG_REV_D_LAMBDA_FREQ Hz, default 100).
NIMG_REV_RANDOM_AZIMUTH     1  rotate every cell about the laminar (z) axis by an
                               angle drawn from a stream seeded by (network seed,
                               cell index).  0 = no azimuthal rotation.
NIMG_REV_LFP_INCLUDE_GLIA   1  glial segments are included in the potential.
NIMG_REV_NO_SOMA_CLAMP      1  do not overwrite the somatic voltage of the first
                               five cells at 100-ms chunk boundaries.
NIMG_REV_CHAIN_LENGTH_UM    full  length of the node/internode chain attached to the
                               distal end of the initial segment.  'full' = the
                               whole reconstructed main axon; a number = that many
                               micrometres of it (100 = the axon length of the
                               ball-and-stick cells of the code as copied).
NIMG_REV_CHAIN_FIT          adjust  'adjust': integer number of node+internode
                               periods, terminal node at the end, internode length
                               adjusted uniformly.  'truncate': nominal lengths,
                               last section cut at the chain length (layout rule of
                               the code as copied).
NIMG_REV_TIMESTEP_RESUME    0  0 = a repeat that was interrupted starts again from t = 0
                               (checkpoints of the interrupted attempt are deleted; no
                               SaveState files are written; the trace chunks are still
                               written).  1 = continue from the latest SaveState checkpoint
                               as in the code as copied.  A continued run is NOT the run
                               that an uninterrupted integration gives
                               (run/test_savestate_facts.py):
                                 - SaveState restores potentials, channel states and the
                                   event queue but no parameters; in Section_6 the first
                                   100 ms after the resume run with the t = 0 myelin
                                   parameters (the update of that chunk is skipped);
                                 - the Random123 streams of the Schaffer inputs start again
                                   at their beginning;
                                 - the WATCH state of the RefracDetect spike detectors is
                                   not part of SaveState;
                                 - spike trains are taken from recording vectors that only
                                   hold the part after the resume.
                               Checkpoints are only written for runs longer than 10 s
                               (Section_6), so Section_5 (5 s) never used them.
NIMG_REV_SLIM_RESULTS       1  Section_6: do not copy the somatic potentials of all cells
                               into simulation_results.pkl (they are in
                               checkpoints/trace_chunks/*.npz).  0 = as copied.
NIMG_REV_CHECKPOINT_INTERVAL_MS  (unset)  Section_6: interval of the time-step checkpoints;
                               unset = 2000 ms for runs longer than 10 s, else 5000 ms
                               (as copied).

Two-cell sections (Section_3, Section_4)
NIMG_REV_S4_SKIP_MYELIN_IN_PSP_WINDOW  0  Section_4 only: 1 = do not call the periodic myelin-parameter
                               update inside each single-stim and paired-stim analysis window
                               ([phase+100, phase+250] and [phase+250, phase+400] ms; 150 ms each,
                               matching analyze_psp / PAIRED_PSP_ENERGY_WINDOW_MS).  The last
                               pre-window myelin state is held; the first update after the window
                               snaps to the scheduled time.  Avoids int(layers) voltage steps
                               inside PSP metrics.  0 = every 10 ms as published.
NIMG_REV_PAIR_ALIGN         1  both cells are put into the slab frame: dendritic axis on +z,
                               soma at (0, 0, NIMG_REV_PAIR_SOMA_Z).  The CA1 layer of a
                               section / synapse is read from z, so the frame decides which
                               Section_1 ECS factor applies.  0 = coordinates of the SWC file
                               (as copied).
NIMG_REV_PAIR_SOMA_Z        -87.5  z of the soma (um); -87.5 = middle of stratum pyramidale.
NIMG_REV_PAIR_MYELIN_FROM_MORPH  1  Section_3: axon calibre and internode coefficient of each
                               cell are taken from its morphology file and cell type (mean
                               reconstructed axon diameter; 80 d pyramidal, 30 d interneuron),
                               as Section_5/6 do and as the no-variation branch of Section_3
                               does.  0 = as copied: with parameter variation on, both cells
                               got d = 1.0 um and 80 d whatever their type.
                               Section_4 (corrected import only): calibre of the chain = mean
                               reconstructed axon diameter, the same number as in Section_3.
                               0 = diameter of the axon section handed to add_myelin (the copied
                               rule: the longest reconstructed axon section with L >= 20 um,
                               d <= 3 um, L/d >= 5; with the corrected import the only axon
                               section present at that point is the initial segment).
NIMG_REV_PAIR_SEEDED_VARIATION  1  the +-5 % parameter variation of a repeat is drawn from a
                               stream seeded by (network seed of the repeat, 6, 0 pre / 1 post):
                               the same repeat has the same factors at every wrap count and
                               the batch can be reproduced.  0 = OS entropy (as copied).
NIMG_REV_PAIR_OUTPUT_AT_LAST_NODE  1  Section_3 and Section_4: synaptic release is triggered at
                               the last node of the chain and conduction is measured from the
                               first to the last node.  0 = second node of the chain (as copied;
                               one internode away from the soma).
NIMG_REV_PAIR_SYN_SITE      basal  place of the single synapse on the postsynaptic cell
                               (corrected import only).
                               'basal' (default): the middle of the thickest first-order basal
                               dendrite (SWC type 3 section attached to the soma; for the
                               interneurons every dendrite is of that kind) that is at least 5 um
                               long.  Further out the basal dendrites of the pyramidal cells are
                               0.3-0.8 um thick, and a lumped conductance large enough for the
                               somatic PSP of the original figures (4-7 mV) would depolarise them by
                               25-340 mV and fire the dendritic sodium channels; the first-order
                               site (diameter 1.8-2.4 um, input resistance 6-8 MOhm) needs 9-14 nS
                               for 4.7 mV with a local deflection of about 6 mV
                               (run/probe_syn_sites.py).  The weights are recalibrated for it
                               (NIMG_REV_PAIR_SYN_WEIGHT_SCALE, run/calibrate_pair_weights.py).
                               'first_dendrite': first segment of the first dendrite of the SWC
                               file, next to the soma = where the code as copied put the synapse
                               in every run (its "stratum oriens dendrite" rule found no dendrite
                               in SO because the cells were left in file coordinates, and fell
                               back to dend_0, the apical root stub at the soma), where the
                               weights were set.  'rule': the rule as written, evaluated in the
                               slab frame (pyramidal target: first SO branch by name, at its
                               middle; interneuron target: middle of dend[0]).
NIMG_REV_PAIR_SYN_WEIGHT_SCALE  (unset)  factor on the peak conductance of the single synapse,
                               per connection: "P-P:1.2,P-I:5.9,I-P:1.0,I-I:1.0" (replaces the
                               calibrated value of the listed connections).  Unset = the values
                               in CALIBRATED_BASAL_WEIGHT_SCALE below for the 'basal' site and 1.0
                               for the other sites.  The calibration sets each factor so that the
                               somatic PSP at maximal myelination (16 wraps pyramidal, 8 wraps
                               interneuron presynaptic cell) equals the amplitude the original
                               Fig. 3 reports (P-P 4.69, P-I 4.02, I-P 4.89, I-I 6.68 mV); the
                               Methods describe the weights as the "compound, spatially distributed
                               synaptic conductance seen at the soma", chosen so that single-synapse
                               somatic PSPs are reliably measurable.
NIMG_REV_PAIR_PSP_AT_SOMA   1  the postsynaptic potential (PSP metrics and postsynaptic spike
                               count) is read at the postsynaptic soma, as the Methods state
                               (corrected import only).  0 = at the synapse site, as copied.
                               With the copied importer that site was the stub of the first
                               dendritic point at the soma for three of the four cells; for the
                               axo-axonic cell (TF35, target of P-I and I-I) it was a dendritic
                               fragment that the importer left unconnected to the soma
                               (run/probe_s3_legacy_topology.py).
NIMG_REV_PAIR_FIXED_STEP    0  Section_3 only.  0 = variable-step integration (CVode), which is
                               what the copied Section_3 code runs (it activates CVode when it
                               switches on the membrane-current recording).  1 = fixed step of
                               config.dt (0.025 ms), which is what the Methods state.
                               Section_4 always runs with the fixed step of 0.025 ms (copied
                               code and corrected code alike).
NIMG_REV_SECONDORDER        (unset)  NEURON's h.secondorder of a fixed-step run.  Unset = NEURON default
                               (0: backward Euler, first order in time).  2 = Crank-Nicolson (second order).
                               Sections 3 (fixed-step runs), 4, 5 and 6.
NIMG_REV_DT                 (unset)  Sections 4, 5, 6: integration step of the fixed-step run in ms.  Unset =
                               0.025 ms as copied.  The stored traces, spike trains, the extracellular
                               potential and the analysis keep the output interval of 0.025 ms
                               (SIMULATION_PARAMS['dt']): recordings use Vector.record(ref, 0.025) and the
                               online potential is sampled every round(0.025 / NIMG_REV_DT) steps.  Section_3
                               takes its step from --dt of the launchers (or runs CVode).
                               Integration-step study (Section 3, Option R, pyramidal presynaptic cell, last-node
                               peak, release threshold -34 mV): CVode (atol 1e-3 ... 1e-7) 4 wraps +4.1 mV,
                               16 wraps +42.9 mV; backward Euler dt 0.025 -> 4 wraps fails, 16 wraps +31.7 mV;
                               Crank-Nicolson dt 0.00625 -> +3.0 / +43.0 mV.
NIMG_REV_PAIR_CVODE_ATOL    (unset)  Section_3, variable-step runs only: absolute tolerance of CVode
                               (NEURON default 1e-3).  Unset = NEURON default.  For convergence tests.
NIMG_REV_PAIR_CVODE_RTOL    (unset)  Section_3, variable-step runs only: relative tolerance of CVode
                               (NEURON default 0).  Unset = NEURON default.
NIMG_REV_PAIR_SLIM_OUTPUT   1  Section_4 (corrected import only): the membrane currents of the
                               postsynaptic cell are recorded, the extracellular potential at
                               the virtual electrodes is computed from them at the end of the
                               run (fig_data/spatial_lfp_heatmap_*_data.npz), and the current
                               matrices are not written to the result files.  0 = the currents
                               of both cells are written to continuous_dynamics.pkl,
                               time_series.npz, signals/*.npz|mat and repeat_result.pkl as in
                               the copied code (2,500 ms at 0.025 ms = 100,001 samples per
                               source: several GB per file).
Section_4 with NIMG_REV_FIXED_IMPORT=1, without a switch of their own:
  - the spatial heat map of a run is computed from the recorded currents (nA) of all segments
    of the postsynaptic cell.  The copied code never handed the currents to the plotting
    function, which then used dV/dt of the recorded postsynaptic potential as one current on
    the first line source; with the corrected import a mismatch between currents and line
    sources is an error (no heat map) instead of that fallback;
  - the 20 points on each virtual electrode contact, which MEAutility draws from NumPy's global
    generator, come from a fixed generator state (the same contact points in every run);
  - the leak reversal of the initial segment is -60 mV as in Section_3 (the copied Section_4
    leaves it at the hh default of -54.3 mV on a section that it then cuts off).
S4_DEBUG_LOG_PATH           (unset)  Section_4 appends debugging lines to Section_4/debug.log inside
                               the code tree; this variable puts the file elsewhere (the
                               launchers in run put it with the results of the run).

Networks (Section_5, Section_6)
NIMG_REV_NET_CONN_PROB_SCALE  1.0  factor on the connection probability of every neuron pair
                               (p = base * exp(-d / 200 um) * factor).  1.0 = as copied.  Used
                               for network-size pilots: with N cells in the same slab,
                               200 / N keeps the mean number of inputs per neuron of the
                               200-cell network.  One random number is drawn per pair whatever
                               the factor, so 1.0 reproduces the copied network exactly.
NIMG_REV_CONN_BASE_PROBS     (unset)  Section_5, Section_6: base connection probabilities "pp,pi,ip,ii" (P->P, P->I, I->P, I->I)
                               replacing the ones of the copied code (S5 0.6,0.6,0.8,0.6; S6 0.35,0.35,0.50,0.40) before the
                               distance factor and NIMG_REV_NET_CONN_PROB_SCALE. : Section_6 is run with 0.6,0.6,0.8,0.6.
NIMG_REV_PAIR_RA            100.0  Sections 3 and 4: axial resistivity (Ohm cm) of every section of the two-cell models, axon chain
                               included (the copied code hard-codes 100; Sections 5 and 6 use NEURON's default 35.4). : one
                               value in all sections, 35.4.  S4_RA_OVERRIDE (sensitivity sweep) keeps precedence in Section_4.
NIMG_REV_PAIR_GEOMETRY       initial  Sections 3 and 4 (chain mode): internode length of the presynaptic and postsynaptic axon chain.
                               'initial' = the rule of the Methods (Rushton L = k d, k = 80 pyramidal / 30
                               interneuron, times the total fibre diameter (axon + sheath) / d, capped at 80 sqrt(d) and 500 um)
                               evaluated at the fully myelinated state (16 wraps pyramidal, 8 wraps interneuron; sheath thickness
                               0.1165 / 0.0776 um, the means of the initial phase of Section 6), fixed for every wrap number: the
                               physical internode length is set by the development of the axon, not by the myelin it carries at a
                               given moment, so the wraps of a run (Section 3) or of a phase (Section 4) change the electrical
                               parameters of the internodes only (cm, g_pas), as in Sections 5 and 6 (pyramidal c10261: 43.1 um,
                               interneuron TF35: 14.6 um).  'legacy' = as copied: Section 3 matches the internode length to the wrap
                               number of the run (28 um at 2 wraps to 44 um at 16 wraps, pyramidal axon of c10261), Section 4 uses
                               the nominal 80 d (24 um) without the fibre-diameter factor.
NIMG_REV_PAIR_IPSP_EREV      ecs  Sections 3 and 4: rule of the IPSP reversal-potential shift of the ECS coupling (inhibitory synapses).
                               'ecs' = as copied in Sections 3 and 4: shift = 10 mV x d_norm, d_norm from the ECS dilution of the layer of the
                               synapse (the same rule as for the EPSP).  'layer' = as in Sections 5 and 6 (MECH1_IPSP_EREV_LAYER_BASED = True):
                               shift = 10 mV x (N_norm - N) / N_norm, linear in the wrap number, independent of the ECS data.  The two differ by
                               at most 0.7 mV (the comment in Section 3: 7.6 / 4.3 / 2.0 / 0.4 mV against 7.5 / 5.0 / 2.5 / 0.0 mV at 2 / 4 / 6 / 8 wraps).
NIMG_REV_PAIR_VREST_SPATIAL  1  Sections 3 and 4: 1 = as copied: the resting potential (el_hh) of each soma and dendrite section is computed with the
                               ECS volume of the layer that section lies in.  0 = as in Sections 5 and 6: one value per cell, from the layer of
                               the soma, written to the soma and all dendrite sections.
NIMG_REV_S6_CENSUS           csds  Section_6 program: cell census of the network.  'csds' = chronic inflammatory (production of
                               Section 6; 50/28/14/8 % neurons/astrocytes/oligodendrocytes/microglia).  'normal' = the normal census of
                               Section 5 (55/24/16/5 %). : the static networks of Section 5 are run with the Section 6 program
                               (one implementation of the network, the axons, the ECS mapping and the drive), so that the only
                               difference between Sections 5 and 6 is that the myelin parameters are held (NIMG_REV_MYELIN_HOLD).
NIMG_REV_MYELIN_HOLD         (unset)  Section_6 program: hold the myelin parameters at one fixed value for the whole run instead of
                               letting them follow the five phases.  'initial' (= the high-myelination groups of Section 5),
                               'minimum' (= the low-myelination groups), 'final', or 'level:P,I' = wraps of the pyramidal and the
                               interneuron axons (the dose-response of Section 5, e.g. level:4,2).  The wrap numbers are drawn exactly as in
                               the phase of that name (same ranges, same jitter, same random streams); the geometry of the axon (internode
                               length) always comes from the initial-phase draw, as in the dynamic run.  Unset = the dynamic run.
NIMG_REV_VIZ                 1  Section_6 program: 0 skips the per-cell membrane-potential plots and their .mat files (8-12 GB per
                               500-cell run); everything else (spikes, LFP, manifest, wrap log) is written as before.
NIMG_REV_MECH1_<NAME>        (unset)  Section_5, Section_6: sensitivity of the ECS-to-synapse mapping.
                               Replaces the MECH1 constant MECH1_<NAME> of the network code, NAME in
                               LEAK_DEPOLARIZATION_MAX_MV (4.0), K_HYPERPOLARIZATION_MAX_MV (3.0),
                               EPSP_EREV_SHIFT_MAX_MV (6.0), IPSP_EREV_SHIFT_MAX_MV (10.0),
                               PRESYNAPTIC_WEIGHT_SCALE_MIN_E (0.28), PRESYNAPTIC_WEIGHT_SCALE_MIN_I (0.70),
                               PRESYNAPTIC_WEIGHT_LAYER_EXPONENT (1.4), IPSP_EREV_LAYER_BASED (1); the published
                               value in brackets.  IPSP_EREV_LAYER_BASED (added): 1 = the IPSP reversal shift is
                               10 mV x (N_norm - N)/N_norm, linear in the wraps, as published for Sections 5 and 6;
                               0 = the shift is 10 mV x d_norm from the ECS dilution, as in Sections 3 and 4 (there
                               the default is NIMG_REV_PAIR_IPSP_EREV=ecs).
                               ECS_ABSOLUTE_MAX_DILUTION (0.5; added): the dilution d = 1 - 1/V that counts as
                               fully diluted (d_norm = clip(d / this, 0, 1)); 1.0 halves and 0.25 doubles every
                               ECS-driven shift (EPSP reversal, K+ dilution of the resting potential, ECS rule of the IPSP),
                               the sensitivity of the model to a calibration of the pore fraction.
                               From the overrides also work in Sections 3 and 4 (same names).
                               'No ECS effect on synapses and resting potential': MIN_E = MIN_I = 1 and the
                               four MAX_MV values 0.  Unset = published values (nothing changes).
NIMG_REV_QD_IOTA_EXPONENT    1.0  All sections: exponent p of the wrap-to-electrical mapping, iota_eff(N) = iota(N)**p, iota the Quandt-Davis index
                               (linear in N between 0.125 / 0.0625 at 2 wraps and 1 at 16 / 8 wraps).  The internode capacitance and leak are
                               divided by (iota_eff N + 1).  p = 1 as published; p = 0 the classical N + 1 rule.  Only the wrap -> electrical mapping changes, not the index <-> wrap table of the phases.
NIMG_REV_PAIR_AXON_SCALE     1.0  Section 3: factor on the calibre of the axon chain (internode length follows by the rule of the Methods); the
                               axon-calibre axis of the one-at-a-time sweep (Section 4 has S4_AXON_GEOM_SCALE_OVERRIDE for the same axis).  1.0 = as published.
NIMG_REV_PAIR_RELEASE_THRESHOLD_MV  (unset)  Sections 3 and 4: "pyr,int" release thresholds of the presynaptic terminals in mV
                               (as copied -34,-28); sensitivity of the transmission classification (Methods of the submitted version).
NIMG_REV_NET_RELEASE_THRESHOLD_MV  (unset)  Sections 5 and 6: release threshold in mV of the network synapses at the last
                               axonal node, also the threshold of the distal-axon output spikes of pyramidal cells (as copied -20).
NIMG_REV_PYR_CHANNELS        hh  Section_6 program: 'ca1' = the pyramidal cells get the CA1 channels of Migliore et al. 1999
                               (na3/nax/kdr/kap/kad, densities of the paper) instead of hh in soma, dendrites, initial segment and nodes
                               (revcore/ca1_channels.py); 'hh' = as copied.  With hh at 37 C every strong synaptic event gives 2-4 action
                               potentials 0.6 ms apart.  Interneurons and glia are not changed.
NIMG_REV_CA1_NODE_NA_FACTOR  1.0  with NIMG_REV_PYR_CHANNELS=ca1: nax of a node = the node's hh gNa (myelin-dependent) x this factor.
NIMG_REV_CA1_NODE_K_FACTOR   1.0  with NIMG_REV_PYR_CHANNELS=ca1: kdr of a node = the node's hh gK x this factor.
NIMG_REV_HH_CELSIUS          (unset)  Sections 3, 4 and the Section_6 program: celsius of the run.  It only enters the rate factor of the hh-family
                               channels, phi = 3^((celsius - 6.3)/10) (squid-axon kinetics of 1952 defined at 6.3 C): 37 (published)
                               gives somatic action potentials of 0.06 ms half-width and doublets 0.6 ms apart; 15 gives 0.63 ms and one
                               action potential per synaptic event (run/test_s6_ap_width.py).  Unset = the program's 37.
NIMG_REV_SCHAFFER_TO_INT     0  Sections 5 and 6: 1 = every interneuron also gets a CA3 (Schaffer) fibre, with the drive of a
                               pyramidal cell (same rate, number of synapses, weight, kinetics and ECS modulation; sites in SR first, as
                               for the pyramidal cells): the feed-forward inhibition of CA1.  As copied (0) the interneurons are driven
                               only by the local pyramidal axons, so they fall silent when those fail.  The pyramidal fibres keep their
                               random streams and synapse sites (the interneuron fibres are added after them).
NIMG_REV_SCHAFFER_INT_WEIGHT_SCALE  1.0  with NIMG_REV_SCHAFFER_TO_INT=1: factor on the weight of the interneuron Schaffer synapses
                               only (the calibration falls back to it if the pyramidal-cell drive alone makes the interneurons fire
                               above the target rate).
NIMG_REV_FIXED_REVERSAL     0  Section 6 program: 1 = the reversal potentials ena and ek of the network cells keep the values of
                               CELL_PARAMETERS instead of the +-5 % cell-to-cell draw (they are set by the ion concentrations of the
                               shared extracellular fluid).  The random numbers are still drawn, so every other parameter of every cell
                               is unchanged.  With hh kinetics at 15 C a pyramidal cell fires on its own from ek of about -68 mV, which
                               the draw (sd 3.9 mV around -77) reaches for about 2 % of the cells.
NIMG_REV_ECS_DATA_DIR     ''  Sections 3-6: directory holding Simulation_<r>_<layer>_New/ecs_volume_data.json, the ECS volume factors
                               of the Section 1 geometries (absolute, or relative to the code root, e.g. data/extracellular_fraction/gap_20nm for the
                               geometries filled with small processes, Section_1/pack_fine_processes.py).  Unset = Section_1,
                               the published geometries.  Only the data are read from there; the s1 package is still imported from
                               Section_1.
"""
from __future__ import annotations

import os


_TRUE_WORDS = ("1", "true", "yes", "on")
_FALSE_WORDS = ("0", "false", "no", "off", "")


def _flag(name: str, default: str) -> bool:
    """Boolean switch.  Any word outside the two lists raises."""
    v = os.environ.get(name, default).strip().lower()
    if v in _TRUE_WORDS:
        return True
    if v in _FALSE_WORDS:
        return False
    raise ValueError(f"{name}={os.environ.get(name)!r}: expected one of 0/1/true/false/yes/no/on/off")


def _num(name: str, default: float) -> float:
    """Numeric switch; unset or empty = default, an unparsable value raises (it used to fall back silently)."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return float(default)
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not a number") from None


def fixed_import() -> bool:
    return _flag("NIMG_REV_FIXED_IMPORT", "1")


def fixed_axon() -> bool:
    return fixed_import() and _flag("NIMG_REV_FIXED_AXON", "1")


def online_lfp() -> bool:
    return _flag("NIMG_REV_ONLINE_LFP", "1")


def lfp_synth_noise() -> bool:
    return _flag("NIMG_REV_LFP_SYNTH_NOISE", "0")


def apply_vrest() -> bool:
    return _flag("NIMG_REV_APPLY_VREST", "1")


def syn_layer_from_z() -> bool:
    return _flag("NIMG_REV_SYN_LAYER_FROM_Z", "1")


def ais_length_um() -> float:
    return _num("NIMG_REV_AIS_LENGTH_UM", 30.0)


def d_lambda() -> float:
    return _num("NIMG_REV_D_LAMBDA", 0.1)


def d_lambda_freq() -> float:
    return _num("NIMG_REV_D_LAMBDA_FREQ", 100.0)


def random_azimuth() -> bool:
    return _flag("NIMG_REV_RANDOM_AZIMUTH", "1")


def lfp_include_glia() -> bool:
    return _flag("NIMG_REV_LFP_INCLUDE_GLIA", "1")


def no_soma_clamp() -> bool:
    return _flag("NIMG_REV_NO_SOMA_CLAMP", "1")


def chain_length_um():
    """None = whole reconstructed main axon; otherwise the chain length in micrometres."""
    v = os.environ.get("NIMG_REV_CHAIN_LENGTH_UM", "full").strip().lower()
    if v in ("", "full", "all", "none"):
        return None
    try:
        f = float(v)
    except ValueError:
        raise ValueError(f"NIMG_REV_CHAIN_LENGTH_UM={v!r}: expected 'full' or a length in micrometres") from None
    if not f > 0:
        raise ValueError(f"NIMG_REV_CHAIN_LENGTH_UM={v!r}: the chain length must be positive")
    return f


def chain_fit() -> str:
    v = os.environ.get("NIMG_REV_CHAIN_FIT", "adjust").strip().lower()
    if v == "":
        return "adjust"
    if v not in ("adjust", "truncate"):
        raise ValueError(f"NIMG_REV_CHAIN_FIT={v!r}: expected 'adjust' or 'truncate'")
    return v


def timestep_resume() -> bool:
    return _flag("NIMG_REV_TIMESTEP_RESUME", "0")


def slim_results() -> bool:
    return _flag("NIMG_REV_SLIM_RESULTS", "1")


def checkpoint_interval_ms():
    """None = rule of the code as copied; otherwise the checkpoint interval in ms."""
    v = os.environ.get("NIMG_REV_CHECKPOINT_INTERVAL_MS", "").strip()
    if not v:
        return None
    try:
        f = float(v)
    except ValueError:
        raise ValueError(f"NIMG_REV_CHECKPOINT_INTERVAL_MS={v!r} is not a number") from None
    return f if f > 0 else None


def pair_align() -> bool:
    return _flag("NIMG_REV_PAIR_ALIGN", "1")


def pair_soma_z() -> float:
    return _num("NIMG_REV_PAIR_SOMA_Z", -87.5)


def pair_myelin_from_morph() -> bool:
    return _flag("NIMG_REV_PAIR_MYELIN_FROM_MORPH", "1")


def pair_seeded_variation() -> bool:
    return _flag("NIMG_REV_PAIR_SEEDED_VARIATION", "1")


def pair_output_at_last_node() -> bool:
    return _flag("NIMG_REV_PAIR_OUTPUT_AT_LAST_NODE", "1")


def _opt_num(name: str):
    """Optional numeric switch: None when unset or empty; an unparsable value raises (it used to give None)."""
    v = os.environ.get(name, "").strip()
    if not v:
        return None
    try:
        return float(v)
    except ValueError:
        raise ValueError(f"{name}={v!r} is not a number") from None


def secondorder():
    """NEURON's h.secondorder for fixed-step runs: None = NEURON default (0); 0, 1 or 2 are the integrator variants."""
    v = _opt_num("NIMG_REV_SECONDORDER")
    if v is None:
        return None
    if v not in (0.0, 1.0, 2.0):
        raise ValueError(f"NIMG_REV_SECONDORDER={v!r}: expected 0, 1 or 2")
    return int(v)


def integration_dt(default: float) -> float:
    """Integration step (ms) of a fixed-step run: NIMG_REV_DT, else ``default`` (0.025 ms as copied).

    The output interval ``default`` must be a whole number of integration steps: the stored traces and the online potential
    are sampled every round(default / dt) steps, and a step that does not divide the interval would mislabel the time axis
    (dt = 0.01 ms with a 0.025 ms interval gave every = 2, stamped 0.025 ms: a 20 % error)."""
    v = _opt_num("NIMG_REV_DT")
    if v is None:
        return float(default)
    if not v > 0:
        raise ValueError(f"NIMG_REV_DT={v!r}: the step must be positive")
    ratio = float(default) / float(v)
    if abs(ratio - round(ratio)) > 1e-6 * max(1.0, abs(ratio)):
        raise ValueError(f"NIMG_REV_DT={v!r} ms does not divide the output interval {float(default)} ms (ratio {ratio:.6f})")
    return float(v)


def output_record_dt(out_dt: float):
    """Interval for Vector.record when the integration step differs from the output interval, else None."""
    d = integration_dt(out_dt)
    return None if abs(d - float(out_dt)) <= 1e-12 else float(out_dt)


def pair_cvode_atol():
    return _opt_num("NIMG_REV_PAIR_CVODE_ATOL")


def pair_cvode_rtol():
    return _opt_num("NIMG_REV_PAIR_CVODE_RTOL")


def pair_syn_site() -> str:
    v = os.environ.get("NIMG_REV_PAIR_SYN_SITE", "basal").strip().lower()
    if v == "":
        return "basal"
    if v in ("rule", "first_dendrite", "basal"):
        return v
    raise ValueError(f"NIMG_REV_PAIR_SYN_SITE={v!r}: expected 'basal', 'rule' or 'first_dendrite'")


# Factor on the peak conductance of the single synapse (connection weights of the Methods:
# 0.02 / 0.002 / 0.2 / 0.2 uS for P-P / P-I / I-P / I-I) for the 'basal' site.  Set by
# run/calibrate_pair_weights.py (server run s3cal_b2c438b, 2026-) so that the somatic PSP at
# maximal myelination equals the amplitude of the original Fig. 3:
#   P-P 0.6877 -> 4.678 mV (target 4.69)    P-I 6.0791 -> 4.009 mV (target 4.02)
#   I-P 0.6560 -> 4.893 mV (target 4.89)
#   I-I 1.0 (the weight of the Methods, 0.2 uS) -> 4.18 mV.  The target of 6.68 mV cannot be reached: the
#   original value is the local potential of a dendritic fragment of TF35 that the old importer left
#   unconnected to the soma; on the connected cell the somatic IPSP saturates near 6.4 mV (reversal
#   potential -80 mV, driving force about 12 mV) even at 45 times the weight (9 uS).
CALIBRATED_BASAL_WEIGHT_SCALE = {"P-P": 0.6877, "P-I": 6.0791, "I-P": 0.6560, "I-I": 1.0}


def _conn_key(pre_type: str, post_type: str) -> str:
    short = {"pyramidal": "P", "interneuron": "I"}
    return f"{short.get(str(pre_type), '?')}-{short.get(str(post_type), '?')}"


def pair_syn_weight_scale(pre_type: str, post_type: str) -> float:
    """Factor on the base peak conductance of one connection type (see NIMG_REV_PAIR_SYN_WEIGHT_SCALE)."""
    key = _conn_key(pre_type, post_type)
    scale = float(CALIBRATED_BASAL_WEIGHT_SCALE.get(key, 1.0)) if pair_syn_site() == "basal" else 1.0
    for item in os.environ.get("NIMG_REV_PAIR_SYN_WEIGHT_SCALE", "").split(","):
        if ":" in item:
            k, v = item.split(":", 1)
            if k.strip().upper() == key:
                try:
                    scale = float(v)
                except Exception:
                    pass
    return scale


def pair_ra() -> float:
    """Axial resistivity (Ohm cm) of every section of the two-cell models (Sections 3 and 4): 100 = as copied;
    35.4 = NEURON's default, the value Sections 5 and 6 run with."""
    v = _num("NIMG_REV_PAIR_RA", 100.0)
    if not v > 0:
        raise ValueError(f"NIMG_REV_PAIR_RA={v!r}: the axial resistivity must be positive")
    return v


def pair_psp_at_soma() -> bool:
    return _flag("NIMG_REV_PAIR_PSP_AT_SOMA", "1")


def pair_fixed_step() -> bool:
    return _flag("NIMG_REV_PAIR_FIXED_STEP", "0")


def pair_slim_output() -> bool:
    return _flag("NIMG_REV_PAIR_SLIM_OUTPUT", "1")


def net_conn_prob_scale() -> float:
    v = _num("NIMG_REV_NET_CONN_PROB_SCALE", 1.0)
    return v if v > 0 else 1.0


def conn_base_probs():
    """None = the base connection probabilities of the network code as copied (Section_5: 0.6, 0.6, 0.8, 0.6; Section_6:
    0.35, 0.35, 0.50, 0.40).  NIMG_REV_CONN_BASE_PROBS="pp,pi,ip,ii" replaces them (P->P, P->I, I->P, I->I);: Section_6
    is run with the Section_5 values."""
    v = os.environ.get("NIMG_REV_CONN_BASE_PROBS", "").strip()
    if not v:
        return None
    try:
        p = tuple(float(x) for x in v.split(","))
    except ValueError:
        raise ValueError(f"NIMG_REV_CONN_BASE_PROBS={v!r}: expected four comma-separated numbers (P-P,P-I,I-P,I-I)") from None
    if len(p) != 4 or any(not (0.0 <= x <= 1.0) for x in p):
        raise ValueError(f"NIMG_REV_CONN_BASE_PROBS={v!r}: expected four probabilities between 0 and 1 (P-P,P-I,I-P,I-I)")
    return p


def s6_census() -> str:
    """'csds' (default) or 'normal': the cell census of the Section_6 program (see NIMG_REV_S6_CENSUS)."""
    v = os.environ.get("NIMG_REV_S6_CENSUS", "csds").strip().lower()
    if v == "":
        return "csds"
    if v not in ("csds", "normal"):
        raise ValueError(f"NIMG_REV_S6_CENSUS={v!r}: expected 'csds' or 'normal'")
    return v


def myelin_hold():
    """None (the myelin parameters follow the five phases) or a tuple: ('phase', 'initial'|'minimum'|'final') or
    ('level', wraps_pyramidal, wraps_interneuron) (see NIMG_REV_MYELIN_HOLD)."""
    v = os.environ.get("NIMG_REV_MYELIN_HOLD", "").strip().lower()
    if v == "":
        return None
    if v in ("initial", "minimum", "final"):
        return ("phase", v)
    if v.startswith("level:"):
        try:
            p, i = (int(x) for x in v[len("level:"):].split(","))
        except ValueError:
            raise ValueError(f"NIMG_REV_MYELIN_HOLD={v!r}: expected level:P,I with two integers") from None
        if not (2 <= p <= 16 and 2 <= i <= 8):
            raise ValueError(f"NIMG_REV_MYELIN_HOLD={v!r}: wraps must be 2..16 (pyramidal) and 2..8 (interneuron)")
        return ("level", p, i)
    raise ValueError(f"NIMG_REV_MYELIN_HOLD={v!r}: expected 'initial', 'minimum', 'final' or 'level:P,I'")


def s4_skip_myelin_in_psp_window() -> bool:
    """Section_4: skip periodic myelin-parameter updates inside single/paired PSP analysis windows
    (NIMG_REV_S4_SKIP_MYELIN_IN_PSP_WINDOW; default 0 = update every 10 ms as published).  1 = hold the
    last pre-window myelin state through each [stim, stim+150] ms window so int(layers) steps cannot
    land inside the metrics window; the next update after the window snaps to the scheduled time."""
    return _flag("NIMG_REV_S4_SKIP_MYELIN_IN_PSP_WINDOW", "0")


def viz() -> bool:
    return _flag("NIMG_REV_VIZ", "1")


def hh_celsius(default: float) -> float:
    """celsius of the hh rate factor (NIMG_REV_HH_CELSIUS); default = the program's own value."""
    return _num("NIMG_REV_HH_CELSIUS", default)


def schaffer_to_interneurons() -> bool:
    """Feed-forward CA3 drive of the interneurons (NIMG_REV_SCHAFFER_TO_INT)."""
    return _flag("NIMG_REV_SCHAFFER_TO_INT", "0")


def schaffer_int_weight_scale() -> float:
    """Factor on the weight of the interneuron Schaffer synapses (NIMG_REV_SCHAFFER_INT_WEIGHT_SCALE)."""
    return _num("NIMG_REV_SCHAFFER_INT_WEIGHT_SCALE", 1.0)


def fixed_reversal() -> bool:
    """Reversal potentials ena, ek without the cell-to-cell variation (NIMG_REV_FIXED_REVERSAL)."""
    return _flag("NIMG_REV_FIXED_REVERSAL", "0")


def ecs_data_dir(default: str = "") -> str:
    """Directory of the Section 1 ECS volume data (NIMG_REV_ECS_DATA_DIR); a relative value is taken from the code root, the
    parent of `default` (the Section_1 directory)."""
    v = os.environ.get("NIMG_REV_ECS_DATA_DIR", "").strip()
    if not v:
        return default
    if not os.path.isabs(v) and default:
        v = os.path.join(os.path.dirname(os.path.normpath(default)), v)
    if not os.path.isdir(v):
        raise ValueError(f"NIMG_REV_ECS_DATA_DIR={os.environ.get('NIMG_REV_ECS_DATA_DIR')!r}: no such directory ({v})")
    return v


def pair_geometry() -> str:
    """'initial' (default) or 'legacy': the rule for the internode length of the chains of Sections 3 and 4
    (see NIMG_REV_PAIR_GEOMETRY)."""
    v = os.environ.get("NIMG_REV_PAIR_GEOMETRY", "initial").strip().lower()
    if v == "":
        return "initial"
    if v not in ("initial", "legacy"):
        raise ValueError(f"NIMG_REV_PAIR_GEOMETRY={v!r}: expected 'initial' or 'legacy'")
    return v


def pair_ipsp_erev() -> str:
    """'ecs' (default, as copied in Sections 3 and 4) or 'layer' (as in Sections 5 and 6): the rule of the IPSP reversal shift
    (see NIMG_REV_PAIR_IPSP_EREV)."""
    v = os.environ.get("NIMG_REV_PAIR_IPSP_EREV", "ecs").strip().lower()
    if v == "":
        return "ecs"
    if v not in ("ecs", "layer"):
        raise ValueError(f"NIMG_REV_PAIR_IPSP_EREV={v!r}: expected 'ecs' or 'layer'")
    return v


def pair_vrest_spatial() -> bool:
    """True (default, as copied in Sections 3 and 4): resting potential per dendrite section by the layer of the section;
    False (as in Sections 5 and 6): one value per cell by the layer of the soma (see NIMG_REV_PAIR_VREST_SPATIAL)."""
    return _flag("NIMG_REV_PAIR_VREST_SPATIAL", "1")


# Sheath thickness (um) of the fully myelinated state used for the reference geometry: the means of the thickness drawn in the
# initial phase of Section 6 (0.1 iota^1.5 * 1.2 pyramidal / * 0.8 interneuron with iota about 0.97 / 0.94); run/test_myelin_hold.py
# and the audit (code_audit/unify_audit_A.md, section 4.2) give 0.1165 +- 0.0062 and 0.0776 +- 0.0042.
PAIR_REF_THICKNESS_UM = {"pyramidal": 0.1165, "interneuron": 0.0776}


def pair_reference_internode_um(cell_type: str, axon_diameter_um: float) -> float:
    """Internode length (um) of an axon of calibre d at the fully myelinated state: the rule of Section 5 and 6
    (_s3_scaled_internode_length with the optimal cap of N >= 8 wraps), without the random draws of the networks."""
    import math
    d = max(float(axon_diameter_um), 0.1)
    k = 30.0 if str(cell_type) == "interneuron" else 80.0
    th = PAIR_REF_THICKNESS_UM["interneuron" if str(cell_type) == "interneuron" else "pyramidal"]
    length = k * d * (d + 2.0 * th) / d
    length = min(length, 80.0 * math.sqrt(d) * 1.0)
    return float(min(length, 500.0))


def qd_iota_exponent() -> float:
    """Exponent p of the electrical mapping iota_eff(N) = iota(N)**p of the Quandt-Davis internode (all four sections); 1.0 = as published
    (iota linear in the wraps).  p = 0 gives the classical 1 / (N + 1) rule, p > 1 a mapping that insulates less at few wraps.
    The Q-D capacitance and leak of the internodes are divided by (iota_eff N + 1).  See NIMG_REV_QD_IOTA_EXPONENT."""
    v = os.environ.get("NIMG_REV_QD_IOTA_EXPONENT", "").strip()
    if v == "":
        return 1.0
    try:
        p = float(v)
    except ValueError:
        raise ValueError(f"NIMG_REV_QD_IOTA_EXPONENT={v!r} is not a number") from None
    if not (0.0 <= p <= 4.0):
        raise ValueError(f"NIMG_REV_QD_IOTA_EXPONENT={v!r}: expected a number between 0 and 4")
    return p


def pair_axon_scale() -> float:
    """Factor on the calibre of the axon chain of the two-cell models of Section 3 (NIMG_REV_PAIR_AXON_SCALE, default 1.0 = as published).
    The internode length follows the calibre (rule of the Methods), as in the axon-geometry axis of the Section 4 sweep (S4_AXON_GEOM_SCALE_OVERRIDE)."""
    v = os.environ.get("NIMG_REV_PAIR_AXON_SCALE", "").strip()
    if v == "":
        return 1.0
    try:
        s = float(v)
    except ValueError:
        raise ValueError(f"NIMG_REV_PAIR_AXON_SCALE={v!r} is not a number") from None
    if not (0.3 <= s <= 3.0):
        raise ValueError(f"NIMG_REV_PAIR_AXON_SCALE={v!r}: expected a factor between 0.3 and 3")
    return s


def pair_release_threshold():
    """None (as copied: -34 mV pyramidal, -28 mV interneuron presynaptic terminals) or (pyramidal, interneuron) in mV
    from NIMG_REV_PAIR_RELEASE_THRESHOLD_MV="pyr,int" (Sections 3 and 4; sensitivity of the transmission classification)."""
    v = os.environ.get("NIMG_REV_PAIR_RELEASE_THRESHOLD_MV", "").strip()
    if v == "":
        return None
    parts = [x for x in v.replace(";", ",").split(",") if x.strip()]
    if len(parts) != 2:
        raise ValueError(f"NIMG_REV_PAIR_RELEASE_THRESHOLD_MV={v!r}: expected 'pyramidal,interneuron' in mV")
    try:
        a, b = float(parts[0]), float(parts[1])
    except ValueError:
        raise ValueError(f"NIMG_REV_PAIR_RELEASE_THRESHOLD_MV={v!r} is not two numbers") from None
    if not (-60.0 <= a <= 0.0 and -60.0 <= b <= 0.0):
        raise ValueError(f"NIMG_REV_PAIR_RELEASE_THRESHOLD_MV={v!r}: thresholds must lie between -60 and 0 mV")
    return (a, b)


def net_release_threshold():
    """None (as copied: -20 mV) or the release threshold in mV of the network synapses at the last axonal node from
    NIMG_REV_NET_RELEASE_THRESHOLD_MV (Sections 5 and 6); the distal-axon output spikes of pyramidal cells are counted at it too."""
    v = os.environ.get("NIMG_REV_NET_RELEASE_THRESHOLD_MV", "").strip()
    if v == "":
        return None
    try:
        x = float(v)
    except ValueError:
        raise ValueError(f"NIMG_REV_NET_RELEASE_THRESHOLD_MV={v!r} is not a number") from None
    if not -60.0 <= x <= 20.0:
        raise ValueError(f"NIMG_REV_NET_RELEASE_THRESHOLD_MV={v!r}: threshold must lie between -60 and 20 mV")
    return x


MECH1_OVERRIDE_NAMES = ("LEAK_DEPOLARIZATION_MAX_MV", "K_HYPERPOLARIZATION_MAX_MV", "EPSP_EREV_SHIFT_MAX_MV",
                        "IPSP_EREV_SHIFT_MAX_MV", "PRESYNAPTIC_WEIGHT_SCALE_MIN_E", "PRESYNAPTIC_WEIGHT_SCALE_MIN_I",
                        "PRESYNAPTIC_WEIGHT_LAYER_EXPONENT", "IPSP_EREV_LAYER_BASED", "ECS_ABSOLUTE_MAX_DILUTION")


def mech1_overrides() -> dict:
    """The MECH1 constants replaced through NIMG_REV_MECH1_<NAME> (empty = published values)."""
    out = {}
    for n in MECH1_OVERRIDE_NAMES:
        v = os.environ.get("NIMG_REV_MECH1_" + n, "").strip()
        if v:
            out[n] = float(v)
    return out


def snapshot() -> dict:
    """All switches with their effective values (written to the run manifest)."""
    return {
        "NIMG_REV_MECH1_OVERRIDES": mech1_overrides(),
        "NIMG_REV_S6_CENSUS": s6_census(),
        "NIMG_REV_MYELIN_HOLD": myelin_hold(),
        "NIMG_REV_S4_SKIP_MYELIN_IN_PSP_WINDOW": s4_skip_myelin_in_psp_window(),
        "NIMG_REV_VIZ": viz(),
        "NIMG_REV_PAIR_GEOMETRY": pair_geometry(),
        "NIMG_REV_QD_IOTA_EXPONENT": qd_iota_exponent(),
        "NIMG_REV_PAIR_RELEASE_THRESHOLD_MV": pair_release_threshold(),
        "NIMG_REV_NET_RELEASE_THRESHOLD_MV": net_release_threshold(),
        "NIMG_REV_PAIR_AXON_SCALE": pair_axon_scale(),
        "NIMG_REV_PAIR_IPSP_EREV": pair_ipsp_erev(),
        "NIMG_REV_PAIR_VREST_SPATIAL": pair_vrest_spatial(),
        "NIMG_REV_NET_CONN_PROB_SCALE": net_conn_prob_scale(),
        "NIMG_REV_CONN_BASE_PROBS": conn_base_probs(),
        "NIMG_REV_PAIR_RA": pair_ra(),
        "NIMG_REV_PAIR_SYN_WEIGHT_SCALE": {k: pair_syn_weight_scale(*v) for k, v in (
            ("P-P", ("pyramidal", "pyramidal")), ("P-I", ("pyramidal", "interneuron")),
            ("I-P", ("interneuron", "pyramidal")), ("I-I", ("interneuron", "interneuron")))},
        "NIMG_REV_PAIR_PSP_AT_SOMA": pair_psp_at_soma(),
        "NIMG_REV_PAIR_FIXED_STEP": pair_fixed_step(),
        "NIMG_REV_SECONDORDER": secondorder(),
        "NIMG_REV_DT": _opt_num("NIMG_REV_DT"),
        "NIMG_REV_PAIR_CVODE_ATOL": pair_cvode_atol(),
        "NIMG_REV_PAIR_CVODE_RTOL": pair_cvode_rtol(),
        "NIMG_REV_PAIR_SLIM_OUTPUT": pair_slim_output(),
        "NIMG_REV_PAIR_SYN_SITE": pair_syn_site(),
        "NIMG_REV_PAIR_ALIGN": pair_align(),
        "NIMG_REV_PAIR_SOMA_Z": pair_soma_z(),
        "NIMG_REV_PAIR_MYELIN_FROM_MORPH": pair_myelin_from_morph(),
        "NIMG_REV_PAIR_SEEDED_VARIATION": pair_seeded_variation(),
        "NIMG_REV_PAIR_OUTPUT_AT_LAST_NODE": pair_output_at_last_node(),
        "NIMG_REV_FIXED_IMPORT": fixed_import(),
        "NIMG_REV_FIXED_AXON": fixed_axon(),
        "NIMG_REV_ONLINE_LFP": online_lfp(),
        "NIMG_REV_LFP_SYNTH_NOISE": lfp_synth_noise(),
        "NIMG_REV_APPLY_VREST": apply_vrest(),
        "NIMG_REV_SYN_LAYER_FROM_Z": syn_layer_from_z(),
        "NIMG_REV_AIS_LENGTH_UM": ais_length_um(),
        "NIMG_REV_D_LAMBDA": d_lambda(),
        "NIMG_REV_D_LAMBDA_FREQ": d_lambda_freq(),
        "NIMG_REV_RANDOM_AZIMUTH": random_azimuth(),
        "NIMG_REV_LFP_INCLUDE_GLIA": lfp_include_glia(),
        "NIMG_REV_NO_SOMA_CLAMP": no_soma_clamp(),
        "NIMG_REV_CHAIN_LENGTH_UM": ("full" if chain_length_um() is None else chain_length_um()),
        "NIMG_REV_CHAIN_FIT": chain_fit(),
        "NIMG_REV_TIMESTEP_RESUME": timestep_resume(),
        "NIMG_REV_SLIM_RESULTS": slim_results(),
        "NIMG_REV_CHECKPOINT_INTERVAL_MS": checkpoint_interval_ms(),
        "NIMG_REV_HH_CELSIUS": _opt_num("NIMG_REV_HH_CELSIUS"),
        "NIMG_REV_SCHAFFER_TO_INT": schaffer_to_interneurons(),
        "NIMG_REV_SCHAFFER_INT_WEIGHT_SCALE": schaffer_int_weight_scale(),
        "NIMG_REV_FIXED_REVERSAL": fixed_reversal(),
        "NIMG_REV_ECS_DATA_DIR": os.environ.get("NIMG_REV_ECS_DATA_DIR", "").strip(),
        **_ca1_snapshot(),
    }


def _ca1_snapshot() -> dict:
    from . import ca1_channels
    return ca1_channels.snapshot()
