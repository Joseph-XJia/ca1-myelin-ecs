# -*- coding: utf-8 -*-
"""Test harness for the Section_6 program (also the program of the static networks of Section 5): load its monolith and build one
neuron through its own code path.

build_cell repeats, statement for statement, the per-cell block of create_neural_network in Section_6/s6/l2_pipeline/monolith_body.py
(create_neuron_from_swc -> hh in every section, axon sections x _non_soma_na_scale_for -> layer for the ECS lookup -> add_myelin ->
dynamic resting potential), without the parameter variation (the base parameters of CELL_PARAMETERS).  STATIC_ENV is the environment of
the static 2 x 2 runs (run_manifest.json of s5u2_pilot_n500/normal_high_r1); NIMG_REV_MYELIN_HOLD selects the myelin phase.
"""
from __future__ import annotations

import os
import sys
import json
from pathlib import Path

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from revcore import protocol

PYR_FILES = list(protocol.PYRAMIDAL)
_network = json.loads((Path(REPO)/"configs/network.json").read_text(encoding="utf-8"))

STATIC_ENV = {
    **_network["common"], **_network["arms"]["G1_high"]["env"],
    "SECTION6_TOTAL_TIME_OVERRIDE": "500", "SECTION6_NUM_NEURONS_OVERRIDE": "4", "S6_SKIP_METRICS": "1",
    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "MPLBACKEND": "Agg",
}


def morph_path(name: str, cell_type: str = "pyramidal") -> str:
    folder = "pyramidal_neuron" if cell_type == "pyramidal" else cell_type
    return os.path.join("Section_6", "neuron_morphologies", folder, name)


def load_s6(env=None):
    """Import the Section_6 monolith (cwd = repo root: morphology paths are relative, the NEURON mechanisms are loaded from there)."""
    os.chdir(REPO)
    for k, v in {**STATIC_ENV, **(env or {})}.items():
        os.environ[k] = str(v)
    s6dir = os.path.join(REPO, "Section_6")
    for p in (s6dir, REPO):
        if p not in sys.path:
            sys.path.insert(0, p)
    from s6.l2_pipeline import monolith_body as mb
    mb._ECS_REPEAT_INDEX = 0
    return mb


def build_cell(mb, morph_file, cell_type="pyramidal", index=0, pos=(0.0, 0.0, -87.5), state="normal", hold="initial",
               node_gnabar_base=None):
    """One neuron as in create_neural_network.  hold: NIMG_REV_MYELIN_HOLD of the myelin manager; node_gnabar_base: pyramidal nodal gNa
    before the axonal factor (the run value is set by NIMG_REV_PYR_NODE_GNABAR_BASE at import; None keeps it)."""
    os.environ["NIMG_REV_MYELIN_HOLD"] = hold
    mb.SIMULATION_STATE = state
    if node_gnabar_base is not None:
        mb.AXON_NODE_PARAMETERS["pyramidal"]["gnabar"] = float(node_gnabar_base)
    myelin_manager = mb.MyelinDynamics(state)
    protocol.verify_swc(morph_file, cell_type)
    swc_data = mb.read_swc_file(morph_file)
    soma, all_sections = mb.create_neuron_from_swc(swc_data, f"cell_{index}", pos=list(pos), cell_type=cell_type)
    params = dict(mb.CELL_PARAMETERS[state][cell_type])
    for sec in all_sections:
        sec.insert("hh")
        if sec == soma:
            sec.gnabar_hh = params["gnabar"]
        elif "axon" in sec.name().lower():
            sec.gnabar_hh = params["gnabar"] * mb._non_soma_na_scale_for(cell_type)
        else:
            sec.gnabar_hh = params["gnabar"]
        sec.gkbar_hh = params["gkbar"]
        sec.gl_hh = params["gl"]
        sec.el_hh = params["el"]
        for seg in sec:
            seg.ena = params["ena"]
            seg.ek = params["ek"]
    mb.SECTION_ECS_LAYER_OVERRIDE[id(soma)] = mb.determine_ca1_layer(float(pos[2]))
    axon = mb.add_myelin(soma, cell_type, myelin_manager, is_tracked=False, morphology_sections=all_sections)
    layers = axon.num_layers
    v_rest = mb.calculate_dynamic_resting_potential(myelin_layers=layers, base_v_rest=params.get("el", -60.0), cell_type=cell_type,
                                                    cell=soma)
    mb.apply_resting_potential_to_cell(soma, v_rest, cell_type)
    mb.SECTION6_CELL_SECTIONS[id(soma)] = list(all_sections)
    secs = list(getattr(axon, "all_axon_sections", None) or []) if axon is not None else []
    nodes = [s for s in secs if "_node_" in s.name()]
    ais = next((s for s in all_sections + secs if "ais" in s.name().lower()), None)
    return dict(soma=soma, sections=all_sections, axon=axon, axon_sections=secs, nodes=nodes, ais=ais, params=params, v_rest=v_rest,
                myelin_layers=layers, ball_stick=id(soma) in getattr(mb, "_BALL_STICK_SOMA_IDS", set()))


def detect_aps(t, v, thr=protocol.SOMA_MV, rearm=None):
    """Every action potential: upward crossings of thr, counted again only after v fell below rearm (no refractory period, no merging)."""
    import numpy as np
    if rearm is None:
        rearm = thr - protocol.HYSTERESIS_MV
    v = np.asarray(v, float)
    above = v > thr
    up = np.where(above[1:] & ~above[:-1])[0] + 1
    out, last = [], None
    for i in up:
        if last is not None and not np.any(v[last:i] < rearm):
            continue
        out.append(i)
        last = i
    return np.asarray(t, float)[out] if out else np.array([])
