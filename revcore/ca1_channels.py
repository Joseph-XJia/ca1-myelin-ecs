# -*- coding: utf-8 -*-
"""Pyramidal cells with the CA1 channels of Migliore, Hoffman, Magee & Johnston (1999, J Comput Neurosci 7:5-15; ModelDB 2796;
mod/na3.mod, nax.mod, kdrca1.mod, kaprox.mod, kadist.mod) instead of hh (switch NIMG_REV_PYR_CHANNELS=ca1, Section_6 program).

: with hh at 37 C every strong synaptic event makes the pyramidal cells fire 2-4 action potentials 0.6 ms apart (the kinetics of
the squid-axon model scaled by Q10 = 3 from 6.3 C); the channels fitted to CA1 pyramidal cells fire one action potential per event
(run/test_s6_ca1_channels.py).

convert_cell is applied to a pyramidal cell after it has been built with hh (create_neural_network): every hh section of the cell
gets the channels of its region with the densities of fig_1a.hoc of the paper, times the cell's own variation of gNa and gK:

  soma               na3 0.032 S/cm2 (ar2 0.8), kdr 0.01, kap 0.048
  initial segment    the reconstructed axon kept as initial segment: nax 2 x 0.032, kdr 0.01, kap 0.2 x 0.048
  basal dendrites    na3 0.032 (ar2 1), kdr 0.01, kap 0.048
  apical dendrites   diameter > 0.5 um and within 500 um of the soma: na3 0.032 (ar2 0.5), kdr 0.01, kap 0.048 (1 + d/100 um) up to
                     100 um, kad 0.048 (1 + d/100 um) beyond (d capped at 500 um); thinner or farther apical sections passive
  nodes              nax and kdr at the densities the node had with hh (myelin-dependent, as set by add_myelin and
                     update_myelin_parameters) times NIMG_REV_CA1_NODE_NA_FACTOR and NIMG_REV_CA1_NODE_K_FACTOR

ENa 55 mV and EK -90 mV (fig_1a.hoc).  The leak of hh (gl, el) becomes pas (g_pas, e_pas), so the passive membrane and the
myelin/ECS-dependent resting potential (el -> e_pas, apply_resting_potential_to_cell) are those of the hh cell.  Interneurons and
glia keep their mechanisms.
"""
from __future__ import annotations

import os

GNA, AXONM, GKDR, KMULT, KMULTP = 0.032, 2.0, 0.01, 0.048, 0.048
ENA, EK = 55.0, -90.0
_NA_MECHS = ("na3", "nax")
_K_MECHS = ("kdr", "kap", "kad")
_CONVERTED = set()  # names of the converted sections (unique in the network: they contain the cell name)


def _num(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return float(default)
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not a number") from None


def mode() -> str:
    v = os.environ.get("NIMG_REV_PYR_CHANNELS", "hh").strip().lower() or "hh"
    if v not in ("hh", "ca1"):
        raise ValueError(f"NIMG_REV_PYR_CHANNELS={v!r}: expected 'hh' or 'ca1'")
    return v


def active() -> bool:
    return mode() == "ca1"


def node_na_factor() -> float:
    return _num("NIMG_REV_CA1_NODE_NA_FACTOR", 1.0)


def node_k_factor() -> float:
    return _num("NIMG_REV_CA1_NODE_K_FACTOR", 1.0)


def is_converted(sec) -> bool:
    try:
        return sec.name() in _CONVERTED
    except Exception:
        return False


def _is_node(sec) -> bool:
    nm = sec.name().lower()
    return ("_node_" in nm) or nm.startswith("axon_node")


def _swap(sec, per_seg) -> None:
    """hh -> pas (leak kept) + the channels per_seg(seg) returns, {mech: {param: value}}."""
    had_hh = sec.has_membrane("hh")
    leak = [(seg.gl_hh, seg.el_hh) if had_hh else (seg.g_pas, seg.e_pas) for seg in sec] if (
        had_hh or sec.has_membrane("pas")) else [(1.0 / 28000.0, -65.0)] * sec.nseg
    if had_hh:
        sec.uninsert("hh")
    if not sec.has_membrane("pas"):
        sec.insert("pas")
    for seg, (g, e) in zip(sec, leak):
        seg.g_pas, seg.e_pas = g, e
    for seg in sec:
        for mech, params in per_seg(seg).items():
            if not sec.has_membrane(mech):
                sec.insert(mech)
            for k, val in params.items():
                setattr(seg, f"{k}_{mech}", val)
    if any(sec.has_membrane(m) for m in _NA_MECHS):
        for seg in sec:
            seg.ena = ENA
    if any(sec.has_membrane(m) for m in _K_MECHS):
        for seg in sec:
            seg.ek = EK
    _CONVERTED.add(sec.name())


def convert_cell(h, soma, sections, axon_sections, na_factor: float = 1.0, k_factor: float = 1.0) -> dict:
    """Replace hh by the CA1 channels in every hh section of one pyramidal cell (see the module docstring).  sections: the
    reconstructed sections (soma, dendrites, initial segment); axon_sections: the node/internode chain.  Returns a count per region."""
    fn, fk = float(na_factor), float(k_factor)
    count = {"soma": 0, "initial_segment": 0, "basal": 0, "apical": 0, "apical_passive": 0, "node": 0}
    own = [s for s in sections if s is not None]
    chain = [s for s in (axon_sections or []) if s is not None]
    seen = set()
    for sec in own + chain:
        key = sec.name()
        if key in seen or not sec.has_membrane("hh"):
            continue
        seen.add(key)
        nm = key.lower()
        if sec == soma:
            _swap(sec, lambda seg: {"na3": {"gbar": GNA * fn, "ar2": 0.8}, "kdr": {"gkdrbar": GKDR * fk},
                                    "kap": {"gkabar": KMULTP * fk}})
            count["soma"] += 1
        elif _is_node(sec):
            gna = [seg.gnabar_hh * node_na_factor() for seg in sec]
            gk = [seg.gkbar_hh * node_k_factor() for seg in sec]
            it = iter(zip(gna, gk))

            def node(seg, _it=it):
                a, b = next(_it)
                return {"nax": {"gbar": a}, "kdr": {"gkdrbar": b}}
            _swap(sec, node)
            count["node"] += 1
        elif "axon" in nm:
            _swap(sec, lambda seg: {"nax": {"gbar": GNA * AXONM * fn}, "kdr": {"gkdrbar": GKDR * fk},
                                    "kap": {"gkabar": KMULTP * 0.2 * fk}})
            count["initial_segment"] += 1
        elif "apic" in nm:
            if sec.diam > 0.5 and h.distance(soma(0.5), sec(0.5)) < 500.0:
                def apical(seg):
                    d = min(float(h.distance(soma(0.5), seg)), 500.0)
                    ka = ({"kap": {"gkabar": KMULTP * (1 + d / 100.0) * fk}, "kad": {"gkabar": 0.0}} if d <= 100.0
                          else {"kap": {"gkabar": 0.0}, "kad": {"gkabar": KMULT * (1 + d / 100.0) * fk}})
                    return {"na3": {"gbar": GNA * fn, "ar2": 0.5}, "kdr": {"gkdrbar": GKDR * fk}, **ka}
                _swap(sec, apical)
                count["apical"] += 1
            else:
                _swap(sec, lambda seg: {})
                count["apical_passive"] += 1
        else:
            _swap(sec, lambda seg: {"na3": {"gbar": GNA * fn, "ar2": 1.0}, "kdr": {"gkdrbar": GKDR * fk},
                                    "kap": {"gkabar": KMULTP * fk}})
            count["basal"] += 1
    return count


def set_node(sec, gnabar_hh: float, gkbar_hh: float, gl_hh: float) -> None:
    """update_myelin_parameters for a converted node: the densities hh would get, on nax / kdr / pas."""
    for seg in sec:
        seg.gbar_nax = float(gnabar_hh) * node_na_factor()
        seg.gkdrbar_kdr = float(gkbar_hh) * node_k_factor()
        seg.g_pas = float(gl_hh)


def set_rest(sec, v_rest: float) -> None:
    """apply_resting_potential_to_cell for a converted section: the leak reversal (el_hh of hh) is e_pas."""
    for seg in sec:
        seg.e_pas = float(v_rest)


def snapshot() -> dict:
    return {"NIMG_REV_PYR_CHANNELS": mode(), "NIMG_REV_CA1_NODE_NA_FACTOR": node_na_factor(),
            "NIMG_REV_CA1_NODE_K_FACTOR": node_k_factor()}
