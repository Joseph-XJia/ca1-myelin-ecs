# -*- coding: utf-8 -*-
"""Parameter values read back from the built network (for the run manifest).

The numbers are taken from the NEURON sections after the network was built, i.e. they are the
values the integration starts with, not the constants of the source file.  Per cell type the
mean, minimum and maximum over the cells are reported (the cell-to-cell variation and the wrap
count drawn for each cell make them differ between cells).
"""
from __future__ import annotations

from typing import Any, Dict, List

from . import registry


def _mech(seg, mech: str, name: str):
    try:
        return float(getattr(getattr(seg, mech), name))
    except Exception:
        return None


def _stat(values: List[float]) -> Dict[str, Any]:
    v = [float(x) for x in values if x is not None]
    if not v:
        return dict(n=0)
    return dict(n=len(v), mean=float(sum(v) / len(v)), min=float(min(v)), max=float(max(v)))


def probe() -> Dict[str, Any]:
    """Summary over all cells registered in revcore.registry (call after the network is built)."""
    per_type: Dict[str, Dict[str, List[float]]] = {}

    def put(ct: str, key: str, value):
        per_type.setdefault(ct, {}).setdefault(key, []).append(value)

    for rec in registry.records():
        ct = str(rec.cell_type)
        try:
            s = rec.soma(0.5)
            put(ct, "soma_gnabar_hh_S_cm2", _mech(s, "hh", "gnabar"))
            put(ct, "soma_gkbar_hh_S_cm2", _mech(s, "hh", "gkbar"))
            put(ct, "soma_gl_hh_S_cm2", _mech(s, "hh", "gl"))
            put(ct, "soma_el_hh_mV", _mech(s, "hh", "el"))
            put(ct, "soma_gbar_na3_S_cm2", _mech(s, "na3", "gbar"))
            put(ct, "soma_gkdrbar_kdr_S_cm2", _mech(s, "kdr", "gkdrbar"))
            put(ct, "soma_e_pas_mV", _mech(s, "pas", "e"))
            put(ct, "soma_cm_uF_cm2", float(s.cm))
            put(ct, "soma_Ra_ohm_cm", float(rec.soma.Ra))
        except Exception:
            pass
        if rec.ais is not None:
            try:
                a = rec.ais(0.5)
                put(ct, "ais_length_um", float(rec.ais.L))
                put(ct, "ais_diam_um", float(a.diam))
                put(ct, "ais_nseg", float(rec.ais.nseg))
                put(ct, "ais_gnabar_hh_S_cm2", _mech(a, "hh", "gnabar"))
                put(ct, "ais_gkbar_hh_S_cm2", _mech(a, "hh", "gkbar"))
                put(ct, "ais_gl_hh_S_cm2", _mech(a, "hh", "gl"))
            except Exception:
                pass
        nodes, inters = [], []
        for sec in rec.chain or []:
            nm = sec.name().lower()
            if ("_node_" in nm) or nm.startswith("axon_node"):
                nodes.append(sec)
            else:
                inters.append(sec)
        if nodes:
            n0, n1 = nodes[0](0.5), nodes[-1](0.5)
            put(ct, "node_length_um", float(nodes[0].L))
            put(ct, "node_diam_um", float(n0.diam))
            put(ct, "node_gnabar_hh_S_cm2", _mech(n0, "hh", "gnabar"))
            put(ct, "node_gkbar_hh_S_cm2", _mech(n0, "hh", "gkbar"))
            put(ct, "node_gl_hh_S_cm2", _mech(n0, "hh", "gl"))
            put(ct, "last_node_gnabar_hh_S_cm2", _mech(n1, "hh", "gnabar"))
            put(ct, "node_gbar_nax_S_cm2", _mech(n0, "nax", "gbar"))
            put(ct, "node_gkdrbar_kdr_S_cm2", _mech(n0, "kdr", "gkdrbar"))
            put(ct, "n_nodes", float(len(nodes)))
        if inters:
            i0 = inters[0](0.5)
            put(ct, "internode_length_um", float(inters[0].L))
            put(ct, "last_internode_length_um", float(inters[-1].L))
            put(ct, "internode_nseg", float(inters[0].nseg))
            put(ct, "internode_cm_uF_cm2", float(i0.cm))
            put(ct, "internode_g_pas_S_cm2", _mech(i0, "pas", "g"))
            put(ct, "internode_e_pas_mV", _mech(i0, "pas", "e"))
            put(ct, "n_internodes", float(len(inters)))
        info = rec.chain_info or {}
        for k_src, k_dst in (("length", "chain_length_um"), ("ais_length", "ais_length_um_chain"),
                             ("num_layers_at_build", "wraps_at_build"),
                             ("nominal_internode_len", "nominal_internode_length_um"),
                             ("rel_adjust", "internode_rel_adjust")):
            if k_src in info and info[k_src] is not None:
                try:
                    put(ct, k_dst, float(info[k_src]))
                except Exception:
                    pass
        if "last_section_is_node" in info:
            put(ct, "chain_ends_with_node", 1.0 if info["last_section_is_node"] else 0.0)
    return {ct: {k: _stat(v) for k, v in sorted(d.items())} for ct, d in sorted(per_type.items())}
