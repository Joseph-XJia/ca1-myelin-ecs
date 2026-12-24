# -*- coding: utf-8 -*-
"""Per-network registry of the cells built with revcore.

The monoliths identify a cell by its soma Section (``id(soma)``); the registry
keeps, for every such cell, what the corrected code paths need later: the
morphological sections, the node/internode chain, the main axon polyline, the
cell type and the transform that was applied.
"""
from __future__ import annotations

from typing import Dict, List, Optional


class CellRecord:
    __slots__ = ("soma", "cell_type", "index", "position", "sections", "chain", "ais",
                 "axon_path", "morph_file", "chain_info", "soma_kind", "stats", "azimuth")

    def __init__(self, soma, cell_type=None, index=None):
        self.soma = soma
        self.cell_type = cell_type
        self.index = index
        self.position = None
        self.sections: List[object] = []
        self.chain: List[object] = []
        self.ais = None
        self.axon_path: Optional[dict] = None
        self.morph_file = None
        self.chain_info: Optional[dict] = None
        self.soma_kind = None
        self.stats: dict = {}
        self.azimuth = 0.0

    def all_sections(self) -> List[object]:
        return list(self.sections) + list(self.chain)


CELLS: Dict[int, CellRecord] = {}
ORDER: List[int] = []


def clear() -> None:
    CELLS.clear()
    del ORDER[:]


def add(record: CellRecord) -> CellRecord:
    key = id(record.soma)
    CELLS[key] = record
    ORDER.append(key)
    return record


def get(soma) -> Optional[CellRecord]:
    return CELLS.get(id(soma))


def records() -> List[CellRecord]:
    return [CELLS[k] for k in ORDER if k in CELLS]
