# -*- coding: utf-8 -*-
"""revcore: shared, corrected building blocks.

Used by Section_3/4/5/6 so that every section instantiates morphology, the
myelinated axon and the extracellular potential in the same way.

Modules
-------
swc_import   SWC -> NEURON sections (one section per unbranched path, pt3dadd,
             d_lambda discretisation, optional alignment of the apical axis).
axon_chain   node / internode chain laid out along the reconstructed main axon.
online_lfp   line-source extracellular potential from the transmembrane current
             of every segment, accumulated while the simulation runs.
manifest     run manifest (seeds, switches, versions, git commit).
flags        environment switches (all default to the corrected behaviour).
"""

__all__ = ["flags", "swc_import", "axon_chain", "online_lfp", "manifest", "registry"]
