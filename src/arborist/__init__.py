"""
Arborist
========

A class-based, HDF5-native successor to SatGen for growing and evolving
dark matter subhalo merger trees.

This package is a ground-up reorganization of the SatGen codebase
(Jiang, Green, Monzon et al.) around three object types -- `Host`,
`Subhalo`, and `Orbit` -- assembled into a `Tree`, with optional,
pluggable tidal-stripping (`arborist.tidal`) and empirical baryonic-
physics (`arborist.baryons`) models attached on top. See README.md for
the design rationale and build roadmap.

Status: early scaffold. Most physics is not yet ported from SatGen --
see the module docstrings and `NotImplementedError` markers throughout
for what's stubbed out vs. implemented.
"""

__version__ = "0.1.0"

from arborist.core.tree import Tree
from arborist.core.host import Host
from arborist.core.subhalo import Subhalo
from arborist.core.orbit import Orbit
from arborist.cosmology import build_cosmology, deltac, build_deltac_interpolator
from arborist.grow import grow_tree
from arborist.forest import Forest
from arborist.canopy import Canopy

__all__ = [
    "Tree", "Host", "Subhalo", "Orbit", "build_cosmology", "deltac",
    "build_deltac_interpolator", "grow_tree", "Forest", "Canopy", "__version__",
]
