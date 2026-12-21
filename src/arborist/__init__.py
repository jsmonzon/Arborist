"""
Arborist
========

Semi-analytic dark matter subhalo merger trees: grow a tree with the
extended Press-Schechter algorithm of Parkinson, Cole & Helly (2008),
evolve every subhalo's orbit and tidal stripping in its host, and save
the result as one self-describing HDF5 file per tree.

Arborist is a class-based successor to SatGen (Jiang et al. 2021). A
tree is a graph of a `Host` and its `Subhalo` objects; each subhalo
carries its own accretion properties, orbit and post-infall histories.

Typical use::

    from arborist import (build_cosmology, grow_tree, ResolutionConfig,
                          PhysicsConfig)

    cosmology = build_cosmology(h=0.7, Om0=0.286, Ob0=0.048, sigma8=0.82, ns=0.96)
    resolution = ResolutionConfig(leaf_mass_resolution=1e8,
                                  disruption_mass_resolution=1e7)
    tree = grow_tree(cosmology, target_mass=1e12, resolution=resolution, seed=42)
    tree.evolve(physics=PhysicsConfig(), seed=1)
    tree.save("tree.h5")

Documentation: https://arborist.readthedocs.io
"""

__version__ = "0.3.0"

from arborist.io.canopy import Canopy
from arborist.concentration import ConcentrationConfig
from arborist.config import PhysicsConfig, ResolutionConfig
from arborist.constraints import MergerConstraint
from arborist.core.host import Host
from arborist.core.orbit import Orbit
from arborist.core.subhalo import Status, Subhalo
from arborist.core.tree import Tree
from arborist.cosmology import build_cosmology, build_deltac_interpolator, deltac
from arborist.forest import Forest
from arborist.grow import ParkinsonParams, grow_tree
from arborist.visualization.style import STYLE_PATH, style_context, use_style

__all__ = [
    "Tree", "Host", "Subhalo", "Status", "Orbit",
    "build_cosmology", "deltac", "build_deltac_interpolator",
    "ResolutionConfig", "PhysicsConfig", "ParkinsonParams", "ConcentrationConfig", "MergerConstraint",
    "grow_tree", "Forest", "Canopy", "__version__",
    "use_style", "style_context", "STYLE_PATH",
]
