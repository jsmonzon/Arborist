"""
arborist.forest
================

`Forest` grows and holds a batch of `Tree`s -- e.g. an ensemble of
merger histories for hosts of the same mass, used to characterize the
scatter in subhalo populations rather than a single realization.
"""

from __future__ import annotations

from typing import List, Optional

from arborist.config import ResolutionConfig, get_logger
from arborist.core.tree import Tree
from arborist.grow import ParkinsonParams, grow_tree

log = get_logger(__name__)


class Forest:
    """
    A batch of independently-grown `Tree`s sharing a cosmology, host
    mass, and resolution -- differing only in random seed.

    Syntax
    ------
        resolution = ResolutionConfig(
            leaf_mass_resolution=1e8, disruption_mass_resolution=1e6,
        )
        forest = Forest.grow(
            cosmology, target_mass=1e12, n_trees=50, resolution=resolution, base_seed=0,
        )
        for tree in forest:
            ...

    Parameters
    ----------
    trees : list of Tree
        The grown trees.

    Attributes
    ----------
    trees : list of Tree
    """

    def __init__(self, trees: List[Tree]):
        self.trees = trees

    @classmethod
    def grow(
        cls,
        cosmology,
        target_mass: float,
        n_trees: int,
        resolution: ResolutionConfig,
        base_seed: Optional[int] = None,
        z0: float = 0.0,
        zmax: float = 20.0,
        params: Optional[ParkinsonParams] = None,
    ) -> "Forest":
        """
        Grow `n_trees` independent trees for a host of `target_mass`
        [Msun/h], with seeds `base_seed, base_seed+1, ...,
        base_seed+n_trees-1` (or unseeded, if `base_seed` is None --
        then trees are not individually reproducible via
        `Tree.regrow()`). `resolution` is required -- see
        `arborist.config.ResolutionConfig`.

        This runs sequentially. For large ensembles at fine mass
        resolution, growing trees in parallel (e.g. with
        ``multiprocessing.Pool``, one seed per worker) is a
        straightforward extension -- each tree's growth is fully
        independent of every other's.
        """
        trees = []
        for i in range(n_trees):
            seed = None if base_seed is None else base_seed + i
            log.info("growing tree %d/%d (seed=%s)", i + 1, n_trees, seed)
            trees.append(
                grow_tree(
                    cosmology, target_mass, resolution=resolution, seed=seed,
                    z0=z0, zmax=zmax, params=params,
                )
            )
        return cls(trees)

    def __iter__(self):
        return iter(self.trees)

    def __len__(self) -> int:
        return len(self.trees)

    def __getitem__(self, i) -> Tree:
        return self.trees[i]

    def subhalo_counts(self) -> List[int]:
        """Number of subhalos in each tree -- a quick look at tree-to-tree scatter."""
        return [len(t) for t in self.trees]

    def __repr__(self) -> str:
        return f"Forest(n_trees={len(self.trees)})"
