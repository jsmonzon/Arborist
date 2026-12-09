"""
arborist.forest
================

`Forest` grows and holds a batch of `Tree` objects -- e.g. an ensemble of
merger histories for hosts of the same mass, used to characterize the
scatter in subhalo populations rather than a single realization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from arborist.config import ResolutionConfig, get_logger
from arborist.core.tree import Tree
from arborist.grow import ParkinsonParams, grow_tree
from arborist.parallel import run_in_parallel

log = get_logger(__name__)


@dataclass
class _GrowTask:
    """Picklable bundle of `grow_tree` arguments for one tree -- see
    `arborist.parallel.run_in_parallel`'s module docstring for why
    this needs to be a plain, module-level, picklable object rather
    than (say) a closure over `Forest.grow`'s local variables."""

    cosmology: object
    target_mass: float
    resolution: ResolutionConfig
    seed: Optional[int]
    z0: float
    zmax: float
    params: Optional[ParkinsonParams]
    concentration: object = None


def _grow_one(task: "_GrowTask") -> Tree:
    return grow_tree(
        task.cosmology, task.target_mass, resolution=task.resolution,
        seed=task.seed, z0=task.z0, zmax=task.zmax, params=task.params,
        concentration=task.concentration,
    )


class Forest:
    """
    A batch of independently grown `Tree` objects sharing a cosmology, host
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
        ncpus: int = 1,
        concentration=None,
    ) -> "Forest":
        """
        Grow `n_trees` independent trees for a host of `target_mass`
        [Msun/h], with seeds `base_seed, base_seed+1, ...,
        base_seed+n_trees-1` (or unseeded, if `base_seed` is None --
        then trees are not individually reproducible via
        `Tree.regrow()`). `resolution` is required -- see
        `arborist.config.ResolutionConfig`. `concentration` chooses the
        concentration model, as in `grow_tree`.

        ncpus : int, default 1
            1 (the default) grows every tree sequentially, in-process
            -- identical behavior to before this parameter existed.
            >1 grows trees across `ncpus` worker processes instead,
            via `arborist.parallel.run_in_parallel` -- each tree's
            growth is fully independent of every other's (different
            seed, same cosmology/target_mass/resolution), so this is
            an embarrassingly parallel batch, not a physics change:
            given the same `base_seed`, the trees this returns are
            identical regardless of `ncpus`. See
            `arborist.parallel`'s module docstring for what this
            requires of anything you pass in (must be picklable if
            ncpus>1) and how failures propagate (here: exceptions are
            NOT caught -- a bad tree stops the whole batch, same as a
            plain loop would; `projects/*/run.py` opts into
            `catch_exceptions=True` instead, since a production run
            of thousands of trees shouldn't die over one of them).
        """
        seeds = [None if base_seed is None else base_seed + i for i in range(n_trees)]
        tasks = [
            _GrowTask(cosmology, target_mass, resolution, seed, z0, zmax, params, concentration)
            for seed in seeds
        ]

        def _log_progress(i, n, _tree):
            log.info("grew tree %d/%d (seed=%s)", i + 1, n, seeds[i])

        trees = run_in_parallel(_grow_one, tasks, ncpus=ncpus, on_result=_log_progress)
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
