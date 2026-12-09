"""
arborist.forest
================

`Forest` grows, evolves, saves and loads a batch of `Tree` objects --
e.g. an ensemble of merger histories for hosts of the same mass, used
to characterize the scatter in subhalo populations rather than a
single realization.

Parallelism
-----------
`Forest` is the one place in Arborist that spreads work across CPU
cores with processes. Every method takes `ncpus`:

- `ncpus=1` (default): trees are handled one after another in the
  current process. Evolution still uses numba's threaded kernels, so
  a single tree already uses several cores.
- `ncpus>1`: each tree is handled by its own worker process
  (`arborist.parallel.run_in_parallel`), and each worker uses a single
  numba thread so the machine is not oversubscribed.

Trees are independent, so the results do not depend on `ncpus`: the
same seeds give the same trees, and the same evolution, either way.
A single `Tree` is never split across processes; growing or evolving
one tree is cheap, and its time steps are sequential.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Union

from arborist.config import ResolutionConfig, get_logger
from arborist.core.tree import Tree
from arborist.grow import ParkinsonParams, grow_tree
from arborist.parallel import run_in_parallel

log = get_logger(__name__)


# --- picklable one-tree jobs (module level, so worker processes can import them)

@dataclass
class _GrowTask:
    """Arguments of `grow_tree` for one tree."""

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


@dataclass
class _EvolveTask:
    """One tree plus the arguments of `Tree.evolve`."""

    tree: Tree
    physics: object
    seed: Optional[int]
    ad_seed: Optional[int]
    integrator: str
    backend: str


def _evolve_one(task: "_EvolveTask") -> Tree:
    task.tree.evolve(
        physics=task.physics, seed=task.seed, ad_seed=task.ad_seed,
        integrator=task.integrator, backend=task.backend,
    )
    return task.tree


def _save_one(task) -> str:
    tree, path = task
    tree.save(path)
    return path


def _load_one(path: str) -> Tree:
    return Tree.load(path)


def _offset_seeds(base: Optional[int], n: int) -> List[Optional[int]]:
    return [None if base is None else base + i for i in range(n)]


class Forest:
    """
    A batch of independent `Tree` objects that share a cosmology, host
    mass and resolution and differ only in random seed.

    Every method takes `ncpus`; with `ncpus > 1` each tree runs in its own
    worker process (see the module docstring). Results do not depend on
    `ncpus`.

    Syntax
    ------
        resolution = ResolutionConfig(
            leaf_mass_resolution=1e8, disruption_mass_resolution=1e6,
        )
        forest = Forest.grow(cosmology, target_mass=1e12, n_trees=50,
                             resolution=resolution, base_seed=0, ncpus=8)
        forest.evolve(physics=PhysicsConfig(), base_seed=100, ncpus=8)
        paths = forest.save("output/", ncpus=8)
        forest = Forest.load("output/", ncpus=8)

    Parameters
    ----------
    trees : list of Tree
        The trees.

    Attributes
    ----------
    trees : list of Tree
    """

    def __init__(self, trees: List[Tree]):
        self.trees = list(trees)

    # ------------------------------------------------------------------ grow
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
        Grow `n_trees` independent trees for a host of `target_mass` [Msun/h].

        Parameters
        ----------
        cosmology, target_mass, resolution, z0, zmax, params, concentration
            As in `arborist.grow.grow_tree`.
        n_trees : int
            Number of trees.
        base_seed : int, optional
            Tree `i` is grown with seed `base_seed + i`, so any one tree can
            be regrown on its own with `Tree.regrow()`. None leaves the trees
            unseeded (not reproducible).
        ncpus : int, default 1
            Worker processes; 1 grows the trees one after another in this
            process. The trees do not depend on `ncpus`.

        Returns
        -------
        Forest
        """
        seeds = _offset_seeds(base_seed, n_trees)
        tasks = [
            _GrowTask(cosmology, target_mass, resolution, seed, z0, zmax, params, concentration)
            for seed in seeds
        ]

        def _log_progress(i, n, _tree):
            log.info("grew tree %d/%d (seed=%s)", i + 1, n, seeds[i])

        trees = run_in_parallel(_grow_one, tasks, ncpus=ncpus, on_result=_log_progress)
        return cls(trees)

    # ---------------------------------------------------------------- evolve
    def evolve(
        self,
        physics=None,
        base_seed: Optional[int] = None,
        base_ad_seed: Optional[int] = None,
        ncpus: int = 1,
        integrator: str = "batched",
        backend: str = "numba",
    ) -> "Forest":
        """
        Evolve every tree (orbits, stripping, release); see `Tree.evolve`.

        The trees in `self.trees` are replaced by their evolved versions
        (with `ncpus > 1` the evolved trees come back from the workers).

        Parameters
        ----------
        physics : PhysicsConfig, optional
            Evolution physics, shared by all trees (default `PhysicsConfig()`).
        base_seed, base_ad_seed : int, optional
            Tree `i` uses release seed `base_seed + i` and
            artificial-disruption seed `base_ad_seed + i`. None leaves that
            draw unseeded.
        ncpus : int, default 1
            Worker processes; 1 evolves the trees one after another in this
            process, each using numba's threads. The result does not depend
            on `ncpus`.
        integrator, backend : str
            As in `Tree.evolve`.

        Returns
        -------
        Forest
            `self`, for chaining.
        """
        n = len(self.trees)
        seeds = _offset_seeds(base_seed, n)
        ad_seeds = _offset_seeds(base_ad_seed, n)
        tasks = [
            _EvolveTask(tree, physics, s, a, integrator, backend)
            for tree, s, a in zip(self.trees, seeds, ad_seeds)
        ]

        def _log_progress(i, n, _tree):
            log.info("evolved tree %d/%d", i + 1, n)

        self.trees = run_in_parallel(_evolve_one, tasks, ncpus=ncpus, on_result=_log_progress)
        return self

    # ------------------------------------------------------------ save / load
    def save(
        self,
        directory: str,
        ncpus: int = 1,
        prefix: str = "tree",
    ) -> List[str]:
        """
        Write each tree to its own HDF5 file in `directory`.

        Files are named `{prefix}_{i:05d}.h5` for tree `i`; the directory is
        created if needed.

        Parameters
        ----------
        directory : str
            Output directory.
        ncpus : int, default 1
            Worker processes writing files at the same time.
        prefix : str, default "tree"
            File name prefix.

        Returns
        -------
        list of str
            The file paths, in tree order.
        """
        os.makedirs(directory, exist_ok=True)
        paths = [os.path.join(directory, f"{prefix}_{i:05d}.h5") for i in range(len(self.trees))]
        return run_in_parallel(_save_one, list(zip(self.trees, paths)), ncpus=ncpus)

    @classmethod
    def load(
        cls,
        source: Union[str, Sequence[str]],
        ncpus: int = 1,
        pattern: str = "*.h5",
    ) -> "Forest":
        """
        Read trees saved with `Forest.save` or `Tree.save`.

        Parameters
        ----------
        source : str or sequence of str
            A directory (every file matching `pattern`, in sorted order) or
            an explicit list of file paths (kept in the given order).
        ncpus : int, default 1
            Worker processes reading files at the same time.
        pattern : str, default ``"*.h5"``
            Glob pattern used when `source` is a directory.

        Returns
        -------
        Forest
        """
        if isinstance(source, (str, os.PathLike)):
            paths = sorted(glob.glob(os.path.join(os.fspath(source), pattern)))
            if not paths:
                raise FileNotFoundError(f"no files matching {pattern!r} in {source!r}")
        else:
            paths = [os.fspath(p) for p in source]
        return cls(run_in_parallel(_load_one, paths, ncpus=ncpus))

    # ------------------------------------------------------------- container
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
