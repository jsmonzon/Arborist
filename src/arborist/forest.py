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
  (`run_in_parallel`, below), and each worker uses a single
  numba thread so the machine is not oversubscribed.

Trees are independent, so the results do not depend on `ncpus`: the
same seeds give the same trees, and the same evolution, either way.
A single `Tree` is never split across processes; growing or evolving
one tree is cheap, and its time steps are sequential.
"""

from __future__ import annotations

import glob
import multiprocessing as mp
import os
import traceback
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, TypeVar, Union

from arborist.config import ResolutionConfig, get_logger
from arborist.core.tree import Tree
from arborist.grow import ParkinsonParams, grow_tree

log = get_logger(__name__)


# =====================================================================
# Running one-tree jobs on several processes
# =====================================================================
#
# Thin multiprocessing wrapper shared by `Forest` (grow, evolve, save,
# load) and the `projects/*/run.py` scripts. Not a general task-queue system --
# just the one pattern this package needs: run the same one-tree job
# (grow, or grow+evolve+save) over a list of independent argument
# tuples, on `ncpus` worker processes instead of one.
#
# Where the cores go
# ------------------
# Arborist parallelizes across trees, never within one tree's merger
# history or time steps:
#
# - A single `Tree` (grow, evolve, save, load) always runs in one
#   process. Its evolution still uses several cores through numba's
#   threaded kernels (one thread per core by default).
# - Many trees, through `Forest` with `ncpus > 1` (or
#   `run_in_parallel` directly), run one tree per worker process. Each
#   worker is pinned to ONE numba thread, so `ncpus` processes use
#   `ncpus` cores rather than `ncpus x n_cores` competing threads.
#
# Design
# ------
# - `ncpus <= 1` (the default everywhere it's exposed) runs every task
#   sequentially, in-process, via a plain loop -- the exact same code
#   path as before this module existed. No multiprocessing overhead,
#   no pickling requirement on `worker`/`tasks` at all. This is
#   deliberate: nothing pays any multiprocessing cost or complexity
#   unless the caller actually asked for more than one core.
# - `ncpus > 1` runs tasks in a `multiprocessing.Pool(ncpus)` with the
#   "spawn" start method on every platform (fork can deadlock once the
#   parent has run numba's threaded kernels). `worker` must
#   therefore be a plain module-level function (not a closure, lambda,
#   or bound method -- spawn re-imports it by module path + name), and
#   everything in each task plus its result must be picklable.
#   `colossus.cosmology.cosmology.Cosmology`, `ResolutionConfig`,
#   `ParkinsonParams`, and `PhysicsConfig` are all confirmed picklable
#   (see tests/test_parallel.py) -- the usual grow/evolve
#   arguments need no special handling.
# - Results come back in the SAME ORDER as `tasks`, regardless of
#   which worker finishes first (`Pool.imap`, not `imap_unordered`),
#   so callers can zip `tasks` (or a parallel list of labels) back up
#   with `results` safely.
# - `catch_exceptions=True` converts a per-task exception into a
#   returned `TaskError` instead of letting it propagate and (with
#   ncpus>1) tear down the whole pool along with every other in-flight
#   or queued task. Off by default, so ncpus=1 behaves exactly like a
#   plain loop that doesn't catch anything either. `projects/*/run.py`
#   turn this on: one crashed tree out of thousands shouldn't cost you
#   the rest of an hours-long run.
#
# Not handled here: nested parallelism (don't call `run_in_parallel`
# from inside a worker that's itself already running under
# `run_in_parallel`), and progress across process boundaries beyond
# `on_result` -- everything a worker itself logs (e.g. `grow_tree`'s
# own "growing tree: ..." line) still prints from that worker's own
# process/stdout, interleaved with other workers' output.



T = TypeVar("T")
R = TypeVar("R")


class TaskError:
    """
    Sentinel returned in place of a task's real result by
    `run_in_parallel(..., catch_exceptions=True)` when that task's
    `worker(task)` call raised. Carries the original exception object
    (`.exc`, for `isinstance`/`str()` checks) and the full traceback
    text formatted at the point of failure (`.traceback_str`) -- a
    raw exception's own traceback doesn't survive being pickled back
    across a `multiprocessing.Pool` boundary, so this is captured as
    plain text instead.
    """

    def __init__(self, exc: BaseException, traceback_str: str):
        self.exc = exc
        self.traceback_str = traceback_str

    def __repr__(self) -> str:
        return f"TaskError({self.exc!r})"


def _init_worker(numba_threads: int) -> None:
    """Pool initializer: limit numba's thread pool in each worker so
    that worker processes don't oversubscribe the cores."""
    import numba

    numba.set_num_threads(max(1, min(int(numba_threads), numba.config.NUMBA_NUM_THREADS)))


def _call_worker(payload):
    """
    Module-level (spawn-safe) wrapper actually invoked by the worker
    pool: unpacks `(worker, task, catch_exceptions)`, calls
    `worker(task)`, and -- only if `catch_exceptions` -- converts any
    exception into a `TaskError` rather than letting it propagate.
    Used for BOTH the ncpus==1 and ncpus>1 code paths in
    `run_in_parallel`, so the two behave identically either way.
    """
    worker, task, catch = payload
    if not catch:
        return worker(task)
    try:
        return worker(task)
    except Exception as exc:  # noqa: BLE001 -- deliberately broad: see class docstring
        # get_logger() is safe to call fresh here even from inside a
        # spawned worker process -- it just attaches its own
        # StreamHandler in that process, same as any other module import.
        worker_log = get_logger(getattr(worker, "__module__", __name__))
        worker_log.error("task failed: %s", exc, exc_info=True)
        return TaskError(exc, traceback.format_exc())


def run_in_parallel(
    worker: Callable[[T], R],
    tasks: Sequence[T],
    ncpus: int = 1,
    on_result: Optional[Callable[[int, int, Any], None]] = None,
    catch_exceptions: bool = False,
    numba_threads: int = 1,
) -> List[Any]:
    """
    Run `worker(task)` for each `task` in `tasks`; see the module
    docstring for the full ncpus=1-vs->1 and catch_exceptions design.

    Parameters
    ----------
    worker : callable
        Takes one task, returns one result. Must be a plain
        module-level function if `ncpus > 1` (see module docstring).
    tasks : sequence
        One entry per unit of work; `worker` is called once per entry.
    ncpus : int, default 1
        1 runs sequentially in-process. >1 uses
        `multiprocessing.Pool(ncpus)`, capped to `len(tasks)` (no
        point spinning up more workers than there is work).
    on_result : optional callable(i, n, result)
        Called in the PARENT process as each task's result becomes
        available, in `tasks` order (i = 0-based index, n =
        len(tasks)) -- e.g. for progress logging. Ordinary closures
        are fine here even when ncpus>1, since this always runs in
        the parent, never inside a worker.
    catch_exceptions : bool, default False
        See module docstring. False: an exception from any task
        propagates immediately and stops the whole batch (matching
        plain-loop behavior). True: caught per-task and returned as a
        `TaskError` in that task's place; the caller must check
        `isinstance(result, TaskError)`.
    numba_threads : int, default 1
        numba threads per worker process when `ncpus > 1`. Leave at 1
        so `ncpus` workers use `ncpus` cores. Ignored when
        `ncpus == 1` (the current process keeps its own setting).

    Returns
    -------
    list
        Results (or `TaskError`s, if `catch_exceptions`), in the same
        order as `tasks`.
    """
    n = len(tasks)
    if ncpus is None:
        ncpus = 1
    ncpus = int(ncpus)
    if ncpus < 1:
        raise ValueError(f"ncpus must be >= 1, got {ncpus}")
    if n == 0:
        return []

    payloads = [(worker, task, catch_exceptions) for task in tasks]

    if ncpus == 1:
        results: List[Any] = []
        for i, payload in enumerate(payloads):
            result = _call_worker(payload)
            results.append(result)
            if on_result is not None:
                on_result(i, n, result)
        return results

    ncpus = min(ncpus, n)
    log.info("running %d task(s) across %d worker process(es)", n, ncpus)
    results = [None] * n
    # "spawn", not fork: forking a parent that has already run numba's
    # threaded kernels can deadlock the children.
    with mp.get_context("spawn").Pool(processes=ncpus, initializer=_init_worker,
                 initargs=(numba_threads,)) as pool:
        for i, result in enumerate(pool.imap(_call_worker, payloads)):
            results[i] = result
            if on_result is not None:
                on_result(i, n, result)
    return results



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


def _evolve_one(task: "_EvolveTask") -> Tree:
    task.tree.evolve(
        physics=task.physics, seed=task.seed, ad_seed=task.ad_seed,
    )
    return task.tree


def _save_one(task) -> str:
    tree, path, precision = task
    tree.save(path, precision=precision)
    return path


def _load_one(path: str) -> Tree:
    return Tree.load(path)


def _offset_seeds(base: Optional[int], n: int) -> List[int]:
    # No base seed: draw one at random, so the forest is still a block of
    # consecutive, recorded seeds (each tree stores its own).
    from arborist.config import new_seed

    base = new_seed() if base is None else base
    return [base + i for i in range(n)]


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
            be regrown on its own with `Tree.regrow()`. If omitted, a random
            base seed is drawn; each tree still records its own seed.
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
            artificial-disruption seed `base_ad_seed + i`. If omitted, a
            random base seed is drawn; each tree records its own seeds.
        ncpus : int, default 1
            Worker processes; 1 evolves the trees one after another in this
            process. The result does not depend on `ncpus`.

        Returns
        -------
        Forest
            `self`, for chaining.
        """
        n = len(self.trees)
        seeds = _offset_seeds(base_seed, n)
        ad_seeds = _offset_seeds(base_ad_seed, n)
        tasks = [
            _EvolveTask(tree, physics, s, a)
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
        precision: str = "single",
    ) -> List[str]:
        """
        Write each tree to its own rings file in `directory`.

        Files are named `{prefix}_{i:05d}.h5` for tree `i`; the directory is
        created if needed. Each file is exactly what `Tree.save` writes for
        that tree (there is no separate forest format), so any one tree can
        be opened on its own with `Tree.load`.

        Parameters
        ----------
        directory : str
            Output directory.
        ncpus : int, default 1
            Worker processes writing files at the same time.
        prefix : str, default "tree"
            File name prefix.
        precision : {"single", "double"}
            Precision of the saved histories, as in `Tree.save`.

        Returns
        -------
        list of str
            The file paths, in tree order.
        """
        os.makedirs(directory, exist_ok=True)
        paths = [os.path.join(directory, f"{prefix}_{i:05d}.h5") for i in range(len(self.trees))]
        tasks = [(tree, path, precision) for tree, path in zip(self.trees, paths)]
        return run_in_parallel(_save_one, tasks, ncpus=ncpus)

    @classmethod
    def load(
        cls,
        source: Union[str, Sequence[str]],
        ncpus: int = 1,
        pattern: str = "*.h5",
    ) -> "Forest":
        """
        Read trees saved with `Forest.save` or `Tree.save` (the same rings
        file either way). The files are not checked for belonging together
        (host mass, cosmology, settings); each tree keeps its own settings.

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
