"""
arborist.parallel
==================

Thin multiprocessing wrapper shared by `Forest` (grow, evolve, save,
load) and the `projects/*/run.py` scripts. Not a general task-queue system --
just the one pattern this package needs: run the same one-tree job
(grow, or grow+evolve+save) over a list of independent argument
tuples, on `ncpus` worker processes instead of one.

Where the cores go
------------------
Arborist parallelizes across trees, never within one tree's merger
history or time steps:

- A single `Tree` (grow, evolve, save, load) always runs in one
  process. Its evolution still uses several cores through numba's
  threaded kernels (one thread per core by default).
- Many trees, through `Forest` with `ncpus > 1` (or
  `run_in_parallel` directly), run one tree per worker process. Each
  worker is pinned to ONE numba thread, so `ncpus` processes use
  `ncpus` cores rather than `ncpus x n_cores` competing threads.

Design
------
- `ncpus <= 1` (the default everywhere it's exposed) runs every task
  sequentially, in-process, via a plain loop -- the exact same code
  path as before this module existed. No multiprocessing overhead,
  no pickling requirement on `worker`/`tasks` at all. This is
  deliberate: nothing pays any multiprocessing cost or complexity
  unless the caller actually asked for more than one core.
- `ncpus > 1` runs tasks in a `multiprocessing.Pool(ncpus)` with the
  "spawn" start method on every platform (fork can deadlock once the
  parent has run numba's threaded kernels). `worker` must
  therefore be a plain module-level function (not a closure, lambda,
  or bound method -- spawn re-imports it by module path + name), and
  everything in each task plus its result must be picklable.
  `colossus.cosmology.cosmology.Cosmology`, `ResolutionConfig`,
  `ParkinsonParams`, and `PhysicsConfig` are all confirmed picklable
  (see tests/test_parallel.py) -- the usual grow/evolve
  arguments need no special handling.
- Results come back in the SAME ORDER as `tasks`, regardless of
  which worker finishes first (`Pool.imap`, not `imap_unordered`),
  so callers can zip `tasks` (or a parallel list of labels) back up
  with `results` safely.
- `catch_exceptions=True` converts a per-task exception into a
  returned `TaskError` instead of letting it propagate and (with
  ncpus>1) tear down the whole pool along with every other in-flight
  or queued task. Off by default, so ncpus=1 behaves exactly like a
  plain loop that doesn't catch anything either. `projects/*/run.py`
  turn this on: one crashed tree out of thousands shouldn't cost you
  the rest of an hours-long run.

Not handled here: nested parallelism (don't call `run_in_parallel`
from inside a worker that's itself already running under
`run_in_parallel`), and progress across process boundaries beyond
`on_result` -- everything a worker itself logs (e.g. `grow_tree`'s
own "growing tree: ..." line) still prints from that worker's own
process/stdout, interleaved with other workers' output.
"""

from __future__ import annotations

import multiprocessing as mp
import traceback
from typing import Any, Callable, List, Optional, Sequence, TypeVar

from arborist.config import get_logger

log = get_logger(__name__)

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
