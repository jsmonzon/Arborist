"""
Tests for arborist.parallel: picklability of the objects worker
processes need (cosmology, ResolutionConfig, ParkinsonParams,
PhysicsConfig -- referenced by name in arborist.parallel's own module
docstring), and run_in_parallel's ncpus=1-vs->1 equivalence, ordering,
on_result callback, and catch_exceptions isolation.

Forest.grow(ncpus=...) itself -- the thing that actually matters
scientifically (parallelizing must not change which trees you get) --
is covered in test_grow.py; Forest.evolve/save/load are covered at the
end of this file.
"""

import pickle

import pytest

from arborist import build_cosmology
from arborist.concentration import ConcentrationConfig
from arborist.config import PhysicsConfig, ResolutionConfig
from arborist.grow import ParkinsonParams
import numba
import numpy as np

from arborist.forest import Forest
from arborist.parallel import TaskError, run_in_parallel

_FAST_RESOLUTION = ResolutionConfig(
    leaf_mass_resolution=5e10, disruption_mass_resolution=5e7,
)


@pytest.fixture(scope="module")
def cosmology():
    return build_cosmology()


# --- picklability of what Forest.grow / projects/*/run.py hand to workers --

@pytest.mark.parametrize("make, attribute", [
    (lambda: build_cosmology(), "h"),
    (lambda: _FAST_RESOLUTION, "leaf_mass_resolution"),
    (lambda: ParkinsonParams(), "G0"),
    (lambda: PhysicsConfig(), "beta_DF"),
    (lambda: ConcentrationConfig(model="ludlow16"), "model"),
])
def test_worker_arguments_are_picklable(make, attribute):
    """Everything a worker process receives must survive pickling."""
    obj = make()
    restored = pickle.loads(pickle.dumps(obj))
    assert getattr(restored, attribute) == getattr(obj, attribute)


# --- run_in_parallel itself -------------------------------------------
# _square/_raise_on_three MUST be module-level (not nested in a test
# function) -- multiprocessing needs to pickle them by reference,
# which only works for plain top-level functions. See
# arborist.parallel's own module docstring.

def _square(x):
    return x * x


def _raise_on_three(x):
    if x == 3:
        raise ValueError("boom")
    return x * x


def test_run_in_parallel_empty_tasks():
    assert run_in_parallel(_square, [], ncpus=1) == []
    assert run_in_parallel(_square, [], ncpus=3) == []


def test_run_in_parallel_rejects_bad_ncpus():
    with pytest.raises(ValueError):
        run_in_parallel(_square, [1, 2], ncpus=0)


def test_run_in_parallel_ncpus1_matches_plain_loop():
    tasks = list(range(6))
    assert run_in_parallel(_square, tasks, ncpus=1) == [_square(t) for t in tasks]


def test_run_in_parallel_multiprocess_matches_sequential_and_preserves_order():
    tasks = list(range(8))
    seq = run_in_parallel(_square, tasks, ncpus=1)
    par = run_in_parallel(_square, tasks, ncpus=3)
    assert par == seq == [_square(t) for t in tasks]


def test_run_in_parallel_ncpus_never_exceeds_task_count():
    # 1 task, ncpus=8 requested -- shouldn't error or hang spinning up
    # workers it has no work for.
    assert run_in_parallel(_square, [7], ncpus=8) == [49]


def test_run_in_parallel_on_result_callback_fires_in_task_order():
    tasks = list(range(5))
    seen = []
    run_in_parallel(_square, tasks, ncpus=1, on_result=lambda i, n, r: seen.append((i, n, r)))
    assert seen == [(i, 5, _square(i)) for i in tasks]


def test_run_in_parallel_on_result_callback_fires_in_task_order_multiprocess():
    tasks = list(range(5))
    seen = []
    run_in_parallel(_square, tasks, ncpus=2, on_result=lambda i, n, r: seen.append((i, n, r)))
    assert seen == [(i, 5, _square(i)) for i in tasks]


def test_run_in_parallel_propagates_exceptions_by_default():
    with pytest.raises(ValueError):
        run_in_parallel(_raise_on_three, list(range(5)), ncpus=1)


def test_run_in_parallel_catch_exceptions_isolates_one_bad_task():
    results = run_in_parallel(_raise_on_three, list(range(5)), ncpus=1, catch_exceptions=True)
    assert results[0] == 0
    assert results[1] == 1
    assert results[2] == 4
    assert isinstance(results[3], TaskError)
    assert isinstance(results[3].exc, ValueError)
    assert results[4] == 16


def test_run_in_parallel_catch_exceptions_isolates_one_bad_task_multiprocess():
    results = run_in_parallel(_raise_on_three, list(range(6)), ncpus=3, catch_exceptions=True)
    for i, r in enumerate(results):
        if i == 3:
            assert isinstance(r, TaskError)
            assert isinstance(r.exc, ValueError)
        else:
            assert r == i * i


# --- numba threads in worker processes ----------------------------------

def _numba_threads(_):
    return numba.get_num_threads()


def test_workers_use_one_numba_thread():
    """ncpus>1: each worker is pinned to one numba thread (no oversubscription)."""
    assert run_in_parallel(_numba_threads, [0, 1], ncpus=2) == [1, 1]


# --- Forest.evolve / save / load across processes -----------------------

def _evolved_signature(tree):
    """Accretion properties plus the full bound-mass history of every subhalo."""
    return sorted(
        (round(s.accretion_mass, 6), round(s.accretion_redshift, 6), str(s.status),
         tuple(np.round(np.asarray(s.bound_mass_history, dtype=float), 6)))
        for s in tree.subhalos
    )


@pytest.mark.slow
def test_forest_evolve_does_not_depend_on_ncpus(cosmology):
    def evolved(ncpus):
        forest = Forest.grow(cosmology, target_mass=1e12, n_trees=3,
                             resolution=_FAST_RESOLUTION, base_seed=11)
        return forest.evolve(PhysicsConfig(), base_seed=5, base_ad_seed=9, ncpus=ncpus)

    sequential, parallel = evolved(1), evolved(3)
    for t_seq, t_par in zip(sequential, parallel):
        assert _evolved_signature(t_seq) == _evolved_signature(t_par)


@pytest.mark.slow
def test_forest_save_load_round_trip_in_parallel(cosmology, tmp_path):
    forest = Forest.grow(cosmology, target_mass=1e12, n_trees=3,
                         resolution=_FAST_RESOLUTION, base_seed=3)
    forest.evolve(PhysicsConfig(), base_seed=1, base_ad_seed=2, ncpus=2)
    paths = forest.save(tmp_path, ncpus=2)
    assert [p.split("/")[-1] for p in paths] == ["tree_00000.h5", "tree_00001.h5", "tree_00002.h5"]

    from_dir = Forest.load(tmp_path, ncpus=2)
    from_list = Forest.load(paths[::-1], ncpus=1)
    assert len(from_dir) == 3
    for original, loaded in zip(forest, from_dir):
        assert _evolved_signature(original) == _evolved_signature(loaded)
    assert _evolved_signature(from_list[0]) == _evolved_signature(forest[2])


def test_forest_load_empty_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        Forest.load(tmp_path)
