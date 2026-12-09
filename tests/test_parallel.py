"""
Tests for arborist.parallel: picklability of the objects worker
processes need (cosmology, ResolutionConfig, ParkinsonParams,
PhysicsConfig -- referenced by name in arborist.parallel's own module
docstring), and run_in_parallel's ncpus=1-vs->1 equivalence, ordering,
on_result callback, and catch_exceptions isolation.

Forest.grow(ncpus=...) itself -- the thing that actually matters
scientifically (parallelizing must not change which trees you get) --
is covered separately in test_forest.py.
"""

import pickle

import pytest

from arborist import build_cosmology
from arborist.config import PhysicsConfig, ResolutionConfig
from arborist.grow import ParkinsonParams
from arborist.parallel import TaskError, run_in_parallel

_FAST_RESOLUTION = ResolutionConfig(
    leaf_mass_resolution=5e10, disruption_mass_resolution=5e7,
)


@pytest.fixture(scope="module")
def cosmology():
    return build_cosmology()


# --- picklability of what Forest.grow / projects/*/run.py hand to workers --

def test_cosmology_is_picklable(cosmology):
    restored = pickle.loads(pickle.dumps(cosmology))
    assert restored.h == cosmology.h


def test_resolution_config_is_picklable():
    restored = pickle.loads(pickle.dumps(_FAST_RESOLUTION))
    assert restored.leaf_mass_resolution == _FAST_RESOLUTION.leaf_mass_resolution
    assert restored.disruption_mass_resolution == _FAST_RESOLUTION.disruption_mass_resolution


def test_parkinson_params_is_picklable():
    p = ParkinsonParams()
    restored = pickle.loads(pickle.dumps(p))
    assert restored.G0 == p.G0
    assert restored.gamma1 == p.gamma1


def test_physics_config_is_picklable():
    p = PhysicsConfig()
    restored = pickle.loads(pickle.dumps(p))
    assert restored.beta_DF == p.beta_DF
    assert restored.alpha_mode == p.alpha_mode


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
