"""
Tests for arborist.forest.Forest -- in particular, that Forest.grow's
ncpus parameter (arborist.parallel-backed multiprocessing) is an
embarrassingly-parallel BATCHING change only: given the same
base_seed, it must not change which trees you get. If this test ever
fails, treat it as a correctness regression in the parallelism, not a
tolerance to loosen.
"""

import pytest

from arborist import build_cosmology
from arborist.config import ResolutionConfig
from arborist.forest import Forest

# Same deliberately-coarse resolution as test_grow.py -- fast, not
# science-grade; this file is about ncpus not changing results, not
# about the physics itself.
_FAST_RESOLUTION = ResolutionConfig(
    leaf_mass_resolution=5e10, disruption_mass_resolution=5e7,
)


@pytest.fixture(scope="module")
def cosmology():
    return build_cosmology()


def _tree_signature(tree):
    """Cheap, order-independent fingerprint of a tree's contents --
    enough to catch ANY difference in what got grown, without
    depending on subhalos coming back in the same list order."""
    return sorted(
        (round(s.accretion_mass, 6), round(s.accretion_redshift, 6), s.order)
        for s in tree.subhalos
    )


def test_forest_grow_ncpus1_is_default_and_deterministic(cosmology):
    f1 = Forest.grow(cosmology, target_mass=1e12, n_trees=3, resolution=_FAST_RESOLUTION, base_seed=42)
    f2 = Forest.grow(cosmology, target_mass=1e12, n_trees=3, resolution=_FAST_RESOLUTION, base_seed=42, ncpus=1)
    assert len(f1.trees) == len(f2.trees) == 3
    for t1, t2 in zip(f1.trees, f2.trees):
        assert _tree_signature(t1) == _tree_signature(t2)


def test_forest_grow_ncpus_does_not_change_which_trees_you_get(cosmology):
    sequential = Forest.grow(
        cosmology, target_mass=1e12, n_trees=5, resolution=_FAST_RESOLUTION,
        base_seed=7, ncpus=1,
    )
    parallel = Forest.grow(
        cosmology, target_mass=1e12, n_trees=5, resolution=_FAST_RESOLUTION,
        base_seed=7, ncpus=3,
    )
    assert len(sequential.trees) == len(parallel.trees) == 5
    for t_seq, t_par in zip(sequential.trees, parallel.trees):
        assert len(t_seq) == len(t_par)
        assert _tree_signature(t_seq) == _tree_signature(t_par)


def test_forest_grow_ncpus_exceeding_n_trees_still_works(cosmology):
    # More workers requested than trees to grow -- shouldn't error or
    # hang spinning up workers with nothing to do (run_in_parallel
    # caps ncpus at len(tasks); this exercises that through Forest).
    forest = Forest.grow(
        cosmology, target_mass=1e12, n_trees=2, resolution=_FAST_RESOLUTION,
        base_seed=1, ncpus=8,
    )
    assert len(forest.trees) == 2


def test_forest_grow_unseeded_still_returns_n_trees(cosmology):
    forest = Forest.grow(
        cosmology, target_mass=1e12, n_trees=3, resolution=_FAST_RESOLUTION,
        base_seed=None, ncpus=2,
    )
    assert len(forest.trees) == 3
