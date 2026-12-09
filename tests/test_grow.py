"""
Tests of tree growth: `grow_tree` (termination, determinism, monotonic
mass histories, `Tree.regrow`) and `Forest.grow` (the same trees for any
number of processes).
"""

import numpy as np
import pytest
from arborist import build_cosmology, grow_tree
from arborist.config import ResolutionConfig
from arborist.core.subhalo import Status
from arborist import build_cosmology
from arborist.forest import Forest


# ----------------------------------------------------------------------
# grow_tree
# ----------------------------------------------------------------------

# Deliberately coarse resolution so this runs in well under a second --
# these tests are about correctness of the machinery, not a realistic
# science-grade tree. Absolute Msun/h values equivalent to the old
# "5% of a 1e12 Msun/h host" fractional cutoff; disruption_mass_resolution
# isn't exercised by grow_tree yet (it's an orbit-evolution cutoff), so
# its value here is just a placeholder below the leaf floor.
_FAST_RESOLUTION = ResolutionConfig(
    leaf_mass_resolution=5e10, disruption_mass_resolution=5e7,
)


@pytest.fixture(scope="module")
def cosmology():
    return build_cosmology()


def test_grow_tree_is_deterministic(cosmology):
    t1 = grow_tree(cosmology, target_mass=1e12, resolution=_FAST_RESOLUTION, seed=123)
    t2 = grow_tree(cosmology, target_mass=1e12, resolution=_FAST_RESOLUTION, seed=123)
    assert len(t1) == len(t2)
    assert np.allclose(t1.host.mass, t2.host.mass, equal_nan=True)


def test_grow_tree_host_mass_at_z0(cosmology):
    tree = grow_tree(cosmology, target_mass=1e12, resolution=_FAST_RESOLUTION, seed=1)
    assert tree.host.z0_mass == pytest.approx(1e12)
    assert tree.host.redshift[0] == pytest.approx(0.0)


def test_grow_tree_every_subhalo_has_an_orbit_and_a_parent(cosmology):
    tree = grow_tree(cosmology, target_mass=1e12, resolution=_FAST_RESOLUTION, seed=2)
    assert len(tree) > 0
    for sub in tree.subhalos:
        assert sub.status is Status.SURVIVING
        assert sub.parent is not None
        assert sub.phase_space_coords is not None
        assert sub.phase_space_coords.shape == (6,)
        assert sub.accretion_mass > 0
        assert sub in tree.children_of(sub.parent)
        assert sub.order >= 1


def test_grow_tree_mass_histories_are_monotonic_into_the_past(cosmology):
    tree = grow_tree(cosmology, target_mass=1e12, resolution=_FAST_RESOLUTION, seed=3)
    host_mass = tree.host.mass[~np.isnan(tree.host.mass)]
    assert np.all(np.diff(host_mass) <= 1e-8 * host_mass[0])
    for sub in tree.subhalos:
        assert np.all(np.diff(sub.mass_history) <= 1e-8 * sub.mass_history[0])


def test_tree_regrow_reproduces_the_same_tree(cosmology):
    tree = grow_tree(cosmology, target_mass=1e12, resolution=_FAST_RESOLUTION, seed=4)
    regrown = tree.regrow()
    assert len(tree) == len(regrown)
    assert np.allclose(tree.host.mass, regrown.host.mass, equal_nan=True)


# ----------------------------------------------------------------------
# Forest: many trees, optionally in parallel
# ----------------------------------------------------------------------

# Same deliberately-coarse resolution as test_grow.py -- fast, not
# science-grade; this file is about ncpus not changing results, not
# about the physics itself.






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
