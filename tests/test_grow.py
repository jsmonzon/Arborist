"""
Tests for arborist.grow -- actually growing a small tree and checking
the invariants that matter: it terminates, it's deterministic given a
seed, masses only decrease going into the past, and Tree.regrow()
reproduces the same tree.
"""

import numpy as np
import pytest

from arborist import build_cosmology, grow_tree
from arborist.config import ResolutionConfig
from arborist.core.subhalo import Status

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
