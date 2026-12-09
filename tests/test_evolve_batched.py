"""
End-to-end tests of `evolve_tree` with the batched integrator: on a
grown tree, `integrator="batched"` must reproduce `integrator="scalar"`
(one scipy dopri5 call per subhalo) subhalo by subhalo.
"""

import numpy as np
import pytest

from arborist import build_cosmology
from arborist.config import PhysicsConfig, ResolutionConfig
from arborist.core.orbit_batch import HAVE_NUMBA
from arborist.evolve import evolve_tree
from arborist.grow import grow_tree

BACKENDS = ["numpy"] + (["numba"] if HAVE_NUMBA else [])
M0 = 2e11  # Msun/h: small enough to evolve in a few seconds


@pytest.fixture(scope="module")
def tree():
    cosmology = build_cosmology(h=0.7, Om0=0.286, Ob0=0.048, sigma8=0.82, ns=0.96)
    resolution = ResolutionConfig(leaf_mass_resolution=1e-3 * M0,
                                  disruption_mass_resolution=1e-4 * M0,
                                  spatial_resolution_kpc_h=1e-3)
    return grow_tree(cosmology, M0, resolution=resolution, seed=11, z0=0.0, zmax=20.0)


def _evolve(tree, release, **kwargs):
    """Evolve `tree` in place; return (status, mass history, position
    history) for every accreted subhalo."""
    evolve_tree(tree, physics=PhysicsConfig(), seed=5, ad_seed=6, release=release, **kwargs)
    return [(s.status, np.array(s.bound_mass_history), np.array(s.position_history))
            for s in tree.subhalos if s.bound_mass_history is not None]


@pytest.mark.parametrize("release", [False, True])
@pytest.mark.parametrize("backend", BACKENDS)
def test_batched_matches_scalar(tree, backend, release):
    expect = _evolve(tree, release, integrator="scalar")
    counts_expect = dict(tree.evolve_counts)
    got = _evolve(tree, release, integrator="batched", backend=backend)
    assert dict(tree.evolve_counts) == counts_expect
    assert len(got) == len(expect) > 10
    for (s1, m1, x1), (s2, m2, x2) in zip(got, expect):
        assert s1 is s2
        assert m1.shape == m2.shape
        np.testing.assert_allclose(m1, m2, rtol=1e-8)
        np.testing.assert_allclose(x1, x2, rtol=1e-6, atol=1e-6)  # kpc/h


def test_unknown_integrator_is_rejected(tree):
    with pytest.raises(ValueError):
        tree.evolve(integrator="leapfrog")
