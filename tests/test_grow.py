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


# ---- per-cosmology tables (2026-12-19 speed-up) ---------------------------

def test_sigma_table_matches_colossus():
    """`SigmaTable` replaces scalar Colossus sigma calls in every P08
    step; it must agree with them to well below the P08 fit's accuracy."""
    from colossus.lss import peaks

    from arborist import build_cosmology
    from arborist.cosmology import SigmaTable

    cosmology = build_cosmology()
    table = SigmaTable.get(cosmology)
    assert SigmaTable.get(cosmology) is table  # cached per cosmology
    rng = np.random.default_rng(0)
    for M in 10 ** rng.uniform(3.0, 15.5, 300):
        R = peaks.lagrangianR(M)
        assert table.sigma(M) == pytest.approx(cosmology.sigma(R, z=0.0), rel=1e-6)
        assert table.dlnsigma_dlnR(M) == pytest.approx(
            cosmology.sigma(R, z=0.0, derivative=True), abs=1e-6)
    # array path agrees with the scalar path
    Ms = 10 ** rng.uniform(3.0, 15.5, 50)
    np.testing.assert_allclose(table.sigma(Ms), [table.sigma(float(m)) for m in Ms], rtol=1e-14)


def test_deltac_table_round_trips_z_of_W():
    """W(z) from the table inverts z(W) to float rounding, so each P08
    step starts exactly where the previous one ended."""
    from arborist import build_cosmology
    from arborist.cosmology import build_deltac_interpolator, deltac, deltac_from_table

    cosmology = build_cosmology()
    z_of_W = build_deltac_interpolator(cosmology)
    for W in np.linspace(deltac(cosmology, 0.0), deltac(cosmology, 20.0), 200):
        assert deltac_from_table(cosmology, float(z_of_W(W))) == pytest.approx(W, rel=1e-12)
    for z in np.linspace(0.0, 20.0, 200):
        assert deltac_from_table(cosmology, z) == pytest.approx(deltac(cosmology, z), rel=1e-6)
    # clamped like the interp1d it replaced
    assert float(z_of_W(0.0)) == pytest.approx(0.0)
    assert np.shape(z_of_W(np.array([2.0, 3.0]))) == (2,)


def test_interp_scalar_is_np_interp():
    """`interp_scalar` (the NumPy-free lookup used once or more per P08
    step) gives exactly np.interp's value, edges and clamping included."""
    from arborist.cosmology import interp_scalar

    rng = np.random.default_rng(3)
    xs = np.sort(rng.uniform(-5.0, 5.0, 200))
    ys = rng.normal(size=200)
    xl, yl = xs.tolist(), ys.tolist()
    queries = np.concatenate([rng.uniform(-6.0, 6.0, 2000), xs, [xs[0], xs[-1], -1e9, 1e9]])
    for q in queries:
        assert interp_scalar(float(q), xl, yl) == float(np.interp(q, xs, ys))
    assert np.isnan(interp_scalar(float("nan"), xl, yl))


def test_tree_len_does_not_build_the_subhalo_list(monkeypatch):
    """`len(tree)` is O(1): grow_tree calls it after every branch, and
    building `tree.subhalos` there made growth O(N^2) in total."""
    from arborist import build_cosmology, grow_tree
    from arborist.core.tree import Tree

    tree = grow_tree(build_cosmology(), 1e12,
                     ResolutionConfig(leaf_mass_resolution=1e9, disruption_mass_resolution=1e9), seed=5)
    n = len(tree.subhalos)
    monkeypatch.setattr(Tree, "subhalos", property(lambda self: (_ for _ in ()).throw(AssertionError)))
    assert len(tree) == n
