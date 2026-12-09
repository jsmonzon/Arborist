"""
Tests of constrained merger trees (`arborist.constraints`): the
conditioned main branch lands exactly on its pin, the forced satellite is
in the tree with the requested mass and redshift, and the constraint is
reproducible and survives saving. The statistical comparison with brute
force is in benchmarks/constrained_vs_bruteforce.py.
"""

import dataclasses

import numpy as np
import pytest

from arborist import ResolutionConfig, Tree, build_cosmology, grow_tree
from arborist.constraints import MergerConstraint, grow_pinned_main_branch
from arborist.cosmology import build_deltac_interpolator
from arborist.grow import ParkinsonParams, _JuresTable

M0 = 2e11
LEAF = 1e9
SAT = MergerConstraint(satellite_mass=2e10, redshift=0.5, n_pilot=60)


@pytest.fixture(scope="module")
def cosmology():
    return build_cosmology(h=0.7, Om0=0.286, Ob0=0.048, sigma8=0.82, ns=0.96)


@pytest.fixture(scope="module")
def resolution():
    return ResolutionConfig(leaf_mass_resolution=LEAF, disruption_mass_resolution=LEAF / 10)


@pytest.fixture(scope="module")
def tree(cosmology, resolution):
    return grow_tree(cosmology, M0, resolution=resolution, seed=4, constraint=SAT)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_pinned_main_branch_lands_on_its_pin(cosmology, seed):
    params = ParkinsonParams()
    np.random.seed(seed)
    M_pin, z_pin = 0.7 * M0, 0.5
    M, z, children, diag = grow_pinned_main_branch(
        cosmology, params, _JuresTable.build(params), build_deltac_interpolator(cosmology),
        M0, 0.0, M_pin, z_pin, LEAF, 0.04 * LEAF)
    assert (M[-1], z[-1]) == (M_pin, z_pin)
    assert np.all(np.diff(M) <= 0)          # masses only decrease into the past
    assert np.all(M >= M_pin)               # never below the pin
    assert np.all(np.diff(z) > 0)
    assert all(m > LEAF for m, _ in children)
    # mass is conserved: what the branch lost went into resolved
    # progenitors or below-resolution accretion
    assert sum(m for m, _ in children) <= M0 - M_pin + 1.0


@pytest.mark.slow
def test_tree_contains_the_forced_satellite(tree):
    sat = tree.constrained_subhalo
    assert sat is not None and sat.order == 1 and sat.parent is tree.host
    assert sat.accretion_mass == pytest.approx(SAT.satellite_mass, rel=1e-6)
    dz = np.diff(tree.host.redshift).max()
    assert abs(sat.accretion_redshift - SAT.redshift) <= dz
    host_mass = tree.merger_constraint.host_mass
    assert 2 * SAT.satellite_mass < host_mass < M0
    assert tree.host.mass[0] == pytest.approx(M0)


@pytest.mark.slow
def test_constraint_is_reproducible_and_does_not_mutate_the_callers(cosmology, resolution, tree):
    assert SAT.host_mass is None
    again = grow_tree(cosmology, M0, resolution=resolution, seed=4, constraint=SAT)
    assert again.merger_constraint.host_mass == tree.merger_constraint.host_mass
    np.testing.assert_array_equal(again.host.mass, tree.host.mass)
    regrown = tree.regrow()
    np.testing.assert_array_equal(regrown.host.mass, tree.host.mass)
    assert regrown.constrained_subhalo.accretion_mass == tree.constrained_subhalo.accretion_mass


@pytest.mark.slow
def test_constraint_survives_save_and_load(tree, tmp_path):
    path = str(tmp_path / "tree.h5")
    tree.save(path)
    loaded = Tree.load(path)
    assert dataclasses.asdict(loaded.merger_constraint) == dataclasses.asdict(tree.merger_constraint)
    i = tree.subhalos.index(tree.constrained_subhalo)
    assert loaded.constrained_subhalo is loaded.subhalos[i]


@pytest.mark.parametrize("bad", [
    dict(satellite_mass=2e10, redshift=0.0),     # at z0
    dict(satellite_mass=2e10, redshift=25.0),    # beyond zmax
    dict(satellite_mass=5e8, redshift=0.5),      # below the leaf mass
    dict(satellite_mass=1.5e11, redshift=0.5),   # more than half the host
])
def test_impossible_constraints_are_rejected(cosmology, resolution, bad):
    with pytest.raises(ValueError):
        grow_tree(cosmology, M0, resolution=resolution, seed=1, constraint=MergerConstraint(**bad))
