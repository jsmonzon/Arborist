"""
Tests of `arborist.concentration`: the Correa+15 and Ludlow+16 models
against independent implementations, and the `grow_tree` integration.
"""

import numpy as np
import pytest
from colossus.cosmology import cosmology as colossus_cosmology
from colossus.halo import concentration as colossus_concentration
from colossus.halo import mass_so

from arborist import ResolutionConfig, Tree, build_cosmology, grow_tree
from arborist.concentration import (
    ConcentrationConfig, Correa15Table, _ludlow_analytic_c, correa15_c200c, correa15_cvir,
)
from arborist.cosmology import build_deltac_interpolator


def _cosmology(name, H0, Om0, Ob0, sigma8, ns):
    return colossus_cosmology.setCosmology(
        name, dict(flat=True, H0=H0, Om0=Om0, Ob0=Ob0, sigma8=sigma8, ns=ns, relspecies=False),
        persistence="")


@pytest.fixture(scope="module")
def wmap5():
    return _cosmology("test_wmap5", 71.9, 0.258, 0.044, 0.796, 0.963)


@pytest.fixture(scope="module")
def planck13():
    return _cosmology("test_planck13", 67.1, 0.317, 0.050, 0.82344, 0.9624)


# -- Correa+15 -------------------------------------------------------

@pytest.mark.parametrize("which, A, z, commah", [
    ("wmap5", 887.0, 0.0, 7.66308),
    ("planck13", 880.0, 0.0, 9.250262507139139),
    ("wmap5", 887.0, 2.0, 4.26342),
])
def test_correa15_matches_commah(request, which, A, z, commah):
    """c_200c of a 1e12 Msun halo against the unit tests of Correa's own
    code (COMMAH v0.3). The ~1% residual is the power spectrum:
    COMMAH normalizes sigma_8 with cosmolopy's transfer function."""
    cosmology = request.getfixturevalue(which)
    c, _ = correa15_c200c(1e12 * cosmology.h, z, cosmology, A)
    assert float(c) == pytest.approx(commah, rel=0.02)


def test_correa15_does_not_depend_on_the_current_cosmology(wmap5, planck13):
    colossus_cosmology.setCurrent(planck13)
    a, _ = correa15_c200c(1e12 * wmap5.h, 0.0, wmap5)
    colossus_cosmology.setCurrent(wmap5)
    b, _ = correa15_c200c(1e12 * wmap5.h, 0.0, wmap5)
    assert float(a) == float(b)


def test_correa15_table_matches_direct_solution(planck13):
    rng = np.random.default_rng(0)
    m = 10 ** rng.uniform(7, 15, 200)
    z = rng.uniform(0, 8, 200)
    table = Correa15Table(planck13, A=880.0)
    np.testing.assert_allclose(table(m, z), correa15_cvir(m, z, planck13, 880.0), rtol=1e-3)


# -- Ludlow+16 -------------------------------------------------------

def test_ludlow16_analytic_matches_colossus(planck13, monkeypatch):
    """With the analytic collapsed mass history and M_200c (Delta = 200),
    the model is the one Colossus implements as 'ludlow16'."""
    colossus_cosmology.setCurrent(planck13)
    z_of_deltac = build_deltac_interpolator(planck13)
    monkeypatch.setattr(mass_so, "deltaVir", lambda z: np.full(np.shape(z), 200.0))
    m = 10.0 ** np.array([9.0, 12.0, 14.0, 9.0, 12.0, 14.0])
    z = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    c, ok = _ludlow_analytic_c(m, z, np.full(6, 10.0), planck13, 0.02, 650.0, z_of_deltac)
    expect = [colossus_concentration.concentration(mi, "200c", zi, model="ludlow16")
              for mi, zi in zip(m, z)]
    assert ok.all()
    np.testing.assert_allclose(c, expect, rtol=0.02)


# -- configuration ---------------------------------------------------

def test_config_validation():
    assert ConcentrationConfig.coerce(None).model == "zhao09"
    assert ConcentrationConfig.coerce("ludlow16").model == "ludlow16"
    with pytest.raises(ValueError):
        ConcentrationConfig(model="duffy08")
    with pytest.raises(ValueError):
        ConcentrationConfig(model="ludlow16", ludlow16_cmh="sometimes")


# -- grow_tree integration ---------------------------------------------

M0 = 2e11


@pytest.fixture(scope="module")
def trees():
    cosmology = build_cosmology(h=0.7, Om0=0.286, Ob0=0.048, sigma8=0.82, ns=0.96)
    resolution = ResolutionConfig(leaf_mass_resolution=1e-3 * M0,
                                  disruption_mass_resolution=1e-4 * M0)
    return {model: grow_tree(cosmology, M0, resolution=resolution, seed=3, concentration=model)
            for model in ("zhao09", "correa15", "ludlow16")}


@pytest.mark.slow
def test_every_model_shares_the_merger_history(trees):
    ref = trees["zhao09"]
    for tree in trees.values():
        assert len(tree) == len(ref)
        np.testing.assert_array_equal(tree.host.mass, ref.host.mass)
        for a, b in zip(tree.subhalos, ref.subhalos):
            np.testing.assert_array_equal(a.mass_history, b.mass_history)
            assert a.accretion_redshift == b.accretion_redshift


@pytest.mark.slow
@pytest.mark.parametrize("model", ["zhao09", "correa15", "ludlow16"])
def test_concentrations_are_finite_and_plausible(trees, model):
    tree = trees[model]
    c_host = tree.host.concentration[np.isfinite(tree.host.concentration)]
    assert np.all((c_host > 2) & (c_host < 40))
    for sub in tree.subhalos:
        assert np.all(np.isfinite(sub.concentration_history))
        assert sub.accretion_concentration == sub.concentration_history[0]
        assert 1.5 < sub.accretion_concentration < 60


@pytest.mark.slow
def test_models_differ(trees):
    c = {m: np.array([s.accretion_concentration for s in t.subhalos]) for m, t in trees.items()}
    assert not np.allclose(c["zhao09"], c["correa15"])
    assert not np.allclose(c["zhao09"], c["ludlow16"])


@pytest.mark.slow
def test_model_survives_save_load_and_regrow(trees, tmp_path):
    tree = trees["ludlow16"]
    path = tmp_path / "tree.h5"
    tree.save(str(path))
    loaded = Tree.load(str(path))
    assert loaded.concentration_config == tree.concentration_config
    regrown = tree.regrow()
    np.testing.assert_allclose(
        [s.accretion_concentration for s in regrown.subhalos],
        [s.accretion_concentration for s in tree.subhalos])
