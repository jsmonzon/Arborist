"""
Tests of `arborist.potentials.packed`: the batched potential evaluation
must reproduce the scalar `NFW` and `Green` methods to round-off.
"""

import numpy as np
import pytest

from arborist import build_cosmology
from arborist.potentials import green as green_module
from arborist.potentials.green import Green
from arborist.potentials.nfw import NFW
from arborist.potentials.packed import PackedPotentials, dash_rows

H = 0.7


@pytest.fixture(scope="module")
def cosmology():
    return build_cosmology(h=H, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0)


@pytest.fixture(scope="module")
def potentials(cosmology):
    rng = np.random.default_rng(1)
    pots = [NFW(1e12, 10.0, 200.0, 0.5, cosmology), NFW(3e10, 14.0, 200.0, 2.0, cosmology)]
    for _ in range(25):
        g = Green(10 ** rng.uniform(8, 11), rng.uniform(2, 35), 200.0,
                  rng.uniform(0, 3), cosmology)
        g.update_mass_jsm(10 ** rng.uniform(-4.9, -0.01))
        pots.append(g)
    pots.append(Green(1e10, 12.0, 200.0, 0.0, cosmology))  # unstripped, fb = 1
    return pots


def test_dash_rows_match_each_slice_spline():
    rng = np.random.default_rng(0)
    # include points outside the tabulated (f_b, c_s) range: both must clamp
    log10fb = np.concatenate([rng.uniform(-5, 0, 40), [-6.0, 0.3]])
    log10cs = np.concatenate([rng.uniform(0, 1.6, 40), [-0.2, 1.9]])
    mass_rows, sigma_rows = dash_rows(log10fb, log10cs)
    for j in range(green_module._N_R):
        expect_m = green_module._MASS_SPLINES[j].ev(log10fb, log10cs)
        expect_s = green_module._SIGMA_SPLINES[j].ev(log10fb, log10cs)
        np.testing.assert_allclose(mass_rows[:, j], expect_m, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(sigma_rows[:, j], expect_s, rtol=1e-13, atol=1e-15)


def test_radial_terms_match_scalar_methods(potentials):
    rng = np.random.default_rng(2)
    packed = PackedPotentials(potentials, H)
    which = rng.integers(0, len(potentials), 3000)
    r = 10 ** rng.uniform(-4, 3, 3000)  # physical kpc, inside and outside the DASH range
    g_r, rho, sigma = packed.radial_terms(r, which)
    for k in range(0, 3000, 7):
        p, rk = potentials[which[k]], r[k]
        assert g_r[k] == pytest.approx(p.fgrav_physical(rk, 0.0)[0], rel=1e-13)
        assert rho[k] == pytest.approx(p.density_physical(rk), rel=1e-13)
        assert sigma[k] == pytest.approx(p.sigma_physical(rk), rel=1e-13)


def test_green_rows_are_cached_per_mass_state(cosmology):
    g = Green(1e10, 10.0, 200.0, 0.0, cosmology)
    g.update_mass_jsm(0.3)
    PackedPotentials([g], H)
    rows = g._dash_rows
    PackedPotentials([g], H)
    assert g._dash_rows is rows  # unchanged mass: reused
    g.update_mass_jsm(0.1)
    packed = PackedPotentials([g], H)
    assert g._dash_rows is not rows  # new mass: recomputed
    np.testing.assert_allclose(packed.mass_rows[0], dash_rows([g.log10fb], [g.log10ch])[0][0])


def test_non_spherical_potential_is_rejected():
    class Flattened:
        is_spherical = False

    with pytest.raises(TypeError):
        PackedPotentials([Flattened()], H)
