"""
Tests for arborist.potentials.green.Green -- the Green & van den Bosch
(2019) tidally-stripped profile (see arborist_progress.md's "TidalTrack
scope"/"OPEN DESIGN QUESTION"/task-#13 sections for how this was
scoped, designed, and validated).

Deliberately NOT dependent on SatGen being importable (same convention
as tests/test_nfw.py, tests/test_orbit.py) -- the actual line-by-line
cross-check against SatGen's profiles.Green was done via an ad-hoc
script (not committed; see arborist_progress.md for the numbers:
structural quantities ~2e-5-7e-5, density/enclosed_mass ~1.6e-5-4.8e-5,
all consistent with the already-documented rho_crit constant-precision
residual, not a units bug).
"""

import numpy as np
import pytest

from arborist import build_cosmology
from arborist.potentials.green import Green

_M_ACC_PHYS = 1e9
_C_ACC = 15.0
_Z = 0.5
_H = 0.7


def _make_green(h=_H):
    cosmology = build_cosmology(h=h, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0)
    return Green(
        accretion_mass=_M_ACC_PHYS * h, accretion_concentration=_C_ACC,
        delta=200.0, z=_Z, cosmology=cosmology,
    )


def test_at_accretion_matches_the_frozen_infall_nfw_closely():
    """At fb=1 (no stripping yet), Green's DASH-interpolated
    enclosed_mass should closely track its own frozen infall-time NFW
    (the calibration is built to reduce to plain NFW at fb=1) -- not
    bit-identical, since one path is a closed form and the other an
    interpolated table, but close. Locks in ~1e-3 relative agreement,
    the level actually observed (see module docstring)."""
    g = _make_green()
    for r in (0.5, 1.0, 5.0, 10.0, g.rh * 0.5):
        m_green = g.enclosed_mass(r)
        m_nfw = g._nfw_infall.enclosed_mass(r)
        assert m_green == pytest.approx(m_nfw, rel=2e-3)


def test_update_mass_jsm_reduces_mass_and_recomputes_rmax():
    g = _make_green()
    Mh0, rmax0, Vmax0 = g.Mh, g.rmax, g.Vmax
    g.update_mass_jsm(0.5)
    assert g.Mh == pytest.approx(g.Minit * 0.5, rel=1e-10)
    assert g.Mh < Mh0
    # rmax/Vmax must have actually been RECOMPUTED (the whole point of
    # task #13's fix over SatGen's own stale update_mass path), not
    # left at their infall values.
    assert g.rmax != rmax0
    assert g.Vmax != Vmax0
    assert g.rmax < rmax0  # stripping shrinks r_max monotonically here


def test_repeated_stripping_is_monotonically_non_increasing():
    g = _make_green()
    fbs = [0.8, 0.5, 0.3, 0.1, 0.02]
    masses = [g.Mh]
    for fb in fbs:
        g.update_mass_jsm(fb)
        masses.append(g.Mh)
    assert np.all(np.diff(masses) <= 1e-6)


def test_bound_fraction_floored_at_dash_calibration_floor():
    g = _make_green()
    g.update_mass_jsm(1e-8)  # below the DASH grid's own floor (1e-5)
    assert g.fb == pytest.approx(1e-5, rel=1e-6)
    assert g.Mh == pytest.approx(g.Minit * 1e-5, rel=1e-6)


def test_concentration_and_minit_never_change():
    """Per the TidalTrack scope decision: concentration is frozen at
    accretion_concentration for a subhalo's whole life -- no
    "effective concentration" tracking."""
    g = _make_green()
    ch0, minit0 = g.ch, g.Minit
    for fb in (0.7, 0.3, 0.05):
        g.update_mass_jsm(fb)
    assert g.ch == ch0
    assert g.concentration == ch0
    assert g.Minit == minit0


def test_mass_property_is_an_alias_for_Mh():
    g = _make_green()
    assert g.mass == g.Mh
    g.update_mass_jsm(0.4)
    assert g.mass == g.Mh


def test_native_quantities_match_across_cosmologies_at_fixed_native_inputs():
    """Same claim tests/test_nfw.py locks in for NFW: at IDENTICAL
    native (kpc/h-argument) inputs -- same native accretion_mass, not
    the same PHYSICAL mass rescaled to native units by two different h
    (that's a different, larger native mass at larger h, and is
    exactly the false-h-invariance trap this project keeps re-catching
    -- see test_orbit.py's module docstring) -- density/enclosed_mass
    match exactly across different h, because no native method should
    accidentally read self.cosmology.h. Mirrors test_nfw.py's own
    test_native_quantities_match_across_cosmologies_at_fixed_native_inputs,
    which fixes mass_native identically across h for the same reason."""
    cosmology_hi = build_cosmology(h=0.7, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0)
    cosmology_lo = build_cosmology(h=0.5, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0)
    mass_native = 7e8  # Msun/h, IDENTICAL for both -- not physical-mass-derived
    g07 = Green(accretion_mass=mass_native, accretion_concentration=_C_ACC,
                delta=200.0, z=_Z, cosmology=cosmology_hi)
    g05 = Green(accretion_mass=mass_native, accretion_concentration=_C_ACC,
                delta=200.0, z=_Z, cosmology=cosmology_lo)
    r_native = 3.0
    assert g07.density(r_native) == pytest.approx(g05.density(r_native), rel=1e-10)
    assert g07.enclosed_mass(r_native) == pytest.approx(g05.enclosed_mass(r_native), rel=1e-10)


def test_circular_velocity_matches_the_general_v_circ_identity():
    """circular_velocity should equal sqrt(G*enclosed_mass(r)/r) exactly
    -- the general identity true for any spherical profile, and the
    reason (see class Notes) circular_velocity/sigma come out
    h-independent the same way NFW's do. NOT tested by comparing
    across different h at fixed PHYSICAL accretion mass -- that
    comparison is explicitly expected to differ (same root cause as
    test_nfw.py's own h^(1/3)-scaling regression test: changing h
    changes the real critical density, hence the physical halo itself,
    for a fixed physical input mass) -- see test_orbit.py's module
    docstring for the general "don't assert this" lesson this project
    has now hit three times."""
    from arborist.constants import G as _G

    g = _make_green()
    for r in (1.0, 5.0, g.rh * 0.3):
        expected = np.sqrt(_G * g.enclosed_mass(r) / r)
        assert g.circular_velocity(r) == pytest.approx(expected, rel=1e-12)


def test_fgrav_physical_and_density_physical_finite_and_attractive():
    g = _make_green()
    fR, fphi, fz = g.fgrav_physical(5.0, 0.0)
    assert fR < 0.0  # attractive
    assert fphi == 0.0
    assert g.density_physical(5.0) > 0.0
    assert g.tdyn_physical(5.0) > 0.0
    assert g.sigma_physical(5.0) > 0.0


def test_potential_is_finite_and_more_negative_closer_in():
    g = _make_green()
    phi_near = g.potential(1.0)
    phi_far = g.potential(20.0)
    assert phi_near < phi_far < 0.0


def test_repr_reports_key_quantities():
    g = _make_green()
    r = repr(g)
    assert "Green(" in r
    assert "fb=" in r


def test_tabulated_rmax_matches_the_exact_root_find():
    from arborist.potentials.green import _exact_log10_rmax_over_rh

    rng = np.random.default_rng(3)
    for _ in range(40):
        c = 10 ** rng.uniform(np.log10(3), np.log10(40))
        fb = 10 ** rng.uniform(-5, 0) if rng.random() < 0.6 else 1 - 10 ** rng.uniform(-8, -1)
        g = Green(1e10, c, delta=200.0, z=0.0, cosmology=build_cosmology(h=0.7, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0))
        g.update_mass_jsm(fb)
        exact = 10 ** _exact_log10_rmax_over_rh(g) * g.rh
        assert g.rmax == pytest.approx(exact, rel=1e-3)


def test_cached_profile_is_bit_identical_to_the_uncached_lookup():
    from arborist.potentials import green as G

    g = Green(1e10, 12.0, delta=200.0, z=0.0, cosmology=build_cosmology(h=0.7, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0))
    for fb in (1.0, 0.3, 0.3, 1e-3):
        g.update_mass_jsm(fb)
        for r in np.geomspace(1e-4, 2.0, 25) * g.rh:
            uncached = G._interp_from_grid(G._MASS_SPLINES, r / g.rh, g.log10fb, g.log10ch) * g.Minit
            assert g.enclosed_mass(r) == uncached
