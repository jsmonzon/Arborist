"""
Tests of the density profiles: `NFW` (its h-scaling contract against a
first-principles calculation), `Green` (the stripped profile and its DASH
tables) and `PackedPotentials` (the batched evaluation, which must equal the
scalar methods to round-off).
"""

import numpy as np
import pytest
from arborist import build_cosmology
from arborist.potentials.nfw import NFW
from arborist.potentials.green import Green
from arborist.potentials import green as green_module
from arborist.potentials.packed import PackedPotentials, dash_rows


# ----------------------------------------------------------------------
# NFW
# ----------------------------------------------------------------------

_M_PHYS = 1e12
_C = 10.0
_DELTA = 200.0
_Z_NFW = 0.0
_G_PHYS = 4.4985e-06  # kpc^3 Gyr^-2 Msun^-1 -- same constant nfw.py uses


def _make_halo(h, mass_native=None):
    cosmology = build_cosmology(h=h, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0)
    mass = mass_native if mass_native is not None else _M_PHYS * h
    return NFW(mass=mass, concentration=_C, delta=_DELTA, z=_Z_NFW, cosmology=cosmology)


def _independent_physical_nfw(M_phys, c, delta, z, cosmology):
    """
    An NFW halo's physical properties, computed from scratch (no kpc/h
    bookkeeping at all) as a cross-check independent of nfw.py's own
    implementation:

        rho_crit(z) = 3 H(z)^2 / (8 pi G)          [physical]
        r_delta = (3 M / (4 pi delta rho_crit))^(1/3)
        rs = r_delta / c ;  rmax = 2.163 rs
        rho_0 = delta*rho_crit/3 * c^3 / g(c),  g(x) = ln(1+x) - x/(1+x)
        M_enc(r) = 4 pi rho_0 rs^3 g(r/rs)
        Phi(r) = -4 pi G rho_0 rs^3 ln(1+r/rs) / r
        v_circ(r) = sqrt(G M_enc(r) / r)
    """
    H_kms_Mpc = cosmology.Hz(z)
    H_per_Gyr = H_kms_Mpc / 977.79222  # km/s/Mpc -> Gyr^-1
    rho_crit = 3.0 * H_per_Gyr**2 / (8.0 * np.pi * _G_PHYS)  # Msun/kpc^3

    def g(x):
        return np.log(1.0 + x) - x / (1.0 + x)

    rho_halo = delta * rho_crit
    r_delta = (3.0 * M_phys / (4.0 * np.pi * rho_halo)) ** (1.0 / 3.0)
    rs = r_delta / c
    rmax = 2.163 * rs
    rho0 = rho_halo / 3.0 * c**3 / g(c)

    def potential(r):
        return -4.0 * np.pi * _G_PHYS * rho0 * rs**3 / r * np.log(1.0 + r / rs)

    def vcirc(r):
        M_enc = 4.0 * np.pi * rho0 * rs**3 * g(r / rs)
        return np.sqrt(_G_PHYS * M_enc / r)

    return dict(r_delta=r_delta, rmax=rmax, vmax=vcirc(rmax), potential=potential, vcirc=vcirc)


def test_physical_quantities_match_independent_first_principles_calculation():
    """
    circular_velocity/potential/v_max, evaluated at a native radius
    R_native = R_phys * h, must match an NFW calculation built entirely
    from first principles (no kpc/h bookkeeping, no reuse of nfw.py's
    own code) -- this is the real content behind "no extra h correction
    is needed", checked against an independent implementation rather
    than against itself.
    """
    h = 0.7
    halo = _make_halo(h)
    ref = _independent_physical_nfw(_M_PHYS, _C, _DELTA, _Z_NFW, halo.cosmology)

    assert halo.r_max / h == pytest.approx(ref["rmax"], rel=1e-5)
    assert halo.v_max == pytest.approx(ref["vmax"], rel=1e-5)

    r_phys = 30.0
    r_native = r_phys * h
    assert halo.potential(r_native) == pytest.approx(ref["potential"](r_phys), rel=1e-4)
    assert halo.circular_velocity(r_native) == pytest.approx(ref["vcirc"](r_phys), rel=1e-5)


def test_physical_mass_differs_in_v_max_across_cosmologies_as_physics_predicts():
    """
    The tempting-but-wrong test: build the SAME physical mass under two
    different h and expect the same v_max. It's wrong because physical
    rho_crit(z) = 3 H(z)^2/(8 pi G) genuinely depends on h through
    H0 = 100 h km/s/Mpc -- a higher-h cosmology is physically denser at
    fixed z, so the same physical mass collapses to a smaller physical
    radius and reaches a HIGHER v_max. This test locks in that expected
    *disagreement*, scaled exactly as physics predicts
    (v_max ~ rho_crit(h)^(1/6)), so nobody re-introduces the wrong
    invariant-under-h assertion later.
    """
    h_hi, h_lo = 0.7, 0.5
    halo_hi = _make_halo(h_hi)
    halo_lo = _make_halo(h_lo)

    assert halo_hi.v_max != pytest.approx(halo_lo.v_max, rel=1e-3)

    predicted_ratio = (h_hi / h_lo) ** (1.0 / 3.0)  # rho_crit ~ h^2 => v_max ~ rho_crit^(1/6) = h^(1/3)
    assert halo_hi.v_max / halo_lo.v_max == pytest.approx(predicted_ratio, rel=1e-6)


def test_nfw_native_quantities_match_across_cosmologies():
    """
    Regression guard for the OTHER direction: native (kpc/h-argument)
    methods -- potential, circular_velocity, v_max, density,
    enclosed_mass, rhobar, fgrav, halo_radius, scale_radius, r_max --
    must depend only on the native mass/concentration/delta/z inputs
    and on Colossus's own h-invariant rho_c(z), never on
    `self.cosmology.h` directly. So for IDENTICAL native inputs, two
    halos built under different h cosmologies must come out with
    bit-for-bit-close identical values across the board. (This is a
    different, narrower claim than the two tests above, which hold
    PHYSICAL mass fixed instead of native mass -- see the module
    docstring.)
    """
    halo_hi = _make_halo(0.7, mass_native=1e12)
    halo_lo = _make_halo(0.5, mass_native=1e12)

    assert halo_hi.halo_radius == pytest.approx(halo_lo.halo_radius, rel=1e-10)
    assert halo_hi.scale_radius == pytest.approx(halo_lo.scale_radius, rel=1e-10)
    assert halo_hi.r_max == pytest.approx(halo_lo.r_max, rel=1e-10)
    assert halo_hi.v_max == pytest.approx(halo_lo.v_max, rel=1e-10)

    R = 30.0  # kpc/h
    assert halo_hi.density(R) == pytest.approx(halo_lo.density(R), rel=1e-10)
    assert halo_hi.enclosed_mass(R) == pytest.approx(halo_lo.enclosed_mass(R), rel=1e-10)
    assert halo_hi.rhobar(R) == pytest.approx(halo_lo.rhobar(R), rel=1e-10)
    assert halo_hi.potential(R) == pytest.approx(halo_lo.potential(R), rel=1e-10)
    assert halo_hi.circular_velocity(R) == pytest.approx(halo_lo.circular_velocity(R), rel=1e-10)

    fR_hi, fphi_hi, fz_hi = halo_hi.fgrav(R, 0.0)
    fR_lo, fphi_lo, fz_lo = halo_lo.fgrav(R, 0.0)
    assert fR_hi == pytest.approx(fR_lo, rel=1e-10)
    assert fphi_hi == pytest.approx(fphi_lo) == 0.0
    assert fz_hi == pytest.approx(fz_lo, rel=1e-10)


def test_physical_wrappers_match_native_methods_by_the_derived_h_power():
    """fgrav_physical = h * fgrav(R*h); tdyn_physical = tdyn(R*h) / h;
    sigma_physical = sigma(R*h) -- the derived h-correction each
    *_physical wrapper applies on top of the native method."""
    h = 0.7
    halo = _make_halo(h)
    r_phys = 42.0
    R_arb = r_phys * h

    fR_native, _, fz_native = halo.fgrav(R_arb, 0.0)
    fR_phys, _, fz_phys = halo.fgrav_physical(r_phys)
    assert fR_phys == pytest.approx(fR_native * h, rel=1e-10)
    assert fz_phys == pytest.approx(fz_native * h, rel=1e-10)

    assert halo.tdyn_physical(r_phys) == pytest.approx(halo.tdyn(R_arb) / h, rel=1e-10)
    assert halo.sigma_physical(r_phys) == pytest.approx(halo.sigma(R_arb), rel=1e-10)


def test_sigma_and_tdyn_positive():
    """Basic sanity: velocity dispersion and dynamical time stay
    positive across a wide radial range."""
    halo = _make_halo(0.7)
    r_phys = np.geomspace(0.1, 300.0, 50)
    assert np.all(np.array([halo.sigma_physical(r) for r in r_phys]) > 0)
    assert np.all(np.array([halo.tdyn_physical(r) for r in r_phys]) > 0)


# ----------------------------------------------------------------------
# Green & van den Bosch (2019) stripped profile
# ----------------------------------------------------------------------

_M_ACC_PHYS = 1e9
_C_ACC = 15.0
_Z_GREEN = 0.5
_H = 0.7


def _make_green(h=_H):
    cosmology = build_cosmology(h=h, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0)
    return Green(
        accretion_mass=_M_ACC_PHYS * h, accretion_concentration=_C_ACC,
        delta=200.0, z=_Z_GREEN, cosmology=cosmology,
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
    # rmax/Vmax must have been recomputed (SatGen's own update_mass
    # path leaves them at their infall values).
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


def test_green_native_quantities_match_across_cosmologies():
    """Same claim tests/test_nfw.py locks in for NFW: at IDENTICAL
    native (kpc/h-argument) inputs -- same native accretion_mass, not
    the same PHYSICAL mass rescaled to native units by two different h
    (that's a different, larger native mass at larger h, and is
    exactly the false-h-invariance trap this project keeps re-catching
    -- see test_orbit.py's module docstring) -- density/enclosed_mass
    match exactly across different h, because no native method should
    accidentally read self.cosmology.h. Mirrors test_nfw.py's own
    test_green_native_quantities_match_across_cosmologies,
    which fixes mass_native identically across h for the same reason."""
    cosmology_hi = build_cosmology(h=0.7, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0)
    cosmology_lo = build_cosmology(h=0.5, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0)
    mass_native = 7e8  # Msun/h, IDENTICAL for both -- not physical-mass-derived
    g07 = Green(accretion_mass=mass_native, accretion_concentration=_C_ACC,
                delta=200.0, z=_Z_GREEN, cosmology=cosmology_hi)
    g05 = Green(accretion_mass=mass_native, accretion_concentration=_C_ACC,
                delta=200.0, z=_Z_GREEN, cosmology=cosmology_lo)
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


# ----------------------------------------------------------------------
# PackedPotentials: many profiles at once
# ----------------------------------------------------------------------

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
