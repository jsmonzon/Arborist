"""
Tests for arborist.potentials.nfw.NFW -- specifically the h-scaling
contract documented in the class's Notes: potential/circular_velocity/
v_max/sigma (and the *_physical methods) are computed directly from the
h-scaled (Msun/h, kpc/h) mass/radius convention with NO extra h
correction needed, because that correction already cancels against
Colossus's own h-invariant `rho_c(z)` convention; density/enclosed_mass/
rhobar/fgrav (native, kpc/h-argument methods) do NOT get this free pass
and are genuinely h-scaled.

IMPORTANT PHYSICS NOTE (read before changing these tests): "no extra h
correction needed" is a claim about self-consistent unit bookkeeping
*within one fixed cosmology*. It is emphatically NOT a claim that a
halo of some fixed PHYSICAL mass has the same v_max regardless of which
h you build it in. Changing h at fixed Om0/Ode0 changes the actual
physical H0 = 100*h km/s/Mpc, which changes the physical critical
density rho_crit(z) = 3 H(z)^2 / (8 pi G), which changes the physical
size of a halo of fixed physical mass defined at delta*rho_crit(z) --
and hence its v_max. A higher-h cosmology has a denser critical
density, so the same physical mass is packed into a smaller physical
radius and reaches a HIGHER v_max. This is real physics (confirmed
against an independent from-first-principles calculation below, and
against a direct analytic scaling argument), not a bug -- an earlier
version of this test file asserted the opposite (same physical mass,
different h => same v_max) and that assertion was simply wrong; it has
been replaced with the two tests below that check what the class
Notes actually promise.

Self-contained regression guard for a real bug caught during
development: a naive port of SatGen's fgrav formula, fed an h-scaled
radius without correction, came out 1/h - 1 (~43% at h=0.7) too large
-- see nfw.py's class Notes and arborist_progress.md for the full
derivation. Doesn't depend on the sibling SatGen repo (that cross-check
lives in scripts/validate_against_satgen.py); this only checks
Arborist's own code is internally consistent with the physics it
claims, using an independent from-first-principles NFW calculation
where useful.
"""

import numpy as np
import pytest

from arborist import build_cosmology
from arborist.potentials.nfw import NFW

_M_PHYS = 1e12
_C = 10.0
_DELTA = 200.0
_Z = 0.0
_G_PHYS = 4.4985e-06  # kpc^3 Gyr^-2 Msun^-1 -- same constant nfw.py uses


def _make_halo(h, mass_native=None):
    cosmology = build_cosmology(h=h, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0)
    mass = mass_native if mass_native is not None else _M_PHYS * h
    return NFW(mass=mass, concentration=_C, delta=_DELTA, z=_Z, cosmology=cosmology)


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
    ref = _independent_physical_nfw(_M_PHYS, _C, _DELTA, _Z, halo.cosmology)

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


def test_native_quantities_match_across_cosmologies_at_fixed_native_inputs():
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
