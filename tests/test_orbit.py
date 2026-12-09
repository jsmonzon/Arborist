"""
Tests for arborist.core.orbit.Orbit -- the ODE integrator ported from
SatGen's orbit.py (gravity + Chandrasekhar dynamical friction; see
arborist_progress.md's "Next planned step"/"Orbit integration backend"
sections for how this was scoped and validated).

Deliberately NOT dependent on SatGen being importable (same convention
as tests/test_nfw.py) -- the actual line-by-line cross-check against
SatGen's orbit.py/profiles.fDF was done via an ad-hoc script (not
committed; see arborist_progress.md for the numbers: density_physical
~2e-5-7e-5, DF acceleration ~8e-6, full 3 Gyr trajectory with DF
~3-4e-5, all consistent with the already-documented rho_crit
constant-precision residual, not a units bug).

IMPORTANT (read before adding an h-scaling test here): unlike NFW's
INSTANTANEOUS structural quantities (density, mass, potential, v_max --
see test_nfw.py), there is no meaningful h-invariance claim for a full
orbit integration, in EITHER the "same physical initial conditions"
sense or the "same native initial conditions" sense:

  - Same PHYSICAL host mass at different h gives a genuinely different
    physical halo (see test_nfw.py's own
    test_physical_mass_differs_in_v_max_across_cosmologies_as_physics_predicts) --
    so the orbits are correctly expected to differ.
  - Same NATIVE inputs (same numeric R/mass in kpc/h, Msun/h) at
    different h correspond to a DIFFERENT physical starting radius
    (R_phys = R_native/h) and a different physical DF density
    (rho_phys = rho_native * h^2) -- so these orbits are correctly
    expected to differ too, even though the native NFW *structure*
    itself is h-invariant at fixed native inputs (test_nfw.py again).

Both were checked numerically while writing these tests and both
diverge substantially, confirming this isn't a case where "no
h-correction needed" applies -- h genuinely sets the physical scale of
time evolution, full stop. Don't reintroduce either version of this
assumption; validate Orbit's h-handling by comparing a PHYSICAL problem
against SatGen's own physical-unit code instead (as above).
"""

import numpy as np
import pytest

from arborist import build_cosmology
from arborist.potentials.nfw import NFW
from arborist.core.orbit import Orbit

_M_HOST_PHYS = 1e12
_C = 10.0
_Z = 0.0
_H = 0.7


def _make_host(h=_H):
    cosmology = build_cosmology(h=h, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0)
    return NFW(mass=_M_HOST_PHYS * h, concentration=_C, delta=200.0, z=_Z, cosmology=cosmology)


def _initial_xv(h=_H):
    # R,z native (kpc/h); VR,Vphi,Vz physical (kpc/Gyr) -- an eccentric-ish
    # orbit with real angular momentum, chosen arbitrarily but fixed.
    return np.array([100.0 * h, 0.3, 20.0 * h, 10.0, 120.0, 5.0])


def _energy_and_L(orbit, potential, h):
    """Specific orbital energy [(kpc/Gyr)^2] and |L| [kpc (kpc/Gyr)],
    both genuinely physical, from an Orbit's current (native) xv."""
    R, phi, z, VR, Vphi, Vz = orbit.xv
    # potential() is h-independent when fed the object's own native
    # (kpc/h) coordinates directly -- see NFW's class Notes.
    E = 0.5 * (VR**2 + Vphi**2 + Vz**2) + potential.potential(R, z)
    R_phys, z_phys = R / h, z / h
    x, y = R_phys * np.cos(phi), R_phys * np.sin(phi)
    vx = VR * np.cos(phi) - Vphi * np.sin(phi)
    vy = VR * np.sin(phi) + Vphi * np.cos(phi)
    L = float(np.linalg.norm(np.cross([x, y, z_phys], [vx, vy, Vz])))
    return float(E), L


def test_pure_gravity_conserves_energy_and_angular_momentum():
    host = _make_host()
    orbit = Orbit(_initial_xv(), potential=host)
    E0, L0 = _energy_and_L(orbit, host, _H)
    for _ in range(8):
        orbit.integrate(0.3, mass=None)
    E1, L1 = _energy_and_L(orbit, host, _H)
    assert E1 == pytest.approx(E0, rel=1e-4)
    assert L1 == pytest.approx(L0, rel=1e-4)


def test_dynamical_friction_dissipates_energy_and_angular_momentum():
    host = _make_host()
    m_sat_native = 1e9 * _H
    orbit = Orbit(_initial_xv(), potential=host)
    Es, Ls = [], []
    for _ in range(10):
        E, L = _energy_and_L(orbit, host, _H)
        Es.append(E)
        Ls.append(L)
        orbit.integrate(0.3, mass=m_sat_native)
    # Chandrasekhar dynamical friction is a drag force: it can only
    # remove orbital energy and angular momentum, never add either.
    assert np.all(np.diff(Es) <= 1e-6), "energy should be monotonically non-increasing under DF"
    assert np.all(np.diff(Ls) <= 1e-6), "|L| should be monotonically non-increasing under DF"
    assert Es[-1] < Es[0] - 1e-3, "DF should have measurably reduced orbital energy over 3 Gyr"
    assert Ls[-1] < Ls[0] * 0.99, "DF should have measurably reduced angular momentum over 3 Gyr"


def test_mass_parameter_actually_toggles_dynamical_friction():
    host = _make_host()
    o_nodf = Orbit(_initial_xv(), potential=host)
    o_withdf = Orbit(_initial_xv(), potential=host)
    for _ in range(5):
        o_nodf.integrate(0.3, mass=None)
        o_withdf.integrate(0.3, mass=1e9 * _H)
    assert not np.allclose(o_nodf.xv, o_withdf.xv, rtol=1e-3)


def test_spherical_and_axisymmetric_paths_agree():
    """For a spherical host, the plane-reduced fast path and the
    general 6D fallback solve the SAME physics (see Orbit's module
    docstring for why this is exact, not approximate) -- so, run on
    identical initial conditions, they must agree. phi is compared
    modulo 2*pi since the two paths parametrize the azimuthal angle
    differently."""
    host = _make_host()
    xv0 = _initial_xv()
    m_sat_native = 1e9 * _H

    o_fast = Orbit(xv0.copy(), potential=host)
    o_general = Orbit(xv0.copy(), potential=host)
    for _ in range(6):
        o_fast.integrate(0.4, mass=m_sat_native)  # dispatches via is_spherical
        o_general._integrate_axisymmetric_3d(0.4, mass=m_sat_native)  # force the general path

    assert o_fast.xv[0] == pytest.approx(o_general.xv[0], rel=1e-4)  # R
    assert o_fast.xv[2] == pytest.approx(o_general.xv[2], rel=1e-4)  # z
    assert o_fast.xv[3] == pytest.approx(o_general.xv[3], rel=1e-3)  # VR
    assert o_fast.xv[4] == pytest.approx(o_general.xv[4], rel=1e-3)  # Vphi
    assert o_fast.xv[5] == pytest.approx(o_general.xv[5], rel=1e-3)  # Vz
    dphi = (o_fast.xv[1] - o_general.xv[1] + np.pi) % (2 * np.pi) - np.pi
    assert dphi == pytest.approx(0.0, abs=1e-4)


def test_integrate_requires_a_potential():
    orbit = Orbit(_initial_xv(), potential=None)
    with pytest.raises(ValueError):
        orbit.integrate(0.1)


def test_is_spherical_cached_from_potential():
    host = _make_host()
    orbit = Orbit(_initial_xv(), potential=host)
    assert orbit.is_spherical is True
    assert Orbit(_initial_xv(), potential=None).is_spherical is False


def test_repr_reports_mode():
    host = _make_host()
    orbit = Orbit(_initial_xv(), potential=host)
    assert "spherical-1D" in repr(orbit)
