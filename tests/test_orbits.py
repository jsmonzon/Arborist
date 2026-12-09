"""
Tests of orbit integration: the scalar reference `Orbit` and the batched
`integrate_orbits` (agreement with the reference orbit by orbit, NumPy vs
numba, independence from batch composition, conservation laws, dynamical
friction, circular and radial orbits).
"""

import numpy as np
import pytest
from arborist import build_cosmology
from arborist.potentials.nfw import NFW
from arborist.core.orbit import Orbit
from arborist.core.orbit_batch import HAVE_NUMBA, integrate_orbits
from arborist.potentials.green import Green


# ----------------------------------------------------------------------
# Orbit: one orbit, scipy DOPRI5 (the reference)
# ----------------------------------------------------------------------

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


def _orbit_energy_and_L(orbit, potential, h):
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
    E0, L0 = _orbit_energy_and_L(orbit, host, _H)
    for _ in range(8):
        orbit.integrate(0.3, mass=None)
    E1, L1 = _orbit_energy_and_L(orbit, host, _H)
    assert E1 == pytest.approx(E0, rel=1e-4)
    assert L1 == pytest.approx(L0, rel=1e-4)


def test_dynamical_friction_dissipates_energy_and_angular_momentum():
    host = _make_host()
    m_sat_native = 1e9 * _H
    orbit = Orbit(_initial_xv(), potential=host)
    Es, Ls = [], []
    for _ in range(10):
        E, L = _orbit_energy_and_L(orbit, host, _H)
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


# ----------------------------------------------------------------------
# integrate_orbits: many orbits at once
# ----------------------------------------------------------------------

H = 0.7
BACKENDS = ["numpy"] + (["numba"] if HAVE_NUMBA else [])


@pytest.fixture(scope="module")
def cosmology():
    return build_cosmology(h=H, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0)


@pytest.fixture(scope="module")
def host(cosmology):
    return NFW(1e12, 10.0, 200.0, 0.0, cosmology)


@pytest.fixture(scope="module")
def batch(cosmology, host):
    """300 orbits: 200 in the host NFW, 100 in 15 different stripped
    Green parents; every 5th orbit without dynamical friction."""
    rng = np.random.default_rng(3)
    parents = []
    for _ in range(15):
        g = Green(10 ** rng.uniform(10, 11.5), rng.uniform(5, 20), 200.0,
                  rng.uniform(0, 2), cosmology)
        g.update_mass_jsm(10 ** rng.uniform(-3, 0))
        parents.append(g)
    n = 300
    pots = [host if i < 200 else parents[rng.integers(len(parents))] for i in range(n)]
    xv = np.empty((n, 6))
    for i, p in enumerate(pots):
        r_vir = p.halo_radius if isinstance(p, NFW) else p.rh
        xv[i] = [rng.uniform(0.05, 1.0) * r_vir, rng.uniform(0, 2 * np.pi),
                 rng.uniform(-0.5, 0.5) * r_vir, *rng.normal(0, 100, 3)]
    masses = 10 ** rng.uniform(8, 10.5, n)
    masses[::5] = np.nan
    return xv, pots, masses


def _positions(xv):
    return np.stack([xv[:, 0] * np.cos(xv[:, 1]), xv[:, 0] * np.sin(xv[:, 1]), xv[:, 2]], axis=1)


def _velocities(xv):
    R, phi, z, VR, Vphi, Vz = xv.T
    return np.stack([VR * np.cos(phi) - Vphi * np.sin(phi),
                     VR * np.sin(phi) + Vphi * np.cos(phi), Vz], axis=1)


def _scalar(xv, pots, masses, dt, lnL_floor=0.0):
    out = []
    for x, p, m in zip(xv, pots, masses):
        orbit = Orbit(x, potential=p, beta_DF=0.75, lnL_floor=lnL_floor)
        out.append(orbit.integrate(dt, mass=None if np.isnan(m) else m))
    return np.array(out)


# -- 1. agreement with the scalar reference --------------------------

@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("lnL_floor", [0.0, None])
def test_matches_scalar_orbit_integrate(batch, backend, lnL_floor):
    xv, pots, masses = batch
    dt = 0.25  # Gyr: several internal steps (max_step = 0.1 Gyr)
    expect = _scalar(xv, pots, masses, dt, lnL_floor)
    got = integrate_orbits(xv, pots, dt, masses, h=H, lnL_floor=lnL_floor, backend=backend)
    r = np.linalg.norm(_positions(expect), axis=1)
    v = np.linalg.norm(_velocities(expect), axis=1)
    dx = np.linalg.norm(_positions(got) - _positions(expect), axis=1) / r
    dv = np.linalg.norm(_velocities(got) - _velocities(expect), axis=1) / v
    # Same algorithm as the Fortran code, so agreement is at round-off,
    # far below the integration tolerance (1e-5).
    assert np.max(dx) < 1e-10
    assert np.max(dv) < 1e-10


# -- 2. internal consistency ----------------------------------------

@pytest.mark.skipif(not HAVE_NUMBA, reason="numba not installed")
def test_numpy_and_numba_backends_agree(batch):
    xv, pots, masses = batch
    a = integrate_orbits(xv, pots, 0.3, masses, h=H, backend="numpy")
    b = integrate_orbits(xv, pots, 0.3, masses, h=H, backend="numba")
    scale = np.linalg.norm(_positions(a), axis=1)
    assert np.max(np.linalg.norm(_positions(a) - _positions(b), axis=1) / scale) < 1e-12


@pytest.mark.parametrize("backend", BACKENDS)
def test_result_does_not_depend_on_batch_composition(batch, backend):
    xv, pots, masses = batch
    together = integrate_orbits(xv, pots, 0.2, masses, h=H, backend=backend)
    for i in (0, 57, 250):
        alone = integrate_orbits(xv[i:i + 1], pots[i:i + 1], 0.2, masses[i:i + 1],
                                 h=H, backend=backend)
        np.testing.assert_allclose(alone[0], together[i], rtol=1e-13, atol=1e-13)


def test_empty_batch_and_bad_arguments(host):
    assert integrate_orbits(np.empty((0, 6)), [], 0.1, h=H).shape == (0, 6)
    xv = np.array([[50.0, 0.0, 0.0, 0.0, 150.0, 0.0]])
    with pytest.raises(ValueError):
        integrate_orbits(xv, [host, host], 0.1, h=H)
    with pytest.raises(ValueError):
        integrate_orbits(xv, [host], 0.1, h=H, backend="fortran")


# -- 3. physics -----------------------------------------------------

def _energy_and_L(xv, host):
    pos, vel = _positions(xv), _velocities(xv)
    phi = host.potential(np.linalg.norm(pos, axis=1))  # native radius in, physical out
    energy = 0.5 * np.sum(vel**2, axis=1) + phi
    L = np.linalg.norm(np.cross(pos / H, vel), axis=1)
    return energy, L


@pytest.mark.parametrize("backend", BACKENDS)
def test_conserves_energy_and_angular_momentum_without_friction(host, backend):
    rng = np.random.default_rng(5)
    n = 50
    xv = np.column_stack([rng.uniform(20, 200, n), rng.uniform(0, 6, n), rng.uniform(-50, 50, n),
                          rng.normal(0, 80, n), rng.normal(100, 30, n), rng.normal(0, 50, n)])
    e0, l0 = _energy_and_L(xv, host)
    out = xv
    for _ in range(40):  # 4 Gyr, several orbits
        out = integrate_orbits(out, [host] * n, 0.1, h=H, backend=backend)
    e1, l1 = _energy_and_L(out, host)
    assert np.max(np.abs(e1 / e0 - 1)) < 1e-3
    # L = r v_theta is integrated, not built in, so both drift at the
    # level of the integration tolerance (rtol = atol = 1e-5).
    assert np.max(np.abs(l1 / l0 - 1)) < 1e-4


@pytest.mark.parametrize("backend", BACKENDS)
def test_friction_removes_angular_momentum(host, backend):
    xv = np.array([[80.0, 0.0, 0.0, 0.0, 150.0, 0.0]] * 3)
    masses = np.array([1e9, 1e10, 1e11])
    _, l0 = _energy_and_L(xv, host)
    out = xv
    for _ in range(20):
        out = integrate_orbits(out, [host] * 3, 0.1, masses, h=H, backend=backend)
    _, l1 = _energy_and_L(out, host)
    assert np.all(l1 < l0)
    assert l1[0] > l1[1] > l1[2]  # heavier satellites sink faster


@pytest.mark.parametrize("backend", BACKENDS)
def test_circular_orbit_stays_circular(host, backend):
    r_nat = 100.0
    v_c = host.circular_velocity(r_nat)
    xv = np.array([[r_nat, 0.0, 0.0, 0.0, v_c, 0.0]])
    out = integrate_orbits(xv, [host], 2.0, h=H, backend=backend)
    assert np.linalg.norm(_positions(out)[0]) == pytest.approx(r_nat, rel=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_radial_orbit_passes_through_centre(host, backend):
    """The case SatGen's cylindrical integrator gets wrong (it clamps
    R at the axis and creates energy): here the orbit simply comes out
    the other side with its energy intact."""
    xv = np.array([[30.0, 0.0, 0.0, -100.0, 1e-6, 0.0]])  # sin(angle) ~ 1e-8
    e0, _ = _energy_and_L(xv, host)
    out = integrate_orbits(xv, [host], 0.5, h=H, backend=backend)
    e1, _ = _energy_and_L(out, host)
    assert abs(e1[0] / e0[0] - 1) < 1e-3
    assert np.all(np.isfinite(out))
