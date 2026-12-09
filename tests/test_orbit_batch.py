"""
Tests of `arborist.core.orbit_batch.integrate_orbits`, the batched orbit
integrator used by `evolve_tree`.

Three kinds of check:

1. Agreement with the reference scalar integrator, `Orbit.integrate`
   (scipy's Fortran dopri5), orbit by orbit, for NFW and stripped Green
   hosts, with and without dynamical friction.
2. Internal consistency: the NumPy and numba backends agree, and an
   orbit's result does not depend on which other orbits share its batch.
3. Physics: energy and angular momentum are conserved without friction,
   friction removes angular momentum, circular orbits stay circular and
   radial orbits pass through the centre.
"""

import numpy as np
import pytest

from arborist import build_cosmology
from arborist.core.orbit import Orbit
from arborist.core.orbit_batch import HAVE_NUMBA, integrate_orbits
from arborist.potentials.green import Green
from arborist.potentials.nfw import NFW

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
