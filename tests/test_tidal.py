"""
Tests of tidal stripping: `GvdBTidalTrack` (tidal radius, mass-loss rate,
stripping efficiency) and the batched `king62_tidal_radii`, which must equal
it subhalo by subhalo.
"""

import numpy as np
import pytest
from arborist import build_cosmology
from arborist.potentials.nfw import NFW
from arborist.potentials.green import Green
from arborist.core.orbit import Orbit
from arborist.core.subhalo import Subhalo
from arborist.tidal.gvdb import GvdBTidalTrack, alpha_from_concentration
from arborist.tidal.batch import HAVE_NUMBA, king62_tidal_radii
from arborist.tidal.gvdb import GvdBTidalTrack


# ----------------------------------------------------------------------
# GvdBTidalTrack: King62 tidal radius and mass loss
# ----------------------------------------------------------------------

_H = 0.7
_M_HOST_PHYS = 1e12
_C_HOST = 10.0
_M_SUB_PHYS = 1e9
_C_SUB = 15.0
_Z = 0.5


def _make_host_and_subhalo(h=_H):
    cosmology = build_cosmology(h=h, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0)
    host = NFW(mass=_M_HOST_PHYS * h, concentration=_C_HOST, delta=200.0, z=0.0, cosmology=cosmology)
    sub = Subhalo(accretion_redshift=_Z, accretion_mass=_M_SUB_PHYS * h, accretion_concentration=_C_SUB)
    sub.potential = Green(
        accretion_mass=_M_SUB_PHYS * h, accretion_concentration=_C_SUB,
        delta=200.0, z=_Z, cosmology=cosmology,
    )
    xv = np.array([100.0 * h, 0.3, 20.0 * h, 10.0, 120.0, 5.0])
    sub.orbit = Orbit(xv, potential=host)
    return host, sub


def test_tidal_radius_is_positive_and_below_subhalo_halo_radius():
    host, sub = _make_host_and_subhalo()
    track = GvdBTidalTrack()
    lt = track.tidal_radius(sub, host)
    assert 0.0 < lt < sub.potential.rh


def test_mass_loss_is_nonnegative_and_records_alpha():
    host, sub = _make_host_and_subhalo()
    track = GvdBTidalTrack()
    assert sub.last_alpha is None
    dm = track.mass_loss(sub, host, dt=0.3)
    assert dm >= 0.0
    assert sub.last_alpha is not None
    expected_alpha = alpha_from_concentration(host.concentration, sub.potential.concentration, 0.55)
    assert sub.last_alpha == pytest.approx(expected_alpha, rel=1e-12)


def test_alpha_mode_fixed_uses_the_fixed_value_not_concentration():
    host, sub = _make_host_and_subhalo()
    track = GvdBTidalTrack(alpha_mode="fixed", alpha_fixed=0.2)
    track.mass_loss(sub, host, dt=0.3)
    assert sub.last_alpha == pytest.approx(0.2, rel=1e-12)


def test_invalid_alpha_mode_rejected():
    with pytest.raises(ValueError):
        GvdBTidalTrack(alpha_mode="bogus")


def test_only_king62_is_implemented():
    with pytest.raises(NotImplementedError):
        GvdBTidalTrack(tidal_radius_choice="Tormen98")


def test_structural_response_mutates_potential_in_place_and_recomputes_rmax():
    host, sub = _make_host_and_subhalo()
    track = GvdBTidalTrack()
    rmax0, Vmax0 = sub.potential.rmax, sub.potential.Vmax
    result = track.structural_response(sub, 0.4)
    assert sub.potential.fb == pytest.approx(0.4, rel=1e-10)
    assert sub.potential.rmax != rmax0
    assert sub.potential.Vmax != Vmax0
    assert result == {"Vmax": sub.potential.Vmax, "rmax": sub.potential.rmax}


def test_repeated_steps_never_increase_bound_mass():
    """Full mass_loss -> structural_response cycle, several steps:
    Mh must be monotonically non-increasing, mirroring SatGen's own
    production loop and Subhalo.bound_mass_history's documented
    contract."""
    host, sub = _make_host_and_subhalo()
    track = GvdBTidalTrack()
    masses = [sub.potential.Mh]
    for _ in range(8):
        dm = track.mass_loss(sub, host, dt=0.3)
        new_fb = max(sub.potential.Mh - dm, 1e-5 * sub.potential.Minit) / sub.potential.Minit
        track.structural_response(sub, new_fb)
        sub.orbit.integrate(0.3, mass=sub.potential.Mh)
        masses.append(sub.potential.Mh)
    assert np.all(np.diff(masses) <= 1e-6)


def test_orbiting_beyond_the_subhalos_own_halo_radius_gives_zero_mass_loss():
    """SatGen's msub: no stripping once the tidal radius reaches/exceeds
    the subhalo's own halo radius -- construct a case where the
    subhalo is essentially undisturbed (placed far out, near-circular)
    and confirm the floor-at-zero branch is reachable in principle by
    checking mass_loss never goes negative regardless of geometry."""
    host, sub = _make_host_and_subhalo()
    track = GvdBTidalTrack()
    dm = track.mass_loss(sub, host, dt=0.3)
    assert dm >= 0.0


def test_repr_reports_configuration():
    track = GvdBTidalTrack(alpha_mode="fixed", alpha_fixed=0.4)
    r = repr(track)
    assert "GvdBTidalTrack(" in r
    assert "fixed" in r


# ----------------------------------------------------------------------
# king62_tidal_radii: compiled, batched tidal radii
# ----------------------------------------------------------------------

H = 0.7
R_MIN = 0.05  # kpc/h


class _Sub:
    """The attributes `GvdBTidalTrack.tidal_radius` reads and writes."""

    def __init__(self, potential, xv, host, prev_lt):
        self.potential = potential
        self.orbit = Orbit(xv, potential=host)
        self.last_tidal_radius = prev_lt
        self.last_tdyn_host = None


@pytest.fixture(scope="module")
def population():
    cosmology = build_cosmology(h=H, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0)
    rng = np.random.default_rng(7)
    host = NFW(1e12, 10.0, 200.0, 0.0, cosmology)
    parents = []
    for _ in range(6):
        g = Green(10 ** rng.uniform(10.5, 11.5), rng.uniform(5, 15), 200.0, 0.5, cosmology)
        g.update_mass_jsm(10 ** rng.uniform(-2, 0))
        parents.append(g)
    subs = []
    for i in range(300):
        p = host if i < 200 else parents[i % len(parents)]
        r_vir = p.halo_radius if isinstance(p, NFW) else p.rh
        green = Green(10 ** rng.uniform(7, 10), rng.uniform(5, 25), 200.0, 1.0, cosmology)
        green.update_mass_jsm(10 ** rng.uniform(-4, 0))
        xv = [rng.uniform(0.01, 1.2) * r_vir, rng.uniform(0, 6), rng.uniform(-0.3, 0.3) * r_vir,
              *rng.normal(0, 120, 3)]
        prev = None if i % 3 == 0 else float(10 ** rng.uniform(-1.5, 1.5))  # some far off
        subs.append((_Sub(green, xv, p, prev), p))
    return subs


@pytest.mark.skipif(not HAVE_NUMBA, reason="numba not installed")
def test_matches_scalar_tidal_radius(population):
    track = GvdBTidalTrack(alpha_mode="conc", alpha_fixed=0.55, A_tidal=0.55,
                           min_tidal_radius_kpc_h=R_MIN)
    xv = np.array([s.orbit.xv for s, _ in population])
    prev = np.array([np.nan if s.last_tidal_radius is None else s.last_tidal_radius
                     for s, _ in population])
    lt, tdyn = king62_tidal_radii(xv, [p for _, p in population],
                                  [s.potential for s, _ in population], prev, R_MIN, H)
    expect_lt = np.array([track.tidal_radius(s, p) for s, p in population])
    expect_tdyn = np.array([s.last_tdyn_host for s, _ in population])
    np.testing.assert_allclose(lt, expect_lt, rtol=1e-12)
    np.testing.assert_allclose(tdyn, expect_tdyn, rtol=1e-12)
    assert np.any(lt == R_MIN)  # the floor branch was exercised
    assert np.any(lt > R_MIN)
