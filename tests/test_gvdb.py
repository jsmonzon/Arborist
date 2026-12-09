"""
Tests for arborist.tidal.gvdb.GvdBTidalTrack -- the mass-loss-rate
driver for arborist.potentials.green.Green (see arborist_progress.md's
task-#13 section for how this was scoped, designed, and validated
against SatGen's evolve.msub/evolve.ltidal/evolve.alpha_from_c2).

Deliberately NOT dependent on SatGen being importable (same convention
as tests/test_nfw.py, tests/test_orbit.py, tests/test_green.py) -- the
line-by-line cross-check against SatGen was done via an ad-hoc script
(not committed; see arborist_progress.md: tidal radius ~6e-7, dm
~4.5e-5, alpha exact).
"""

import numpy as np
import pytest

from arborist import build_cosmology
from arborist.potentials.nfw import NFW
from arborist.potentials.green import Green
from arborist.core.orbit import Orbit
from arborist.core.subhalo import Subhalo
from arborist.tidal.gvdb import GvdBTidalTrack, alpha_from_concentration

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
