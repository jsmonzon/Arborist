"""
Tests of `arborist.tidal.batch.king62_tidal_radii`: the compiled, batched
King62 tidal radius must equal `GvdBTidalTrack.tidal_radius` subhalo by
subhalo, through every branch of its logic (warm start, fallback to the
full bracket, floor at r_res).
"""

import numpy as np
import pytest

from arborist import build_cosmology
from arborist.core.orbit import Orbit
from arborist.potentials.green import Green
from arborist.potentials.nfw import NFW
from arborist.tidal.batch import HAVE_NUMBA, king62_tidal_radii
from arborist.tidal.gvdb import GvdBTidalTrack

pytestmark = pytest.mark.skipif(not HAVE_NUMBA, reason="numba not installed")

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
