"""
arborist.core.host
===================

`Host` is the central halo a `Tree` is rooted on: it owns the merger
tree's global time axis (redshift/cosmic time sampling) and its own
mass-accretion history, and it is the gravitational potential every
`Subhalo`'s `Orbit` is integrated in.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from arborist.config import get_logger

log = get_logger(__name__)


class Host(object):
    """
    The central halo of a `Tree`.

    Syntax
    ------
        h = Host(redshift=z_grid, cosmic_time=t_grid, mass=Mz, concentration=cz)

    Parameters
    ----------
    redshift : array
        The tree's global redshift sampling (shared by every subhalo).
    cosmic_time : array
        Cosmic time [Gyr] at each `redshift` entry.
    mass : array
        Host virial mass [Msun/h] at each `redshift` entry (the host's
        own mass-accretion history -- SatGen's ``mass[0, :]``).
    concentration : array, optional
        Host NFW-equivalent concentration at each `redshift` entry, if
        already known; otherwise left for a concentration model to
        fill in later (TODO: port ``ludlow.py`` / ``galhalo.c2_Zhao09``
        equivalents).

    Attributes
    ----------
    (none stored beyond the constructor args above -- `potential_at(z)`
    below builds the host's NFW potential fresh from `mass`/
    `concentration` on demand, rather than caching one.)
    """

    def __init__(
        self,
        redshift: np.ndarray,
        cosmic_time: np.ndarray,
        mass: np.ndarray,
        concentration: Optional[np.ndarray] = None,
        cosmology=None,
    ):
        self.redshift = np.asarray(redshift, dtype=float)
        self.cosmic_time = np.asarray(cosmic_time, dtype=float)
        self.mass = np.asarray(mass, dtype=float)
        self.concentration = (
            np.asarray(concentration, dtype=float) if concentration is not None else None
        )
        self.cosmology = cosmology  # the Colossus Cosmology this host was grown in

    @property
    def z0_mass(self) -> float:
        """Host virial mass [Msun/h] at the z=0 snapshot (index 0 -- `Host.redshift`
        is stored ascending from the tree's starting redshift)."""
        return float(self.mass[0])

    def nearest_known_index(self, z: float) -> int:
        """
        Snapshot nearest to `z` among those where the host has both a mass
        and a concentration. Its history can stop a snapshot or two before
        the redshift of its earliest infall (near `zmax`), because an infall
        is recorded at the snapshot before it. Earlier than that, the host
        keeps its earliest known state, as a subhalo's parent does.
        """
        known = np.flatnonzero(np.isfinite(self.mass) & np.isfinite(self.concentration))
        if known.size == 0:
            raise RuntimeError("the host has no snapshot with both a mass and a concentration")
        return int(known[np.argmin(np.abs(self.redshift[known] - z))])

    def potential_at(self, z: float):
        """
        Return a FRESH `NFW` built directly from `mass`/`concentration`
        at the nearest sampled redshift to `z` -- the host is ALWAYS
        NFW, sourced straight from its own mass-accretion history, and
        is never itself tidally stripped (it has no parent). Matches
        SatGen's own `jsm_SubEvo.py` production loop exactly: the host
        (whose `izroot` is always its own z=0 snapshot) takes the
        "before accretion, halo is an NFW profile... this is always
        the case for the host halo" branch on every single timestep,
        rebuilding `NFW(mass[id,iz], concentration[id,iz],
        Delta=VirialOverdensity[iz], z=redshift[iz])` fresh each time
        rather than mutating a persistent object -- so this does the
        same (no caching between calls).
        """
        from colossus.halo import mass_so

        from arborist.potentials.nfw import NFW

        z_snap = float(self.redshift[np.argmin(np.abs(self.redshift - z))])
        idx = self.nearest_known_index(z_snap)
        return NFW(
            mass=float(self.mass[idx]),
            concentration=float(self.concentration[idx]),
            delta=mass_so.deltaVir(z_snap),
            z=z_snap,
            cosmology=self.cosmology,
        )

    def __repr__(self) -> str:
        return f"Host(z0_mass={self.z0_mass:.3e} Msun/h, n_snapshots={self.redshift.size})"
