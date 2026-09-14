"""
arborist.canopy
================

Inspecting a `Tree` at a single snapshot -- by default z=0, the top of
the tree's growth. The counterpart to `arborist.rings` (the full
growth history).

Note on what "z=0" means right now: `arborist.grow` only draws each
subhalo's *pre-infall* merger-tree mass history and its orbit at
accretion -- it doesn't yet integrate that orbit forward or apply
tidal stripping (`Tree.evolve()`, not yet implemented). So today,
every subhalo `grow_tree` produces is still `Status.SURVIVING` with
its accretion-time properties, regardless of when it was accreted --
`canopy` currently reports that raw accreted population, not a true
tidally-evolved z=0 mass function. It becomes meaningfully different
from that raw population once `Tree.evolve()` exists.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from arborist.core.subhalo import Status
from arborist.core.tree import Tree


@dataclass
class CanopyRow:
    """One subhalo's properties, as known at the snapshot `Canopy` was taken."""

    order: int
    status: str
    accretion_redshift: float
    accretion_mass: float
    accretion_concentration: float


class Canopy:
    """
    A snapshot view of a `Tree`'s subhalo population.

    Syntax
    ------
        snap = Canopy(tree)
        snap.masses          # array of accretion masses
        snap.table()         # list of CanopyRow, one per subhalo

    Parameters
    ----------
    tree : Tree
        The tree to snapshot.
    status : Status, optional
        If given, only include subhalos in this `Status` (e.g.
        `Status.SURVIVING`). Default: include every subhalo in the tree.
    """

    def __init__(self, tree: Tree, status: Status = None):
        self.tree = tree
        subs = tree.subhalos
        if status is not None:
            subs = [s for s in subs if s.status is status]
        self._subhalos = subs

    @property
    def n_subhalos(self) -> int:
        return len(self._subhalos)

    @property
    def masses(self) -> np.ndarray:
        """Accretion mass [Msun/h] of every subhalo in this snapshot."""
        return np.array([s.accretion_mass for s in self._subhalos])

    @property
    def orders(self) -> np.ndarray:
        """Hierarchy order (1 = direct host accretion) of every subhalo."""
        return np.array([s.order for s in self._subhalos])

    def mass_function(self, bins=None):
        """
        The CUMULATIVE subhalo mass function: N(>M), the number of
        subhalos with `accretion_mass` greater than M, for
        `self.masses`.

        Parameters
        ----------
        bins : None, int, or array-like, optional
            No binning scheme is assumed by default (`bins=None`):
            returns the full empirical distribution, i.e. every
            subhalo's own exact `accretion_mass` (sorted ascending) as
            the M values -- the most information-preserving choice,
            and the right default absent some other reason to throw
            resolution away. Pass an int to bin into that many
            log-spaced mass edges instead, or an array of your own
            mass edges directly -- both are the caller's explicit
            choice, never this method's.

        Returns
        -------
        (M, N) : ndarray, ndarray
            `M` is either every subhalo's own `accretion_mass`
            (`bins=None`) or the requested/generated bin edges; `N[i]`
            is the number of subhalos with `accretion_mass > M[i]`.
        """
        masses = self.masses
        if bins is None:
            M = np.sort(masses)
        elif np.ndim(bins) == 0:
            M = np.logspace(np.log10(masses.min()), np.log10(masses.max()), int(bins))
        else:
            M = np.asarray(bins, dtype=float)
        N = np.array([(masses > m).sum() for m in M])
        return M, N

    def table(self) -> List[CanopyRow]:
        """One `CanopyRow` per subhalo in this snapshot."""
        return [
            CanopyRow(
                order=s.order,
                status=s.status.name,
                accretion_redshift=s.accretion_redshift,
                accretion_mass=s.accretion_mass,
                accretion_concentration=s.accretion_concentration,
            )
            for s in self._subhalos
        ]

    def __repr__(self) -> str:
        return f"Canopy(n_subhalos={self.n_subhalos})"
