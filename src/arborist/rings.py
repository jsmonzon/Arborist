"""
arborist.rings
===============

Full growth-history inspection for a `Tree` -- mass-accretion tracks
over the whole redshift range a branch was grown on, across the host
and every subhalo. The counterpart to `arborist.canopy` (a single
snapshot).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from arborist.core.subhalo import Status
from arborist.core.tree import Tree


def snapshot_indices(tree: Tree, redshifts) -> np.ndarray:
    """Index of the host snapshot nearest to each of `redshifts`."""
    grid = np.asarray(tree.host.redshift, dtype=float)
    return np.argmin(np.abs(grid[None, :] - np.atleast_1d(redshifts)[:, None]), axis=1)


def host_entry_indices(tree: Tree) -> dict:
    """
    When each evolved subhalo became part of the host's mass.

    Returns ``{subhalo: iz}``: the subhalo is inside the host's mass at
    snapshots ``<= iz`` (later times). A higher-order subhalo enters with
    its order-1 ancestor. The mass history at an accretion snapshot still
    excludes the halo being accreted, and can lag one snapshot further
    because it is sampled on a coarser grid than it was drawn on; a
    subhalo counts from the first later snapshot by which the host has
    grown by at least its mass (one or two steps).
    """
    mass = np.asarray(tree.host.mass, dtype=float)
    evolved = [s for s in tree if s.bound_redshift_history is not None]  # parents first
    if not evolved:
        raise RuntimeError("this needs an evolved tree -- call tree.evolve() first")
    accretion = snapshot_indices(tree, [s.bound_redshift_history[0] for s in evolved])
    entry = {}
    for s, iz in zip(evolved, accretion):
        iz = int(iz)
        if s.parent is tree.host:
            grown = iz >= 1 and mass[iz - 1] - mass[iz] >= s.accretion_mass
            entry[s] = iz - 1 if grown else iz - 2
        else:
            entry[s] = min(iz - 1, entry.get(s.parent, -1))
    return entry


def splashback_mass(tree: Tree) -> np.ndarray:
    """
    Bound mass [Msun/h] outside the host's virial radius in subhalos that
    have entered the host, at every host snapshot. Needs an evolved tree.

    Every subhalo counts by its own position, with its smooth mass (its
    bound mass minus that of the subhalos directly nested in it), so
    nothing is counted twice.
    """
    entry = host_entry_indices(tree)
    nodes = list(tree)  # topological order, as in current_host_history
    by_id = {id(s): s for s in nodes}
    row_of = {s: {int(iz): k for k, iz in enumerate(snapshot_indices(tree, s.bound_redshift_history))}
              for s in entry}

    def in_host(s, iz):
        ended = s.status is not Status.SURVIVING and row_of[s].get(iz) == len(s.bound_mass_history) - 1
        return iz <= entry[s] and iz in row_of[s] and not ended

    outside = np.zeros(len(tree.host.redshift))
    for iz, frame in tree._stitched_trajectory().items():
        is_out = {by_id[sid] for sid in tree._outside_rvir(iz, frame)}
        if not is_out:
            continue
        for _, _, _, _, mass, sid in frame:
            s = by_id[sid]
            if not in_host(s, iz):
                continue
            holder = s  # the nearest subhalo whose mass includes this one's
            while True:
                rows = row_of[holder]
                k = rows.get(iz, len(holder.bound_mass_history) - 1)
                index = int(holder.current_host_history[k])
                if index == -1:
                    holder = None
                    break
                holder = nodes[index]
                if in_host(holder, iz):
                    break
            outside[iz] += mass * (float(s in is_out) - float(holder in is_out))
    return outside


def host_growth_track(tree: Tree, splashback: bool = True):
    """
    The host's own mass-accretion history.

    Parameters
    ----------
    tree : Tree
    splashback : bool
        True (default): the merger tree's own history, which includes
        everything the host ever accreted. False: leave out subhalos that
        are outside the virial radius at each snapshot (`splashback_mass`;
        needs an evolved tree).

    Returns
    -------
    redshift, mass : ndarray
        The host's redshift grid and its mass [Msun/h] at each point
        (``NaN`` past the host's own leaf redshift).
    """
    if splashback:
        return tree.host.redshift, tree.host.mass
    return tree.host.redshift, tree.host.mass - splashback_mass(tree)


def subhalo_growth_track(subhalo):
    """
    One subhalo's own pre-infall mass-accretion history (its
    `mass_history`/`redshift_history`, as grown by `arborist.grow` --
    see that module's docstring for what this does and doesn't include
    once `Tree.evolve()` exists).

    Returns
    -------
    redshift, mass : ndarray
    """
    return subhalo.redshift_history, subhalo.mass_history


def formation_redshift(tree: Tree, fraction: float = 0.5, splashback: bool = True) -> float:
    """
    The redshift at which the host's main-branch mass first reached
    `fraction` of its z=0 mass (default: the half-mass / "formation"
    redshift, z_50). `splashback` is passed to `host_growth_track`.
    """
    redshift, mass = host_growth_track(tree, splashback=splashback)
    valid = ~np.isnan(mass)
    redshift, mass = redshift[valid], mass[valid]
    target = fraction * mass[0]
    # The history without splashback subhalos is not monotonic: take the
    # earliest crossing, then whichever snapshot around it is closer.
    first = int(np.flatnonzero(mass >= target)[-1])
    around = np.arange(first, min(first + 2, len(mass)))
    return float(redshift[around[np.argmin(np.abs(mass[around] - target))]])


def plot_host_growth(tree: Tree, ax=None):
    """
    Plot the host's mass-accretion history with and without the subhalos
    that are outside its virial radius, and the fraction of the host's
    mass they hold (of mass, not of the number of subhalos).

    Parameters
    ----------
    tree : Tree
        Must have been evolved.
    ax : (matplotlib.axes.Axes, matplotlib.axes.Axes), optional
        A (top, bottom) pair to draw onto; otherwise a new figure.

    Returns
    -------
    (matplotlib.axes.Axes, matplotlib.axes.Axes)

    Requires matplotlib (the ``viz`` extra).
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(2, 1, figsize=(6, 6), sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [2.2, 1]})
    z, total = host_growth_track(tree)
    outside = splashback_mass(tree)
    x = np.log10(1.0 + z)
    ax[0].plot(x, total, color="k", lw=2, label="everything accreted")
    ax[0].plot(x, total - outside, color="C3", lw=1.5, label=r"only inside $R_{\rm vir}$")
    ax[0].set_yscale("log")
    ax[0].set_ylabel(r"host mass [$M_\odot/h$]")
    ax[0].legend(loc="lower right")
    ax[1].plot(x, outside / total, color="C3", lw=1.5)
    ax[1].set_ylim(bottom=0)
    ax[1].set_ylabel(r"mass fraction outside $R_{\rm vir}$")
    ax[1].set_xlabel(r"$\log_{10}(1+z)$")
    ax[1].set_xlim(np.nanmax(x[np.isfinite(total)]), 0.0)  # time runs left to right
    return ax


def plot_growth(tree: Tree, ax=None, max_subhalos: Optional[int] = 50):
    """
    Plot the host's and every subhalo's mass-accretion track against
    redshift -- literal growth rings, read outward from z=0 at the
    center to the tree's earliest branches at the edge.

    Requires matplotlib (the ``viz`` extra: ``pip install arborist[viz]``).

    Parameters
    ----------
    tree : Tree
    ax : matplotlib.axes.Axes, optional
        Draw onto this axes; otherwise create a new figure.
    max_subhalos : int, optional
        Only plot this many subhalos (chosen by descending accretion
        mass), to keep large trees legible. None plots all of them.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4.5))

    # log10(1+z), not raw z -- this project's standing convention for
    # any plot with redshift as an axis.
    z_host, m_host = host_growth_track(tree)
    ax.plot(np.log10(1.0 + z_host), m_host, color="black", lw=2, label="host")

    subs = sorted(tree.subhalos, key=lambda s: -(s.accretion_mass or 0))
    if max_subhalos is not None:
        subs = subs[:max_subhalos]
    for s in subs:
        z, m = subhalo_growth_track(s)
        if z is None:
            continue
        ax.plot(np.log10(1.0 + z), m, alpha=0.5, lw=0.8, color=f"C{s.order % 10}")

    ax.set_yscale("log")
    ax.set_xlabel(r"$\log_{10}(1+z)$")
    ax.set_ylabel(r"mass [$M_\odot/h$]")
    ax.legend(loc="upper right")
    # Time flows early (left) -> present/z=0 (right), matching the
    # reading direction used elsewhere for this same axis convention.
    ax.invert_xaxis()
    return ax
