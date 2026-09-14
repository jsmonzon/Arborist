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

from arborist.core.tree import Tree


def host_growth_track(tree: Tree):
    """
    The host's own mass-accretion history.

    Returns
    -------
    redshift, mass : ndarray
        The host's redshift grid and its mass [Msun/h] at each point
        (``NaN`` past the host's own leaf redshift).
    """
    return tree.host.redshift, tree.host.mass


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


def formation_redshift(tree: Tree, fraction: float = 0.5) -> float:
    """
    The redshift at which the host's main-branch mass first reached
    `fraction` of its z=0 mass (default: the half-mass / "formation"
    redshift, z_50).
    """
    target = fraction * tree.host.z0_mass
    mass = tree.host.mass
    valid = ~np.isnan(mass)
    idx = np.argmin(np.abs(mass[valid] - target))
    return float(tree.host.redshift[valid][idx])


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
