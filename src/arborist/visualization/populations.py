"""
arborist.visualization.populations
===================================

The subhalo population at one snapshot, from a `Tree` or a `Canopy`:

- `plot_mass_function`: cumulative N(>m) against m/M_host, of accretion
  mass (the unevolved function) or bound mass (the evolved one);
- `plot_unevolved_shmf`: shorthand for the accretion-mass version;
- `plot_radial_distribution`: N(<r)/N(<r_vir) above mass cuts, with the
  host's own mass profile.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from arborist.config import get_logger
from arborist.core.subhalo import Status, Subhalo  # noqa: F401

log = get_logger(__name__)


def _as_canopy(data, status=None):
    """A `Canopy` from a Tree (final snapshot) or a Canopy (optionally
    keeping one status)."""
    from arborist.io.canopy import Canopy

    if isinstance(data, Canopy):
        if status is None or "status" not in data.columns:
            return data
        name = status.name if hasattr(status, "name") else str(status)
        return data.select(np.asarray(data["status"]) == name)
    return data.canopy(status=status)


def plot_mass_function(data, mass: str = "accretion", bins=None, relative: bool = True,
                       status=None, ax=None, **kwargs):
    """
    Cumulative subhalo mass function N(>m).

    Parameters
    ----------
    data : Tree or Canopy
        A tree is read at its final snapshot (`tree.canopy()`).
    mass : {"accretion", "bound"}
        "accretion": the unevolved mass function (every subhalo ever
        accreted). "bound": the evolved one, which needs an evolved tree.
    bins : None, int or array_like, optional
        None (default) steps at every subhalo's own mass; an int or edges
        bin it (see `Canopy.mass_function`).
    relative : bool
        Plot m / M_host (default) instead of m [Msun/h].
    status : Status, optional
        Keep one status, e.g. ``Status.SURVIVING``.
    ax : matplotlib.axes.Axes, optional
    **kwargs
        Passed to ``ax.step`` (``label``, ``color``, ...).

    Returns
    -------
    matplotlib.axes.Axes

    Syntax
    ------
        plot_mass_function(tree)                                   # unevolved
        alive = tree.canopy(status=Status.SURVIVING)
        ax = plot_mass_function(tree, mass="accretion", label="accretion")
        plot_mass_function(alive, mass="bound", ax=ax, label="bound")
    """
    import matplotlib.pyplot as plt

    canopy = _as_canopy(data, status)
    m, n = canopy.mass_function(bins, mass=mass)
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.5))
    x = np.asarray(m) / canopy.host_mass if relative else m
    kwargs.setdefault("where", "post")
    ax.step(x, n, **kwargs)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$m/M_{\rm host}$" if relative else r"$m\ [M_\odot/h]$")
    ax.set_ylabel(r"$N(>m)$")
    return ax


def plot_unevolved_shmf(tree, bins=None, ax=None, **kwargs):
    """The unevolved subhalo mass function: `plot_mass_function` of
    accretion masses, N(>m_acc) against m_acc/M_host."""
    ax = plot_mass_function(tree, mass="accretion", bins=bins, ax=ax, **kwargs)
    ax.set_xlabel(r"$m_{\rm acc}/M_{\rm host}$")
    return ax


def plot_radial_distribution(data, mass_cuts=(1e-6, 1e-5, 1e-4), mass: str = "bound",
                             host_profile: bool = True, ax=None):
    """
    Cumulative radial distribution of surviving subhalos, N(<r)/N(<r_vir),
    above each mass cut, with the host's own NFW mass profile.

    Parameters
    ----------
    data : Tree or Canopy
        An evolved tree (read at its final snapshot) or a canopy with the
        snapshot columns. Only surviving subhalos are counted.
    mass_cuts : sequence of float
        Minimum masses as fractions of the host mass.
    mass : {"bound", "accretion"}
        The mass the cuts apply to.
    host_profile : bool
        Also draw M_host(<r)/M_host(<r_vir) for an NFW with the host's
        concentration.
    ax : matplotlib.axes.Axes, optional

    Returns
    -------
    matplotlib.axes.Axes
    """
    import matplotlib.pyplot as plt

    canopy = _as_canopy(data, Status.SURVIVING)
    if "r" not in canopy.columns:
        raise ValueError("plot_radial_distribution needs an evolved tree or canopy")
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.5))
    M, rvir = canopy.host_mass, canopy.host_rvir
    x = np.asarray(canopy["r"]) / rvir
    m = np.asarray(canopy[mass + "_mass"])
    for cut in mass_cuts:
        keep = m > cut * M
        if not keep.any():
            continue
        xs = np.sort(x[keep])
        n_in = max(int(np.sum(xs < 1.0)), 1)
        ax.plot(xs, np.arange(1, len(xs) + 1) / n_in,
                label=rf"$m > 10^{{{np.log10(cut):.0f}}}\,M_{{\rm host}}$ ({keep.sum():,})")
    if host_profile and np.isfinite(canopy.host_concentration):
        c = canopy.host_concentration
        mu = lambda y: np.log1p(y) - y / (1 + y)  # noqa: E731
        xx = np.linspace(0, 1.5, 200)
        ax.plot(xx, mu(c * xx) / mu(c), "k:", label=f"host mass (NFW, $c={c:.1f}$)")
    ax.axvline(1, color="0.5", lw=1, ls="--", label=r"$r_{\rm vir}$")
    ax.set(xlim=(0, 1.5), ylim=(0, None), xlabel=r"$r/r_{\rm vir}$",
           ylabel=r"$N(<r)\,/\,N(<r_{\rm vir})$")
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    return ax
