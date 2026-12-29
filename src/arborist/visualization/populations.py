"""
arborist.visualization.populations
===================================

The subhalo population at one snapshot, from a `Tree` or a `Canopy`:

- `plot_mass_function`: dN/dlog m, the number of subhalos per dex in mass,
  of accretion mass (the unevolved function) or bound mass (the evolved one);
- `plot_unevolved_shmf`: shorthand for the accretion-mass version;
- `plot_radial_distribution`: N(<r/R_vir), the number of subhalos within
  each radius, above mass cuts.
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
                       status=None, cumulative: bool = False, ax=None, **kwargs):
    """
    The subhalo mass function (SHMF), dN/dlog m against log m.

    Parameters
    ----------
    data : Tree or Canopy
        A tree is read at its final snapshot (`tree.canopy()`).
    mass : {"accretion", "bound"}
        "accretion": the unevolved mass function (every subhalo ever
        accreted, of every order, at its mass at accretion). "bound": the
        evolved one (the bound mass of the survivors), which needs an
        evolved tree.
    bins : None, int or array_like, optional
        Bins in mass, see `Canopy.mass_function` (default 0.25 dex).
    relative : bool
        Plot log(m / M_host) (default) instead of log m [Msun/h].
    status : Status, optional
        Keep one status, e.g. ``Status.SURVIVING``.
    cumulative : bool
        Plot the cumulative N(>m) instead of dN/dlog m.
    ax : matplotlib.axes.Axes, optional
    **kwargs
        Passed to ``ax.plot`` (``label``, ``color``, ...).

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
    m, n = canopy.mass_function(bins, mass=mass, cumulative=cumulative)
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.5))
    x = np.log10(np.asarray(m) / canopy.host_mass if relative else m)
    if cumulative:
        kwargs.setdefault("drawstyle", "steps-post")
    else:
        kwargs.setdefault("marker", "o")
        kwargs.setdefault("ms", 3)
    ax.plot(x, np.where(np.asarray(n) > 0, n, np.nan), **kwargs)
    ax.set_yscale("log")
    ax.set_xlabel(r"$\log(m\,/\,M_{\rm host})$" if relative else r"$\log(m\,/\,h^{-1}{\rm M}_\odot)$")
    ax.set_ylabel(r"$N(>m)$" if cumulative else r"$\mathrm{d}N\,/\,\mathrm{d}\log m$")
    return ax


def plot_unevolved_shmf(tree, bins=None, ax=None, **kwargs):
    """The unevolved subhalo mass function: `plot_mass_function` of
    accretion masses, dN/dlog m_acc against log(m_acc/M_host)."""
    ax = plot_mass_function(tree, mass="accretion", bins=bins, ax=ax, **kwargs)
    ax.set_xlabel(r"$\log(m_{\rm acc}\,/\,M_{\rm host})$")
    return ax


def plot_radial_distribution(data, mass_cuts=(1e-6, 1e-5, 1e-4), mass: str = "bound",
                             normalized: bool = False, ax=None):
    """
    Radial distribution of surviving subhalos: N(<r/R_vir), the number
    within each radius, above each mass cut.

    Parameters
    ----------
    data : Tree or Canopy
        An evolved tree (read at its final snapshot) or a canopy with the
        snapshot columns. Only surviving subhalos are counted, of every order.
    mass_cuts : sequence of float
        Minimum masses as fractions of the host mass.
    mass : {"bound", "accretion"}
        The mass the cuts apply to.
    normalized : bool
        Divide by the number within R_vir, to compare shapes, and add the
        host's own mass profile M(<r)/M_vir (an NFW with its concentration).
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
    x = np.asarray(canopy["r"]) / canopy.host_rvir
    m = np.asarray(canopy[mass + "_mass"])
    low = 0.1
    for cut in mass_cuts:
        inside = np.sort(x[(m > cut * canopy.host_mass) & (x < 1)])
        if not len(inside):
            continue
        n = np.arange(1, len(inside) + 1) / (len(inside) if normalized else 1)
        low = min(low, inside[0])
        ax.plot(np.append(inside, 1), np.append(n, n[-1]),
                label=rf"$m > 10^{{{np.log10(cut):.0f}}}\,M_{{\rm host}}$ ({len(inside):,})")
    if normalized and np.isfinite(canopy.host_concentration):
        c = canopy.host_concentration
        mu = lambda y: np.log1p(y) - y / (1 + y)  # noqa: E731
        xx = np.logspace(np.log10(low), 0, 200)
        ax.plot(xx, mu(c * xx) / mu(c), "k:", label=f"host mass (NFW, $c={c:.1f}$)")
    ax.set(xscale="log", yscale="log", xlim=(low, 1), xlabel=r"$r/R_{\rm vir}$",
           ylabel=r"$N(<r/R_{\rm vir})\,/\,N(<1)$" if normalized else r"$N(<r/R_{\rm vir})$")
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    return ax
