"""
arborist.visualization.profiles
================================

Any density profile (`NFW`, `Green`) on its own, no tree needed:
`plot_density_profile` and `plot_circular_velocity`.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from arborist.config import get_logger
from arborist.core.subhalo import Status, Subhalo  # noqa: F401

log = get_logger(__name__)


def plot_density_profile(potential, r_range=None, ax=None):
    """
    Quick diagnostic plot of `density(r)` vs `r`, log-log -- mimics
    galpy's `Potential.plotDensity()`, adapted to this interface:
    both axes stay in Arborist's native h-scaled convention (r in
    kpc/h, density in Msun/h per (kpc/h)^3 -- see this class's
    Notes on why NOT mixing in a physical quantity here is the
    right call, unlike `plot_circular_velocity` below).

    Useful for sanity-checking one profile in isolation -- e.g.
    ``plot_density_profile(NFW(mass=1e12, concentration=10, delta=200,
    z=0, cosmology=cosmology))`` -- without building a
    whole `Tree` first.

    Parameters
    ----------
    r_range : array_like or (float, float), optional
        Either the radii [kpc/h] to evaluate at directly, or a
        `(r_min, r_max)` pair to log-space 200 points between (see
        `_resolve_r_range`). Defaults to `[1e-3, 10]` times this
        profile's own characteristic radius.
    ax : matplotlib.axes.Axes, optional
        Draw onto this axes; otherwise create a new figure.

    Returns
    -------
    matplotlib.axes.Axes

    Uses matplotlib (installed with Arborist).
    """
    import matplotlib.pyplot as plt

    r = potential._resolve_r_range(r_range)
    # Evaluate one radius at a time rather than `potential.density(r)` on
    # the whole array: not every concrete profile's native methods
    # are vectorized (e.g. `Green`'s DASH-interpolation-grid lookup
    # uses scalar `min`/`max` internally and raises on array input),
    # so looping here is what actually works for every subclass --
    # this is a diagnostic-only plot, not a hot path, so the cost of
    # not exploiting vectorization where it IS available is fine.
    rho = np.array([potential.density(ri) for ri in r])
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    ax.plot(r, rho, color="k")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$r$ [$h^{-1}{\rm kpc}$]")
    ax.set_ylabel(r"$\rho(r)$ [$h^2\,{\rm M}_\odot\,{\rm kpc}^{-3}$]")
    ax.set_title(repr(potential))
    return ax

def plot_circular_velocity(potential, r_range=None, ax=None):
    """
    Quick diagnostic plot of `circular_velocity(r)` vs `r` -- mimics
    galpy's `Potential.plotRotcurve()`. Unlike `plot_density`, this
    deliberately pairs a NATIVE r [kpc/h] with a genuinely PHYSICAL
    v_circ [kpc/Gyr] on the same axes: `circular_velocity` is
    h-independent by construction for a NATIVE-kpc/h input (see
    this class's Notes), so there's no unit inconsistency here
    despite the mixed-looking labels -- it's the same convention
    `plot_host_mah`'s Vmax panel already uses.

    Parameters/Returns: same as `plot_density`.
    """
    import matplotlib.pyplot as plt

    r = potential._resolve_r_range(r_range)
    # See `plot_density` above for why this loops rather than calling
    # `potential.circular_velocity(r)` on the whole array at once.
    v = np.array([potential.circular_velocity(ri) for ri in r])
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    ax.plot(r, v, color="k")
    ax.set_xscale("log")
    ax.set_xlabel(r"$r$ [$h^{-1}{\rm kpc}$]")
    ax.set_ylabel(r"$V_{\rm circ}(r)$ [kpc/Gyr]")
    ax.set_title(repr(potential))
    return ax
