"""
arborist.cosmology
===================

Arborist doesn't wrap Colossus (https://bdiemer.bitbucket.io/colossus/)
in an Arborist-specific class -- code that needs a cosmological
quantity calls Colossus's own `Cosmology` object and the
`colossus.lss.peaks` / `colossus.halo.mass_so` module functions
directly. `build_cosmology()` below is just a thin, Arborist-styled
constructor (flat LCDM, keyword arguments matching the rest of this
package) around Colossus's own `setCosmology`; everything it returns
is a real Colossus object, not an Arborist type.

Two things Colossus genuinely doesn't provide are kept here as plain
functions: the growing collapse barrier `deltac(z)` and its inverse
`build_deltac_interpolator`, both specific to the Parkinson+08 time
variable used in `arborist.grow`.

Things to know when calling Colossus directly (this used to be, and no
longer is, hidden behind a wrapper method -- see project history):
- `peaks`/`mass_so` module functions want mass in Msun/h -- which is
  exactly the convention the rest of Arborist uses for every mass
  (see `arborist.config`'s module docstring), so call them directly
  with no conversion: ``peaks.lagrangianR(mass)``, not
  ``peaks.lagrangianR(mass * cosmology.h)``. (Older versions of this
  file, from before Arborist moved all masses to Msun/h, said the
  opposite -- that a `* cosmology.h` conversion was needed because the
  rest of Arborist used physical Msun. That's no longer true anywhere
  in this package; see `arborist.grow`'s actual call sites, none of
  which convert.)
- Constructing a `Cosmology` registers it as Colossus's global
  "current cosmology", which those module-level functions read from
  implicitly. Don't build two `Cosmology` instances concurrently in
  one process.
- `peaks.collapseOverdensity()` (no arguments) returns Colossus's
  fixed, EdS-limit collapse threshold (~1.68647) -- this is the
  Parkinson+08/SatGen convention. Passing ``corrections=True, z=z``
  applies a small (<0.7%, largest at z=0) non-EdS correction; Arborist
  deliberately does not use it, to stay on the literal published
  algorithm.
"""

from __future__ import annotations

import numpy as np
from colossus.cosmology import cosmology as _cosmology
from colossus.lss import peaks
from scipy.interpolate import interp1d

from arborist.config import get_logger

log = get_logger(__name__)


def build_cosmology(h=0.7, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0, name="arborist"):
    """
    Build a flat LCDM Colossus `Cosmology` and register it as
    Colossus's current cosmology (a Colossus side effect, not an
    Arborist one -- see module docstring).

    Syntax
    ------
        cosmology = build_cosmology(h=0.7, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0)

    Parameters
    ----------
    h : float
        Dimensionless Hubble constant (H0 = 100 h km/s/Mpc).
    Om0, Ob0 : float
        Matter and baryon density parameters at z=0.
    sigma8 : float
        RMS matter density fluctuation in an 8 Mpc/h sphere, at z=0.
    ns : float
        Scalar spectral index of the primordial power spectrum.
    name : str, optional
        A label for this cosmology (passed through to Colossus).

    Returns
    -------
    colossus.cosmology.cosmology.Cosmology
        Colossus's own object -- ``cosmology.h``, ``cosmology.age(z)``,
        ``cosmology.growthFactor(z)``, ``cosmology.sigma(R, z=...)``,
        etc. are Colossus's API, not Arborist's.
    """
    return _cosmology.setCosmology(
        name,
        params=dict(
            flat=True, Om0=Om0, Ob0=Ob0, H0=100.0 * h, sigma8=sigma8, ns=ns,
            relspecies=False,
        ),
    )


def deltac(cosmology, z):
    """
    The growing critical-overdensity barrier ``1.68647 / D(z)``, used
    as the Parkinson+08 algorithm's time variable "W(z)". Colossus's
    own `peaks.collapseOverdensity()` gives the (constant) numerator on
    its own; dividing by the growth factor to get the redshift-
    dependent barrier isn't a single Colossus call.
    """
    return peaks.collapseOverdensity() / cosmology.growthFactor(z)


def build_deltac_interpolator(cosmology, z_max=200.0, n_grid=4000):
    """
    ``z(W)`` -- the inverse of `deltac` -- as a
    `scipy.interpolate.interp1d`, used by `arborist.grow` to step
    forward in the Parkinson+08 time variable. `deltac` grows
    monotonically with z, so this is safely invertible.

    `W_grid` is built with a Python-level loop of SCALAR `deltac`
    calls, not one vectorized `deltac(cosmology, z_grid)` call --
    deliberately, to avoid a real Colossus quirk found 2026-09-18:
    a Colossus cosmology built with `interpolation=True` (the
    default -- see `build_cosmology`) answers `growthFactor` slightly
    DIFFERENTLY for a scalar query than for an array query (the array
    path goes through Colossus's own internal spline, the scalar path
    doesn't). `arborist.grow` always calls `deltac` as a SCALAR, on
    whatever `z0` a branch is currently at -- so a table built from
    the vectorized call disagreed with that scalar call by ~5e-5 in W
    right at the z=0 edge, which is enough to put `state.W0 + state.dW`
    just OUTSIDE the table's own vectorized-derived minimum on a
    tree's very first branching step at fine resolution (small `dW`),
    crashing `interp1d`'s default `bounds_error=True`. Building the
    table via the same scalar path removes the mismatch at its source
    rather than papering over the crash. This makes table construction
    ~250x slower (a Python loop of `n_grid` scalar Colossus calls
    instead of one array call -- tens of ms instead of a fraction of a
    ms) but it is built only ONCE per tree, so the cost is negligible
    next to growing/evolving the tree itself.

    `bounds_error=False, fill_value=(z_grid[0], z_grid[-1])` is kept as
    a defensive backstop on top of that fix, not a substitute for it:
    `z(W)` is genuinely monotonic, so clamping a query that still
    lands a hair outside `[W_grid.min(), W_grid.max()]` (e.g. ordinary
    float64 rounding, unrelated to the Colossus-specific bug above) to
    the nearest edge is physically exact there, not an approximation.

    Parameters
    ----------
    n_grid : int, optional
        Number of grid points. 4000 (this function's long-standing
        default) remains the default; raise it if `arborist.grow` is
        ever run at leaf-mass resolutions much finer than this project
        has validated (see `arborist.grow`'s own resolution-depth
        guidance) and interpolation ACCURACY near z=0 (not crashing --
        this function's fix already rules that out) needs tightening.
    """
    z_grid = np.logspace(0.0, np.log10(1.0 + z_max), n_grid) - 1.0
    W_grid = np.array([deltac(cosmology, float(z)) for z in z_grid])
    return interp1d(
        W_grid, z_grid, kind="linear",
        bounds_error=False, fill_value=(z_grid[0], z_grid[-1]),
    )
