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

Things to know when calling Colossus directly:

- `peaks`/`mass_so` module functions want mass in Msun/h, which is
  the convention the rest of Arborist uses for every mass, so call
  them with no conversion: ``peaks.lagrangianR(mass)``, not
  ``peaks.lagrangianR(mass * cosmology.h)``.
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

import math
from bisect import bisect_right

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
    deliberately, to avoid a Colossus quirk:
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
    z_grid, W_grid = _deltac_grid(cosmology, z_max, n_grid)
    return _LinearInterp(W_grid, z_grid)


class _LinearInterp:
    """
    Linear interpolation clamped to the edge values outside the grid:
    the same values as ``interp1d(x, y, kind="linear", bounds_error=False,
    fill_value=(y[0], y[-1]))``, but through `np.interp`, which costs about
    1 µs per scalar query instead of ~10 µs. This matters because
    `arborist.grow` queries ``z(W)`` once per Parkinson+08 step.
    Accepts scalars or arrays; ``.x``/``.y`` hold the grid, like `interp1d`.
    """

    __slots__ = ("x", "y", "_xs", "_ys")

    def __init__(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if np.any(np.diff(x) <= 0):
            order = np.argsort(x)
            x, y = x[order], y[order]
        self.x, self.y = x, y
        self._xs, self._ys = x.tolist(), y.tolist()

    def __call__(self, q):
        if isinstance(q, (float, int, np.floating, np.integer)):
            return interp_scalar(float(q), self._xs, self._ys)
        return np.interp(q, self.x, self.y)


def interp_scalar(x: float, xs: list, ys: list) -> float:
    """
    `np.interp` for one float, on a grid held as Python lists: the same
    formula, clamping and edge cases as NumPy's C implementation, so the
    result is identical, but without NumPy's per-call overhead (type
    checks and array conversion, ~1 µs), which dominated `arborist.grow`
    once the Colossus calls were tabulated: tree growth makes several
    such lookups per Parkinson+08 step.
    """
    if x != x:
        return x  # NaN
    if x > xs[-1]:
        return ys[-1]
    if x < xs[0]:
        return ys[0]
    j = bisect_right(xs, x) - 1
    if j >= len(xs) - 1 or xs[j] == x:
        return ys[j]
    slope = (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j])
    out = slope * (x - xs[j]) + ys[j]
    if out != out:  # as NumPy: retry from the right-hand node
        out = slope * (x - xs[j + 1]) + ys[j + 1]
        if out != out and ys[j] == ys[j + 1]:
            out = ys[j]
    return out


# Per-cosmology caches. Keyed on the Cosmology object's identity plus its
# defining parameters, so a cosmology mutated in place (or a new one that
# reuses a freed id) never gets a stale table.
_DELTAC_GRIDS = {}
_DELTAC_LISTS = {}
_SIGMA_TABLES = {}


def _cosmo_key(cosmology):
    return (id(cosmology), cosmology.Om0, cosmology.Ob0, cosmology.H0,
            cosmology.sigma8, cosmology.ns, getattr(cosmology, "Tcmb0", None))


def _deltac_grid(cosmology, z_max=200.0, n_grid=4000):
    """The scalar-built ``(z_grid, W_grid)`` behind `build_deltac_interpolator`,
    computed once per cosmology and grid (see that function for why the
    grid uses scalar `deltac` calls)."""
    key = _cosmo_key(cosmology) + (float(z_max), int(n_grid))
    grid = _DELTAC_GRIDS.get(key)
    if grid is None:
        z_grid = np.logspace(0.0, np.log10(1.0 + z_max), n_grid) - 1.0
        W_grid = np.array([deltac(cosmology, float(z)) for z in z_grid])
        grid = (z_grid, W_grid)
        _DELTAC_GRIDS[key] = grid
    return grid


def deltac_from_table(cosmology, z):
    """
    `deltac` interpolated on the same scalar-built grid as
    `build_deltac_interpolator`, so ``deltac_from_table(z_of_W(W))``
    gives back ``W`` to float rounding. `arborist.grow` uses it for the
    W of each step, so each step starts where the previous one ended
    without a scalar Colossus `growthFactor` call. It agrees with
    `deltac` to <1e-6 relative on the default grid.
    """
    key = _cosmo_key(cosmology)
    lists = _DELTAC_LISTS.get(key)
    if lists is None:
        z_grid, W_grid = _deltac_grid(cosmology)
        lists = _DELTAC_LISTS[key] = (z_grid.tolist(), W_grid.tolist())
    return interp_scalar(float(z), *lists)


class SigmaTable:
    """
    sigma(M) at z=0 and dln(sigma)/dln(R), tabulated once per cosmology
    on a fine log-mass grid from Colossus's own vectorized `sigma` (which
    matches its scalar call bit for bit, see `arborist.grow`), and
    linearly interpolated in (ln M, ln sigma).

    It replaces the 3-5 scalar Colossus calls in every Parkinson+08 step.
    Each of those calls pays Colossus's per-call overhead (hashing the
    cosmology, `splev`), which was ~2/3 of `grow_tree`'s runtime. With
    the default 6000 points over 1e2-1e17 Msun/h the interpolation error
    is ~1e-8 in sigma and ~1e-6 in the log-slope, small next to
    Colossus's own spline. Masses outside the grid fall back to the
    exact Colossus call.

        table = SigmaTable.get(cosmology)
        s = table.sigma(M); dlns_dlnR = table.dlnsigma_dlnR(M)
    """

    def __init__(self, cosmology, Mmin=1e2, Mmax=1e17, n_grid=6000):
        self.cosmology = cosmology
        lnM = np.linspace(np.log(Mmin), np.log(Mmax), n_grid)
        R = peaks.lagrangianR(np.exp(lnM))
        self.lnM = lnM
        self.lnsig = np.log(cosmology.sigma(R, z=0.0))
        self.dlns = np.asarray(cosmology.sigma(R, z=0.0, derivative=True), dtype=float)
        self._lo, self._hi = lnM[0], lnM[-1]
        # list copies for the scalar path (`interp_scalar`)
        self._lnM_l, self._lnsig_l, self._dlns_l = lnM.tolist(), self.lnsig.tolist(), self.dlns.tolist()

    @classmethod
    def get(cls, cosmology):
        key = _cosmo_key(cosmology)
        t = _SIGMA_TABLES.get(key)
        if t is None:
            t = cls(cosmology)
            _SIGMA_TABLES[key] = t
        return t

    def sigma(self, M):
        if np.ndim(M) == 0:  # scalar fast path (the per-step case)
            lnM = math.log(M)
            if not (self._lo <= lnM <= self._hi):
                return float(self.cosmology.sigma(peaks.lagrangianR(M), z=0.0))
            return math.exp(interp_scalar(lnM, self._lnM_l, self._lnsig_l))
        lnM = np.log(M)
        if np.any(lnM < self._lo) or np.any(lnM > self._hi):
            return self.cosmology.sigma(peaks.lagrangianR(M), z=0.0)
        return np.exp(np.interp(lnM, self.lnM, self.lnsig))

    def dlnsigma_dlnR(self, M):
        if np.ndim(M) == 0:
            lnM = math.log(M)
            if not (self._lo <= lnM <= self._hi):
                return float(self.cosmology.sigma(peaks.lagrangianR(M), z=0.0, derivative=True))
            return interp_scalar(lnM, self._lnM_l, self._dlns_l)
        lnM = np.log(M)
        if np.any(lnM < self._lo) or np.any(lnM > self._hi):
            return self.cosmology.sigma(peaks.lagrangianR(M), z=0.0, derivative=True)
        return np.interp(lnM, self.lnM, self.dlns)
