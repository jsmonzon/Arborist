"""
arborist.potentials.green
===========================

The Green & van den Bosch (2019) tidally-stripped NFW profile:

    rho(R,z) = H(r | f_b, c_s) * rho_NFW(R,z)

where r = sqrt(R^2+z^2), rho_NFW is the profile of the NFW halo this
subhalo had AT ACCRETION (frozen structural parameters -- see below),
and H is a transfer function, calibrated against the DASH simulation
suite, that reshapes that frozen NFW profile according to how much of
it is still bound (f_b) and how concentrated it started out (c_s).

This is the subhalo-side counterpart to `arborist.potentials.nfw.NFW`:
where `NFW` represents a halo whose structure never changes, `Green`
represents one that gets stripped over time, tracked via `update_mass_jsm`
(called by `arborist.tidal.gvdb.GvdBTidalTrack`, the mass-loss driver
that decides HOW MUCH mass is stripped each step -- this class only
knows how to reshape itself given a bound fraction, not how fast one
should be applied).

Ported from SatGen's `profiles.Green` and `evolve.py`'s
`msub`/`ltidal`, with two deliberate departures:

    1. r_max/V_max are ALWAYS recomputed after a mass update here
       (SatGen has this as the unused `update_mass_jsm`/`update_rmax`
       pair; Arborist reads r_max from a table built once by that same
       root-solve -- see `_build_rmax_table`) -- SatGen's own
       production loop instead calls the sibling `update_mass()`,
       which leaves r_max/V_max frozen at their infall values for a
       subhalo's entire post-infall life. That's an acknowledged bug
       in SatGen's actual shipped behavior, not a deliberate choice;
       Arborist fixes it.
    2. `Green` is a first-class `Potential` subclass here (it wasn't a
       `Potential` interface implementer in the same sense in SatGen,
       just a profiles.py class with a compatible duck-typed API) --
       because a `Green` instance plays TWO roles at once for any
       subhalo with its own children: it is that subhalo's own
       mass-loss bookkeeping AND, unchanged, it's exactly what an
       order+1 child's `Orbit` uses as `potential=`. Since
       `update_mass_jsm` mutates a `Green` instance IN PLACE, a
       higher-order subhalo orbiting `parent.potential` automatically
       feels its parent's current (stripped) structure every step --
       no separate "rebuild the host potential" machinery needed.

Concentration is frozen at `accretion_concentration` for a subhalo's
entire life (matching SatGen's actual behavior here -- deliberately,
per the TidalTrack scope decision, NOT tracking a time-varying
"effective concentration").

Data dependency
----------------
`enclosed_mass`/`sigma` are NOT closed-form (unlike `density`, which
*is* analytic via the transfer function times the frozen NFW's own
density) -- Green & van den Bosch (2019) calibrated them against the
DASH simulation suite as tables in (f_b, c_s, r/r_vir), which this
module loads once at import time from `tidal/etc/gvdb_mm.npy`
(enclosed mass) and `gvdb_sm.npy` (velocity dispersion), copied
byte-for-byte from SatGen's own `src/etc/`. `gvdb_pm.npy` (SatGen's
third table, for `d2Phidr2`) is NOT copied -- nothing in Arborist
consumes that quantity yet (same spirit as SatGen's own `Green.Phi`
being left unimplemented -- "not needed"; add it if a future feature
needs it). See Green & van den Bosch (2019), MNRAS, for the underlying
physics and DASH calibration.

Building ~131 `RectBivariateSpline` objects (one per r-slice) is done
ONCE at module-import time, shared by every `Green` instance -- same
pattern SatGen's own `config.py` uses, and for the same reason: with
potentially thousands of subhalos, rebuilding these per-instance would
be needlessly expensive, and the calibration data doesn't depend on
any one halo's own parameters.
"""

from __future__ import annotations

import os

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import root_scalar

from arborist.config import G as _G
from arborist.potentials.base import Potential, physical
from arborist.potentials.nfw import NFW

# ---------------------------------------------------------------------
# Module-level DASH-calibration data and transfer-function coefficients
# ---------------------------------------------------------------------

_ETC_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "tidal", "etc")

# Transfer-function fit coefficients, Table 1 of Green & van den Bosch
# (2019) -- ported byte-for-byte from SatGen's config.py (cfg.gvdb_fp).
_GVDB_FP = np.array([
    3.37821658e-01, -2.21730464e-04, 1.56793984e-01, 1.33726984e+00,
    4.47757739e-01, 2.71551083e-01, -1.98632609e-01, 1.05905814e-02,
    -1.11879075e+00, 9.26587706e-02, 4.43963825e-01, -3.46205146e-02,
    -3.37271922e-01, -9.91000445e-02, 4.14500861e-01,
])

_N_FB, _N_R, _N_CS = 100, 131, 30
_FB_VALS = np.logspace(-5, 0, _N_FB)
_R_VALS = np.logspace(-5.5, 1.0, _N_R)  # r / r_vir, dimensionless
_CS_VALS = np.logspace(0, np.log10(40), _N_CS)
_LOG_FB_VALS = np.log10(_FB_VALS)
_LOG_CS_VALS = np.log10(_CS_VALS)
_RV_MIN, _RV_MAX = float(_R_VALS.min()), float(_R_VALS.max())
_FBV_MIN = float(_FB_VALS.min())  # matches SatGen's phi_res floor, 10^-5

_gvdb_mm = np.load(os.path.join(_ETC_DIR, "gvdb_mm.npy"))  # enclosed-mass grid
_gvdb_sm = np.load(os.path.join(_ETC_DIR, "gvdb_sm.npy"))  # velocity-dispersion grid

_MASS_SPLINES = [
    RectBivariateSpline(_LOG_FB_VALS, _LOG_CS_VALS, _gvdb_mm[:, :, i])
    for i in range(_N_R)
]
_SIGMA_SPLINES = [
    RectBivariateSpline(_LOG_FB_VALS, _LOG_CS_VALS, _gvdb_sm[:, :, i])
    for i in range(_N_R)
]

def _make_point_evaluator():
    """
    Return ``f(spline, x, y) -> float``, the value of a
    `RectBivariateSpline` at one point: ``float(spline(x, y)[0][0])``.

    `RectBivariateSpline.__call__` spends most of its time on input
    checks before it reaches FITPACK's ``bispev``. The DASH lookups below
    run a few hundred thousand times per tree, so when this SciPy has the
    private ``scipy.interpolate._fitpack.bispev`` with the signature we
    expect, we call it directly. We check at import that it gives exactly
    the same values as the public call on a handful of points; on any
    mismatch or error (e.g. another SciPy's private API) we fall back to
    the public call. Either way the numbers are identical.
    """
    def public(spline, x, y):
        return float(spline(x, y)[0][0])

    try:
        from scipy.interpolate import _fitpack as _fp

        bispev = _fp.bispev
    except Exception:
        return public

    def direct(spline, x, y):
        tx, ty, c, kx, ky = spline._arborist_tck
        z, ier = bispev(tx, ty, c, kx, ky, np.array([x], dtype=float), np.array([y], dtype=float))
        if ier != 0:
            raise ValueError(f"bispev error code {ier}")
        return float(np.asarray(z).reshape(-1)[0])

    try:
        for sp in (_MASS_SPLINES[0], _MASS_SPLINES[65], _SIGMA_SPLINES[-1]):
            tx, ty = sp.tck[:2]
            for x, y in ((-4.3, 0.7), (-0.2, 1.4), (-1.1, 0.05)):
                sp._arborist_tck = tuple(sp.tck[:3]) + tuple(sp.degrees)
                if direct(sp, x, y) != public(sp, x, y):
                    return public
    except Exception:
        return public
    return direct


def _attach_tck(splines):
    for sp in splines:
        sp._arborist_tck = tuple(sp.tck[:3]) + tuple(sp.degrees)


_attach_tck(_MASS_SPLINES)
_attach_tck(_SIGMA_SPLINES)
_spline_at = _make_point_evaluator()


# r_max / r_h as a function of (f_b, c_s). A stripped Green profile's
# shape depends only on (f_b, c_s) in units of r_h, so r_max/r_h does too;
# it is tabulated once by the exact root-find (`_build_rmax_table`, written
# to etc/gvdb_rmax.npz) and interpolated in `Green.update_mass_jsm` instead
# of root-finding after every mass update. Two tables: one in log10 f_b for
# f_b <= _RMAX_FB_SPLIT, and one in log10(1 - f_b) above it, because the
# transfer function's (1 - f_b)^0.0106 term makes r_max change steeply as
# f_b -> 1. Outside the tables' concentration range the exact root-find is
# used.
_RMAX_TABLE_PATH = os.path.join(_ETC_DIR, "gvdb_rmax.npz")
_RMAX_FB_SPLIT = 0.9
_RMAX_LOG_1MFB_MIN = -10.0
_RMAX_SPLINES = None
_RMAX_LOG_CS_RANGE = (np.inf, -np.inf)
if os.path.exists(_RMAX_TABLE_PATH):
    _rmax_tab = np.load(_RMAX_TABLE_PATH)
    _RMAX_SPLINES = (
        RectBivariateSpline(_rmax_tab["log10fb"], _rmax_tab["log10cs"], _rmax_tab["low"]),
        RectBivariateSpline(_rmax_tab["log10_1mfb"], _rmax_tab["log10cs"], _rmax_tab["high"]),
    )
    _attach_tck(_RMAX_SPLINES)
    _RMAX_LOG_CS_RANGE = (float(_rmax_tab["log10cs"][0]), float(_rmax_tab["log10cs"][-1]))


def _tabulated_log10_rmax_over_rh(fb, log10fb, log10ch):
    """log10(r_max/r_h) from the r_max tables, or None outside them."""
    if _RMAX_SPLINES is None or not (_RMAX_LOG_CS_RANGE[0] <= log10ch <= _RMAX_LOG_CS_RANGE[1]):
        return None
    if fb <= _RMAX_FB_SPLIT:
        return _spline_at(_RMAX_SPLINES[0], log10fb, log10ch)
    x = max(np.log10(max(1.0 - fb, 1e-300)), _RMAX_LOG_1MFB_MIN)
    return _spline_at(_RMAX_SPLINES[1], x, log10ch)


def _exact_log10_rmax_over_rh(g):
    """Root-find for one (f_b, c_s) state of Green `g`, bracketed like
    `update_rmax` ([1e-4 r_h, r_h]) and widened to 10 r_h only where
    r_max lies beyond r_h (c_s < 2.163, barely stripped) -- not always,
    since past a few r_h the DASH table is extrapolating."""
    lo, hi = 1e-4 * g.rh, g.rh
    if g._rmax_root(lo) * g._rmax_root(hi) > 0:
        hi = 10.0 * g.rh
    sol = root_scalar(g._rmax_root, bracket=(lo, hi), method="brentq", xtol=1e-12 * g.rh)
    return np.log10(sol.root / g.rh)


def _build_rmax_table(n_low=201, n_high=121, n_cs=121):
    """Tabulate log10(r_max/r_h) with the exact root-find on
    (log10 f_b in [-5, log10 0.95]) x (log10 c_s) and
    (log10(1 - f_b) in [-10, log10 0.2]) x (log10 c_s), overlapping
    around _RMAX_FB_SPLIT, and write etc/gvdb_rmax.npz. Run once, after
    any change to the DASH tables:
    ``python -c "from arborist.potentials.green import _build_rmax_table; _build_rmax_table()"``
    """
    from arborist import build_cosmology

    cosmology = build_cosmology(h=0.7, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0)
    log10fb = np.linspace(np.log10(_FBV_MIN), np.log10(0.95), n_low)
    log10_1mfb = np.linspace(_RMAX_LOG_1MFB_MIN, np.log10(0.2), n_high)
    log10cs = np.linspace(_LOG_CS_VALS[0], _LOG_CS_VALS[-1], n_cs)
    low = np.empty((n_low, n_cs))
    high = np.empty((n_high, n_cs))
    for j, lc in enumerate(log10cs):
        g = Green(1e10, 10**lc, delta=200.0, z=0.0, cosmology=cosmology)
        for table, fbs in ((low, 10**log10fb), (high, 1.0 - 10**log10_1mfb)):
            for i, fb in enumerate(fbs):
                g.fb, g.log10fb = fb, np.log10(fb)
                g.Mh = g.Minit * fb
                table[i, j] = _exact_log10_rmax_over_rh(g)
    np.savez(_RMAX_TABLE_PATH, log10fb=log10fb, log10_1mfb=log10_1mfb, log10cs=log10cs,
             low=low, high=high)
    return low, high


def _interp_from_grid(splines, r_by_rvir, log10fb, log10ch, cache=None):
    """Shared linear-in-r-slice interpolation used by both the
    enclosed-mass and velocity-dispersion DASH grids -- direct port of
    SatGen's `profiles.Green._from_interp`, modulo one deliberate
    guard: SatGen's own version can index `splines[-1]` (silently
    wrapping to the LAST r-slice) if `r_by_rvir` lands exactly on the
    grid's minimum edge, because `np.searchsorted` returns 0 there and
    SatGen never floors `ind_low` at 0. Clamped here instead -- this
    only changes behavior in that one degenerate edge case (r exactly
    at 10^-5.5 r_vir), never in normal use."""
    r_by_rvir = min(max(r_by_rvir, _RV_MIN), _RV_MAX)
    ind_high = np.searchsorted(_R_VALS, r_by_rvir)
    ind_high = min(max(ind_high, 1), _N_R - 1)
    ind_low = ind_high - 1
    if cache is None:
        val1 = _spline_at(splines[ind_low], log10fb, log10ch)
        val2 = _spline_at(splines[ind_high], log10fb, log10ch)
    else:
        # `cache` maps r-slice index -> that slice's spline value at this
        # (log10fb, log10ch); valid for one mass state (see Green._caches)
        val1 = cache.get(ind_low)
        if val1 is None:
            val1 = cache[ind_low] = _spline_at(splines[ind_low], log10fb, log10ch)
        val2 = cache.get(ind_high)
        if val2 is None:
            val2 = cache[ind_high] = _spline_at(splines[ind_high], log10fb, log10ch)
    frac = (r_by_rvir - _R_VALS[ind_low]) / (_R_VALS[ind_high] - _R_VALS[ind_low])
    return val1 + (val2 - val1) * frac


class Green(Potential):
    r"""
    The Green & van den Bosch (2019) tidally-stripped profile.

    Syntax
    ------
        sub = Green(accretion_mass=1e10, accretion_concentration=15.0,
                     delta=200.0, z=1.5, cosmology=cosmology)

    Parameters
    ----------
    accretion_mass : float
        Halo mass [Msun/h] at infall (SatGen: `Mi`) -- frozen forever,
        this is `self.Minit`, the normalization every bound fraction
        is measured against.
    accretion_concentration : float
        NFW concentration at infall -- frozen forever (see module
        docstring: no "effective concentration" tracking).
    delta : float
        Spherical overdensity (units of critical density) `accretion_mass`
        is defined at.
    z : float
        Redshift at infall.
    cosmology : colossus.cosmology.cosmology.Cosmology
        Retained for the `*_physical` methods' native<->physical
        conversion, same as `NFW`.

    Attributes
    ----------
    Minit : float
        Frozen accretion-time mass [Msun/h] (SatGen: `.Minit`).
    Mh : float
        CURRENT bound mass [Msun/h] -- mutated in place by
        `update_mass_jsm`. This is what `.mass` (below) exposes, and
        matches SatGen's own `Green.Mh`/`p.Mh` -- e.g. the Coulomb
        logarithm in `arborist.core.orbit._coulomb_log` reads a host's
        *current* mass, not its accretion mass, matching SatGen's own
        `lnL = np.log(p.Mh/m)`.
    mass : float (property)
        Alias for `Mh`, for interface parity with `NFW.mass` --
        `arborist.core.orbit`'s Coulomb-log helper reads `potential.mass`
        generically regardless of which `Potential` subclass it's given.
    fb : float
        Current bound fraction `Mh / Minit`, in [~1e-5, 1].
    ch : float
        Frozen accretion concentration (SatGen: `.ch`).
    rh, rs : float
        Frozen halo/scale radius [kpc/h] of the infall-time NFW
        structure (SatGen: `.rh`/`.rs`) -- reused from a private `NFW`
        instance built at `__init__` rather than re-derived here, so
        Green's rho_crit/h-scaling handling can never drift from
        `NFW`'s own (already validated) derivation.
    rmax, Vmax : float
        Radius of peak circular velocity [kpc/h] and its value
        [kpc/Gyr, physical] -- start at the (unstripped) infall values
        and get properly recomputed via a root-solve every time
        `update_mass_jsm` is called (see module docstring point 1).
    is_spherical : bool
        Always True.

    Notes
    -----
    Same h-scaling categories as `NFW` (see that class's Notes for the
    full derivation): `density`/`enclosed_mass`/`fgrav` are h-scaled,
    NOT physical; `circular_velocity`/`sigma` ARE genuinely physical.
    The general reason `circular_velocity` comes out h-independent
    isn't special to NFW's closed form -- it's the identity
    `v_circ(r) = sqrt(G*M(r)/r)`, true for ANY spherical profile, and
    `enclosed_mass` is h-scaled (Msun/h) the exact same way for `Green`
    as for `NFW` (both are `Minit`/`mass`-like quantities times a
    dimensionless shape factor) -- so the same cancellation against
    the unchanged physical `_G` applies here too, verified numerically
    against SatGen.

    `potential()` is Arborist-original, NOT ported from SatGen --
    SatGen's own `Green` class skips it ("not implemented currently,
    since not needed"). Implemented here via direct numerical
    integration of the standard spherical relation, since `Orbit`'s
    integrator itself never calls it (it uses `fgrav_physical`
    directly) -- this exists only so `Green` is a fully functional
    `Potential`, e.g. for energy-conservation diagnostics.
    """

    is_spherical = True

    def __init__(self, accretion_mass, accretion_concentration, delta, z, cosmology):
        self.Minit = float(accretion_mass)
        self.ch = float(accretion_concentration)
        self.delta = float(delta)
        self.z_infall = float(z)
        self.cosmology = cosmology

        # Frozen infall-time NFW structure -- see class Notes on why
        # this is built via a private NFW instance rather than
        # re-deriving rho_crit/rh/rs by hand.
        self._nfw_infall = NFW(
            mass=self.Minit, concentration=self.ch, delta=self.delta,
            z=self.z_infall, cosmology=cosmology,
        )
        self.rh = self._nfw_infall.halo_radius
        self.rs = self._nfw_infall.scale_radius

        self.Mh = self.Minit
        self.fb = 1.0
        self.log10fb = 0.0
        self.log10ch = np.log10(self.ch)
        self._cache_log10fb = None  # mass state the caches below belong to

        # Physical-units multiplier for the DASH sigma interpolator --
        # same h-scaling cancellation as v_circ/v_max (see class Notes):
        # Minit [Msun/h] / rh [kpc/h] against the unchanged physical _G.
        self.sigma0 = np.sqrt(_G * self.Minit / self.rh)

        # Matches SatGen's own __init__ exactly: rmax starts at the
        # unstripped 2.163*rs value, Vmax is then computed from THAT
        # rmax via the (at fb=1) interpolated enclosed mass -- not
        # simply copied from the frozen NFW's own v_max, so this is
        # numerically comparable to SatGen's Green.__init__ output.
        self.rmax = self._nfw_infall.r_max
        self.Vmax = float(np.sqrt(_G * self.enclosed_mass(self.rmax) / self.rmax))

    @property
    def mass(self):
        """Current bound mass [Msun/h] -- alias for `Mh`, see class
        docstring."""
        return self.Mh

    @property
    def concentration(self):
        """Frozen accretion concentration -- alias for `ch`, for
        interface parity with `NFW.concentration` (the canonical
        Arborist name any generic `Potential`-consuming code, e.g.
        `arborist.tidal.gvdb.alpha_from_concentration`, should read).
        `ch` is kept as the primary attribute name because it matches
        SatGen's own `Green.ch` 1:1, aiding direct validation."""
        return self.ch

    def _caches(self):
        """Per-mass-state caches: DASH r-slice values for M(<r) and
        sigma(r), and the transfer function's three coefficients. All
        depend only on (f_b, c_s), and f_b changes once per step while
        these are evaluated many times per step; rebuilt whenever
        `log10fb` has changed. Values are bit-identical to the uncached
        computation."""
        if self._cache_log10fb != self.log10fb:
            self._cache_log10fb = self.log10fb
            self._mass_slices = {}
            self._sigma_slices = {}
            self._transfer_coeffs = self._compute_transfer_coeffs()

    def _compute_transfer_coeffs(self):
        """(f_te, (c_s - r_te)/(c_s r_te), delta) of the transfer
        function -- eqs (5-8) and Table 1 of Green & van den Bosch (2019)."""
        fp = _GVDB_FP
        fte = 10 ** (
            fp[0] * (self.ch / 10.0) ** fp[1] * self.log10fb
            + fp[2] * (1.0 - self.fb) ** fp[3] * self.log10ch
        )
        rte = 10 ** (
            self.log10ch
            + fp[4] * (self.ch / 10.0) ** fp[5] * self.log10fb
            + fp[6] * (1.0 - self.fb) ** fp[7] * self.log10ch
        ) * np.exp(fp[8] * (self.ch / 10.0) ** fp[9] * (1.0 - self.fb))
        delta = 10 ** (
            fp[10] + fp[11] * (self.ch / 10.0) ** fp[12] * self.log10fb
            + fp[13] * (1.0 - self.fb) ** fp[14] * self.log10ch
        )
        rte = min(rte, self.ch)
        return fte, (self.ch - rte) / (self.ch * rte), delta

    def transfer(self, x):
        """Green & van den Bosch (2019) transfer function H(x|f_b,c_s),
        eqs (5-8) and Table 1 -- direct port of SatGen's
        `profiles.Green.transfer`."""
        self._caches()
        fte, a, delta = self._transfer_coeffs
        return fte / (1.0 + (x * a) ** delta)

    @property
    def truncation_radius(self):
        """The transfer function's r_te [kpc/h], eq (7) of Green & van den
        Bosch (2019): where the stripped profile starts to steepen, not
        where it ends. Equals `rh` before any stripping. SatGen's
        `profiles.Green.rte`."""
        self._caches()
        return self.rs / (self._transfer_coeffs[1] + 1.0 / self.ch)

    @physical(power_of_h=2)
    def density(self, R, z=0.0):
        """Local density [Msun/h per (kpc/h)^3] -- h-scaled, like
        `NFW.density` (see class Notes). Analytic: the transfer
        function times the frozen infall-time NFW's own density."""
        r = np.sqrt(R**2 + z**2)
        x = r / self.rs
        return self.transfer(x) * self._nfw_infall.density(R, z)

    def enclosed_mass(self, R, z=0.0):
        """Mass [Msun/h] enclosed within r=sqrt(R^2+z^2) -- h-scaled.
        NOT analytic -- from the DASH-calibrated interpolation grid
        (see module docstring), since the transfer function reshapes
        the profile in a way that doesn't integrate in closed form."""
        r = np.sqrt(R**2 + z**2)
        r_by_rvir = r / self.rh
        self._caches()
        frac = _interp_from_grid(_MASS_SPLINES, r_by_rvir, self.log10fb, self.log10ch,
                                 self._mass_slices)
        return frac * self.Minit

    def rhobar(self, R, z=0.0):
        """Mean density [Msun/h per (kpc/h)^3] within r=sqrt(R^2+z^2)
        -- h-scaled, like `density`/`enclosed_mass`."""
        r = np.sqrt(R**2 + z**2)
        return self.enclosed_mass(R, z) / (4.0 / 3.0 * np.pi * r**3)

    @physical(power_of_h=-1)
    def tdyn(self, R, z=0.0):
        """Dynamical time [Gyr] within r=sqrt(R^2+z^2) -- NOT
        h-independent, use `tdyn_physical`."""
        return np.sqrt(3.0 * np.pi / (16.0 * _G * self.rhobar(R, z)))

    @physical(power_of_h=1)
    def fgrav(self, R, z):
        """Gravitational acceleration [(kpc/Gyr)^2 (kpc/h)^-1] at
        (R,z) -- NOT h-independent, use `fgrav_physical`. Returns
        (fR, fphi, fz)."""
        r = np.sqrt(R**2 + z**2)
        fac = -_G * self.enclosed_mass(R, z) / r**3
        return fac * R, 0.0, fac * z

    def circular_velocity(self, R, z=0.0):
        """Circular velocity [kpc/Gyr] at r=sqrt(R^2+z^2) -- genuinely
        physical (h-independent), via the general identity
        v_circ=sqrt(G*M(r)/r) -- see class Notes."""
        r = np.sqrt(R**2 + z**2)
        return np.sqrt(_G * self.enclosed_mass(R, z) / r)

    @physical(power_of_h=0)
    def sigma(self, R, z=0.0):
        """1D velocity dispersion [kpc/Gyr] at r=sqrt(R^2+z^2), from
        the DASH-calibrated interpolation grid -- genuinely physical
        (h-independent), like `circular_velocity` (see class Notes)."""
        r = np.sqrt(R**2 + z**2)
        r_by_rvir = r / self.rh
        self._caches()
        frac = _interp_from_grid(_SIGMA_SPLINES, r_by_rvir, self.log10fb, self.log10ch,
                                 self._sigma_slices)
        return frac * self.sigma0

    def potential(self, R, z=0.0):
        """Gravitational potential [(kpc/Gyr)^2] -- genuinely physical.
        Arborist-original (SatGen skips this), via
        Phi(r) = -G*M(r)/r - 4*pi*G*int_r^inf r' rho(r') dr' -- see
        class Notes. Diagnostic use only; `Orbit` never calls this."""
        r = np.sqrt(R**2 + z**2)
        r = max(r, 1e-8 * self.rs)
        tail, _ = quad(lambda rp: rp * self.density(rp), r, np.inf, limit=200)
        return float(-_G * self.enclosed_mass(r) / r - 4.0 * np.pi * _G * tail)

    def update_mass_jsm(self, fb):
        """
        Update this Green profile's bound mass/fraction to `fb`
        (dimensionless, `Mh/Minit`), then ALWAYS recompute `rmax`/`Vmax`:
        from the tabulated r_max(f_b, c_s) (see `_build_rmax_table`),
        or, outside the table's concentration range, by `update_rmax`'s
        exact root-solve.

        Direct port of SatGen's `profiles.Green.update_mass_jsm`, with
        the one deliberate difference documented in the module
        docstring: SatGen's own production loop never actually calls
        this method (it calls the sibling `update_mass`, which skips
        the `update_rmax` call and leaves rmax/Vmax stale at their
        infall values) -- Arborist always takes this path.

        `fb` is floored at the DASH grid's own calibration floor
        (`_FBV_MIN = 1e-5`, matching SatGen's `phi_res`) -- below that
        the interpolation tables aren't calibrated at all, independent
        of whatever `ResolutionConfig.disruption_mass_resolution` a
        run is using (that's a separate, coarser floor applied by
        `arborist.evolve.evolve_tree`,
        not by this class).
        """
        if fb == 1.0:
            return
        self.fb = max(float(fb), _FBV_MIN)
        self.Mh = self.Minit * self.fb
        self.log10fb = np.log10(self.fb)
        log_ratio = _tabulated_log10_rmax_over_rh(self.fb, self.log10fb, self.log10ch)
        if log_ratio is None:
            self.update_rmax()
        else:
            self.rmax = self.rh * 10**log_ratio
            self.Vmax = float(np.sqrt(_G * self.enclosed_mass(self.rmax) / self.rmax))

    def _rmax_root(self, r):
        """f(r) = r^3*rho(r) - M(r)/(4*pi); f(r)=0 at r=r_max. Direct
        port of SatGen's `profiles.Green.rmax_root`."""
        return r**3 * self.density(r) - self.enclosed_mass(r) / (4.0 * np.pi)

    def update_rmax(self):
        """Root-solve for the current r_max (see module docstring
        point 1) and update `Vmax` to match. Direct port of SatGen's
        `profiles.Green.update_rmax`.

        Warm-starts brentq's bracket around the PREVIOUS `rmax`
        (mass loss is smooth step-to-step, so rmax moves smoothly
        too, [1e-4*rh, rh] otherwise spans 4 orders of magnitude and
        costs brentq ~13-15 evaluations every call) -- but only when that narrow bracket still actually
        brackets a sign change; otherwise this falls straight back to
        the original full [1e-4*rh, rh] bracket. So this can only
        change how many evaluations the common case takes, never
        whether update_rmax converges or what it converges to.
        """
        full_bracket = (1e-4 * self.rh, self.rh)
        prev_rmax = getattr(self, "rmax", None)
        if prev_rmax is not None:
            lo = max(full_bracket[0], prev_rmax / 10.0)
            hi = min(full_bracket[1], prev_rmax * 10.0)
            # scipy raises ValueError itself when a bracket has no sign
            # change -- catching that and falling through to the full
            # bracket below costs no extra evaluations beyond what brentq
            # needed anyway to find out (an earlier version pre-checked
            # the bracket with 2 manual `_rmax_root` calls first, which
            # cost MORE than the brentq iterations it saved).
            if lo < hi:
                try:
                    sol = root_scalar(self._rmax_root, bracket=(lo, hi), method="brentq")
                except ValueError:
                    sol = None  # narrow bracket didn't hold -- fall through to the full one
                if sol is not None and sol.converged:
                    self.rmax = sol.root
                    self.Vmax = float(np.sqrt(_G * self.enclosed_mass(self.rmax) / self.rmax))
                    return
        sol = root_scalar(self._rmax_root, bracket=full_bracket, method="brentq")
        if not sol.converged:
            raise ValueError("Green.update_rmax: root finding did not converge.")
        self.rmax = sol.root
        self.Vmax = float(np.sqrt(_G * self.enclosed_mass(self.rmax) / self.rmax))

    def __repr__(self) -> str:
        return (
            f"Green(Minit={self.Minit:.3e} Msun/h, fb={self.fb:.3e}, "
            f"ch={self.ch:.2f}, z_infall={self.z_infall:.2f})"
        )
