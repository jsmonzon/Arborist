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

Ported from SatGen's `profiles.Green`, grounded directly in that class
plus `evolve.py`'s `msub`/`ltidal` (read in full before writing this),
per the "ground it in SatGen's real code first" pattern used throughout
this project. Two deliberate departures from a literal port, both
agreed with Sebastian (see `arborist_progress.md`'s TidalTrack scope
section and the follow-up architecture decision):

    1. `update_rmax()`'s proper root-solve for r_max/V_max (which
       exists in SatGen as the unused `update_mass_jsm`/`update_rmax`
       pair) is ALWAYS called after a mass update here -- SatGen's own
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
       no separate "rebuild the host potential" machinery needed. This
       directly answers the "which potential sources a k=3 subhalo's
       orbit" question raised 2026-09-09.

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
module loads once at import time from `potentials/etc/gvdb_mm.npy`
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

from arborist.constants import G as _G
from arborist.potentials.base import Potential, physical
from arborist.potentials.nfw import NFW

# ---------------------------------------------------------------------
# Module-level DASH-calibration data and transfer-function coefficients
# ---------------------------------------------------------------------

_ETC_DIR = os.path.join(os.path.dirname(__file__), "etc")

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


def _interp_from_grid(splines, r_by_rvir, log10fb, log10ch):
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
    val1 = float(splines[ind_low](log10fb, log10ch)[0][0])
    val2 = float(splines[ind_high](log10fb, log10ch)[0][0])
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
    against SatGen (see `arborist_progress.md`).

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

        # Physical-units multiplier for the DASH sigma interpolator --
        # same h-scaling cancellation as v_circ/v_max (see class Notes):
        # Minit [Msun/h] / rh [kpc/h] against the unchanged physical _G.
        self.sigma0 = np.sqrt(_G * self.Minit / self.rh)

        # Matches SatGen's own __init__ exactly: rmax starts at the
        # unstripped 2.163*rs value, Vmax is then computed from THAT
        # rmax via the (at fb=1) interpolated enclosed mass -- not
        # simply copied from the frozen NFW's own v_max, so this is
        # numerically comparable to SatGen's Green.__init__ output
        # directly (see the validation script referenced in
        # arborist_progress.md).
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

    def transfer(self, x):
        """Green & van den Bosch (2019) transfer function H(x|f_b,c_s),
        eqs (5-8) and Table 1 -- direct port of SatGen's
        `profiles.Green.transfer`."""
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
        return fte / (1.0 + (x * ((self.ch - rte) / (self.ch * rte))) ** delta)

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
        frac = _interp_from_grid(_MASS_SPLINES, r_by_rvir, self.log10fb, self.log10ch)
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
        frac = _interp_from_grid(_SIGMA_SPLINES, r_by_rvir, self.log10fb, self.log10ch)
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
        (dimensionless, `Mh/Minit`), then ALWAYS properly recompute
        `rmax`/`Vmax` via `update_rmax`'s root-solve.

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
        `arborist.tidal.gvdb.GvdBTidalTrack`/`Subhalo.evolve_step`,
        not by this class).
        """
        if fb == 1.0:
            return
        self.fb = max(float(fb), _FBV_MIN)
        self.Mh = self.Minit * self.fb
        self.log10fb = np.log10(self.fb)
        self.update_rmax()

    def _rmax_root(self, r):
        """f(r) = r^3*rho(r) - M(r)/(4*pi); f(r)=0 at r=r_max. Direct
        port of SatGen's `profiles.Green.rmax_root`."""
        return r**3 * self.density(r) - self.enclosed_mass(r) / (4.0 * np.pi)

    def update_rmax(self):
        """Root-solve for the current r_max (see module docstring
        point 1) and update `Vmax` to match. Direct port of SatGen's
        `profiles.Green.update_rmax`."""
        bracket = (1e-4 * self.rh, self.rh)
        sol = root_scalar(self._rmax_root, bracket=bracket, method="brentq")
        if not sol.converged:
            raise ValueError("Green.update_rmax: root finding did not converge.")
        self.rmax = sol.root
        self.Vmax = float(np.sqrt(_G * self.enclosed_mass(self.rmax) / self.rmax))

    def __repr__(self) -> str:
        return (
            f"Green(Minit={self.Minit:.3e} Msun/h, fb={self.fb:.3e}, "
            f"ch={self.ch:.2f}, z_infall={self.z_infall:.2f})"
        )
