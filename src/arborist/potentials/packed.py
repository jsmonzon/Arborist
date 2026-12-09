"""
arborist.potentials.packed
==========================

`PackedPotentials`: many spherical host potentials, frozen for one time
step and stored as flat NumPy arrays, so that the radial quantities the
orbit equations need (gravitational acceleration, density and velocity
dispersion) can be evaluated for a whole batch of orbits in one
vectorized call (`PackedPotentials.radial_terms`) or inside the compiled
kernel of `arborist.core.orbit_batch`.

Why this is exact, not an approximation
---------------------------------------
Within one step of `arborist.evolve.evolve_tree` every host potential is
frozen: an `NFW` never changes, and a `Green` profile changes its bound
fraction only *between* steps. For a fixed bound fraction f_b and
concentration c_s, `Green.enclosed_mass` and `Green.sigma` are a
piecewise-linear interpolation in r/r_vir between the 131 DASH r-slices,
each slice being a bicubic spline in (log10 f_b, log10 c_s). Packing
therefore evaluates, once per profile, the 131 slice values for its
current (f_b, c_s) -- a "DASH row" -- and the per-radius work becomes
the same linear interpolation `Green` itself does. All 262 slice splines
(enclosed mass and dispersion) share one knot grid, so a row is computed
for every profile at once as a tensor-product B-spline contraction
(`dash_rows`), identical to evaluating each `RectBivariateSpline` (to
~1e-16, see `tests/test_packed.py`).

Units
-----
Parameter arrays are stored in each potential's native h-scaled units
(kpc/h, Msun/h), exactly as `NFW` and `Green` hold them. `radial_terms`
takes and returns *physical* quantities, applying the same powers of h
as the `*_physical` methods (see `arborist.potentials.base.physical`).

References
----------
- Navarro, Frenk & White (1997), ApJ 490, 493 -- the NFW profile.
- Zentner & Bullock (2003), ApJ 598, 49 -- NFW velocity-dispersion fit.
- Green & van den Bosch (2019), MNRAS 490, 2091 -- the stripped profile
  and its DASH-calibrated enclosed-mass and dispersion tables.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.interpolate import BSpline

from arborist.constants import G as _G
from arborist.potentials import green as _green
from arborist.potentials.green import Green
from arborist.potentials.nfw import NFW

__all__ = ["PackedPotentials", "dash_rows", "KIND_NFW", "KIND_GREEN"]

KIND_NFW = 0
KIND_GREEN = 1

_TINY = 1e-8  # same guard as arborist.core.orbit

# ---------------------------------------------------------------------
# DASH tables as one tensor-product spline
# ---------------------------------------------------------------------

_TX, _TY = _green._MASS_SPLINES[0].get_knots()
_KX, _KY = _green._MASS_SPLINES[0].degrees
_NCX, _NCY = len(_TX) - _KX - 1, len(_TY) - _KY - 1
# coefficient cube, shape (n_coef_x, n_coef_y, 2 * N_R): mass slices first
_COEFFS = np.concatenate(
    [
        np.stack([s.get_coeffs().reshape(_NCX, _NCY) for s in splines], axis=-1)
        for splines in (_green._MASS_SPLINES, _green._SIGMA_SPLINES)
    ],
    axis=-1,
)
_N_R = _green._N_R
R_GRID = np.ascontiguousarray(_green._R_VALS)  #: r / r_vir of the DASH slices
RV_MIN, RV_MAX = _green._RV_MIN, _green._RV_MAX


def _basis(x, knots, degree):
    """Non-zero B-spline basis values and their column indices,
    shape (n, degree + 1) each. Points are clamped to the spline's
    bounding box first, which is what FITPACK's `bispeu` (behind
    `RectBivariateSpline.ev`) does."""
    x = np.clip(np.asarray(x, dtype=float), knots[degree], knots[-degree - 1])
    dm = BSpline.design_matrix(x, knots, degree, extrapolate=True).tocsr()
    dm.sort_indices()
    n = len(x)
    # every row has exactly degree + 1 stored entries (some may be 0.0)
    return dm.data.reshape(n, degree + 1), dm.indices.reshape(n, degree + 1)


def dash_rows(log10fb, log10cs):
    """
    The 131 DASH r-slice values of M(<r)/M_acc and sigma(r)/sigma0 for
    each (log10 f_b, log10 c_s) pair.

    Syntax
    ------
        mass_rows, sigma_rows = dash_rows(log10fb, log10cs)

    Parameters
    ----------
    log10fb, log10cs : array_like, shape (n,)
        Bound fractions and infall concentrations, as stored on `Green`
        (`Green.log10fb`, `Green.log10ch`).

    Returns
    -------
    mass_rows, sigma_rows : ndarray, shape (n, 131)
        Row ``i`` equals ``[spline(log10fb[i], log10cs[i]) for spline in
        _MASS_SPLINES]`` (respectively `_SIGMA_SPLINES`) in
        `arborist.potentials.green`.
    """
    wx, ix = _basis(np.atleast_1d(log10fb), _TX, _KX)
    wy, iy = _basis(np.atleast_1d(log10cs), _TY, _KY)
    out = np.zeros((len(wx), _COEFFS.shape[-1]))
    for a in range(_KX + 1):
        for b in range(_KY + 1):
            out += (wx[:, a] * wy[:, b])[:, None] * _COEFFS[ix[:, a], iy[:, b], :]
    return out[:, :_N_R], out[:, _N_R:]


def _green_rows(profiles: Sequence[Green]):
    """DASH rows for each `Green` in `profiles`, cached on the profile
    for its current mass state (they are recomputed only after
    `Green.update_mass_jsm` changes `log10fb`)."""
    stale = [g for g in profiles
             if getattr(g, "_dash_rows_log10fb", None) != g.log10fb]
    if stale:
        m_rows, s_rows = dash_rows([g.log10fb for g in stale], [g.log10ch for g in stale])
        for g, m_row, s_row in zip(stale, m_rows, s_rows):
            g._dash_rows_log10fb = g.log10fb
            g._dash_rows = (m_row, s_row)
    return (np.array([g._dash_rows[0] for g in profiles]).reshape(-1, _N_R),
            np.array([g._dash_rows[1] for g in profiles]).reshape(-1, _N_R))


# ---------------------------------------------------------------------
# Packed potentials
# ---------------------------------------------------------------------

class PackedPotentials:
    """
    A list of spherical host potentials (`NFW` or `Green`), frozen for
    one time step, flattened into per-potential parameter arrays.

    Syntax
    ------
        packed = PackedPotentials([host_nfw, parent_green, ...], h=0.7)
        g_r, rho, sigma = packed.radial_terms(r_phys, which)

    Parameters
    ----------
    potentials : sequence of NFW or Green
        The distinct host potentials of the batch. Repeated objects are
        allowed but wasteful; `arborist.core.orbit_batch` de-duplicates
        them before packing.
    h : float
        Dimensionless Hubble parameter, for the native <-> physical
        conversion.

    Attributes
    ----------
    n : int
        Number of packed potentials.
    kind : ndarray of int8
        `KIND_NFW` or `KIND_GREEN` per potential.
    mass : ndarray
        Current host mass [Msun/h] (`NFW.mass`, `Green.Mh`), used by
        the Coulomb logarithm ln(M_host / m).
    rs, rho0 : ndarray
        Scale radius [kpc/h] and NFW density normalization
        [Msun/h (kpc/h)^-3] -- for a `Green`, those of its frozen
        infall-time NFW.
    phi0, vmax : ndarray
        NFW only: potential normalization [(kpc/Gyr)^2] and peak
        circular velocity [kpc/Gyr] (0 for a `Green`).
    rh, minit, sigma0 : ndarray
        `Green` only: frozen halo radius [kpc/h], accretion mass
        [Msun/h] and dispersion unit [kpc/Gyr] (0 for an `NFW`).
    fte, ate, dte : ndarray
        `Green` only: the transfer-function coefficients
        H(x) = fte / (1 + (x ate)^dte) for the current bound fraction.
    row : ndarray of int
        Index into `mass_rows`/`sigma_rows` (-1 for an `NFW`).
    mass_rows, sigma_rows : ndarray, shape (n_green, 131)
        DASH rows (see `dash_rows`).
    """

    def __init__(self, potentials: Sequence, h: float):
        self.h = float(h)
        n = len(potentials)
        self.n = n
        self.kind = np.zeros(n, dtype=np.int8)
        self.row = np.full(n, -1, dtype=np.int64)
        for name in ("mass", "rs", "rho0", "phi0", "vmax", "rh", "minit",
                     "sigma0", "fte", "ate", "dte"):
            setattr(self, name, np.zeros(n))

        greens = []
        for i, p in enumerate(potentials):
            if not getattr(p, "is_spherical", False):
                raise TypeError(f"PackedPotentials supports spherical potentials only, got {p!r}")
            if isinstance(p, Green):
                p._caches()
                fte, ate, dte = p._transfer_coeffs
                self.kind[i] = KIND_GREEN
                self.row[i] = len(greens)
                self.mass[i] = p.Mh
                self.rs[i] = p.rs
                self.rho0[i] = p._nfw_infall._rho_0
                self.rh[i] = p.rh
                self.minit[i] = p.Minit
                self.sigma0[i] = p.sigma0
                self.fte[i], self.ate[i], self.dte[i] = fte, ate, dte
                greens.append(p)
            elif isinstance(p, NFW):
                self.kind[i] = KIND_NFW
                self.mass[i] = p.mass
                self.rs[i] = p.scale_radius
                self.rho0[i] = p._rho_0
                self.phi0[i] = p._Phi_0
                self.vmax[i] = p.v_max
            else:
                raise TypeError(f"PackedPotentials cannot pack {type(p).__name__}")
        self.mass_rows, self.sigma_rows = _green_rows(greens)

    def radial_terms(self, r_phys, which):
        """
        Radial gravitational acceleration, density and 1D velocity
        dispersion at physical radius `r_phys` in potential `which`.

        Parameters
        ----------
        r_phys : ndarray
            Physical radii [kpc].
        which : ndarray of int
            Index of the potential for each radius (same shape).

        Returns
        -------
        g_r : ndarray
            Signed radial acceleration [kpc Gyr^-2], negative inward;
            equals ``p.fgrav_physical(r, 0)[0]``.
        rho : ndarray
            Density [Msun kpc^-3]; equals ``p.density_physical(r)``.
        sigma : ndarray
            Velocity dispersion [kpc/Gyr]; equals ``p.sigma_physical(r)``.
        """
        h = self.h
        r_nat = np.maximum(r_phys, _TINY) * h
        kind = self.kind[which]
        rs = self.rs[which]
        x = r_nat / rs
        rho = self.rho0[which] / (x * (1.0 + x) ** 2)
        g = np.empty_like(r_nat)
        sigma = np.empty_like(r_nat)

        nfw = kind == KIND_NFW
        if nfw.any():
            xn = x[nfw]
            rn = r_nat[nfw]
            f = np.log(1.0 + xn) - xn / (1.0 + xn)
            fac = self.phi0[which[nfw]] * (f / xn) / rn**2
            g[nfw] = fac * rn
            sigma[nfw] = (self.vmax[which[nfw]] * 1.4393 * xn**0.354
                          / (1.0 + 1.1756 * xn**0.725))

        grn = ~nfw
        if grn.any():
            w = which[grn]
            rn = r_nat[grn]
            rv = np.clip(rn / self.rh[w], RV_MIN, RV_MAX)
            hi = np.clip(np.searchsorted(R_GRID, rv), 1, _N_R - 1)
            lo = hi - 1
            frac = (rv - R_GRID[lo]) / (R_GRID[hi] - R_GRID[lo])
            row = self.row[w]
            m1, m2 = self.mass_rows[row, lo], self.mass_rows[row, hi]
            s1, s2 = self.sigma_rows[row, lo], self.sigma_rows[row, hi]
            menc = (m1 + (m2 - m1) * frac) * self.minit[w]
            fac = -_G * menc / rn**3
            g[grn] = fac * rn
            sigma[grn] = (s1 + (s2 - s1) * frac) * self.sigma0[w]
            rho[grn] *= self.fte[w] / (1.0 + (x[grn] * self.ate[w]) ** self.dte[w])

        return g * h, rho * h**2, sigma
