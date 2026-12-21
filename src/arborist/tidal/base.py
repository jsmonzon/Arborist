"""
arborist.tidal.base
====================

The interface every tidal-stripping prescription implements
(`TidalTrack`; the one in use is `arborist.tidal.gvdb.GvdBTidalTrack`),
and `king62_tidal_radii`: the King (1962) tidal radius of many subhalos
at once, which `arborist.evolve.evolve_tree` calls every step.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np

from arborist.config import G as _G
from arborist.potentials.base import KIND_NFW, R_GRID, RV_MAX, RV_MIN, PackedPotentials

__all__ = ["TidalTrack", "king62_tidal_radii"]


class TidalTrack(ABC):
    """
    Interface every tidal-stripping prescription must implement.

    A `TidalTrack` maps a subhalo's current bound fraction (and
    whatever structural parameters it needs) onto how much mass is
    stripped in one timestep, and how the subhalo's structural
    parameters (e.g. Vmax, rmax) respond to that stripping.

    Concrete implementations:
        - `arborist.tidal.gvdb.GvdBTidalTrack`: King62 tidal radius +
          SatGen's ``evolve.msub`` mass-loss-rate formula, driving an
          `arborist.potentials.green.Green` profile.
        - EPW18 / P10 (from SatGen's ``evolve.g_EPW18`` / ``g_P10``) --
          not ported.
        - Dekel-profile tracks (from SatGen's ``evolve.Dekel``/``Dekel2``)
          -- not ported.

    Required interface
    -------------------
    All masses/lengths below follow Arborist's usual h-scaled
    convention (Msun/h, kpc/h -- see `arborist.config`'s module
    docstring), with the same physical-vs-native distinction
    `arborist.potentials.nfw.NFW` documents: `Vmax` is genuinely
    physical (kpc/Gyr, h-independent, matching `NFW.v_max`), while
    `rmax` is native h-scaled (kpc/h, matching `NFW.r_max`).

    mass_loss(subhalo, host_potential, dt) -> float
        Mass [Msun/h] stripped from `subhalo` in timestep `dt`.
    structural_response(subhalo, bound_fraction) -> dict
        Updated structural parameters -- {"Vmax": ... [kpc/Gyr,
        physical], "rmax": ... [kpc/h, native]} -- for the new bound
        fraction.
    """

    @abstractmethod
    def mass_loss(self, subhalo, host_potential, dt):
        raise NotImplementedError

    @abstractmethod
    def structural_response(self, subhalo, bound_fraction):
        raise NotImplementedError


# =====================================================================
# King (1962) tidal radii for many subhalos at once
# =====================================================================
#
# `king62_tidal_radii`: the King (1962) tidal radius of many subhalos at
# once, the batched counterpart of `GvdBTidalTrack.tidal_radius` used by
# `arborist.evolve.evolve_tree` when `integrator="batched"`.
#
# For each subhalo at distance r from its host's centre, moving with
# angular speed Omega, the tidal radius l_t solves::
#
#     M_sub(<l_t) / l_t^3 = [2 - dlnM_host/dlnr] M_host(<r) / r^3 + Omega^2 / G,
#
# written, as in `arborist.tidal.gvdb`, in terms of dynamical times
# (M(<r)/r^3 = pi^2 / (4 G t_dyn^2)). The root is found with Brent's
# method, ported line for line from scipy's C implementation of
# `scipy.optimize.brentq`, with the same warm start (a bracket of a
# factor 10 around the previous step's tidal radius), the same fallback to
# the full bracket [r_res, 9.999 r_vir,sub] and the same floor at r_res
# when the bracket holds no root. The result therefore matches
# `GvdBTidalTrack.tidal_radius` subhalo by subhalo (see
# ``tests/test_tidal_batch.py``).
#
# The kernel is compiled with numba.
#
# References
# ----------
# - King (1962), AJ 67, 471 -- the tidal radius.
# - Brent (1973), *Algorithms for Minimization without Derivatives*,
#   Prentice-Hall -- the root finder.







_N_R = len(R_GRID)
_BRENTQ_XTOL = 2e-12  # scipy.optimize.brentq default
_BRENTQ_RTOL = 1e-5   # as in GvdBTidalTrack.tidal_radius
_BRENTQ_MAXITER = 1000


def king62_tidal_radii(xv, hosts, subhalos, prev_lt, r_min, h):
    """
    King62 tidal radii of a batch of subhalos.

    Syntax
    ------
        lt, tdyn_host = king62_tidal_radii(xv, hosts, subs, prev_lt, r_min, h)

    Parameters
    ----------
    xv : ndarray, shape (n, 6)
        Each subhalo's cylindrical phase-space coordinates relative to
        its host (`Orbit.xv` convention).
    hosts : sequence of NFW or Green, length n
        Each subhalo's host potential.
    subhalos : sequence of Green, length n
        Each subhalo's own (current) profile.
    prev_lt : ndarray, shape (n,)
        Previous tidal radius [kpc/h] (`Subhalo.last_tidal_radius`), NaN
        where there is none.
    r_min : float
        Tidal-radius floor and lower bracket [kpc/h]
        (`GvdBTidalTrack.min_tidal_radius_kpc_h`).
    h : float
        Dimensionless Hubble parameter.

    Returns
    -------
    lt : ndarray, shape (n,)
        Tidal radii [kpc/h].
    tdyn_host : ndarray, shape (n,)
        Host dynamical time at each subhalo's position [Gyr, physical].
    """
    from arborist.core.orbit import _deduplicate

    xv = np.ascontiguousarray(xv, dtype=float)
    n = len(xv)
    uh, hw = _deduplicate(hosts)
    us, sw = _deduplicate(subhalos)
    ph = PackedPotentials(uh, h)
    ps = PackedPotentials(us, h)
    lt = np.empty(n)
    tdyn = np.empty(n)
    _tidal_kernel(xv, hw, sw, np.asarray(prev_lt, dtype=float), float(r_min), float(h),
                  *_arrays(ph), *_arrays(ps), R_GRID, lt, tdyn)
    return lt, tdyn


def _arrays(p):
    return (p.kind, p.rs, p.rho0, p.minit, p.rh, p.row,
            np.ascontiguousarray(p.mass_rows), p.fte, p.ate, p.dte)


# ---------------------------------------------------------------------
# Compiled pieces. Each mirrors the corresponding NFW/Green method
# operation for operation, so results agree to round-off.
# ---------------------------------------------------------------------

def _menc(R, z, p, kind, rs, rho0, minit, rh, row, mass_rows, r_grid):
    """Native enclosed mass at (R, z): `NFW.enclosed_mass` /
    `Green.enclosed_mass`."""
    r = math.sqrt(R**2 + z**2)
    if kind[p] == KIND_NFW:
        x = r / rs[p]
        f = math.log(1.0 + x) - x / (1.0 + x)
        return 4.0 * math.pi * rho0[p] * rs[p]**3 * f
    rv = min(max(r / rh[p], RV_MIN), RV_MAX)
    hi = np.searchsorted(r_grid, rv)
    hi = min(max(hi, 1), _N_R - 1)
    lo = hi - 1
    q = row[p]
    v1, v2 = mass_rows[q, lo], mass_rows[q, hi]
    frac = (rv - r_grid[lo]) / (r_grid[hi] - r_grid[lo])
    return (v1 + (v2 - v1) * frac) * minit[p]


def _density(R, z, p, kind, rs, rho0, fte, ate, dte):
    """Native density at (R, z): `NFW.density` / `Green.density`."""
    r = math.sqrt(R**2 + z**2)
    x = r / rs[p]
    rho = rho0[p] / (x * (1.0 + x) ** 2)
    if kind[p] == KIND_NFW:
        return rho
    return fte[p] / (1.0 + (x * ate[p]) ** dte[p]) * rho


def _tdyn_physical(R_phys, z_phys, h, p, kind, rs, rho0, minit, rh, row, mass_rows, r_grid):
    """`Potential.tdyn_physical`: native t_dyn from the mean density,
    times h^-1."""
    R, z = R_phys * h, z_phys * h
    r = math.sqrt(R**2 + z**2)
    rhobar = _menc_nb(R, z, p, kind, rs, rho0, minit, rh, row, mass_rows, r_grid) \
        / (4.0 / 3.0 * math.pi * r**3)
    return math.sqrt(3.0 * math.pi / (16.0 * _G * rhobar)) * h**-1


def _findlt(l_phys, rhs, h, p, kind, rs, rho0, minit, rh, row, mass_rows, r_grid):
    tdyn_l = _tdyn_physical_nb(l_phys, 0.0, h, p, kind, rs, rho0, minit, rh, row,
                               mass_rows, r_grid)
    return math.pi**2 / (4.0 * _G * tdyn_l**2) - rhs


def _brentq(xa, xb, rhs, h, p, kind, rs, rho0, minit, rh, row, mass_rows, r_grid):
    """scipy's `brentq` (C source scipy/optimize/Zeros/brentq.c) on
    `_findlt`. Returns (root, ok); ok is False when f(xa), f(xb) have
    the same sign (scipy raises ValueError there)."""
    xtol, rtol = _BRENTQ_XTOL, _BRENTQ_RTOL
    xpre, xcur = xa, xb
    xblk = 0.0
    fblk = 0.0
    spre = 0.0
    scur = 0.0
    fpre = _findlt_nb(xpre, rhs, h, p, kind, rs, rho0, minit, rh, row, mass_rows, r_grid)
    fcur = _findlt_nb(xcur, rhs, h, p, kind, rs, rho0, minit, rh, row, mass_rows, r_grid)
    if fpre == 0.0:
        return xpre, True
    if fcur == 0.0:
        return xcur, True
    if (fpre < 0.0) == (fcur < 0.0):
        return 0.0, False
    for _ in range(_BRENTQ_MAXITER):
        if fpre != 0.0 and fcur != 0.0 and ((fpre < 0.0) != (fcur < 0.0)):
            xblk = xpre
            fblk = fpre
            spre = scur = xcur - xpre
        if abs(fblk) < abs(fcur):
            xpre = xcur
            xcur = xblk
            xblk = xpre
            fpre = fcur
            fcur = fblk
            fblk = fpre
        delta = (xtol + rtol * abs(xcur)) / 2.0
        sbis = (xblk - xcur) / 2.0
        if fcur == 0.0 or abs(sbis) < delta:
            return xcur, True
        if abs(spre) > delta and abs(fcur) < abs(fpre):
            if xpre == xblk:
                stry = -fcur * (xcur - xpre) / (fcur - fpre)
            else:
                dpre = (fpre - fcur) / (xpre - xcur)
                dblk = (fblk - fcur) / (xblk - xcur)
                stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            if 2.0 * abs(stry) < min(abs(spre), 3.0 * abs(sbis) - delta):
                spre = scur
                scur = stry
            else:
                spre = sbis
                scur = sbis
        else:
            spre = sbis
            scur = sbis
        xpre = xcur
        fpre = fcur
        if abs(scur) > delta:
            xcur += scur
        else:
            xcur += delta if sbis > 0.0 else -delta
        fcur = _findlt_nb(xcur, rhs, h, p, kind, rs, rho0, minit, rh, row, mass_rows, r_grid)
    return xcur, True


def _tidal_kernel(xv, hw, sw, prev_lt, r_min, h,
                  hkind, hrs, hrho0, hminit, hrh, hrow, hmass_rows, hfte, hate, hdte,
                  skind, srs, srho0, sminit, srh, srow, smass_rows, sfte, sate, sdte,
                  r_grid, lt_out, tdyn_out):
    """`GvdBTidalTrack.tidal_radius` for every row of `xv`."""
    for i in _prange(xv.shape[0]):
        R, z = xv[i, 0], xv[i, 2]
        VR, Vphi, Vz = xv[i, 3], xv[i, 4], xv[i, 5]
        p, q = hw[i], sw[i]
        R_phys, z_phys = R / h, z / h
        r_phys = math.sqrt(R_phys**2 + z_phys**2)
        r_native = math.sqrt(R**2 + z**2)
        L_mag = math.sqrt((z_phys * Vphi) ** 2 + (z_phys * VR - R_phys * Vz) ** 2
                          + (R_phys * Vphi) ** 2)
        omega = L_mag / r_phys**2
        tdyn_host = _tdyn_physical_nb(R_phys, z_phys, h, p, hkind, hrs, hrho0, hminit, hrh,
                                      hrow, hmass_rows, r_grid)
        m_r3_host = math.pi**2 / (4.0 * _G * tdyn_host**2)
        dlnm = (4.0 * math.pi * r_native**3
                * _density_nb(R, z, p, hkind, hrs, hrho0, hfte, hate, hdte)
                / _menc_nb(R, z, p, hkind, hrs, hrho0, hminit, hrh, hrow, hmass_rows, r_grid))
        rhs = m_r3_host * (2.0 - dlnm) + omega**2 / _G

        a_phys = r_min / h
        b_phys = 9.999 * srh[q] / h
        lt = math.nan
        if not math.isnan(prev_lt[i]):
            prev = prev_lt[i] / h
            lo = max(a_phys, prev / 10.0)
            hi = min(b_phys, prev * 10.0)
            if lo < hi:
                root, ok = _brentq_nb(lo, hi, rhs, h, q, skind, srs, srho0, sminit, srh, srow,
                                      smass_rows, r_grid)
                if ok:
                    lt = root * h
        if math.isnan(lt):
            fa = _findlt_nb(a_phys, rhs, h, q, skind, srs, srho0, sminit, srh, srow,
                            smass_rows, r_grid)
            fb = _findlt_nb(b_phys, rhs, h, q, skind, srs, srho0, sminit, srh, srow,
                            smass_rows, r_grid)
            if fa * fb > 0.0:
                lt = r_min
            else:
                root, ok = _brentq_nb(a_phys, b_phys, rhs, h, q, skind, srs, srho0, sminit,
                                      srh, srow, smass_rows, r_grid)
                lt = root * h if ok else r_min
        lt_out[i] = lt
        tdyn_out[i] = tdyn_host


import numba as _numba  # noqa: E402

_jit = _numba.njit(cache=True)
_menc_nb = _jit(_menc)
_density_nb = _jit(_density)
_tdyn_physical_nb = _jit(_tdyn_physical)
_findlt_nb = _jit(_findlt)
_brentq_nb = _jit(_brentq)
_prange = _numba.prange
_tidal_kernel = _numba.njit(cache=True, parallel=True)(_tidal_kernel)
