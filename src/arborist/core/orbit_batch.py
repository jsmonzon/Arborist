"""
arborist.core.orbit_batch
=========================

Integrate many subhalo orbits at once. This is the batched counterpart
of `Orbit.integrate` for spherical hosts, used by
`arborist.evolve.evolve_tree` to advance every subhalo of one dependency
round (see that module) through one time step together.

Equations of motion
-------------------
Identical to `arborist.core.orbit` (gravity plus Chandrasekhar dynamical
friction in a spherical host, integrated exactly in the orbital plane)::

    dr/dt      = v_r
    dtheta/dt  = v_theta / r
    dv_r/dt    = v_theta^2 / r + g_r(r) + k v_r
    dv_theta/dt = -v_r v_theta / r + k v_theta

with the dynamical-friction coefficient::

    k = -4 pi G^2 m rho(r) beta_DF ln(Lambda)
        [erf(X) - 2X/sqrt(pi) exp(-X^2)] / |v|^3,   X = |v| / (sqrt(2) sigma(r)),

and ln(Lambda) = max(ln(M_host / m), floor).

Integrator
----------
An explicit Runge-Kutta method of order 5(4), Dormand & Prince (1980),
with the step-size control of Hairer, Norsett & Wanner's DOPRI5 code
(the Fortran solver behind ``scipy.integrate.ode(...).set_integrator(
"dopri5")`` that `Orbit.integrate` uses): the same initial-step
heuristic, error norm, PI step controller (beta = 0.04, safety 0.9,
step-ratio bounds [0.2, 10]), maximum step and step limit. Each orbit
keeps its own step size and error control, so the result for one orbit
does not depend on which other orbits share its batch.

Two interchangeable backends run the same algorithm:

- ``"numpy"``: every Runge-Kutta stage is one vectorized evaluation over
  all orbits still being integrated.
- ``"numba"``: the per-orbit loop is compiled with numba and run in
  parallel threads. Available when numba is installed
  (``pip install "arborist[fast]"``); ``"auto"`` picks it when present.

Both agree with each other to round-off and with `Orbit.integrate` to
within the integration tolerance (see ``tests/test_orbit_batch.py``).

References
----------
- Dormand & Prince (1980), J. Comput. Appl. Math. 6, 19.
- Hairer, Norsett & Wanner (1993), *Solving Ordinary Differential
  Equations I*, 2nd ed., Springer -- the DOPRI5 step-size control.
- Chandrasekhar (1943), ApJ 97, 255 -- dynamical friction.
"""

from __future__ import annotations

import math
import warnings
from typing import Optional, Sequence

import numpy as np
from scipy.special import erf

from arborist.constants import G as _G
from arborist.potentials.packed import (
    KIND_NFW, R_GRID, RV_MAX, RV_MIN, PackedPotentials,
)

try:  # optional compiled backend
    import numba as _numba
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover - exercised only without numba
    _numba = None
    HAVE_NUMBA = False

__all__ = ["integrate_orbits", "HAVE_NUMBA", "DOPRI5_SETTINGS"]

#: Integration settings, identical to `arborist.core.orbit._DOPRI5_KWARGS`
#: plus the DOPRI5 defaults scipy passes to the Fortran code.
DOPRI5_SETTINGS = dict(rtol=1e-5, atol=1e-5, max_step=0.1, nsteps=500,
                       safety=0.9, dfactor=0.2, ifactor=10.0, beta=0.04)

_TINY = 1e-8
_SQRT2 = math.sqrt(2.0)
_TWO_OVER_SQRTPI = 2.0 / math.sqrt(math.pi)
_N_R = len(R_GRID)

# Dormand-Prince 5(4) tableau
_C2, _C3, _C4, _C5 = 1 / 5, 3 / 10, 4 / 5, 8 / 9
_A21 = 1 / 5
_A31, _A32 = 3 / 40, 9 / 40
_A41, _A42, _A43 = 44 / 45, -56 / 15, 32 / 9
_A51, _A52, _A53, _A54 = 19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729
_A61, _A62, _A63, _A64, _A65 = 9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656
_A71, _A73, _A74, _A75, _A76 = 35 / 384, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84
_E1, _E3, _E4, _E5, _E6, _E7 = (71 / 57600, -71 / 16695, 71 / 1920, -17253 / 339200,
                                22 / 525, -1 / 40)


# ---------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------

def integrate_orbits(
    xv: np.ndarray,
    potentials: Sequence,
    dt: float,
    masses: Optional[np.ndarray] = None,
    *,
    h: float,
    beta_DF: float = 0.75,
    lnL_floor: Optional[float] = 0.0,
    backend: str = "auto",
):
    """
    Advance a batch of orbits in spherical host potentials by `dt`.

    Syntax
    ------
        xv_new = integrate_orbits(xv, potentials, dt, masses, h=0.7)

    Parameters
    ----------
    xv : ndarray, shape (n, 6)
        Cylindrical phase-space coordinates [R, phi, z, VR, Vphi, Vz]
        in the `Orbit.xv` convention (positions kpc/h, velocities
        physical kpc/Gyr), each relative to its own host.
    potentials : sequence of length n
        Host potential of each orbit (`NFW` or `Green`; spherical).
        The same object may host many orbits.
    dt : float
        Time to advance [Gyr], the same for every orbit.
    masses : ndarray, shape (n,), optional
        Satellite bound masses [Msun/h] for dynamical friction; NaN (or
        `masses=None`) switches friction off for that orbit.
    h : float
        Dimensionless Hubble parameter.
    beta_DF : float
        Coulomb-logarithm prefactor (`PhysicsConfig.beta_DF`).
    lnL_floor : float or None
        Lower bound on ln(M_host/m) (`PhysicsConfig.coulomb_log_floor`);
        None leaves it unclamped.
    backend : {"auto", "numpy", "numba"}
        See module docstring.

    Returns
    -------
    xv_new : ndarray, shape (n, 6)
        Coordinates after `dt`, same convention as `xv`.
    """
    xv = np.atleast_2d(np.asarray(xv, dtype=float))
    n = len(xv)
    if n == 0:
        return xv.copy()
    if len(potentials) != n:
        raise ValueError("integrate_orbits: need one potential per orbit")
    backend = _resolve_backend(backend)

    unique, which = _deduplicate(potentials)
    packed = PackedPotentials(unique, h)
    if masses is None:
        masses = np.full(n, np.nan)
    masses = np.asarray(masses, dtype=float)

    # per-orbit friction prefactor: -4 pi G^2 m_phys and beta ln(Lambda)
    with np.errstate(divide="ignore", invalid="ignore"):
        lnL = np.log(packed.mass[which] / masses)
    if lnL_floor is not None:
        lnL = np.maximum(lnL, lnL_floor)
    has_df = np.isfinite(masses)
    df_fac = np.where(has_df, -4.0 * np.pi * _G**2 * (masses / h), 0.0)
    df_bl = np.where(has_df, beta_DF * lnL, 0.0)

    y0, e1, e2 = _to_plane(xv, h)
    if backend == "numba":
        y, nstep = _integrate_numba(y0, which, df_fac, df_bl, packed, float(dt))
    else:
        y, nstep = _integrate_numpy(y0, which, df_fac, df_bl, packed, float(dt))
    failed = nstep > DOPRI5_SETTINGS["nsteps"]
    if failed.any():
        warnings.warn(
            f"integrate_orbits: {int(failed.sum())} orbit(s) exceeded "
            f"{DOPRI5_SETTINGS['nsteps']} steps; returned their last state "
            "(as scipy's dopri5 does)", RuntimeWarning, stacklevel=2)
    return _from_plane(y, e1, e2, h)


def _resolve_backend(backend: str) -> str:
    if backend == "auto":
        return "numba" if HAVE_NUMBA else "numpy"
    if backend == "numba" and not HAVE_NUMBA:
        raise ImportError('backend="numba" needs numba: pip install "arborist[fast]"')
    if backend not in ("numpy", "numba"):
        raise ValueError(f"unknown backend {backend!r}; use 'auto', 'numpy' or 'numba'")
    return backend


def _deduplicate(potentials):
    """Distinct potential objects (by identity) and each orbit's index
    into them."""
    index = {}
    unique = []
    which = np.empty(len(potentials), dtype=np.int64)
    for i, p in enumerate(potentials):
        j = index.get(id(p))
        if j is None:
            j = index[id(p)] = len(unique)
            unique.append(p)
        which[i] = j
    return unique, which


# ---------------------------------------------------------------------
# Orbital-plane coordinates (vectorized `Orbit._integrate_spherical_1d`)
# ---------------------------------------------------------------------

def _to_plane(xv, h):
    """Cylindrical state -> in-plane polar state (r, theta=0, v_r,
    v_theta) in physical units, plus the plane's basis vectors e1
    (initial radial direction) and e2."""
    R, phi, z, VR, Vphi, Vz = xv.T
    cphi, sphi = np.cos(phi), np.sin(phi)
    pos = np.stack([R * cphi, R * sphi, z], axis=1) / h
    vel = np.stack([VR * cphi - Vphi * sphi, VR * sphi + Vphi * cphi, Vz], axis=1)

    r0 = np.maximum(np.linalg.norm(pos, axis=1), _TINY)
    e1 = pos / r0[:, None]
    L = np.cross(pos, vel)
    Lmag = np.linalg.norm(L, axis=1)
    v0 = np.linalg.norm(vel, axis=1)
    sin_angle = Lmag / np.maximum(r0 * v0, _TINY)
    radial = sin_angle <= 1e-10

    e3 = np.empty_like(e1)
    e3[~radial] = L[~radial] / Lmag[~radial, None]
    if radial.any():
        # orbital plane undetermined: any unit vector perpendicular to e1
        axis = np.where((np.abs(e1[radial, 0]) > 0.9)[:, None],
                        [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
        perp = np.cross(e1[radial], axis)
        e3[radial] = perp / np.linalg.norm(perp, axis=1)[:, None]
    e2 = np.cross(e3, e1)

    y0 = np.stack([r0, np.zeros_like(r0),
                   np.einsum("ij,ij->i", vel, e1),
                   np.einsum("ij,ij->i", vel, e2)], axis=1)
    return y0, e1, e2


def _from_plane(y, e1, e2, h):
    """Inverse of `_to_plane`: in-plane state -> cylindrical `xv`."""
    r, theta, vr, vt = y.T
    ct, st = np.cos(theta)[:, None], np.sin(theta)[:, None]
    radial_dir = ct * e1 + st * e2
    pos = r[:, None] * radial_dir * h
    vel = vr[:, None] * radial_dir + vt[:, None] * (-st * e1 + ct * e2)
    x, yy, z = pos.T
    vx, vy, vz = vel.T
    R = np.hypot(x, yy)
    R_safe = np.maximum(R, _TINY)
    return np.stack([R, np.arctan2(yy, x), z,
                     (x * vx + yy * vy) / R_safe,
                     (x * vy - yy * vx) / R_safe, vz], axis=1)


# ---------------------------------------------------------------------
# NumPy backend
# ---------------------------------------------------------------------

def _rhs_numpy(y, which, df_fac, df_bl, packed):
    """Vectorized right-hand side for rows of `y` (shape (m, 4))."""
    r, vr, vt = y[:, 0], y[:, 2], y[:, 3]
    r_safe = np.maximum(r, _TINY)
    g_r, rho, sigma = packed.radial_terms(r_safe, which)
    V = np.maximum(np.hypot(vr, vt), _TINY)
    X = V / (_SQRT2 * sigma)
    chandra = erf(X) - _TWO_OVER_SQRTPI * X * np.exp(-(X**2))
    k = df_fac * (rho * df_bl * chandra / V**3)
    out = np.empty_like(y)
    out[:, 0] = vr
    out[:, 1] = vt / r_safe
    out[:, 2] = vt**2 / r_safe + g_r + k * vr
    out[:, 3] = -vr * vt / r_safe + k * vt
    return out


def _initial_step_numpy(f, y, f0, hmax, rtol, atol):
    """DOPRI5's `HINIT` heuristic, per orbit."""
    sk = atol + rtol * np.abs(y)
    dnf = np.sum((f0 / sk) ** 2, axis=1)
    dny = np.sum((y / sk) ** 2, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where((dnf <= 1e-10) | (dny <= 1e-10), 1e-6, np.sqrt(dny / dnf) * 0.01)
    h = np.minimum(h, hmax)
    f1 = f(y + h[:, None] * f0)
    der2 = np.sqrt(np.sum(((f1 - f0) / sk) ** 2, axis=1)) / h
    der12 = np.maximum(np.abs(der2), np.sqrt(dnf))
    with np.errstate(divide="ignore"):
        h1 = np.where(der12 <= 1e-15, np.maximum(1e-6, np.abs(h) * 1e-3),
                      (0.01 / der12) ** 0.2)
    return np.minimum(np.minimum(100.0 * np.abs(h), h1), hmax)


def _integrate_numpy(y0, which, df_fac, df_bl, packed, t_end):
    """DOPRI5 over all orbits, one vectorized stage evaluation per
    Runge-Kutta stage for the orbits still running. Returns the final
    states and each orbit's number of attempted steps."""
    s = DOPRI5_SETTINGS
    rtol, atol, hmax, nmax = s["rtol"], s["atol"], s["max_step"], s["nsteps"]
    beta = s["beta"]
    expo1 = 0.2 - beta * 0.75
    facc1, facc2 = 1.0 / s["dfactor"], 1.0 / s["ifactor"]
    safe = s["safety"]

    n = len(y0)
    y = y0.copy()
    nstep = np.zeros(n, dtype=np.int64)

    def rhs(rows, yy):
        return _rhs_numpy(yy, which[rows], df_fac[rows], df_bl[rows], packed)

    allrows = np.arange(n)
    k1 = rhs(allrows, y)
    h = _initial_step_numpy(lambda yy: rhs(allrows, yy), y, k1, hmax, rtol, atol)
    x = np.zeros(n)
    facold = np.full(n, 1e-4)
    reject = np.zeros(n, dtype=bool)
    active = np.arange(n)

    while active.size:
        # step-count limit (DOPRI5 checks before attempting a step)
        over = nstep[active] > nmax
        if over.any():
            active = active[~over]
            if not active.size:
                break
        a = active
        ya, k1a, xa, ha = y[a], k1[a], x[a], h[a]
        last = (xa + 1.01 * ha - t_end) > 0.0
        ha = np.where(last, t_end - xa, ha)
        nstep[a] += 1

        H = ha[:, None]
        k2 = rhs(a, ya + H * (_A21 * k1a))
        k3 = rhs(a, ya + H * (_A31 * k1a + _A32 * k2))
        k4 = rhs(a, ya + H * (_A41 * k1a + _A42 * k2 + _A43 * k3))
        k5 = rhs(a, ya + H * (_A51 * k1a + _A52 * k2 + _A53 * k3 + _A54 * k4))
        k6 = rhs(a, ya + H * (_A61 * k1a + _A62 * k2 + _A63 * k3 + _A64 * k4 + _A65 * k5))
        y1 = ya + H * (_A71 * k1a + _A73 * k3 + _A74 * k4 + _A75 * k5 + _A76 * k6)
        k7 = rhs(a, y1)
        errv = H * (_E1 * k1a + _E3 * k3 + _E4 * k4 + _E5 * k5 + _E6 * k6 + _E7 * k7)
        sk = atol + rtol * np.maximum(np.abs(ya), np.abs(y1))
        err = np.sqrt(np.mean((errv / sk) ** 2, axis=1))

        fac11 = err**expo1
        fac = np.maximum(facc2, np.minimum(facc1, fac11 / facold[a] ** beta / safe))
        hnew = ha / fac
        acc = err <= 1.0

        # accepted steps
        ia = a[acc]
        facold[ia] = np.maximum(err[acc], 1e-4)
        y[ia] = y1[acc]
        k1[ia] = k7[acc]
        x[ia] = xa[acc] + ha[acc]
        hn = np.minimum(hnew[acc], hmax)
        hn = np.where(reject[ia], np.minimum(hn, ha[acc]), hn)
        reject[ia] = False
        h[ia] = hn
        finished = ia[last[acc]]

        # rejected steps
        ir = a[~acc]
        h[ir] = ha[~acc] / np.minimum(facc1, fac11[~acc] / safe)
        reject[ir] = True

        if finished.size:
            active = np.setdiff1d(active, finished, assume_unique=True)
    return y, nstep


# ---------------------------------------------------------------------
# numba backend: same algorithm, one compiled loop per orbit
# ---------------------------------------------------------------------

def _integrate_numba(y0, which, df_fac, df_bl, packed, t_end):
    s = DOPRI5_SETTINGS
    y = np.ascontiguousarray(y0.copy())
    nstep = np.zeros(len(y), dtype=np.int64)
    _dopri5_batch_nb(
        y, nstep, which, df_fac, df_bl, t_end,
        packed.kind, packed.rs, packed.rho0, packed.phi0, packed.vmax,
        packed.rh, packed.minit, packed.sigma0, packed.fte, packed.ate, packed.dte,
        packed.row, np.ascontiguousarray(packed.mass_rows),
        np.ascontiguousarray(packed.sigma_rows), R_GRID, packed.h,
        s["rtol"], s["atol"], s["max_step"], s["nsteps"], s["safety"],
        1.0 / s["dfactor"], 1.0 / s["ifactor"], s["beta"],
    )
    return y, nstep


def _rhs_scalar(y, out, p, df_fac, df_bl, kind, rs, rho0, phi0, vmax, rh, minit,
                sigma0, fte, ate, dte, row, mass_rows, sigma_rows, r_grid, h):
    """Right-hand side for one orbit; mirrors `_rhs_numpy` and
    `PackedPotentials.radial_terms` operation for operation."""
    r, vr, vt = y[0], y[2], y[3]
    r_safe = max(r, _TINY)
    r_nat = max(r_safe, _TINY) * h
    x = r_nat / rs[p]
    rho = rho0[p] / (x * (1.0 + x) ** 2)
    if kind[p] == KIND_NFW:
        f = math.log(1.0 + x) - x / (1.0 + x)
        g = phi0[p] * (f / x) / r_nat**2 * r_nat
        sigma = vmax[p] * 1.4393 * x**0.354 / (1.0 + 1.1756 * x**0.725)
    else:
        rv = min(max(r_nat / rh[p], RV_MIN), RV_MAX)
        hi = np.searchsorted(r_grid, rv)
        hi = min(max(hi, 1), _N_R - 1)
        lo = hi - 1
        frac = (rv - r_grid[lo]) / (r_grid[hi] - r_grid[lo])
        q = row[p]
        m1, m2 = mass_rows[q, lo], mass_rows[q, hi]
        s1, s2 = sigma_rows[q, lo], sigma_rows[q, hi]
        menc = (m1 + (m2 - m1) * frac) * minit[p]
        g = -_G * menc / r_nat**3 * r_nat
        sigma = (s1 + (s2 - s1) * frac) * sigma0[p]
        rho = rho * (fte[p] / (1.0 + (x * ate[p]) ** dte[p]))
    g_r = g * h
    rho = rho * h * h
    V = max(math.hypot(vr, vt), _TINY)
    X = V / (_SQRT2 * sigma)
    chandra = math.erf(X) - _TWO_OVER_SQRTPI * X * math.exp(-(X * X))
    k = df_fac * (rho * df_bl * chandra / V**3)
    out[0] = vr
    out[1] = vt / r_safe
    out[2] = vt * vt / r_safe + g_r + k * vr
    out[3] = -vr * vt / r_safe + k * vt


def _dopri5_batch(y, nstep, which, df_fac, df_bl, t_end, kind, rs, rho0, phi0, vmax,
                  rh, minit, sigma0, fte, ate, dte, row, mass_rows, sigma_rows, r_grid,
                  h_cosmo, rtol, atol, hmax, nmax, safe, facc1, facc2, beta):
    """DOPRI5 for every orbit (rows of `y`, updated in place); the
    compiled twin of `_integrate_numpy`."""
    expo1 = 0.2 - beta * 0.75
    n = y.shape[0]
    for i in _prange(n):
        p = which[i]
        dff, dfb = df_fac[i], df_bl[i]
        yi = y[i].copy()
        k1 = np.empty(4)
        k2 = np.empty(4)
        k3 = np.empty(4)
        k4 = np.empty(4)
        k5 = np.empty(4)
        k6 = np.empty(4)
        k7 = np.empty(4)
        yt = np.empty(4)
        y1 = np.empty(4)

        args = (p, dff, dfb, kind, rs, rho0, phi0, vmax, rh, minit, sigma0, fte, ate,
                dte, row, mass_rows, sigma_rows, r_grid, h_cosmo)
        _rhs_nb(yi, k1, *args)
        # HINIT
        dnf = 0.0
        dny = 0.0
        for j in range(4):
            sk = atol + rtol * abs(yi[j])
            dnf += (k1[j] / sk) ** 2
            dny += (yi[j] / sk) ** 2
        if dnf <= 1e-10 or dny <= 1e-10:
            hh = 1e-6
        else:
            hh = math.sqrt(dny / dnf) * 0.01
        hh = min(hh, hmax)
        for j in range(4):
            yt[j] = yi[j] + hh * k1[j]
        _rhs_nb(yt, k2, *args)
        der2 = 0.0
        for j in range(4):
            sk = atol + rtol * abs(yi[j])
            der2 += ((k2[j] - k1[j]) / sk) ** 2
        der2 = math.sqrt(der2) / hh
        der12 = max(abs(der2), math.sqrt(dnf))
        if der12 <= 1e-15:
            h1 = max(1e-6, abs(hh) * 1e-3)
        else:
            h1 = (0.01 / der12) ** 0.2
        hh = min(min(100.0 * abs(hh), h1), hmax)

        x = 0.0
        facold = 1e-4
        reject = False
        ns = 0
        while True:
            if ns > nmax:
                break
            last = (x + 1.01 * hh - t_end) > 0.0
            if last:
                hh = t_end - x
            ns += 1
            for j in range(4):
                yt[j] = yi[j] + hh * (_A21 * k1[j])
            _rhs_nb(yt, k2, *args)
            for j in range(4):
                yt[j] = yi[j] + hh * (_A31 * k1[j] + _A32 * k2[j])
            _rhs_nb(yt, k3, *args)
            for j in range(4):
                yt[j] = yi[j] + hh * (_A41 * k1[j] + _A42 * k2[j] + _A43 * k3[j])
            _rhs_nb(yt, k4, *args)
            for j in range(4):
                yt[j] = yi[j] + hh * (_A51 * k1[j] + _A52 * k2[j] + _A53 * k3[j]
                                      + _A54 * k4[j])
            _rhs_nb(yt, k5, *args)
            for j in range(4):
                yt[j] = yi[j] + hh * (_A61 * k1[j] + _A62 * k2[j] + _A63 * k3[j]
                                      + _A64 * k4[j] + _A65 * k5[j])
            _rhs_nb(yt, k6, *args)
            for j in range(4):
                y1[j] = yi[j] + hh * (_A71 * k1[j] + _A73 * k3[j] + _A74 * k4[j]
                                      + _A75 * k5[j] + _A76 * k6[j])
            _rhs_nb(y1, k7, *args)
            err = 0.0
            for j in range(4):
                e = hh * (_E1 * k1[j] + _E3 * k3[j] + _E4 * k4[j] + _E5 * k5[j]
                          + _E6 * k6[j] + _E7 * k7[j])
                sk = atol + rtol * max(abs(yi[j]), abs(y1[j]))
                err += (e / sk) ** 2
            err = math.sqrt(err / 4.0)
            fac11 = err**expo1
            fac = max(facc2, min(facc1, fac11 / facold**beta / safe))
            hnew = hh / fac
            if err <= 1.0:
                facold = max(err, 1e-4)
                for j in range(4):
                    yi[j] = y1[j]
                    k1[j] = k7[j]
                x = x + hh
                if last:
                    break
                hnew = min(hnew, hmax)
                if reject:
                    hnew = min(hnew, hh)
                reject = False
            else:
                hnew = hh / min(facc1, fac11 / safe)
                reject = True
            hh = hnew
        for j in range(4):
            y[i, j] = yi[j]
        nstep[i] = ns


if HAVE_NUMBA:
    _rhs_nb = _numba.njit(cache=True, fastmath=False)(_rhs_scalar)
    _prange = _numba.prange
    _dopri5_batch_nb = _numba.njit(cache=True, parallel=True, fastmath=False)(_dopri5_batch)
else:  # pragma: no cover
    _rhs_nb = _rhs_scalar
    _prange = range
    _dopri5_batch_nb = _dopri5_batch
