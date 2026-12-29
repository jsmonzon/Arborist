"""
arborist.core.orbit
====================

Subhalo orbits in spherical host potentials, integrated with one compiled
(numba) Dormand-Prince integrator. `Orbit` holds one subhalo's
phase-space state; `integrate_orbits` advances a whole batch of them in
one call, and `Orbit.integrate` is a batch of one. There is no other
integration path.

Units
-----
`Orbit.xv` is cylindrical [R, phi, z, VR, Vphi, Vz]: positions in native
kpc/h, velocities physical kpc/Gyr (peculiar velocities are never
h-scaled). The integrator works entirely in physical units, converting
at entry and exit.

Spherical hosts only
--------------------
Every host potential in Arborist (NFW, Green) is spherical, and the
integrator relies on it. In a spherical, non-rotating host both forces --
gravity (radial) and dynamical friction (anti-parallel to the velocity) --
lie in the instantaneous orbital plane, so the plane never precesses even
though friction drains energy and angular momentum. Integrating the 4D
in-plane state (x, y, v_x, v_y) is therefore exact and about twice as
cheap as the full 6D system. The plane's coordinates are Cartesian, not
polar, so nothing is singular at the centre and a radial orbit passes
cleanly through it. A non-spherical component (a disc) would need full 3D
integration; it is not supported.

Equations of motion
-------------------
::

    dx/dt   = v_x
    dy/dt   = v_y
    dv_x/dt = g_r(r) x / r + k v_x
    dv_y/dt = g_r(r) y / r + k v_y,      r = sqrt(x^2 + y^2)

with the Chandrasekhar dynamical-friction coefficient::

    k = -4 pi G^2 m rho(r) beta_DF ln(Lambda)
        [erf(X) - 2X/sqrt(pi) exp(-X^2)] / |v|^3,   X = |v| / (sqrt(2) sigma(r)),

and ln(Lambda) = max(ln(M_host / m), floor) (SatGen's lnL_type = 0).

Integrator
----------
An explicit Runge-Kutta method of order 5(4), Dormand & Prince (1980),
with the step-size control of Hairer, Norsett & Wanner's DOPRI5 code (the
Fortran solver behind SatGen's ``scipy.integrate.ode(...)
.set_integrator("dopri5")``): the same initial-step heuristic, error norm,
PI controller (beta = 0.04, safety 0.9, step-ratio bounds [0.2, 10]),
maximum step (0.1 Gyr), tolerances (1e-5) and step limit (500). Each orbit
keeps its own step size and error control, so an orbit's result does not
depend on which other orbits share its batch. The per-orbit loop is
compiled with numba and run in parallel threads.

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

import numba as _numba
import numpy as np
from scipy.optimize import root_scalar

from arborist.config import G as _G
from arborist.config import get_logger
from arborist.potentials.base import (
    KIND_NFW, R_GRID, RV_MAX, RV_MIN, PackedPotentials,
)

log = get_logger(__name__)

__all__ = ["Orbit", "integrate_orbits", "find_pericenter_apocenter", "DOPRI5_SETTINGS"]

#: Default Coulomb-log prefactor (`PhysicsConfig.beta_DF`).
_DEFAULT_BETA_DF = 0.75

#: Integration settings: SatGen's dopri5 settings plus the DOPRI5
#: defaults scipy passes to the Fortran code.
DOPRI5_SETTINGS = dict(rtol=1e-5, atol=1e-5, max_step=0.1, nsteps=500,
                       safety=0.9, dfactor=0.2, ifactor=10.0, beta=0.04)


class Orbit(object):
    """
    One subhalo's orbit in a spherical host potential.

    Syntax
    ------
        o = Orbit(phase_space_coords, potential=host_potential)
        o.integrate(dt, mass=satellite_mass)

    Parameters
    ----------
    phase_space_coords : array_like, shape (6,)
        Cylindrical phase-space coordinates [R, phi, z, VR, Vphi, Vz] in
        [kpc/h, rad, kpc/h, kpc/Gyr, kpc/Gyr, kpc/Gyr].
    potential : NFW or Green, optional
        The host potential (spherical).
    t0 : float, optional
        Initial time [Gyr].
    beta_DF : float, optional
        Coulomb-log prefactor (`PhysicsConfig.beta_DF`).
    lnL_floor : float or None, optional
        Lower bound on ln(M_host/m) (`PhysicsConfig.coulomb_log_floor`);
        None leaves it unclamped (SatGen's behaviour).

    Attributes
    ----------
    xv : ndarray, shape (6,)
        Current phase-space coordinates; updated in place by `integrate`.
    t : float
        Current time [Gyr].
    """

    def __init__(
        self, phase_space_coords: np.ndarray, potential=None, t0: float = 0.0,
        beta_DF: float = _DEFAULT_BETA_DF, lnL_floor: Optional[float] = 0.0,
    ):
        self.xv = np.asarray(phase_space_coords, dtype=float).copy()
        self.potential = potential
        self.t = float(t0)
        self.beta_DF = float(beta_DF)
        self.lnL_floor = None if lnL_floor is None else float(lnL_floor)

    def integrate(self, dt: float, mass: Optional[float] = None) -> np.ndarray:
        """
        Advance the orbit by `dt` [Gyr] and return the updated `xv`.

        `mass` is the satellite's bound mass [Msun/h]; with it dynamical
        friction acts, without it (None) only gravity. Runs the same
        compiled integrator as `integrate_orbits`, with a batch of one.
        """
        if self.potential is None:
            raise ValueError("Orbit.integrate requires a host potential (set at construction).")
        masses = None if mass is None else np.array([float(mass)])
        self.xv = integrate_orbits(
            self.xv[None, :], [self.potential], dt, masses,
            h=self.potential.cosmology.h, beta_DF=self.beta_DF, lnL_floor=self.lnL_floor,
        )[0]
        self.t += float(dt)
        return self.xv

    def __repr__(self) -> str:
        return f"Orbit(t={self.t:.3f} Gyr, xv={self.xv})"


# --------------------------------------------------------------------

def _cylindrical_to_cartesian(xv):
    """[R,phi,z,VR,Vphi,Vz] -> (position, velocity) Cartesian triples.
    No unit conversion here -- whatever units R/z/VR/Vphi/Vz are in
    going in, position/velocity come out in (position shares R/z's
    units; velocity shares VR/Vphi/Vz's)."""
    R, phi, z, VR, Vphi, Vz = xv
    cphi, sphi = np.cos(phi), np.sin(phi)
    position = np.array([R * cphi, R * sphi, z])
    velocity = np.array([VR * cphi - Vphi * sphi, VR * sphi + Vphi * cphi, Vz])
    return position, velocity


def _cartesian_to_cylindrical(position, velocity):
    """Inverse of `_cylindrical_to_cartesian` -- returns [R,phi,z,VR,Vphi,Vz]."""
    x, y, z = position
    vx, vy, vz = velocity
    R = float(np.hypot(x, y))
    R_safe = max(R, _TINY)
    phi = float(np.arctan2(y, x))
    VR = float((x * vx + y * vy) / R_safe)
    Vphi = float((x * vy - y * vx) / R_safe)
    return np.array([R, phi, float(z), VR, Vphi, float(vz)])


def add_cylindrical_vectors(xv1, xv2):
    """
    Vector-sum two 6D cylindrical phase-space states -- direct port of
    SatGen's `aux.add_cyl_vecs`, used when releasing an order>=2
    subhalo to its grandparent (see `Tree.evolve`'s release logic):
    the released subhalo's coordinates relative to its EX-parent get
    added to the ex-parent's own coordinates relative to the
    grandparent, since both potentials involved are spherical (so
    there's one shared global symmetry axis and vector addition in a
    common Cartesian frame is valid). Reuses `_cylindrical_to_cartesian`/
    `_cartesian_to_cylindrical` rather than re-deriving the addition
    formula -- same result as SatGen's literal trig, verified
    algebraically equivalent (SatGen's own `VRnew`/`Vphinew` are just
    the dot/cross products with the new radial unit vector, which is
    exactly what `_cartesian_to_cylindrical` already computes).
    """
    pos1, vel1 = _cylindrical_to_cartesian(xv1)
    pos2, vel2 = _cylindrical_to_cartesian(xv2)
    return _cartesian_to_cylindrical(pos1 + pos2, vel1 + vel2)


def find_pericenter_apocenter(xv, potential):
    """
    Instantaneous (r_peri, r_apo) [kpc/h, native] for phase-space state
    `xv` (cylindrical [R,phi,z,VR,Vphi,Vz] -- R/z native kpc/h,
    velocities physical kpc/Gyr, the `Orbit.xv` convention) in
    `potential`, ASSUMING the potential and this orbit's energy/angular
    momentum stay frozen at their current values (exact for a static
    potential; an approximation whenever the real potential is still
    evolving -- e.g. the host still growing, or `current_host` still
    being tidally stripped). Direct port of SatGen's own
    `orbit.find_pericenter_apocenter`
    (``r_peri, r_apo = roots of 1/r^2 + 2*(Phi(r)-E)/L^2``), adapted to
    Arborist's native-r/physical-v convention: `potential.potential(R,
    z=0.)` is already genuinely physical (h-independent) for a NATIVE
    kpc/h `R` (see `NFW`/`Green`'s class Notes), so no unit conversion
    is needed here at all -- energy and angular momentum are evaluated
    in this same "native r, physical v" hybrid, self-consistently,
    throughout.

    Used by `Subhalo.apo_peri` (`r_apo`/`r_peri` properties), which
    catches whatever this raises when the root-find doesn't converge
    (e.g. no sign change in the search bracket -- a near-circular,
    near-radial, or otherwise numerically marginal orbit) and returns
    ``(nan, nan)`` instead.
    """
    pos_native, vel_phys = _cylindrical_to_cartesian(xv)
    r0 = max(float(np.linalg.norm(pos_native)), _TINY)
    v_squared = float(np.dot(vel_phys, vel_phys))
    E_orbit = 0.5 * v_squared + potential.potential(r0)
    L2 = max(float(np.linalg.norm(_cross3(pos_native, vel_phys))) ** 2, _TINY)

    # Search brackets scaled to the potential's own characteristic
    # radius (NFW: halo_radius, Green: rh -- both native kpc/h) rather
    # than a hardcoded physical kpc value, so this works the same for
    # a host-scale NFW and a subhalo-scale Green potential alike.
    r_scale = getattr(potential, "halo_radius", None) or getattr(potential, "rh", None) or r0
    r_min = 1e-6 * r_scale
    r_max = 1e4 * r_scale

    def orbital_equation(r):
        return (1.0 / r**2) + 2.0 * (potential.potential(r) - E_orbit) / L2

    peri_result = root_scalar(orbital_equation, bracket=[r_min, r0], method="brentq")
    apo_result = root_scalar(orbital_equation, bracket=[r0, r_max], method="brentq")
    if not (peri_result.converged and apo_result.converged):
        raise RuntimeError("find_pericenter_apocenter: root-finding did not converge.")
    return float(peri_result.root), float(apo_result.root)


def _cross3(a, b):
    """Cross product of two 3-vectors, written out (np.cross has a large
    per-call overhead for 3-vectors, and this runs every step)."""
    return np.array([a[1] * b[2] - a[2] * b[1],
                     a[2] * b[0] - a[0] * b[2],
                     a[0] * b[1] - a[1] * b[0]])


def _arbitrary_perpendicular(v):
    """An arbitrary unit vector perpendicular to unit vector `v` --
    used only for the degenerate purely-radial-orbit case where the
    orbital plane's orientation is physically undetermined (see
    module docstring)."""
    axis = np.array([0.0, 1.0, 0.0]) if abs(v[0]) > 0.9 else np.array([1.0, 0.0, 0.0])
    perp = np.cross(v, axis)
    return perp / np.linalg.norm(perp)


# ---------------------------------------------------------------------
# Batched integration
# ---------------------------------------------------------------------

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
    y, nstep = _integrate_numba(y0, which, df_fac, df_bl, packed, float(dt))
    failed = nstep > DOPRI5_SETTINGS["nsteps"]
    if failed.any():
        warnings.warn(
            f"integrate_orbits: {int(failed.sum())} orbit(s) exceeded "
            f"{DOPRI5_SETTINGS['nsteps']} steps; returned their last state "
            "(as scipy's dopri5 does)", RuntimeWarning, stacklevel=2)
    return _from_plane(y, e1, e2, h)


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
# Orbital-plane coordinates
#
# Cartesian (x, y) in the plane, not polar (r, theta): an orbit that has
# lost its angular momentum passes through r = 0, where the polar
# equations are singular (v_theta^2 / r) and one step across the centre
# could throw the subhalo out at any speed.
# ---------------------------------------------------------------------

def _to_plane(xv, h):
    """Cylindrical state -> in-plane Cartesian state (x, y=0, v_x, v_y)
    in physical units, plus the plane's basis vectors e1 (initial radial
    direction, the x axis) and e2 (the y axis)."""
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
    px, py, pvx, pvy = y.T[:, :, None]
    pos = (px * e1 + py * e2) * h
    vel = pvx * e1 + pvy * e2
    x, yy, z = pos.T
    vx, vy, vz = vel.T
    R = np.hypot(x, yy)
    R_safe = np.maximum(R, _TINY)
    return np.stack([R, np.arctan2(yy, x), z,
                     (x * vx + yy * vy) / R_safe,
                     (x * vy - yy * vx) / R_safe, vz], axis=1)


# ---------------------------------------------------------------------
# The compiled integrator: one DOPRI5 loop per orbit, in parallel threads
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
    """Right-hand side for one orbit; mirrors
    `PackedPotentials.radial_terms` operation for operation."""
    vx, vy = y[2], y[3]
    r_safe = max(math.hypot(y[0], y[1]), _TINY)
    r_nat = r_safe * h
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
    V = max(math.hypot(vx, vy), _TINY)
    X = V / (_SQRT2 * sigma)
    chandra = math.erf(X) - _TWO_OVER_SQRTPI * X * math.exp(-(X * X))
    k = df_fac * (rho * df_bl * chandra / V**3)
    out[0] = vx
    out[1] = vy
    out[2] = g_r * y[0] / r_safe + k * vx
    out[3] = g_r * y[1] / r_safe + k * vy


def _dopri5_batch(y, nstep, which, df_fac, df_bl, t_end, kind, rs, rho0, phi0, vmax,
                  rh, minit, sigma0, fte, ate, dte, row, mass_rows, sigma_rows, r_grid,
                  h_cosmo, rtol, atol, hmax, nmax, safe, facc1, facc2, beta):
    """DOPRI5 for every orbit (rows of `y`, updated in place); the
    port of the Fortran DOPRI5 driver."""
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


_rhs_nb = _numba.njit(cache=True, fastmath=False)(_rhs_scalar)
_prange = _numba.prange
_dopri5_batch_nb = _numba.njit(cache=True, parallel=True, fastmath=False)(_dopri5_batch)
