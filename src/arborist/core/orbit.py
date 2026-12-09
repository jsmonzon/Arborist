"""
arborist.core.orbit
====================

`Orbit` integrates one subhalo's phase-space trajectory in a host
potential. This is a cleaned-up, class-based continuation of SatGen's
``orbit.py``, ported directly from its ``scipy.integrate.ode``/dopri5
setup and its gravity + dynamical-friction right-hand side (ram-
pressure drag is NOT ported -- SatGen's own production runs don't use
it either; see `arborist_progress.md`).

Units boundary
---------------
Positions in the public `xv` are native Arborist units: R, z in kpc/h;
VR, Vphi, Vz are physical kpc/Gyr (peculiar velocities are never
h-scaled -- the usual N-body convention, see `arborist.config`'s
module docstring). But a raw acceleration is NOT automatically
physical just because a potential is (see
`arborist.potentials.nfw.NFW`'s class Notes) -- so both integration
paths below work ENTIRELY in physical units internally, converting
native kpc/h <-> physical kpc only at entry/exit, and calling the host
potential's ``*_physical`` methods (never its native
``fgrav``/``density``/``sigma``/``tdyn``) throughout. This was a real,
numerically-verified bug found while building this class -- see
`arborist_progress.md`'s "Units boundary" section.

Two integration paths
-----------------------
`_integrate_spherical_1d` (used whenever `potential.is_spherical`,
i.e. for every host potential implemented so far) exploits a real
physical fact rather than approximating anything: for a spherically
symmetric, non-rotating host, BOTH forces in play here -- gravity
(always exactly radial) and dynamical friction (always exactly
anti-parallel to the satellite's velocity, which lies in the plane
spanned by its instantaneous position and velocity) -- have zero
component out of the satellite's instantaneous orbital plane. So that
plane never precesses, even though dynamical friction continuously
reshapes the orbit *within* it (bleeding off both energy and angular
momentum) -- which is exactly why the old idea of an energy/angular-
momentum-*conserving* radial quadrature (this class's design before
this file was written) doesn't work once dynamical friction is on: L
isn't conserved, only the plane's *orientation* is. Reducing the 6D
cylindrical state (R,phi,z,VR,Vphi,Vz) to a 4D in-plane polar one
(r,theta,vr,vtheta) is therefore exact, not an approximation, and
about 2x cheaper to integrate than the full 6D system -- see the
AskUserQuestion decision recorded in `arborist_progress.md`
(2026-09-09).

`_integrate_axisymmetric_3d` is the general fallback for a
non-spherical (e.g. host + disk) potential, once one exists -- a
direct port of SatGen's full 6D cylindrical ``orbit.f``, with the same
physical-units fix applied. Nothing in Arborist is non-spherical yet
(NFW is the only `Potential` subclass so far), so this path isn't
exercised in practice today, but `Orbit.integrate` dispatches to it
whenever a future host potential sets `is_spherical = False`.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.integrate import ode
from scipy.optimize import root_scalar
from scipy.special import erf

from arborist.config import get_logger
from arborist.constants import G as _G

log = get_logger(__name__)

# Coulomb-log prefactor for dynamical friction: Green+20's calibrated
# fiducial value. SatGen's own production runs (jsm_SubEvo.py) set
# cfg.lnL_pref = 0.75 explicitly, overriding that module's raw default
# of 1.0 -- see arborist_progress.md. The Coulomb log itself is fixed
# to SatGen's lnL_type=0 choice, ln(M_host/m_satellite) -- the only
# one of SatGen's several lnL_type options actually used in
# production; see `_coulomb_log` below.
#
# This is ONLY the default value now (2026-09-14) -- the real,
# runtime-configurable parameter is `beta_DF` on `Orbit`/
# `arborist.config.PhysicsConfig`, threaded through `Orbit.integrate`'s
# RHS functions down to `_df_coefficient`. Kept as a module constant
# purely so `Orbit`/`PhysicsConfig`'s own default values have exactly
# one place to point at.
_DEFAULT_BETA_DF = 0.75

# scipy.integrate.ode/dopri5 settings, unchanged from SatGen's own
# orbit.py.
_DOPRI5_KWARGS = dict(nsteps=500, max_step=0.1, rtol=1e-5, atol=1e-5)

_TINY = 1e-8  # guards against division by ~0 radius/relative-velocity


class Orbit(object):
    """
    A subhalo's orbit in a (possibly time-dependent) host potential.

    Syntax
    ------
        o = Orbit(phase_space_coords, potential=host_potential)
        o.integrate(dt, mass=satellite_mass)

    Parameters
    ----------
    phase_space_coords : array_like, shape (6,)
        Cylindrical phase-space coordinates
        [R, phi, z, VR, Vphi, Vz] in [kpc/h, rad, kpc/h, kpc/Gyr,
        kpc/Gyr, kpc/Gyr] -- positions are h-scaled (Arborist's mass/
        length convention), velocities are physical, not h-scaled (the
        usual N-body convention for peculiar velocities).
    potential : object, optional
        A host potential object (see `arborist.potentials.Potential`),
        providing `fgrav_physical`/`sigma_physical`/`density_physical`/
        `tdyn_physical` and a `.cosmology` attribute (see that
        interface's docstring). If `potential.is_spherical` is True,
        `integrate` takes the cheaper 1D-in-plane path (see module
        docstring) instead of full 6D integration.
    t0 : float, optional
        Initial integration time [Gyr].

    Attributes
    ----------
    xv : ndarray, shape (6,)
        Current phase-space coordinates; updated in place by `integrate`.
    t : float
        Current integration time [Gyr].
    is_spherical : bool
        Cached from `potential.is_spherical` at construction time.
    """

    def __init__(
        self, phase_space_coords: np.ndarray, potential=None, t0: float = 0.0,
        beta_DF: float = _DEFAULT_BETA_DF, lnL_floor: Optional[float] = 0.0,
    ):
        self.xv = np.asarray(phase_space_coords, dtype=float).copy()
        self.potential = potential
        self.t = float(t0)
        self.is_spherical = bool(getattr(potential, "is_spherical", False))
        # Dynamical-friction Coulomb-log prefactor for every `integrate`
        # call on this Orbit -- see `arborist.config.PhysicsConfig.beta_DF`
        # and this module's docstring. Real constructor argument now
        # (2026-09-14), not a hardcoded module constant.
        self.beta_DF = float(beta_DF)
        # Lower bound on the Coulomb log ln(M_host/m) -- see `_coulomb_log`
        # and `arborist.config.PhysicsConfig.coulomb_log_floor`. None
        # leaves it unclamped (SatGen's behaviour).
        self.lnL_floor = None if lnL_floor is None else float(lnL_floor)

    def integrate(self, dt: float, mass: Optional[float] = None) -> np.ndarray:
        """
        Advance the orbit by `dt` [Gyr] and return the updated `xv`.

        Parameters
        ----------
        dt : float
            Time to advance by [Gyr].
        mass : float, optional
            The satellite's current bound mass [Msun/h] (Arborist's
            native convention, like every other mass in the package).
            If given, dynamical friction is included, matching
            SatGen's own `orbit.integrate(t, potential, m)` -- if
            `None` (default), only gravity acts.

        Dispatches to `_integrate_spherical_1d` when `self.is_spherical`
        is True, else `_integrate_axisymmetric_3d`.
        """
        if self.potential is None:
            raise ValueError("Orbit.integrate requires a host potential (set at construction).")
        if self.is_spherical:
            return self._integrate_spherical_1d(dt, mass=mass)
        return self._integrate_axisymmetric_3d(dt, mass=mass)

    def _integrate_spherical_1d(self, dt: float, mass: Optional[float] = None) -> np.ndarray:
        """
        Fast path for a spherically symmetric host: integrate the
        exact 4D in-plane polar ODE (r, theta, vr, vtheta) instead of
        the full 6D cylindrical one -- see module docstring for why
        this is exact (not an approximation) even with dynamical
        friction included.
        """
        h = self.potential.cosmology.h

        pos_native, vel_phys = _cylindrical_to_cartesian(self.xv)
        pos_phys = pos_native / h

        r0 = max(float(np.linalg.norm(pos_phys)), _TINY)
        e1 = pos_phys / r0
        L_vec = _cross3(pos_phys, vel_phys)
        L_mag = float(np.linalg.norm(L_vec))
        v0 = float(np.linalg.norm(vel_phys))
        sin_angle = L_mag / max(r0 * v0, _TINY)
        if sin_angle > 1e-10:
            e3 = L_vec / L_mag
        else:
            # Purely (or near-purely) radial orbit: the plane
            # orientation is physically undetermined and irrelevant --
            # see module docstring. Any perpendicular e2 works.
            e3 = _arbitrary_perpendicular(e1)
        e2 = _cross3(e3, e1)

        vr0 = float(np.dot(vel_phys, e1))
        vtheta0 = float(np.dot(vel_phys, e2))

        y0 = np.array([r0, 0.0, vr0, vtheta0])
        solver = ode(_rhs_spherical, jac=None).set_integrator("dopri5", **_DOPRI5_KWARGS)
        solver.set_initial_value(y0, self.t)
        solver.set_f_params(self.potential, mass, h, self.beta_DF, self.lnL_floor)
        solver.integrate(self.t + dt)

        r, theta, vr, vtheta = solver.y
        ct, st = np.cos(theta), np.sin(theta)
        pos_final_phys = r * (ct * e1 + st * e2)
        vel_final = vr * (ct * e1 + st * e2) + vtheta * (-st * e1 + ct * e2)
        pos_final_native = pos_final_phys * h

        self.xv = _cartesian_to_cylindrical(pos_final_native, vel_final)
        self.t = solver.t
        return self.xv

    def _integrate_axisymmetric_3d(self, dt: float, mass: Optional[float] = None) -> np.ndarray:
        """
        General path for a non-spherical (axisymmetric) host: full 6D
        cylindrical ODE integration, a direct port of SatGen's
        ``orbit.integrate``/``f`` (``scipy.integrate.ode``, dopri5),
        with the physical-units fix applied (see module docstring).
        """
        h = self.potential.cosmology.h
        R_native, phi, z_native, VR, Vphi, Vz = self.xv
        y0 = np.array([R_native / h, phi, z_native / h, VR, Vphi, Vz])

        solver = ode(_rhs_axisymmetric, jac=None).set_integrator("dopri5", **_DOPRI5_KWARGS)
        solver.set_initial_value(y0, self.t)
        solver.set_f_params(self.potential, mass, h, self.beta_DF, self.lnL_floor)
        solver.integrate(self.t + dt)

        R_phys, phi, z_phys, VR, Vphi, Vz = solver.y
        self.xv = np.array([R_phys * h, phi, z_phys * h, VR, Vphi, Vz])
        self.t = solver.t
        return self.xv

    def __repr__(self) -> str:
        kind = "spherical-1D" if self.is_spherical else "axisymmetric-3D"
        return f"Orbit(t={self.t:.3f} Gyr, xv={self.xv}, mode={kind})"


# --------------------------------------------------------------------
# Module-level helpers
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


def _coulomb_log(potential, mass_native, floor=0.0):
    """ln(M_host/m_satellite) -- SatGen's lnL_type=0 (the only type
    SatGen's own production runs actually use) -- clamped below at
    `floor` (0 by default; None = unclamped, as in SatGen). Unclamped,
    the log goes negative whenever the satellite outweighs its host
    (routine for the children of a subhalo stripped to the disruption
    floor), which turns dynamical friction into an ACCELERATION along
    the velocity. Both masses are in Arborist's native Msun/h
    convention; the ratio is h-independent, so no physical conversion
    is needed here."""
    lnL = np.log(potential.mass / mass_native)
    return lnL if floor is None else max(lnL, floor)


def _df_coefficient(rho_phys, sigma_phys, lnL, m_phys, Vrel_mag, beta_DF):
    """Scalar coefficient k such that the dynamical-friction
    acceleration vector is ``k * Vrel_vector`` -- matching SatGen's
    ``fac * fac_s`` in `profiles.fDF` (Chandrasekhar's formula for a
    Maxwellian background):

        f_DF = -4 pi G^2 m rho(R,z) beta_DF ln(Lambda) [erf(X) - 2X/sqrt(pi) exp(-X^2)]
               * Vrel / |Vrel|^3,   X = |Vrel| / (sqrt(2) sigma(R,z))

    `beta_DF` is the Coulomb-log prefactor (see `Orbit.beta_DF` /
    `arborist.config.PhysicsConfig.beta_DF`) -- a real caller-supplied
    parameter, not a hardcoded constant (2026-09-14). All of
    rho_phys/sigma_phys/m_phys/Vrel_mag must already be in genuinely
    physical units -- this function does no h-conversion of its own,
    unlike the callers that assemble its inputs.
    """
    Vrel_mag = max(Vrel_mag, _TINY)
    X = Vrel_mag / (np.sqrt(2.0) * sigma_phys)
    chandra = erf(X) - (2.0 / np.sqrt(np.pi)) * X * np.exp(-(X**2))
    fac_s = rho_phys * (beta_DF * lnL) * chandra / Vrel_mag**3
    fac = -4.0 * np.pi * _G**2 * m_phys
    return fac * fac_s


def _rhs_spherical(t, y, potential, mass_native, h, beta_DF, lnL_floor=0.0):
    """RHS of the 4D in-plane polar EOM (see module docstring):

        dr/dt = vr
        dtheta/dt = vtheta / r
        dvr/dt = vtheta^2/r + g_r + DF_r
        dvtheta/dt = -vr*vtheta/r + DF_theta

    g_r is the (signed, physical) radial gravitational acceleration --
    obtained by calling `fgrav_physical(r, 0.)`, which is valid for any
    spherically symmetric potential because it depends only on the
    full radius r = sqrt(R^2+z^2), so feeding it (R=r, z=0) gives
    exactly that radial component directly, with the correct sign.
    """
    r, theta, vr, vtheta = y
    r_safe = max(r, _TINY)
    # The `*_physical` wrappers' recipe (arborist.potentials.base.physical),
    # inlined because this is the innermost loop: physical r -> native
    # r*h, then fgrav * h, density * h^2, sigma unchanged.
    r_nat = r_safe * h

    g_r = potential.fgrav(r_nat, 0.0)[0] * h

    if mass_native is None:
        df_r = df_theta = 0.0
    else:
        m_phys = mass_native / h
        rho_phys = potential.density(r_nat, 0.0) * h**2
        sigma_phys = potential.sigma(r_nat, 0.0)
        lnL = _coulomb_log(potential, mass_native, lnL_floor)
        Vrel_mag = float(np.hypot(vr, vtheta))
        k = _df_coefficient(rho_phys, sigma_phys, lnL, m_phys, Vrel_mag, beta_DF)
        df_r = k * vr
        df_theta = k * vtheta

    return [
        vr,
        vtheta / r_safe,
        vtheta**2 / r_safe + g_r + df_r,
        -vr * vtheta / r_safe + df_theta,
    ]


def _rhs_axisymmetric(t, y, potential, mass_native, h, beta_DF, lnL_floor=0.0):
    """RHS of the full 6D cylindrical EOM -- direct analogue of
    SatGen's ``orbit.f``, in physical units (see module docstring)."""
    R, phi, z, VR, Vphi, Vz = y
    R_safe = max(R, _TINY)

    fR, fphi, fz = potential.fgrav_physical(R_safe, z)

    if mass_native is not None:
        m_phys = mass_native / h
        rho_phys = potential.density_physical(R_safe, z)
        sigma_phys = potential.sigma_physical(R_safe, z)
        lnL = _coulomb_log(potential, mass_native, lnL_floor)
        Vrel_mag = float(np.sqrt(VR**2 + Vphi**2 + Vz**2))
        k = _df_coefficient(rho_phys, sigma_phys, lnL, m_phys, Vrel_mag, beta_DF)
        fR += k * VR
        fphi += k * Vphi
        fz += k * Vz

    R_safe_dyn = max(R, _TINY)
    return [
        VR,
        Vphi / R_safe_dyn,
        Vz,
        Vphi**2 / R_safe_dyn + fR,
        -VR * Vphi / R_safe_dyn + fphi,
        fz,
    ]
