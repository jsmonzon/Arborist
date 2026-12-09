"""
arborist.tidal.gvdb
=====================

`GvdBTidalTrack`: the mass-loss-rate DRIVER for
`arborist.potentials.green.Green` profiles -- decides HOW MUCH mass a
subhalo loses in one timestep, then hands the result to `Green` (which
only knows how to reshape itself given a bound fraction, not how fast
one should be applied -- see that module's docstring).

Ported from SatGen's `evolve.msub`/`evolve.ltidal`/`evolve.alpha_from_c2`,
grounded directly against those functions plus `jsm_SubEvo.py`'s actual
production loop (which calls `msub(s, p, xv, dt, choice='King62',
alpha=alpha)` with `alpha_type='conc'`), read in full before writing
this, per the "ground it in SatGen's real code first" pattern used
throughout this project.

Units note -- why this module converts to fully physical units
internally
------------------------------------------------------------------
SatGen's own `ltidal`/`Omega`/`msub` are written in ONE unit system
throughout (SatGen doesn't h-scale anything internally). Arborist's
phase-space convention is NOT uniform in that sense: `Orbit.xv`
positions are NATIVE (kpc/h) while velocities are already PHYSICAL
(kpc/Gyr) -- the standard N-body convention (see `arborist.core.orbit`'s
module docstring). Computing `Omega = |r x v| / r^2` directly from a
raw `xv` would therefore mix unit systems and come out with the wrong
overall units. This module sidesteps that (and the "is this quantity
even h-independent" question generally, the same trap that bit `Orbit`
and `NFW`'s own development -- see `arborist_progress.md`) by doing
ALL of `tidal_radius`'s physics in fully physical units, the same
units-boundary discipline `Orbit.integrate` already uses:

    1. Convert the subhalo's native (R, z) to physical via `/h`, use
       the ALREADY-physical velocities directly.
    2. Get M(r)/r^3 [Msun/kpc^3, physical] at any radius from ANY
       `Potential`'s `tdyn_physical` (guaranteed by the `Potential`
       interface for anything usable as a host) via the identity
       `tdyn = sqrt(3*pi/(16*G*rhobar))`, i.e.
       `M(r)/r^3 = pi^2 / (4*G*tdyn_physical(r)^2)` -- this avoids
       needing a NEW `enclosed_mass_physical` interface method on
       every `Potential` subclass; `tdyn_physical` already has to
       exist on anything used as a host.
    3. `dlnM/dlnr` is a dimensionless log-derivative -- h cancels
       identically whether computed from native or physical
       quantities, so it's computed from the host's plain NATIVE
       `density`/`enclosed_mass` (no extra conversion needed).

King62's tidal-radius equation, in this fully-physical form, algebraically
simplifies from SatGen's `(M/r^3)*(2 + Omega^2*r^3/(G*M) - dlnMdlnr)` to
the equivalent, slightly more transparent
`(M/r^3)*(2 - dlnMdlnr) + Omega^2/G` (the `Omega^2*r^3/(G*M)` term times
`M/r^3` collapses to `Omega^2/G`) -- same physics, verified numerically
against SatGen's own literal formula (see `arborist_progress.md`).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from arborist.config import get_logger
from arborist.constants import G as _G
from arborist.tidal.base import TidalTrack

log = get_logger(__name__)


def alpha_from_concentration(host_concentration, subhalo_concentration, A_tidal=0.55):
    """
    Stripping-efficiency prefactor alpha, as a function of the
    instantaneous host concentration and the subhalo's OWN (frozen,
    infall) concentration -- direct port of SatGen's
    `evolve.alpha_from_c2`. SatGen's own docstring note, carried over:
    the subhalo's INITIAL concentration is used deliberately, since the
    Green & van den Bosch (2019) density model already accounts for
    the stripped profile's evolution starting from that initial NFW.

    `A_tidal` is the normalization (SatGen's own hardcoded 0.55) --
    renamed from this function's original `alpha0` 2026-09-14 for a
    consistent name across the codebase/params.yaml, see
    `arborist.config.PhysicsConfig.A_tidal`.
    """
    return A_tidal * ((subhalo_concentration / host_concentration) / 2.0) ** (-1.0 / 3.0)


class GvdBTidalTrack(TidalTrack):
    """
    The concrete `TidalTrack` this project runs with: King62 tidal
    radius + SatGen's `msub` mass-loss-rate formula, driving a
    subhalo's own `arborist.potentials.green.Green` profile.

    Every free parameter below is an explicit constructor argument
    (never a hardcoded module constant) and every value actually used
    is logged -- per Sebastian's explicit instruction (2026-09-10,
    picking this task back up): "alpha will be a free parameter as
    before - remember one of the main things I want is explicit
    parameter logs." This applies most directly to `alpha_mode`/
    `alpha_fixed`/`A_tidal` (SatGen's own production default is
    `alpha_type='conc'`, i.e. `alpha_mode="conc"` here -- but it stays
    switchable and every per-step value is recorded on the subhalo via
    `subhalo.last_alpha`, not silently baked in).

    Parameters
    ----------
    alpha_mode : {"conc", "fixed"}
        How the per-step stripping efficiency alpha is set.
        "conc" (default, matches SatGen's actual production runs):
        `alpha_from_concentration(host_potential.concentration,
        subhalo.potential.concentration, A_tidal)`. "fixed": always
        `alpha_fixed`.
    alpha_fixed : float
        Value used when `alpha_mode == "fixed"`. Ignored otherwise.
        Default 0.55, matching SatGen's own `alpha_type='fixed'` value.
    A_tidal : float
        The `alpha_from_c2` normalization constant -- 0.55 in SatGen's
        `evolve.alpha_from_c2`, hardcoded there; exposed here as its
        own explicit, loggable parameter (named to match
        `arborist.config.PhysicsConfig.A_tidal`, which is what
        `Tree.evolve(physics=...)` actually builds this from -- see
        that class's docstring). Only used when `alpha_mode == "conc"`.
    tidal_radius_choice : {"King62"}
        Which tidal-radius expression to solve. King62 is SatGen's own
        production default (the default arg of `evolve.msub` itself).
        Tormen98 (SatGen's other option) is NOT ported -- raises
        `NotImplementedError` if requested; add it if a future need
        arises.
    min_tidal_radius_kpc_h : float
        NATIVE kpc/h floor for the tidal-radius root-search bracket and
        its fallback value if no root is found -- analogous to SatGen's
        `cfg.Rres`. Whatever wires this track up
        (`Subhalo.evolve_step`, task #14) should typically pass
        `ResolutionConfig.spatial_resolution_kpc_h` here explicitly --
        kept as a constructor parameter rather than reached for from
        global config, for the same explicit-parameter reason as alpha.

    Notes
    -----
    `mass_loss` returns the mass DELTA to strip [Msun/h], floored at 0
    (a drag-like process, never adds mass) -- it does NOT itself floor
    against any resolution/disruption mass limit; that's
    `Subhalo.evolve_step`'s job (task #14, not yet implemented), the
    same way `Subhalo.termination_reason` is documented as being set
    in exactly one place. `structural_response` applies a bound
    fraction to `subhalo.potential` IN PLACE (via `Green.update_mass_jsm`)
    and returns the resulting {"Vmax", "rmax"} for logging/inspection
    -- the mutation is the primary effect, not the returned dict (see
    that method's docstring).
    """

    def __init__(
        self,
        alpha_mode: str = "conc",
        alpha_fixed: float = 0.55,
        A_tidal: float = 0.55,
        tidal_radius_choice: str = "King62",
        min_tidal_radius_kpc_h: float = 0.1,
    ):
        if alpha_mode not in ("conc", "fixed"):
            raise ValueError(f"alpha_mode must be 'conc' or 'fixed', got {alpha_mode!r}")
        if tidal_radius_choice != "King62":
            raise NotImplementedError(
                f"tidal_radius_choice={tidal_radius_choice!r} is not ported yet -- "
                "only 'King62' (SatGen's own production default) is implemented."
            )
        self.alpha_mode = alpha_mode
        self.alpha_fixed = float(alpha_fixed)
        self.A_tidal = float(A_tidal)
        self.tidal_radius_choice = tidal_radius_choice
        self.min_tidal_radius_kpc_h = float(min_tidal_radius_kpc_h)
        log.info(
            "GvdBTidalTrack configured: alpha_mode=%s alpha_fixed=%.4f A_tidal=%.4f "
            "tidal_radius_choice=%s min_tidal_radius_kpc_h=%.4e",
            self.alpha_mode, self.alpha_fixed, self.A_tidal,
            self.tidal_radius_choice, self.min_tidal_radius_kpc_h,
        )

    def _alpha(self, subhalo, host_potential) -> float:
        if self.alpha_mode == "fixed":
            alpha = self.alpha_fixed
        else:
            alpha = alpha_from_concentration(
                host_potential.concentration, subhalo.potential.concentration, self.A_tidal
            )
        subhalo.last_alpha = float(alpha)  # explicit, inspectable -- see class docstring
        log.debug(
            "GvdBTidalTrack: alpha=%.4f (mode=%s) for %r around %r",
            alpha, self.alpha_mode, subhalo, host_potential,
        )
        return float(alpha)

    def tidal_radius(self, subhalo, host_potential) -> float:
        """
        King62 tidal radius [kpc/h, NATIVE] of `subhalo` around
        `host_potential`, from `subhalo.orbit.xv`. See module
        docstring for the fully-physical-internally derivation.
        """
        h = host_potential.cosmology.h
        R, _phi, z, VR, Vphi, Vz = subhalo.orbit.xv
        R_phys, z_phys = R / h, z / h
        r_phys = float(np.sqrt(R_phys**2 + z_phys**2))
        r_native = float(np.sqrt(R**2 + z**2))

        # Angular speed [1/Gyr], physical -- see module docstring for
        # why this MUST use physical (R,z), not the raw native ones.
        # |r x v| for r = (R, 0, z), v = (VR, Vphi, Vz), written out
        # (np.cross/np.linalg.norm on 3-vectors cost more than the rest
        # of this method's non-root-finding work combined)
        L_mag = np.sqrt((z_phys * Vphi) ** 2 + (z_phys * VR - R_phys * Vz) ** 2
                        + (R_phys * Vphi) ** 2)
        Omega_phys = float(L_mag) / r_phys**2

        # M(r)/r^3 [Msun/kpc^3, physical] at the HOST's position, via
        # tdyn_physical (see module docstring).
        tdyn_host_phys = host_potential.tdyn_physical(R_phys, z_phys)
        M_r3_host_phys = np.pi**2 / (4.0 * _G * tdyn_host_phys**2)

        # dlnM/dlnr at the host's position -- dimensionless, native
        # inputs are fine (see module docstring).
        dlnMdlnr = (
            4.0 * np.pi * r_native**3 * host_potential.density(R, z)
            / host_potential.enclosed_mass(R, z)
        )

        rhs_phys = M_r3_host_phys * (2.0 - dlnMdlnr) + Omega_phys**2 / _G

        sp = subhalo.potential

        def _findlt(l_phys):
            tdyn_l = sp.tdyn_physical(l_phys)
            M_r3_sub_phys = np.pi**2 / (4.0 * _G * tdyn_l**2)
            return M_r3_sub_phys - rhs_phys

        a_phys = self.min_tidal_radius_kpc_h / h
        b_phys = 9.999 * sp.rh / h

        # Warm-start: try brentq directly on a bracket centered on the
        # PREVIOUS step's converged tidal radius (moves smoothly step to
        # step -- 2026-09-23 profiling found this call site firing brentq
        # once essentially every evolve_step). scipy itself raises
        # ValueError when a bracket has no sign change, so we just let it
        # -- catching that and falling through to the ORIGINAL logic on
        # the full [a_phys, b_phys] bracket costs no extra function
        # evaluations beyond what brentq needed anyway to find out (an
        # earlier version of this warm-start pre-checked the bracket with
        # 2 manual `_findlt` calls first, which turned out to cost MORE
        # than the brentq iterations it saved -- see the corrected 3-tree
        # 1e-3 profiling in the arborist_hdf5_compaction_and_vectorization
        # memory note). `subhalo.last_tidal_radius` already exists for
        # this (set at the bottom of this method, NATIVE units, `None`
        # before any tidal-track step has run) -- no new state needed.
        prev_lt_native = getattr(subhalo, "last_tidal_radius", None)
        if prev_lt_native is not None:
            prev_lt_phys = prev_lt_native / h
            lo = max(a_phys, prev_lt_phys / 10.0)
            hi = min(b_phys, prev_lt_phys * 10.0)
            if lo < hi:
                try:
                    lt_native = float(brentq(_findlt, lo, hi, rtol=1e-5, maxiter=1000) * h)
                    subhalo.last_tidal_radius = lt_native
                    subhalo.last_tdyn_host = float(tdyn_host_phys)
                    return lt_native
                except ValueError:
                    pass  # narrow bracket didn't hold -- fall through below

        fa, fb = _findlt(a_phys), _findlt(b_phys)
        if fa * fb > 0.0:
            lt_native = self.min_tidal_radius_kpc_h
        else:
            try:
                lt_phys = brentq(_findlt, a_phys, b_phys, rtol=1e-5, maxiter=1000)
                lt_native = lt_phys * h
            except ValueError:
                lt_native = self.min_tidal_radius_kpc_h
        lt_native = float(lt_native)
        # Explicit, inspectable -- same convention as last_alpha (see class
        # docstring): a released order>=2 child's ejection probability
        # (Tree.evolve) needs its EX-PARENT's own most recent tidal_radius
        # and tdyn_host (SatGen's VirialRadius[ip,iz]/tdyns[ip,iz]), not
        # recomputed independently, so both get stashed here once.
        subhalo.last_tidal_radius = lt_native
        subhalo.last_tdyn_host = float(tdyn_host_phys)
        return lt_native

    def mass_loss(self, subhalo, host_potential, dt: float) -> float:
        """
        Mass [Msun/h] to strip from `subhalo` over timestep `dt` [Gyr]
        -- direct port of SatGen's `evolve.msub`:

            dm = alpha * (Mh - M(l_t)) * dt / t_dyn,host(R,z)

        floored at 0 (a drag-like process, never adds mass), and at 0
        again if `l_t >= subhalo.potential.rh` (SatGen: no stripping
        once the tidal radius exceeds the subhalo's own halo radius).
        Does NOT apply any `ResolutionConfig` disruption floor -- see
        class Notes.
        """
        alpha = self._alpha(subhalo, host_potential)
        lt_native = self.tidal_radius(subhalo, host_potential)
        sp = subhalo.potential
        if lt_native >= sp.rh:
            return 0.0

        h = host_potential.cosmology.h
        R, _phi, z, _VR, _Vphi, _Vz = subhalo.orbit.xv
        tdyn_host_phys = host_potential.tdyn_physical(R / h, z / h)

        dm = alpha * (sp.Mh - sp.enclosed_mass(lt_native)) * dt / tdyn_host_phys
        dm = max(float(dm), 0.0)
        log.debug(
            "GvdBTidalTrack.mass_loss: subhalo=%r lt=%.4e kpc/h dm=%.4e Msun/h "
            "(Mh=%.4e, dt=%.4f Gyr, tdyn_host=%.4f Gyr)",
            subhalo, lt_native, dm, sp.Mh, dt, tdyn_host_phys,
        )
        return dm

    def structural_response(self, subhalo, bound_fraction: float) -> dict:
        """
        Apply `bound_fraction` (dimensionless, `Mh/Minit`) to
        `subhalo.potential` IN PLACE, via `Green.update_mass_jsm` --
        which always properly recomputes `rmax`/`Vmax` (see that
        method's docstring). Returns the resulting
        `{"Vmax": ..., "rmax": ...}` for logging/inspection; the
        in-place mutation is the primary effect, not this dict, since
        any order+1 child's `Orbit` may already hold a reference to
        this exact `subhalo.potential` object (see
        `arborist.potentials.green.Green`'s module docstring).
        """
        subhalo.potential.update_mass_jsm(bound_fraction)
        result = {"Vmax": subhalo.potential.Vmax, "rmax": subhalo.potential.rmax}
        log.debug(
            "GvdBTidalTrack.structural_response: subhalo=%r fb=%.4e -> %s",
            subhalo, bound_fraction, result,
        )
        return result

    def __repr__(self) -> str:
        return (
            f"GvdBTidalTrack(alpha_mode={self.alpha_mode!r}, "
            f"alpha_fixed={self.alpha_fixed:.3f}, A_tidal={self.A_tidal:.3f}, "
            f"tidal_radius_choice={self.tidal_radius_choice!r})"
        )
