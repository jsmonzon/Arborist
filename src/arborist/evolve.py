"""
arborist.evolve
================

`evolve_tree`: subhalo orbit + tidal-stripping evolution, a
step-for-step port of SatGen's `jsm_SubEvo.py` production loop onto
Arborist's object model, plus four pieces of Arborist-only logic.

What is ported from `jsm_SubEvo.py` as-is
------------------------------------------
Outer loop over the host's redshift grid from `izmax` down to 1; within
each step, every subhalo in parent-before-child order. For one subhalo
at step `iz` (advancing `z_grid[iz] -> z_grid[iz-1]`):

    1. Accretion (`iz == accretion_iz`): build its `Green` profile and
       `Orbit`, then FALL THROUGH into the regular step below -- SatGen
       evolves a subhalo on its accretion step too (its init block has
       no `continue`).
    2. Apply the mass computed on the PREVIOUS step to the `Green`
       profile (SatGen: `s.update_mass(mass[id,iz])`). The update is
       deferred to the start of the subhalo's own next step on purpose:
       any child processed later in the SAME step still sees its
       parent's pre-stripping profile.
    3. Stripping efficiency `alpha` from the host and subhalo
       concentrations (`alpha_from_c2(p.ch, s.ch)`), then `msub`: King62
       tidal radius and `dm = alpha (m - m(l_t)) dt / t_dyn,host`, the
       result floored at the disruption mass.
    4. If the new mass is still above the disruption mass, integrate
       the orbit over `dt` through the (frozen) host potential, with
       dynamical friction from the PRE-stripping mass (`m_old`).
       Otherwise the subhalo is disrupted: the orbit is not integrated
       and its position becomes SatGen's placeholder
       `[Rres, 0, 0, 0, 0, 0]`.
    5. Release: a subhalo whose current host is itself a subhalo, and
       which now sits outside that host's tidal radius from the
       PREVIOUS step (its virial radius on the host's own accretion
       step), is released to the grandparent with probability
       `alpha_host * dt / t_dyn,host` (both from the host's own step
       this iz). Its phase-space coordinates are vector-added to the
       host's, and its bound mass is subtracted from the host's.
    6. Record the new state at `z_grid[iz-1]`.

`Rres` (tidal-radius search floor and placeholder radius) follows
SatGen: `min(0.1 kpc, 1e-4 * host Rvir at the highest-z snapshot)`.

Arborist-only additions (not in `jsm_SubEvo.py`)
-------------------------------------------------
    A. Disruption is a FIXED ABSOLUTE bound mass,
       `tree.resolution.disruption_mass_resolution` [Msun/h], set when
       the tree is grown. It replaces SatGen's per-subhalo
       `phi_res * m_acc`, both as the stop criterion and as the floor
       `msub` clips to. (`ResolutionConfig.relative_disruption_fraction`
       switches back to SatGen's relative cut, `fraction * m_acc`.)
    B. Merging: after the orbit step, a subhalo whose position AND
       velocity relative to its current host are both within
       `10**physics.merger_crit` of that host's rmax/Vmax is marked
       `Status.MERGED` (`Subhalo.merge_if_close`). This is checked live,
       at the first step it happens, not in a post-processing pass.
       Disruption takes priority if both happen on the same step.
    C. The stripped density profile is recorded at every step:
       `rmax_history`/`vmax_history` (from the `Green` profile at that
       row's bound mass) and `tidal_radius_history`, all index-aligned
       with `bound_mass_history`. Since a `Green` profile depends only on
       frozen accretion properties plus `bound_mass / accretion_mass`,
       `Tree.reconstruct_potential(sub, k)` rebuilds the full profile
       for any row `k`.
    D. Artificial disruption (Green, van den Bosch & Jiang 2021) is a
       flag carried through the run. Each subhalo's disruption mass is
       drawn when it is accreted, and `artificially_disrupted` flips the
       first step its bound mass drops below that draw. It is a flag
       only: evolution continues unchanged. Subhalos below the model's
       calibration floor are not drawn (see
       `arborist.tidal.artificial_disruption`).
    E. Release on host termination (`physics.release_on_host_termination`,
       default on): the step a subhalo is disrupted or merges, every
       surviving subhalo orbiting it is released to that subhalo's own
       host, with phase-space coordinates vector-added (both taken at
       the start of the step). A subhalo that is accreted later onto an
       already-terminated host is passed up the same way, to the
       nearest surviving host, using the terminated hosts' positions
       frozen at termination. Releases counted this way increment
       `Subhalo.n_jump` like stochastic ones.
    F. The dynamical-friction Coulomb log is clamped at
       `physics.coulomb_log_floor` (default 0; see
       `arborist.core.orbit._coulomb_log`).

Terminated (disrupted or merged) subhalos stop being evolved and stop
getting new history rows. With E switched off (SatGen's behaviour) they
still act as a host for their own children, which keep orbiting the
frozen profile and can still be released stochastically.

History alignment: row `k` of every `*_history` array is the state at
`host.redshift[accretion_iz - k]`, with row 0 the accretion state.

Rounds and batching
-------------------
Within a step every host potential is frozen, so the only dependency
between subhalos is parent -> child. Each step is therefore processed in
rounds: a round is every subhalo whose current host has already finished
the step (round 1: those orbiting the main host). Within a round, steps
1-2 run per subhalo in parent-before-child order; the tidal radii (step
3) and the orbits (step 4) are computed for the whole round at once
(`arborist.tidal.batch.king62_tidal_radii`,
`arborist.core.orbit_batch.integrate_orbits`); steps 5-6 again run per
subhalo in order. With `integrator="scalar"` the same rounds call
`GvdBTidalTrack.tidal_radius` and `Orbit.integrate` per subhalo instead;
the two agree to round-off.

The release draw uses one uniform number per subhalo per step, drawn
up front, so results do not depend on the order in which subhalos are
processed.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from arborist.config import PhysicsConfig, get_logger
from arborist.core.subhalo import Status, Subhalo

log = get_logger(__name__)


class _State:
    """Per-subhalo bookkeeping that only exists during `evolve_tree`
    (SatGen's side arrays: `trelease`, `min_mass`, `alphas`, `tdyns`,
    `VirialRadius`-as-release-radius, `ejected_mass`)."""

    __slots__ = (
        "pending_mass", "release_radius", "last_lt", "alpha", "tdyn",
        "xv_start", "host_start", "terminated", "ad_mass", "m_floor",
        "masses", "redshifts", "positions", "velocities", "hosts", "orders",
        "rmax", "vmax", "tidal_radius", "idle",
    )

    def __init__(self):
        self.terminated = False
        # True once a terminated subhalo has had its post-termination
        # step (which fills its last row's rmax/Vmax); from then on it is
        # only stepped while it hosts subhalos that still need it.
        self.idle = False
        for name in ("masses", "redshifts", "positions", "velocities", "hosts",
                     "orders", "rmax", "vmax", "tidal_radius"):
            setattr(self, name, [])


def _strip(sub, lt: float, tdyn: float, alpha: float, dt: float, m_floor: float) -> float:
    """
    One step of tidal stripping given the tidal radius `lt` [kpc/h] and
    the host's dynamical time `tdyn` [Gyr] at the subhalo's position
    (SatGen's `evolve.msub(s, p, xv, dt, choice='King62', alpha=alpha)`):

        m_new = max(m - alpha (m - m(l_t)) dt / t_dyn,host,  m_floor)

    with no stripping at all if `l_t >= r_h`. Does not modify
    `sub.potential` (the new mass is applied at the start of the next
    step -- see module docstring). Returns `m_new` [Msun/h].
    """
    s = sub.potential
    m = s.Mh
    if lt < s.rh:
        dm = alpha * (s.Mh - s.enclosed_mass(lt)) * dt / tdyn
        m = max(s.Mh - max(dm, 0.0), m_floor)
    return m


def _msub(sub, host_potential, track, alpha: float, dt: float, m_floor: float):
    """
    `_strip` with the tidal radius from `track.tidal_radius` (the scalar
    path). Returns `(m_new, l_t, t_dyn_host)` in [Msun/h, kpc/h, Gyr].
    """
    lt = track.tidal_radius(sub, host_potential)  # also sets sub.last_tdyn_host
    tdyn = sub.last_tdyn_host
    return _strip(sub, lt, tdyn, alpha, dt, m_floor), lt, tdyn


def evolve_tree(
    tree,
    physics: Optional[PhysicsConfig] = None,
    seed: Optional[int] = None,
    ad_seed: Optional[int] = None,
    release: bool = True,
    integrator: str = "batched",
    backend: str = "numba",
) -> None:
    """
    Evolve every subhalo of `tree` in place (see module docstring).

    Syntax
    ------
        evolve_tree(tree, physics=PhysicsConfig(), seed=1, ad_seed=2)

    Parameters
    ----------
    tree : Tree
        An unevolved tree (an evolved one is reset first). The
        disruption floor is read from `tree.resolution`: the absolute
        `disruption_mass_resolution` or, if `relative_disruption_fraction`
        is set, that fraction of each subhalo's own accretion mass.
    physics : PhysicsConfig, optional
        Evolution physics (default `PhysicsConfig()`). Its
        `min_tidal_radius_kpc_h` is not used: the tidal-radius floor is
        SatGen's r_res = min(0.1 kpc, 1e-4 r_vir,host(z_max)), stored as
        `tree.tidal_radius_floor_kpc_h`.
    seed : int, optional
        Seed for the release draws.
    ad_seed : int, optional
        Seed for the artificial-disruption mass draws.
    release : bool
        False switches releases to the grandparent off (the only random
        step), e.g. for a deterministic comparison with SatGen.
    integrator : {"batched", "scalar"}
        "batched" (default) advances all subhalos of a round together
        (`arborist.core.orbit_batch.integrate_orbits` and
        `arborist.tidal.batch.king62_tidal_radii`). "scalar" calls
        `Orbit.integrate` and `GvdBTidalTrack.tidal_radius` once per
        subhalo; it is the reference implementation, and the two agree
        to round-off.
    backend : {"numba", "numpy"}
        Backend of the batched integrator: compiled ("numba", default) or
        the plain-NumPy reference ("numpy", which also finds the tidal
        radii one subhalo at a time).

    Notes
    -----
    Sets on `tree`: `physics_config`, `evolve_seed`, `ad_seed`,
    `tidal_radius_floor_kpc_h` and `evolve_counts`. Sets on each
    subhalo: `status`, `termination_reason`, the `*_history` arrays,
    `final_r_peri`, `final_r_apo` and the artificial-disruption fields.
    """
    from colossus.halo import mass_so

    from arborist.core.orbit import Orbit, _cylindrical_to_cartesian, add_cylindrical_vectors
    from arborist.core.orbit_batch import integrate_orbits
    from arborist.tidal.batch import king62_tidal_radii
    from arborist.potentials.green import _FBV_MIN, Green
    from arborist.tidal.artificial_disruption import (
        LOG_M_CALIBRATION_FLOOR, draw_disruption_mass,
    )
    from arborist.tidal.gvdb import GvdBTidalTrack, alpha_from_concentration

    if integrator not in ("batched", "scalar"):
        raise ValueError(f"integrator must be 'batched' or 'scalar', not {integrator!r}")
    physics = physics or PhysicsConfig()
    # backend="numpy" is the plain-Python reference: tidal radii one by one
    batched_tides = integrator == "batched" and backend != "numpy"
    if tree.cosmology is not None:
        from arborist.concentration import _use

        _use(tree.cosmology)  # Colossus functions read the current cosmology
    tree.physics_config = physics
    tree.evolve_seed = seed
    tree.ad_seed = ad_seed
    rng = np.random.default_rng(seed)
    ad_rng = np.random.default_rng(ad_seed)

    if len(tree) == 0:
        log.info("evolve_tree: tree has no subhalos, nothing to evolve")
        return

    host = tree.host
    # colossus's mass_so.deltaVir reads its GLOBAL current cosmology,
    # which is not restored when a tree is unpickled / loaded.
    from colossus.cosmology import cosmology as colossus_cosmology

    colossus_cosmology.setCurrent(host.cosmology)
    h = host.cosmology.h
    z_grid = np.asarray(host.redshift, dtype=float)
    t_grid = np.asarray(host.cosmic_time, dtype=float)
    izmax = len(z_grid) - 1
    m_disrupt = float(tree.resolution.disruption_mass_resolution)

    relative = tree.resolution.relative_disruption_fraction

    def floor_mass(sub):
        if relative is not None:
            return relative * sub.accretion_mass
        return m_disrupt

    # SatGen: cfg.Rres = min(0.1 kpc, 1e-4 * smallest host Rvir), physical
    # kpc there -- converted to native kpc/h here.
    r_res = min(0.1 * h, 1e-4 * host.potential_at(z_grid[izmax]).halo_radius)
    tree.tidal_radius_floor_kpc_h = float(r_res)  # saved by arborist.io.hdf5
    track = GvdBTidalTrack(
        alpha_mode=physics.alpha_mode,
        alpha_fixed=physics.alpha_fixed,
        A_tidal=physics.A_tidal,
        min_tidal_radius_kpc_h=r_res,
    )
    log.info(
        "evolve_tree: %s, disruption=%s, Rres=%.3e kpc/h, release=%s",
        physics.describe(),
        f"{relative:g} * m_acc" if relative is not None
        else f"{m_disrupt:.3e} Msun/h",
        r_res, release,
    )

    def alpha_of(sub, p):
        if physics.alpha_mode == "fixed":
            return physics.alpha_fixed
        return alpha_from_concentration(p.concentration, sub.potential.concentration, physics.A_tidal)

    def rmax_vmax(p):
        if hasattr(p, "rmax"):
            return p.rmax, p.Vmax
        return p.r_max, p.v_max

    # ---- reset -------------------------------------------------------
    order = list(tree)  # topological: parent before child
    index_of = {sub: i for i, sub in enumerate(order)}
    accretion_iz = {sub: int(np.argmin(np.abs(z_grid - sub.accretion_redshift))) for sub in order}
    for sub in order:
        sub.status = Status.UNBORN
        sub.termination_reason = None
        sub.current_host = sub.parent
        sub.orbit = sub.potential = None
        sub.tidal_track = track
        sub.last_alpha = sub.last_tidal_radius = sub.last_tdyn_host = None
        sub.n_jump = 0
        sub.final_r_peri = sub.final_r_apo = None
        sub.artificially_disrupted = False
        sub.artificial_disruption_mass = None
        sub.artificial_disruption_redshift = None
    state: dict = {}
    hosted: dict = {host: set()}  # node -> subhalos currently orbiting it
    # Which subhalos take part in each step. Only live subhalos, those
    # accreting this step, and terminated subhalos that still host
    # someone who needs them (their alpha/tdyn/release radius feed their
    # children's release draws) are stepped. Terminated subhalos with
    # nothing left orbiting them are skipped: stepping them changes
    # nothing, and they used to make up most of the per-step work at
    # fine resolution (2026-12-19 benchmark).
    accreting_at: dict = {}
    for sub in order:
        accretion_iz_sub = accretion_iz[sub]
        accreting_at.setdefault(accretion_iz_sub, []).append(sub)
    live: list = []  # accreted, not terminated (pruned lazily each step)
    tracked_terminated: list = []  # terminated, appended by `terminate`

    def needed_terminated(sub, st, accreting_hosts):
        if not st.idle:
            return True  # its first step after termination always runs
        if sub in accreting_hosts:
            return True
        for child in hosted.get(sub, ()):
            if not state[child].terminated or needed_terminated(child, state[child], accreting_hosts):
                return True
        return False

    def new_orbit(xv, host_node):
        return Orbit(xv, potential=potential_of(host_node), beta_DF=physics.beta_DF,
                     lnL_floor=physics.coulomb_log_floor)

    def rehost(sub, new_host, new_xv):
        hosted[sub.current_host].discard(sub)
        sub.current_host = new_host
        hosted.setdefault(new_host, set()).add(sub)
        sub.orbit = new_orbit(new_xv, new_host)
        sub.n_jump += 1

    def host_index(node):
        return -1 if node is host else index_of[node]

    def record(sub, st, z, lt):
        position, velocity = _cylindrical_to_cartesian(sub.orbit.xv)
        st.masses.append(st.pending_mass)
        st.redshifts.append(z)
        st.positions.append(position)
        st.velocities.append(velocity)
        st.hosts.append(host_index(sub.current_host))
        st.orders.append(sub.dynamical_order)
        st.tidal_radius.append(lt)
        # rmax/Vmax of this row's mass are only known once the Green
        # profile is updated to it, at the start of the next step.
        st.rmax.append(np.nan)
        st.vmax.append(np.nan)

    def apply_pending_mass(sub, st):
        """SatGen's deferred `s.update_mass(mass[id,iz])`, plus filling
        in the profile columns of the row that mass belongs to."""
        s = sub.potential
        fb = max(st.pending_mass / s.Minit, _FBV_MIN)  # Green's own calibration floor
        if fb != s.fb:
            s.update_mass_jsm(fb)
        if st.rmax and np.isnan(st.rmax[-1]):
            st.rmax[-1] = s.rmax
            st.vmax[-1] = s.Vmax

    def terminate(sub, status, reason):
        """Stop evolving `sub`; its position/host at the start of this
        step (`xv_start`/`host_start`) are frozen from here on. With
        `release_on_host_termination`, its surviving children are
        released to its host right away (addition E)."""
        sub.status = status
        sub.termination_reason = reason
        st = state[sub]
        st.terminated = True
        tracked_terminated.append(sub)
        if not physics.release_on_host_termination:
            return
        for child in list(hosted.get(sub, ())):
            if state[child].terminated:
                continue
            rehost(child, st.host_start, add_cylindrical_vectors(child.orbit.xv, st.xv_start))
            counts["released_on_termination"] += 1

    # ---- main loop ----------------------------------------------------
    counts = dict(disrupted=0, merged=0, released=0, released_on_termination=0,
                  passed_up_at_accretion=0, ad=0, nan_coords=0)
    for iz in range(izmax, 0, -1):
        z_now, z_next = float(z_grid[iz]), float(z_grid[iz - 1])
        dt = float(t_grid[iz - 1] - t_grid[iz])
        host_potential = host.potential_at(z_now)
        pre_infall = {}  # NFWs of not-yet-accreted parents, this step
        # one uniform per subhalo per step for the release draw, so the
        # outcome does not depend on the order subhalos are processed in
        release_draws = rng.random(len(order)) if release else None

        def potential_of(node):
            if node is host:
                return host_potential
            if node.potential is not None:
                return node.potential
            if node not in pre_infall:
                pre_infall[node] = tree._potential_of(node, z_now)
            return pre_infall[node]

        def prepare(sub):
            """Steps 1-2 for one subhalo. Returns True if it still has to
            be stripped and moved this step."""
            st = state.get(sub)

            # -- 1. accretion ------------------------------------------
            if st is None:
                if not np.all(np.isfinite(sub.phase_space_coords)):
                    # SatGen drops these branches too (jsm_SubEvo.py).
                    counts["nan_coords"] += 1
                    log.warning("%r: NaN infall coordinates, not evolved", sub)
                    return False
                sub.potential = Green(
                    accretion_mass=sub.accretion_mass,
                    accretion_concentration=sub.accretion_concentration,
                    delta=mass_so.deltaVir(z_now), z=z_now, cosmology=host.cosmology,
                )
                sub.orbit = new_orbit(sub.phase_space_coords, sub.current_host)
                hosted.setdefault(sub.current_host, set()).add(sub)
                if physics.release_on_host_termination:
                    # accreted onto an already-terminated host: pass it up
                    while isinstance(sub.current_host, Subhalo):
                        hst = state.get(sub.current_host)  # None: host still in the field
                        if hst is None or not hst.terminated:
                            break
                        rehost(sub, hst.host_start, add_cylindrical_vectors(sub.orbit.xv, hst.xv_start))
                        counts["passed_up_at_accretion"] += 1
                sub.status = Status.SURVIVING
                st = state[sub] = _State()
                live.append(sub)
                st.host_start = sub.current_host
                st.xv_start = sub.orbit.xv.copy()
                st.pending_mass = sub.accretion_mass
                st.m_floor = floor_mass(sub)
                st.last_lt = sub.potential.rh  # SatGen: VirialRadius[id,izroot]
                st.ad_mass = None
                if np.log10(sub.accretion_mass) >= LOG_M_CALIBRATION_FLOOR:
                    st.ad_mass = float(draw_disruption_mass(
                        sub.accretion_mass, sub.accretion_concentration, ad_rng))
                    sub.artificial_disruption_mass = st.ad_mass
                record(sub, st, z_now, sub.potential.rh)
                if sub.accretion_mass <= st.m_floor:
                    terminate(sub, Status.DISRUPTED, "disruption_mass_resolution")
                    counts["disrupted"] += 1

            # -- 2. deferred mass update -----------------------------------
            apply_pending_mass(sub, st)
            s = sub.potential
            p = potential_of(sub.current_host)
            if not st.terminated:  # frozen at termination (see `terminate`)
                st.host_start = sub.current_host
                st.xv_start = sub.orbit.xv.copy()
            st.release_radius = st.last_lt  # what children compare against this step
            st.alpha = alpha_of(sub, p)

            if st.terminated:
                # Still a host for its own children: SatGen keeps
                # computing alpha and tdyn (at Rres) for their release.
                st.tdyn = p.tdyn_physical(r_res / h)
                st.idle = True
                return False
            return True

        def strip_or_queue(sub, jobs):
            """Steps 3-4 for one subhalo, once its tidal radius is known
            (`sub.last_tidal_radius`/`last_tdyn_host`), except the orbit
            integration itself, which is queued in `jobs`. Returns the
            values steps 5-6 need."""
            st = state[sub]
            s = sub.potential
            p = potential_of(sub.current_host)

            # -- 3. tidal stripping (SatGen evolve.msub) -------------------
            m_old = s.Mh
            lt, st.tdyn = sub.last_tidal_radius, sub.last_tdyn_host
            m = _strip(sub, lt, st.tdyn, st.alpha, dt, st.m_floor)
            st.last_lt = lt
            sub.last_alpha = st.alpha
            st.pending_mass = m

            # -- 4. queue the orbit, or disrupt -----------------------------
            disrupted = m <= st.m_floor
            sub.orbit.potential = p
            if disrupted:
                sub.final_r_peri, sub.final_r_apo = sub.apo_peri()  # last real position
                sub.orbit.xv = np.array([r_res, 0.0, 0.0, 0.0, 0.0, 0.0])
            else:
                jobs.append((sub, m_old))
            return m, lt, disrupted

        def release_and_record(sub, m, lt, disrupted):
            """Steps 5-6 for one subhalo, after its orbit is integrated."""
            st = state[sub]

            # -- 5. release to the grandparent -------------------------------
            parent = sub.current_host
            pst = state.get(parent) if isinstance(parent, Subhalo) else None
            if release and pst is not None:
                xv = sub.orbit.xv
                r = np.hypot(xv[0], xv[2])
                u = release_draws[index_of[sub]]
                if r > pst.release_radius and u < pst.alpha * dt / pst.tdyn:
                    if parent.current_host is pst.host_start:
                        new_xv = add_cylindrical_vectors(xv, parent.orbit.xv)
                    else:  # parent itself was released this step
                        new_xv = add_cylindrical_vectors(xv, pst.xv_start)
                    rehost(sub, pst.host_start, new_xv)
                    counts["released"] += 1
                    # SatGen's ejected_mass bucket: remove the released
                    # mass from the ex-parent (its most recent row too),
                    # clipped at the floor but never raised above its
                    # current value (a host accreted below the floor).
                    pst.pending_mass = max(pst.pending_mass - m,
                                           min(pst.m_floor, pst.pending_mass))
                    if not pst.terminated:
                        pst.masses[-1] = pst.pending_mass

            # -- 6. record, merge check, artificial-disruption flag ---------
            record(sub, st, z_next, lt)
            if disrupted:
                terminate(sub, Status.DISRUPTED, "disruption_mass_resolution")
                counts["disrupted"] += 1
            else:
                prmax, pvmax = rmax_vmax(potential_of(sub.current_host))
                if sub.merge_if_close(prmax, pvmax, physics.merger_crit):
                    sub.final_r_peri, sub.final_r_apo = sub.apo_peri()
                    terminate(sub, Status.MERGED, "merger_crit")
                    counts["merged"] += 1
            if st.ad_mass is not None and not sub.artificially_disrupted and m < st.ad_mass:
                sub.artificially_disrupted = True
                sub.artificial_disruption_redshift = z_next
                counts["ad"] += 1

        # Subhalos taking part in this step, in parent-before-child order
        # (see `accreting_at` above for which ones).
        accreting = accreting_at.get(iz, [])
        accreting_hosts = {sub.current_host for sub in accreting}
        live[:] = [sub for sub in live if not state[sub].terminated]
        pending = list(live) + accreting
        pending += [sub for sub in tracked_terminated
                    if needed_terminated(sub, state[sub], accreting_hosts)]
        pending.sort(key=index_of.__getitem__)
        while pending:
            # A round is every pending subhalo whose current host has
            # already finished this step (or is not part of it). Within
            # a round the orbits are independent, so they are integrated
            # together; rounds follow the dependency order.
            waiting = set(pending)
            ready = [sub for sub in pending if sub.current_host not in waiting]
            if not ready:  # cannot happen: hosts always precede their subhalos
                raise RuntimeError("evolve_tree: circular host assignment")
            pending = [sub for sub in pending if sub.current_host in waiting]

            moving = [sub for sub in ready if prepare(sub)]
            if moving and batched_tides:
                lts, tdyns = king62_tidal_radii(
                    np.array([sub.orbit.xv for sub in moving]),
                    [potential_of(sub.current_host) for sub in moving],
                    [sub.potential for sub in moving],
                    np.array([np.nan if sub.last_tidal_radius is None else sub.last_tidal_radius
                              for sub in moving]),
                    r_res, h,
                )
                for sub, lt, tdyn in zip(moving, lts, tdyns):
                    sub.last_tidal_radius, sub.last_tdyn_host = float(lt), float(tdyn)
            else:
                for sub in moving:
                    track.tidal_radius(sub, potential_of(sub.current_host))
            jobs = []
            stepped = [(sub, strip_or_queue(sub, jobs)) for sub in moving]
            if jobs:
                subs = [job[0] for job in jobs]
                if integrator == "batched":
                    xv_new = integrate_orbits(
                        np.array([sub.orbit.xv for sub in subs]),
                        [sub.orbit.potential for sub in subs], dt,
                        np.array([job[1] for job in jobs]), h=h,
                        beta_DF=physics.beta_DF, lnL_floor=physics.coulomb_log_floor,
                        backend=backend,
                    )
                    for sub, xv in zip(subs, xv_new):
                        sub.orbit.xv = xv
                        sub.orbit.t += dt
                else:
                    for sub, m_old in jobs:
                        sub.orbit.integrate(dt, mass=m_old)
            for sub, out in stepped:
                release_and_record(sub, *out)


    # ---- finalize ----------------------------------------------------
    for sub, st in state.items():
        apply_pending_mass(sub, st)  # final row's rmax/Vmax
        if sub.status is Status.SURVIVING:
            sub.final_r_peri, sub.final_r_apo = sub.apo_peri()
        sub.bound_mass_history = np.array(st.masses)
        sub.bound_redshift_history = np.array(st.redshifts)
        sub.position_history = np.array(st.positions)
        sub.velocity_history = np.array(st.velocities)
        sub.current_host_history = np.array(st.hosts, dtype=int)
        sub.dynamical_order_history = np.array(st.orders, dtype=int)
        sub.rmax_history = np.array(st.rmax)
        sub.vmax_history = np.array(st.vmax)
        sub.tidal_radius_history = np.array(st.tidal_radius)

    tree.evolve_counts = dict(counts)
    n_survived = sum(1 for s in state if s.status is Status.SURVIVING)
    log.info(
        "evolve_tree: %d subhalos accreted, %d survived to z0, %d disrupted, %d merged, "
        "%d stochastic releases, %d releases on host termination, %d passed up at "
        "accretion, %d artificially disrupted, %d skipped (NaN coords)",
        len(state), n_survived, counts["disrupted"], counts["merged"], counts["released"],
        counts["released_on_termination"], counts["passed_up_at_accretion"],
        counts["ad"], counts["nan_coords"],
    )
