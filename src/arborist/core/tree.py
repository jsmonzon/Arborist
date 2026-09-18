"""
arborist.core.tree
===================

`Tree` is the single container object for one merger tree: a `Host`
plus all of its `Subhalo`s, related by parentage in a directed graph.

This replaces SatGen's convention of a dense ``(Nmax, Nz)`` numpy array
per quantity (``mass``, ``order``, ``ParentID``, ...), padded with -99
and indexed by an integer branch id that had to be assigned correctly
by the tree-growing algorithm. That convention is what produced the
"row 1" bug this project grew out of: a bookkeeping slip left one
array row permanently unwritten, silently, in every single tree.

A graph has no such reserved-but-empty slots -- a `Subhalo` exists in
the `Tree` if and only if it was actually drawn by the tree-growing
algorithm, and its edges to its parent are the tree structure itself
(no need to reconstruct one from a `ParentID` column after the fact,
the way SatGen's Tree_Reader does with networkx/treelib post-hoc).
"""

from __future__ import annotations

from typing import Iterator, Optional

import networkx as nx
import numpy as np

from arborist.config import ResolutionConfig, get_logger
from arborist.core.host import Host
from arborist.core.subhalo import Status, Subhalo


def _rmax_vmax(potential):
    """(rmax, Vmax) from a `Potential`, tolerating the two naming
    conventions in use across implementations: `Green` (subhalos) uses
    `.rmax`/`.Vmax`; `NFW` (the host, via `Host.potential_at`) uses
    `.r_max`/`.v_max`. Used by `Tree.evolve()`'s merge check
    (`Subhalo.merge_if_close`) so it works uniformly whether the
    current parent is the `Host` or another `Subhalo`. Returns
    `(None, None)` if `potential` is `None`."""
    if potential is None:
        return None, None
    rmax = getattr(potential, "rmax", None)
    if rmax is None:
        rmax = getattr(potential, "r_max", None)
    Vmax = getattr(potential, "Vmax", None)
    if Vmax is None:
        Vmax = getattr(potential, "v_max", None)
    return rmax, Vmax

log = get_logger(__name__)


class Tree:
    """
    One merger tree: a `Host` at the root plus every `Subhalo` accreted
    onto it or onto one of its subhalos, related by a directed graph
    (parent -> child, i.e. host/subhalo -> the things that fell into
    it).

    Syntax
    ------
        t = Tree(host, resolution=ResolutionConfig(
            leaf_mass_resolution=1e8, disruption_mass_resolution=1e6,
        ), seed=1234)
        t.add_subhalo(sub)
        t.save("tree_0001.h5")
        t2 = Tree.load("tree_0001.h5")

    Parameters
    ----------
    host : Host
        The central halo this tree is rooted on.
    resolution : ResolutionConfig
        The truncation parameters used to grow/evolve this tree.
        Required -- see `arborist.config.ResolutionConfig`. Stored on
        the tree (and written to its HDF5 attrs) so every saved tree
        is self-documenting about what was cut and why.
    seed : int, optional
        The random seed used to grow this tree's mass-accretion
        histories. Storing this (rather than the realized tree) is
        what lets `regrow()` deterministically reproduce the *same*
        unevolved skeleton on demand, instead of persisting both an
        unevolved and an evolved copy of every tree on disk.

    Attributes
    ----------
    host : Host
    resolution : ResolutionConfig
    seed : int or None
        The tree-growth seed (`arborist.grow.grow_tree`) -- reproduces
        the unevolved skeleton via `regrow()`.
    evolve_seed : int or None
        The seed passed to the most recent `evolve()` call, if any --
        together with `seed`, fully documents how to reproduce this
        tree end to end (unevolved skeleton + the stochastic pieces of
        evolution, e.g. order-release ejection draws). `None` if
        `evolve()` hasn't been called, or was called without a seed.
    graph : networkx.DiGraph
        Nodes are `Subhalo` instances (plus the `Host` as the root
        node); edges point from parent to child.
    """

    def __init__(
        self,
        host: Host,
        resolution: ResolutionConfig,
        seed: Optional[int] = None,
    ):
        self.host = host
        self.resolution = resolution
        self.seed = seed
        self.graph = nx.DiGraph()
        self.graph.add_node(host)
        # Set by arborist.grow.grow_tree after construction; regrow() needs
        # these to reproduce the same call.
        self.cosmology = getattr(host, "cosmology", None)
        self.target_mass: Optional[float] = None
        self.z0: Optional[float] = None
        self.zmax: Optional[float] = None
        # Set by evolve() -- see its docstring and the `evolve_seed`/
        # `ad_seed` attrs above.
        self.evolve_seed: Optional[int] = None
        self.ad_seed: Optional[int] = None

    def add_subhalo(self, subhalo: Subhalo, parent: Optional[Subhalo] = None) -> None:
        """
        Add `subhalo` to the tree as a child of `parent` (or of the
        host, if `parent` is None -- i.e. this is a directly-accreted,
        order-1 subhalo).

        Raises
        ------
        ValueError
            If `parent` was given but is not already in this tree.
        """
        node_parent = parent if parent is not None else self.host
        if node_parent not in self.graph:
            raise ValueError(
                f"parent {node_parent!r} is not in this tree yet -- "
                "add it before adding its children."
            )
        subhalo.parent = node_parent
        subhalo.current_host = node_parent  # mutable; see Subhalo docstring
        subhalo.order = getattr(node_parent, "order", 0) + 1
        self.graph.add_node(subhalo)
        self.graph.add_edge(node_parent, subhalo)

    @property
    def subhalos(self) -> list:
        """All subhalos in the tree (host excluded), in insertion order."""
        return [n for n in self.graph.nodes if isinstance(n, Subhalo)]

    def branches_at_order(self, order: int) -> list:
        """All subhalos at a given hierarchy order (1 = direct host accretions)."""
        return [s for s in self.subhalos if s.order == order]

    def children_of(self, node) -> list:
        """The subhalos that fell directly into `node` (a Host or Subhalo)."""
        return list(self.graph.successors(node))

    def __iter__(self) -> Iterator[Subhalo]:
        """Iterate over subhalos in a parent-before-child (topological) order."""
        return (n for n in nx.topological_sort(self.graph) if isinstance(n, Subhalo))

    def __len__(self) -> int:
        return len(self.subhalos)

    def regrow(self) -> "Tree":
        """
        Deterministically rebuild this tree's *unevolved* skeleton from
        `self.seed` (and `self.cosmology`/`self.target_mass`/`self.z0`/
        `self.zmax`, recorded by `arborist.grow.grow_tree` when this
        tree was first grown), without needing a separately-saved
        unevolved copy on disk -- e.g. to hold a mass-accretion history
        fixed while re-running evolution with different parameters.

        Raises
        ------
        ValueError
            If this tree wasn't produced by `arborist.grow.grow_tree`
            (so the parameters needed to reproduce it aren't known).
        """
        if self.cosmology is None or self.target_mass is None:
            raise ValueError(
                "regrow() needs cosmology/target_mass/z0/zmax, which are only "
                "set when a Tree is created via arborist.grow.grow_tree()."
            )
        from arborist.grow import grow_tree

        return grow_tree(
            self.cosmology,
            self.target_mass,
            resolution=self.resolution,
            seed=self.seed,
            z0=self.z0,
            zmax=self.zmax,
        )

    def _potential_of(self, node, z: float):
        """
        Return `node`'s potential at redshift `z`, for orbit integration
        of whatever is currently orbiting it (`current_host` in
        `Subhalo` terms):

            * `node is self.host` -> `Host.potential_at(z)`: a FRESH
              NFW rebuilt from the host's own full mass-accretion
              history every call (see that method's docstring -- the
              host never itself gets tidally stripped, so there is
              nothing to persist between calls).
            * `node` is a `Subhalo` that has ALREADY reached its own
              accretion step (`node.potential is not None`) -> that
              live, tidally-mutated `Green` instance directly (the
              same object `structural_response` updates in place every
              step -- see `Subhalo.potential`'s docstring).
            * `node` is a `Subhalo` that has NOT yet reached its own
              accretion step -- i.e. we're evolving one of ITS
              children, at a redshift when `node` itself is still just
              a field halo growing hierarchically before its own
              infall -- a FRESH `NFW` built from `node`'s own pre-
              infall `mass_history`/`concentration_history` at the
              nearest sampled point to `z`. This exactly mirrors how
              `Host.potential_at` treats the top-level host (rebuilt
              fresh from a known MAH, nothing to mutate), and is
              exactly the same construction `arborist.grow.grow_tree`
              already uses to seed `_sample_infall_orbit` for any
              subhalo whose immediate parent is itself still pre-
              infall at the child's own accretion time.
        """
        if node is self.host:
            return self.host.potential_at(z)
        if node.potential is not None:
            return node.potential

        from colossus.halo import mass_so
        from arborist.potentials.nfw import NFW

        idx = int(np.argmin(np.abs(node.redshift_history - z)))
        z_snap = float(node.redshift_history[idx])
        n_conc = len(node.concentration_history) if node.concentration_history is not None else 0
        if n_conc > 0:
            concentration = float(node.concentration_history[min(idx, n_conc - 1)])
        else:
            # Extremely marginal branch: _finalize_branch never sampled a
            # concentration point for it. Fall back to its own accretion
            # concentration rather than crash -- a coarse but safe choice
            # for what is already a rare, poorly-resolved edge case.
            concentration = float(node.accretion_concentration)
        return NFW(
            mass=float(node.mass_history[idx]),
            concentration=concentration,
            delta=mass_so.deltaVir(z_snap),
            z=z_snap,
            cosmology=self.host.cosmology,
        )

    def _initialize_subhalo(
        self, subhalo: Subhalo, tidal_track, beta_DF: float, iz_accretion: int, index_of: dict,
    ) -> None:
        """
        Bring `subhalo` from `Status.UNBORN` to `Status.SURVIVING` at
        its own accretion step: build its (frozen-concentration) `Green`
        potential from `accretion_mass`/`accretion_concentration`, its
        `Orbit` from `phase_space_coords` (already sampled at grow
        time, see `arborist.grow._sample_infall_orbit`) through its
        `current_host`'s potential AT ACCRETION, attach `tidal_track`,
        and start `bound_mass_history`/`bound_redshift_history` at
        index 0 = `(accretion_mass, accretion_redshift)` (see
        `Subhalo`'s class docstring). Does nothing beyond that -- no
        mass loss or orbit integration happens on the accretion step
        itself, matching SatGen's own `jsm_SubEvo.py` (`iz ==
        izroot[id]` is an init-only branch there too).
        """
        from colossus.halo import mass_so
        from arborist.potentials.green import Green
        from arborist.core.orbit import Orbit

        subhalo.potential = Green(
            accretion_mass=subhalo.accretion_mass,
            accretion_concentration=subhalo.accretion_concentration,
            delta=mass_so.deltaVir(subhalo.accretion_redshift),
            z=subhalo.accretion_redshift,
            cosmology=self.host.cosmology,
        )
        host_potential = self._potential_of(subhalo.current_host, subhalo.accretion_redshift)
        t0 = float(self.host.cosmic_time[iz_accretion])
        subhalo.orbit = Orbit(
            subhalo.phase_space_coords, potential=host_potential, t0=t0, beta_DF=beta_DF,
        )
        subhalo.tidal_track = tidal_track
        subhalo.status = Status.SURVIVING
        subhalo.bound_mass_history = np.array([subhalo.accretion_mass])
        subhalo.bound_redshift_history = np.array([subhalo.accretion_redshift])

        # Seed the phase-space trajectory's index 0 (accretion-time
        # state) -- see class docstring; index_of resolves current_host
        # to the same topological integer scheme arborist.io.hdf5 uses.
        from arborist.core.orbit import _cylindrical_to_cartesian

        position0, velocity0 = _cylindrical_to_cartesian(subhalo.orbit.xv)
        subhalo.position_history = np.asarray(position0, dtype=float).reshape(1, 3)
        subhalo.velocity_history = np.asarray(velocity0, dtype=float).reshape(1, 3)
        subhalo.current_host_history = np.array(
            [-1 if subhalo.current_host is self.host else index_of[subhalo.current_host]]
        )
        subhalo.dynamical_order_history = np.array([subhalo.dynamical_order], dtype=int)

        log.debug(
            "%r accreted onto %s at z=%.3f",
            subhalo,
            "host" if subhalo.current_host is self.host else repr(subhalo.current_host),
            subhalo.accretion_redshift,
        )

    def _maybe_release(self, subhalo: Subhalo, z_now: float, dt_step: float, rng, beta_DF: float) -> None:
        """
        SatGen's order-release mechanic: an order>=2 subhalo that has
        strayed beyond its IMMEDIATE parent's most recent tidal radius
        gets a stochastic chance, each step, of being "released" to
        orbit the grandparent instead -- `dyntime_frac = parent.
        last_alpha * dt_step / parent.last_tdyn_host` (the PARENT's own
        most recent stripping-efficiency/dynamical-time, computed when
        the parent itself was stripped against the grandparent this
        same step -- topological order guarantees the parent was
        already processed this iz). Simplified from SatGen's own
        `(r > VirialRadius[ip,iz]) & (iz <= izroot[ip])` condition: the
        `iz <= izroot[ip]` half (parent has itself already been
        accreted) is automatically true here, since `last_tidal_radius`
        is only ever set once `GvdBTidalTrack.tidal_radius` has run on
        the parent at least once, i.e. after the parent's own accretion.
        """
        parent = subhalo.current_host
        if not isinstance(parent, Subhalo):
            return  # order-1: current_host is the Host, nothing to release from
        if parent.last_tidal_radius is None or parent.last_alpha is None:
            return  # parent hasn't itself been stripped yet this run
        if parent.last_tdyn_host is None or parent.last_tdyn_host <= 0:
            return

        r_native = float(np.sqrt(subhalo.orbit.xv[0] ** 2 + subhalo.orbit.xv[2] ** 2))
        if r_native <= parent.last_tidal_radius:
            return

        dyntime_frac = parent.last_alpha * dt_step / parent.last_tdyn_host
        if rng.random() >= dyntime_frac:
            return

        from arborist.core.orbit import Orbit, add_cylindrical_vectors

        grandparent = parent.current_host
        new_xv = add_cylindrical_vectors(subhalo.orbit.xv, parent.orbit.xv)
        new_host_potential = self._potential_of(grandparent, z_now)
        subhalo.current_host = grandparent
        subhalo.orbit = Orbit(
            new_xv, potential=new_host_potential, t0=subhalo.orbit.t, beta_DF=beta_DF,
        )
        subhalo.n_jump += 1  # dynamical_order just actually changed -- see Subhalo.n_jump

        # Immediately correct the ex-parent's tracked bound mass for the
        # subhalo it just lost -- SatGen defers this to "the start of the
        # next timestep" purely as a dense-array bookkeeping artifact
        # (see arborist_progress.md); Arborist's live Green object lets
        # this be applied right away, which is at least as physically
        # defensible and simpler.
        if parent.potential is not None:
            ejected = subhalo.potential.Mh if subhalo.potential is not None else 0.0
            new_parent_fb = max(parent.potential.Mh - ejected, 0.0) / parent.potential.Minit
            parent.tidal_track.structural_response(parent, new_parent_fb)

        log.debug(
            "%r released from %r to %s at z=%.3f (r=%.3e > parent tidal_radius=%.3e kpc/h)",
            subhalo, parent,
            "host" if grandparent is self.host else repr(grandparent),
            z_now, r_native, parent.last_tidal_radius,
        )

    def evolve(
        self,
        physics=None,
        tidal_track=None,
        dt=None,
        seed: Optional[int] = None,
        ad_seed: Optional[int] = None,
    ) -> None:
        """
        Integrate every subhalo's orbit forward and apply tidal mass
        loss in place, mutating this `Tree` -- there is deliberately no
        separate "evolved tree" object. Saving after calling this
        overwrites the unevolved save rather than producing a second
        file (see `arborist.io.hdf5`).

        Walks the host's own shared redshift/time grid (`self.host.
        redshift`/`cosmic_time`, ascending in z -- the same grid every
        branch was downsampled onto at grow time) from its highest-z
        end down to z0, in parent-before-child (topological) order at
        each step -- mirroring SatGen's `jsm_SubEvo.py` outer loop
        (`for iz in range(izmax, 0, -1): for level in levels: ...`)
        without needing its level-bucketing: `Tree.__iter__`'s
        topological order already guarantees a parent is updated before
        any of its children look at it, THIS SAME step (see
        `Subhalo.evolve_step`'s docstring).

        Every subhalo is reset to `Status.UNBORN` at the start of this
        call, regardless of what `arborist.grow.grow_tree` set (it
        marks freshly-grown subhalos `Status.SURVIVING` purely so
        `evolve()` has something uniform to flip -- see
        `arborist.core.subhalo`'s module docstring on `status` being
        owned by exactly one method). Each subhalo transitions
        UNBORN -> SURVIVING at its own accretion step (`_initialize_
        subhalo`) and, from then on, SURVIVING -> DISRUPTED the moment
        its bound mass crosses `resolution.disruption_mass_resolution`
        (`Subhalo.disrupt_if_below`), OR SURVIVING -> MERGED the moment
        its position/velocity relative to its immediate parent both
        collapse within `physics.merger_crit` of the parent's own
        rmax/Vmax (`Subhalo.merge_if_close`, checked only if it didn't
        ALSO disrupt this same step -- disruption takes priority; see
        that method's docstring). `Status.MERGED` was reserved but
        unused before 2026-09-14 -- this is that implementation, ported
        from this project's SatGen-lineage `jsm_ASH.py` (`mergers()`)
        but as a live first-crossing transition rather than a post-hoc
        scan (see `arborist.config.PhysicsConfig.merger_crit`'s
        docstring). Calling `evolve()` again on an already-evolved tree
        re-runs from scratch -- it is not designed for incremental
        re-evolution.

        As of 2026-09-18, `evolve()` also always ends by running
        `arborist.tidal.artificial_disruption.apply_artificial_disruption`
        on the tree it just finished evolving (see `ad_seed` below) --
        this used to be a separate, opt-in post-processing step a
        caller had to remember to invoke; it's now unconditional, since
        every subhalo's `bound_mass_history` this needs is already
        sitting right there once the main loop below finishes.

        Parameters
        ----------
        physics : PhysicsConfig, optional
            Every free parameter of the evolution physics -- dynamical
            friction (`beta_DF`) and tidal stripping (`A_tidal`/
            `alpha_mode`/`alpha_fixed`/`min_tidal_radius_kpc_h`/
            `tidal_radius_choice`) -- gathered in ONE explicit object,
            the same way `ResolutionConfig` is threaded through
            `grow_tree()` (see `arborist.config.PhysicsConfig`'s
            docstring, 2026-09-14). Defaults to `PhysicsConfig()`
            (Arborist's own code defaults) if not given. Stored as
            `tree.physics_config` and saved on every tree
            (`arborist.io.hdf5`).
        tidal_track : TidalTrack, optional
            ADVANCED override: swap in a different mass-loss-rate
            algorithm entirely (see `arborist.tidal.base.TidalTrack`),
            rather than just tuning `GvdBTidalTrack`'s own parameters
            via `physics` above. When given, `physics`'s tidal-stripping
            fields (`A_tidal`/`alpha_mode`/`alpha_fixed`/
            `min_tidal_radius_kpc_h`/`tidal_radius_choice`) are ignored
            for actually driving mass loss (this object is used
            instead) but `physics.beta_DF` still governs dynamical
            friction regardless, since DF is orthogonal to the tidal
            track's own algorithm. Defaults to `None` (build a
            `GvdBTidalTrack` from `physics`).
        dt : float, optional
            Fixed timestep [Gyr] to use for EVERY outer step, overriding
            the host grid's own per-step spacing. Mainly a hook for
            tests on a hand-built `Host` with only a couple of redshift
            snapshots; when `None` (the default -- the normal case),
            each step instead uses `self.host.cosmic_time[iz-1] -
            self.host.cosmic_time[iz]`, i.e. exactly the grid the tree
            was grown on, matching the "potential frozen per outer step"
            cadence this project settled on (see arborist_progress.md).
        seed : int, optional
            Random seed for the stochastic pieces of evolution (e.g.
            the order-release ejection draw -- see `_maybe_release`
            above). Drawn from a self-contained `numpy.random.
            default_rng(seed)` generator, NOT the global `numpy.random`
            state `arborist.grow` uses -- so this is reproducible
            regardless of what else has touched global RNG state
            between growing and evolving a tree. Stored as
            `self.evolve_seed`.
        ad_seed : int, optional
            Random seed for the artificial-disruption pass
            (`arborist.tidal.artificial_disruption.
            apply_artificial_disruption`), run automatically at the end
            of every `evolve()` call (2026-09-18 -- previously an
            opt-in post-processing step a caller had to remember to
            invoke separately; see that module's docstring). Its own,
            independent RNG stream from `seed` above -- same reasoning
            as keeping `arborist.grow`'s seed separate from this one.
            Stored as `self.ad_seed`. Every subhalo gets
            `artificially_disrupted`/`artificial_disruption_mass`/
            `artificial_disruption_redshift` set, EXCEPT subhalos whose
            `accretion_mass` falls below `arborist.tidal.
            artificial_disruption.LOG_M_CALIBRATION_FLOOR` (1e10
            Msun/h) -- the model isn't calibrated there, so those are
            left exactly as if the pass had never run
            (`artificially_disrupted=False`,
            `artificial_disruption_mass=None`) rather than applying an
            uncalibrated extrapolation. In practice this means
            cluster-mass hosts get real flags and typical MW-mass
            subhalos mostly don't -- an emergent consequence of the
            mass floor, not a per-project special case.
        Every surviving subhalo's native (current-host-relative)
        cartesian position/velocity is recorded at every step into
        `Subhalo.position_history`/`velocity_history` (plus
        `current_host_history`/`dynamical_order_history` -- see
        `Subhalo`'s class docstring), index-aligned with
        `bound_mass_history`/`bound_redshift_history`. This is now
        STANDARD, HDF5-persisted state (2026-09-14) -- there is no
        longer an opt-in `record_trajectory` flag; every `evolve()`
        call records it. `Tree._stitched_trajectory` (used by
        `animate_accretion`/`plot_subhalo_properties`/`plot3d`) is
        what stitches these current-host-relative positions into an
        absolute host-frame trajectory; see that method's docstring.
        """
        from arborist.config import PhysicsConfig
        from arborist.core.orbit import _cylindrical_to_cartesian
        from arborist.tidal.artificial_disruption import apply_artificial_disruption

        self.evolve_seed = seed
        self.ad_seed = ad_seed
        rng = np.random.default_rng(seed)

        physics = physics or PhysicsConfig()
        # Recorded so arborist.io.hdf5 can self-document, on every
        # saved tree, EVERY free parameter this tree was actually
        # evolved with -- see the 2026-09-14 "free parameters"
        # discussion (this replaces the old ad-hoc tidal_track_params
        # dict scraped from whatever `tidal_track` object happened to
        # be passed).
        self.physics_config = physics
        log.info("evolving tree: %s", physics.describe())

        if tidal_track is None:
            from arborist.tidal.gvdb import GvdBTidalTrack

            tidal_track = GvdBTidalTrack(
                alpha_mode=physics.alpha_mode,
                alpha_fixed=physics.alpha_fixed,
                A_tidal=physics.A_tidal,
                tidal_radius_choice=physics.tidal_radius_choice,
                min_tidal_radius_kpc_h=physics.min_tidal_radius_kpc_h,
            )

        z_grid = np.asarray(self.host.redshift, dtype=float)
        t_grid = np.asarray(self.host.cosmic_time, dtype=float)
        izmax = len(z_grid) - 1

        subhalos = self.subhalos
        for sub in subhalos:
            sub.status = Status.UNBORN

        accretion_iz = {
            sub: int(np.argmin(np.abs(z_grid - sub.accretion_redshift))) for sub in subhalos
        }

        # Topological (save-time-equivalent) index of every subhalo,
        # -1 sentinel reserved for the Host -- used to record
        # current_host_history in the SAME integer scheme
        # arborist.io.hdf5 uses for current_host_index, so it needs no
        # translation at save time. Built once here (not per-step)
        # since the graph itself never changes during evolve().
        index_of = {sub: i for i, sub in enumerate(self)}

        n_disrupted = 0
        n_merged = 0
        n_released = 0
        for iz in range(izmax, 0, -1):
            z_now = float(z_grid[iz])
            z_next = float(z_grid[iz - 1])
            dt_step = float(dt) if dt is not None else float(t_grid[iz - 1] - t_grid[iz])

            for sub in self:  # topological (parent-before-child) order
                if sub.status is Status.UNBORN:
                    if accretion_iz[sub] == iz:
                        self._initialize_subhalo(sub, tidal_track, physics.beta_DF, iz, index_of)
                    continue
                if sub.status is not Status.SURVIVING:
                    continue

                host_potential = self._potential_of(sub.current_host, z_now)
                new_mass = sub.evolve_step(dt_step, host_potential)
                sub.bound_mass_history = np.append(sub.bound_mass_history, new_mass)
                sub.bound_redshift_history = np.append(sub.bound_redshift_history, z_next)

                # Phase-space + structural-hierarchy trajectory --
                # ALWAYS recorded (2026-09-14), same cadence as
                # bound_mass_history above: one entry per processed
                # step, including the terminating step for a subhalo
                # that disrupts/merges this same iz (this is the LAST
                # position/frame such a subhalo will ever appear in --
                # exactly the "it disappears here" frame
                # Tree.animate_accretion wants). current_host_history
                # records sub.current_host as of THIS point (i.e.
                # before any release event below reassigns it), so it
                # stays paired with the frame position/velocity were
                # just read in.
                position, velocity = _cylindrical_to_cartesian(sub.orbit.xv)
                sub.position_history = np.vstack([sub.position_history, position])
                sub.velocity_history = np.vstack([sub.velocity_history, velocity])
                host_idx = -1 if sub.current_host is self.host else index_of[sub.current_host]
                sub.current_host_history = np.append(sub.current_host_history, host_idx)
                sub.dynamical_order_history = np.append(
                    sub.dynamical_order_history, sub.dynamical_order
                )

                disrupted = sub.disrupt_if_below(self.resolution)
                if disrupted:
                    n_disrupted += 1

                merged = False
                if not disrupted:
                    parent_rmax, parent_Vmax = _rmax_vmax(host_potential)
                    merged = sub.merge_if_close(parent_rmax, parent_Vmax, physics.merger_crit)
                    if merged:
                        n_merged += 1

                if disrupted or merged:
                    # Freeze (r_peri, r_apo) RIGHT NOW, using sub.orbit.xv/
                    # .potential exactly as evolve_step just left them this
                    # step. For an order>1 subhalo, host_potential (and
                    # therefore sub.orbit.potential) is a LIVE reference to
                    # current_host's own Green instance (Tree._potential_of),
                    # which keeps getting mutated in place for as long as
                    # current_host itself remains SURVIVING -- computing this
                    # HERE, not later (e.g. at save time), is what keeps it
                    # "at the moment of disruption/merging" instead of
                    # silently drifting to reflect the parent's later state.
                    # See Subhalo.final_r_peri/final_r_apo's docstring.
                    sub.final_r_peri, sub.final_r_apo = sub.apo_peri()

                if sub.dynamical_order > 1 and not disrupted and not merged:
                    host_before = sub.current_host
                    self._maybe_release(sub, z_next, dt_step, rng, physics.beta_DF)
                    if sub.current_host is not host_before:
                        n_released += 1

        # Subhalos still SURVIVING once the grid is exhausted made it to
        # z0 -- freeze their (r_peri, r_apo) here. Safe to read self.orbit
        # directly at this point (unlike inside the loop above): evolve()
        # is about to return, so nothing will mutate any potential further,
        # whatever order a subhalo is.
        for sub in subhalos:
            if sub.status is Status.SURVIVING:
                sub.final_r_peri, sub.final_r_apo = sub.apo_peri()

        n_survived = sum(1 for s in subhalos if s.status is Status.SURVIVING)
        log.info(
            "evolved tree: %d subhalos, %d survived to z0, %d disrupted, %d merged, "
            "%d order-release events",
            len(subhalos), n_survived, n_disrupted, n_merged, n_released,
        )

        # Artificial disruption (Green, van den Bosch & Jiang 2021) --
        # automatic as of 2026-09-18, always the last step of evolve():
        # flags subhalos an N-body simulation would likely have
        # spuriously lost, WITHOUT touching status/termination_reason
        # (see arborist.tidal.artificial_disruption's module docstring
        # and ad_seed's own docstring above for the calibration-floor
        # skip). apply_artificial_disruption logs its own summary line.
        apply_artificial_disruption(self, seed=ad_seed)

    def _stitched_trajectory(self) -> dict:
        """
        Build, then stitch into the HOST's own frame, every recorded
        subhalo's `current_host`-relative cartesian trajectory --
        shared by `Tree.animate_accretion`, `Tree.plot_subhalo_
        properties`, and `Tree.plot3d`, so the stitching logic (and
        its frozen-ancestor fallback for a since-disrupted
        `current_host`) lives in exactly one place. See `Tree.
        animate_accretion`'s docstring for the full explanation of why
        stitching is needed at all and how the frozen-ancestor case is
        handled.

        Reads directly from each `Subhalo`'s own persisted
        `position_history`/`velocity_history`/`current_host_history`/
        `dynamical_order_history` (2026-09-14 -- previously this
        needed `evolve(record_trajectory=True)` and an ephemeral,
        NOT-persisted `Tree._trajectory`; that mechanism is gone now
        that every `evolve()` call records this data as standard,
        HDF5-persisted `Subhalo` state). Works identically whether
        `self` was just evolved in this process or freshly loaded via
        `Tree.load` -- the only requirement is that `evolve()` has run
        at some point (raises `RuntimeError` otherwise, e.g. for a
        tree that was only ever grown).

        Row `k` (0-indexed) of a subhalo's `position_history` is at
        host-redshift-grid index ``accretion_iz - k``, where
        ``accretion_iz = argmin(|host.redshift - sub.accretion_redshift|)``
        -- exactly the same nearest-grid-point rule `evolve()` itself
        uses to decide a subhalo's accretion step, and reproducible
        from `sub.accretion_redshift` alone (no separate per-row `iz`
        needs to be stored). `current_host_history[k]` is the
        topological index (`Tree.__iter__` order, matching `arborist.
        io.hdf5`'s `current_host_index` scheme; `-1` = `Host`) of
        whatever `sub` was orbiting at that row -- resolved back to an
        actual node via `list(self)`, which reproduces the same order
        a loaded tree's indices were assigned in.

        Returns
        -------
        dict
            `{iz: [(x, y, z, dynamical_order, mass, subhalo_id), ...]}`,
            one entry per subhalo alive at that `iz`, positions in the
            host's own frame.
        """
        z_grid = np.asarray(self.host.redshift, dtype=float)
        nodes_topo = list(self)  # Tree.__iter__: topological order, matches arborist.io.hdf5
        index_to_node = {i: s for i, s in enumerate(nodes_topo)}

        if not any(sub.position_history is not None for sub in nodes_topo):
            raise RuntimeError(
                "this needs a recorded trajectory -- call tree.evolve() first "
                "(position_history is recorded automatically by every evolve() "
                "call; re-running evolve() with the same seed reproduces the "
                "same evolution)."
            )

        raw_by_iz: dict = {}
        for sub in nodes_topo:
            if sub.position_history is None:
                continue
            accretion_iz = int(np.argmin(np.abs(z_grid - sub.accretion_redshift)))
            sid = id(sub)
            for k in range(len(sub.position_history)):
                iz = accretion_iz - k
                if iz < 0:
                    continue
                host_idx = int(sub.current_host_history[k])
                parent_node = self.host if host_idx == -1 else index_to_node[host_idx]
                x, y, z = sub.position_history[k]
                raw_by_iz.setdefault(iz, []).append((
                    float(x), float(y), float(z),
                    int(sub.dynamical_order_history[k]),
                    float(sub.bound_mass_history[k]),
                    sid, id(parent_node),
                ))

        host_id = id(self.host)

        # Processed high-z -> z=0 (chronological), so `last_known` always
        # reflects what's actually been seen so far.
        last_known = {host_id: (0.0, 0.0, 0.0)}
        stitched_frames: dict = {}
        for iz in sorted(raw_by_iz.keys(), reverse=True):
            raw = {
                sid: (x, y, z, parent_id)
                for (x, y, z, order, mass, sid, parent_id) in raw_by_iz[iz]
            }
            order_of = {sid: order for (x, y, z, order, mass, sid, parent_id) in raw_by_iz[iz]}
            mass_of = {sid: mass for (x, y, z, order, mass, sid, parent_id) in raw_by_iz[iz]}

            def _stitched(sid, _cache={}):
                if sid == host_id:
                    return (0.0, 0.0, 0.0)
                if sid in _cache:
                    return _cache[sid]
                x, y, z, parent_id = raw[sid]
                if parent_id == host_id:
                    result = (x, y, z)
                elif parent_id in raw:
                    px, py, pz = _stitched(parent_id)
                    result = (x + px, y + py, z + pz)
                else:
                    px, py, pz = last_known.get(parent_id, (0.0, 0.0, 0.0))
                    result = (x + px, y + py, z + pz)
                _cache[sid] = result
                return result

            frame = []
            for sid in raw:
                sx, sy, sz = _stitched(sid)
                last_known[sid] = (sx, sy, sz)
                frame.append((sx, sy, sz, order_of[sid], mass_of[sid], sid))
            stitched_frames[iz] = frame

        return stitched_frames

    def reconstruct_potential(self, subhalo: Subhalo, step: int):
        """
        Rebuild `subhalo`'s `arborist.potentials.green.Green` density
        profile exactly as it was at `bound_mass_history[step]`/
        `bound_redshift_history[step]` (`step=0` = accretion), using
        ONLY quantities already persisted to disk -- no live `Orbit`/
        `Green` object needs to have survived a save/load round-trip.

        This works because a `Green` profile's shape at any moment is
        a PURE function of four frozen numbers plus the CURRENT bound
        fraction (Green & van den Bosch 2020, MNRAS 491, 2091 -- see
        `arborist.potentials.green.Green.transfer`): `Minit`
        (`subhalo.accretion_mass`), `ch` (`subhalo.
        accretion_concentration`, frozen for life -- see that module's
        docstring), and `delta`/`z` (both determined by `subhalo.
        accretion_redshift` and the tree's own cosmology via
        `colossus.halo.mass_so.deltaVir`, exactly reproducing how
        `Tree._initialize_subhalo` builds it originally). The bound
        fraction at `step` is just
        ``bound_mass_history[step] / accretion_mass`` -- so nothing
        beyond what `Tree.evolve()` already records is needed; there's
        no separate rmax/Vmax/density history to persist (see the
        2026-09-14 "density profile reconstruction" discussion).

        Parameters
        ----------
        subhalo : Subhalo
            Must have `bound_mass_history` set (i.e. `evolve()` has
            run on this subhalo).
        step : int
            Row index into `bound_mass_history` -- 0 is the accretion-
            time state, -1 the last-recorded state (z=0, or the step
            it disrupted/merged at). To target a specific redshift `z`
            instead: ``step = accretion_iz - iz`` where
            ``accretion_iz = np.argmin(np.abs(host.redshift -
            subhalo.accretion_redshift))`` and ``iz = np.argmin(np.abs(
            host.redshift - z))`` (the same nearest-grid-point
            convention `evolve()` itself uses).

        Returns
        -------
        arborist.potentials.green.Green
            A fresh `Green` instance at the requested step's bound
            fraction -- `.density(R, z)`, `.enclosed_mass(R, z)`,
            `.rmax`, `.Vmax`, `.sigma(R, z)`, etc. are all immediately
            available, exactly as if this were `subhalo.potential`
            live during `evolve()` at that same step.
        """
        from colossus.halo import mass_so
        from arborist.potentials.green import Green

        if subhalo.bound_mass_history is None:
            raise RuntimeError(
                f"{subhalo!r} has no bound_mass_history -- evolve() must be "
                "run before its density profile can be reconstructed at any step."
            )

        green = Green(
            accretion_mass=subhalo.accretion_mass,
            accretion_concentration=subhalo.accretion_concentration,
            delta=mass_so.deltaVir(subhalo.accretion_redshift),
            z=subhalo.accretion_redshift,
            cosmology=self.host.cosmology,
        )
        fb = float(subhalo.bound_mass_history[step] / subhalo.accretion_mass)
        green.update_mass_jsm(fb)
        return green

    def save(self, path: str) -> None:
        """Write this tree to an HDF5 file. See `arborist.io.hdf5.save_tree`."""
        from arborist.io.hdf5 import save_tree

        save_tree(self, path)

    @classmethod
    def load(cls, path: str) -> "Tree":
        """Read a tree back from an HDF5 file. See `arborist.io.hdf5.load_tree`."""
        from arborist.io.hdf5 import load_tree

        return load_tree(path)

    def draw(self, z: Optional[float] = None, ax=None, max_order_colored: Optional[int] = None):
        """
        Draw this tree's merger-tree structure: y-axis is accretion
        redshift (the `Host` at y=0, inverted so it sits at the
        bottom), x-axis is an arbitrary left-to-right leaf ordering
        (no physical meaning -- purely to keep branches visually
        separated), node size ~ log(accretion mass / host mass), node
        color = structural `order`. Direct adaptation of SatGen's own
        `jsm_visualize.Tree_Vis.plot_acc_tree`, generalized with a `z`
        cutoff so the SAME method shows the tree "as of" any redshift,
        not just the final fully-grown one: pass `z` to only draw
        subhalos already accreted by then (`accretion_redshift >= z`)
        -- e.g. ``tree.draw(z=5)`` for the tree as it stood at z=5,
        ``tree.draw()`` (default z=0) for the full final tree. This is
        exactly what `arborist`'s own graph structure makes easy: no
        separate per-redshift snapshot needs to be built, it's just a
        node filter on `accretion_redshift`.

        If this tree has been evolved (`Tree.evolve()`), DISRUPTED
        subhalos are drawn at reduced alpha, so a `z=0` call also
        reads as a quick survived-vs-disrupted structural summary.

        Requires matplotlib and networkx (the ``viz`` extra).

        Parameters
        ----------
        z : float, optional
            Only draw the host plus subhalos with
            ``accretion_redshift >= z`` (i.e. already accreted by this
            redshift). Default 0 -- every subhalo the tree ever grew.
        ax : matplotlib.axes.Axes, optional
            Draw onto this axes; otherwise create a new figure.
        max_order_colored : int, optional
            Structural orders above this are all drawn in the same
            (highest) color -- keeps the discrete colormap legible for
            a tree with a long order tail. Default `None`: use the
            actual highest structural order present among the drawn
            nodes, so the colorbar never shows unused orders (e.g. a
            fixed default of 5 previously kept showing an order-5 band
            even for a tree whose deepest branch only reached order 2).
            Pass an explicit value to force a shared color scale across
            multiple `draw()` calls (e.g. comparing different `z`
            slices of the same tree, or different trees).

        Returns
        -------
        matplotlib.axes.Axes
        """
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        import matplotlib.colors as mcolors
        import networkx as nx

        z_cut = 0.0 if z is None else float(z)
        included = [self.host] + [
            s for s in self.subhalos if s.accretion_redshift >= z_cut
        ]
        included_set = set(included)
        G = self.graph.subgraph(included)

        # A subhalo's own accretion_redshift (when it fell onto its
        # immediate parent) is not monotonic with its ancestors'
        # accretion_redshifts -- a branch can pick up its own
        # subhalos long before that branch itself later falls onto the
        # host. So `included_set` alone is not necessarily connected
        # back to the host through `self.graph`'s edges: an included
        # subhalo can have an EXCLUDED parent. Walk every included
        # subhalo's `.parent` chain up to the host and add those
        # (otherwise-excluded) ancestors to `path_relevant` purely so
        # the recursion below can reach it -- they still won't be
        # drawn (`pos` is only ever set for nodes in `included_set`).
        path_relevant = set(included)
        for s in included:
            if s is self.host:
                continue
            node = s.parent
            while node is not None and node not in path_relevant:
                path_relevant.add(node)
                if node is self.host:
                    break
                node = getattr(node, "parent", None)

        pos = {}
        x_counter = [0]

        def assign_pos(node, x):
            if node in included_set:
                # log10(1+z), not raw z, per this project's convention that
                # any plot with redshift as an axis uses log10(1+z) unless
                # told otherwise -- host sits at log10(1+0) = 0.
                y = 0.0 if node is self.host else np.log10(1.0 + node.accretion_redshift)
                pos[node] = (x, y)
            children = [c for c in self.graph.successors(node) if c in path_relevant]
            if not children:
                x_counter[0] += 5
            for child in children:
                assign_pos(child, x_counter[0])

        assign_pos(self.host, x=0)

        target_mass = self.target_mass if self.target_mass is not None else self.host.z0_mass
        nodes = list(G.nodes)
        masses = np.array([
            target_mass if n is self.host else n.accretion_mass for n in nodes
        ])
        log_frac = np.log10(np.clip(masses / target_mass, 1e-6, None))
        lo, hi = float(log_frac.min()), float(log_frac.max())
        span = hi - lo if hi > lo else 1.0
        min_size, max_size = 30.0, 1800.0
        node_sizes = min_size + (log_frac - lo) / span * (max_size - min_size)

        raw_orders = [0 if n is self.host else int(n.order) for n in nodes]
        if max_order_colored is None:
            # Default: the actual highest order drawn, not a fixed
            # constant -- otherwise the colorbar keeps a band for
            # orders this tree/slice never reaches (see docstring).
            max_order_colored = max(raw_orders) if raw_orders else 0

        # Pastel1 is a 9-color qualitative palette (red, blue, green,
        # purple, orange, yellow, brown, pink, grey); slice its first N
        # colors directly BY INDEX so order 0 (host) = red, order 1 =
        # blue, order 2 = green, etc. `cm.get_cmap(name, lut)` instead
        # RESAMPLES across the full 9-color range whenever `lut != 9`,
        # silently breaking this exact mapping for any tree whose max
        # order isn't 8 -- caught by inspecting a real rendered tree
        # where order-2 came out almost white instead of green.
        base_colors = cm.get_cmap("Pastel1").colors
        n_colors = max_order_colored + 1
        cmap = mcolors.ListedColormap([base_colors[i % len(base_colors)] for i in range(n_colors)])
        norm = mcolors.BoundaryNorm(np.arange(-0.5, n_colors + 0.5, 1), cmap.N)
        order_of = {n: min(o, max_order_colored) for n, o in zip(nodes, raw_orders)}
        # Bake per-node alpha directly into an RGBA color array rather than
        # relying on draw_networkx_nodes's own `alpha=` (which some
        # networkx/matplotlib version combinations don't broadcast
        # per-node) -- this way it's guaranteed to work regardless.
        node_rgba = []
        for n in nodes:
            r, g, b, _a = cmap(norm(order_of[n]))
            disrupted = isinstance(n, Subhalo) and n.status is Status.DISRUPTED
            node_rgba.append((r, g, b, 0.3 if disrupted else 0.9))

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 8))

        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="lightgrey", arrows=False)
        nx.draw_networkx_nodes(
            G, pos, ax=ax, nodelist=nodes, node_size=node_sizes,
            node_color=node_rgba, edgecolors="k", linewidths=0.3,
        )

        sm = cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cbar = ax.figure.colorbar(sm, ax=ax, ticks=range(0, max_order_colored + 1),
                                   fraction=0.045, pad=0.03, aspect=28)
        cbar.set_label("order (0 = host)")

        ax.set_xlabel("(arbitrary horizontal spacing)")
        ax.set_ylabel(r"$\log_{10}(1+z_{\rm acc})$")
        ax.set_title(
            f"{len(nodes) - 1} subhalos accreted by z={z_cut:.2f}"
            if z is not None else f"{len(nodes) - 1} subhalos (full tree)"
        )
        ax.invert_yaxis()  # host (z~0) at the bottom, earliest accretions at the top
        return ax

    def plot_unevolved_shmf(self, ax=None, bins=None):
        """
        Plot this tree's UNEVOLVED subhalo mass function -- what it
        looks like "at z=z_acc" for every subhalo (accretion mass,
        before any tidal stripping `Tree.evolve()` later applies) --
        as a CUMULATIVE count, N(>M): the number of subhalos with
        accretion_mass greater than M. A thin wrapper around
        `arborist.canopy.Canopy(tree).mass_function()` -- the graph
        already carries every subhalo's own `accretion_mass` directly,
        so there's nothing else to compute here.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Draw onto this axes; otherwise create a new figure.
        bins : None, int, or array-like, optional
            No binning scheme is assumed by default (`bins=None`):
            plots the full empirical N(>M), one step per subhalo at
            its own exact accretion_mass. Pass an int to bin into that
            many log-spaced mass edges instead, or an array of your
            own mass edges directly -- see `Canopy.mass_function`.

        Requires matplotlib (the ``viz`` extra).
        """
        import matplotlib.pyplot as plt

        from arborist.canopy import Canopy

        if ax is None:
            _, ax = plt.subplots(figsize=(5, 4))

        M, N = Canopy(self).mass_function(bins=bins)
        ax.step(M, N, where="post", color="black")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"accretion mass [$M_\odot/h$]")
        ax.set_ylabel(r"$N(>M)$")
        ax.set_title(f"unevolved SHMF ({len(self)} subhalos, z=z$_{{\\rm acc}}$)")
        return ax

    def animate_accretion(
        self,
        out_path: str = "accretion.gif",
        fps: int = 8,
        start_z: Optional[float] = None,
        max_order_colored: Optional[int] = None,
        marker_size_range: tuple = (20.0, 220.0),
        marker_alpha: float = 0.7,
        dpi: int = 110,
    ) -> str:
        """
        Render a movie of this tree's subhalos orbiting the host, one
        frame per evolve() timestep, from `start_z` down to z=0.

        Requires `self.evolve()` to have already been run (raises
        `RuntimeError` otherwise, via `_stitched_trajectory`) -- this
        method only ever READS each `Subhalo`'s persisted `position_
        history`/etc., it never evolves the tree itself, so a saved-
        and-reloaded tree can be re-rendered just as well as one still
        live in memory (different `start_z`, colors, etc. -- no
        re-integration needed either way). Position/velocity history
        is now standard, HDF5-persisted `Subhalo` state (2026-09-14) --
        see that class's docstring.

        Coordinate frame -- stitched, not raw
        --------------------------------------
        `self._trajectory` stores each subhalo's position RELATIVE TO
        `current_host` at that step (exactly what `sub.orbit.xv`
        itself is, since that's the frame the orbit is literally
        integrated in). For an order-1 subhalo `current_host` IS the
        host, so that's already a host-frame position. But for an
        order>=2 subhalo that hasn't (yet, or ever) been released to
        the host directly (`Tree._maybe_release`), `current_host` is
        another, still-alive, `Subhalo` -- so its raw recorded position
        is relative to THAT subhalo, not the host. Plotting those raw
        coordinates directly (as the pre-2026-09-11 version of
        `scripts/movie_single_host.py` did) silently mis-places every
        such subhalo.

        This method fixes that by STITCHING every position into the
        host's own frame before plotting, mirroring SatGen's own
        `cartesian_stitched` pattern (`jsm_ASH.py`/`jsm_stellarhalo.py`):
        at each frame, walk a subhalo's `current_host` chain (as
        RECORDED at that same frame -- a subhalo's `current_host` can
        itself change partway through its life, so the chain to walk
        can differ frame to frame) and sum native cartesian positions
        up to the host. One wrinkle `cartesian_stitched` doesn't have
        to deal with: `current_host` here can be a subhalo that has
        ITSELF since disrupted (Arborist lets a child go on orbiting a
        disrupted parent's frozen, no-longer-updated `Green` potential
        -- see `Tree._potential_of` -- rather than reassigning it, and
        a disrupted node stops being recorded in `self._trajectory`
        the instant it disrupts). When that ancestor is missing from
        the current frame, its LAST recorded stitched position is
        reused as a frozen anchor -- consistent with the potential it's
        still gravitationally being evolved against also being frozen.

        Visual conventions
        -------------------
        * Markers are drawn with `marker_alpha` transparency and sorted
          by ascending structural order before the single `scatter`
          call that draws them, so higher-order subhalos are drawn
          LAST -- i.e. on top of whatever (lower-order) subhalo they
          currently appear near/on top of, keeping them visible rather
          than hidden under their parent's marker.
        * The x/y axis limits are FIXED across every frame at
          `1.1 * host Rvir at z=0` -- not dynamically rescaled per
          frame -- so the host's z=0 virial-radius circle fills
          essentially the whole frame by the final frame. Early (high
          z) frames, where the host and its orbits are physically much
          smaller, will look small/centered rather than filling the
          frame -- expected, not a bug; the point is a movie that reads
          naturally ending at z=0, not one auto-zoomed at every step.

        Parameters
        ----------
        out_path : str
            Where to write the movie. The extension picked (`.gif` or
            `.mp4`) is honored if `imageio` has a working writer for
            it; an `.mp4` request silently falls back to `.gif` (same
            basename) if no ffmpeg-backed plugin is available -- the
            actual path written is always what's returned.
        fps : int
            Playback frames per second.
        start_z : float, optional
            Don't render frames earlier (higher-z) than this. Defaults
            to the highest z at which `self._trajectory` actually has
            at least one recorded subhalo -- i.e. skips the leading
            stretch of frames that are empty simply because nothing
            has been accreted yet.
        max_order_colored : int, optional
            Structural orders above this share the same (highest)
            colorbar color -- keeps the discrete colormap legible for
            a tree with a long order tail. Default `None`: use the
            actual highest `dynamical_order` ever recorded in this
            tree's trajectory, so the colorbar never shows an order
            this particular tree/run never reaches. Matches
            `Tree.draw`'s own parameter of the same name/purpose.
        marker_size_range : (float, float)
            Matplotlib `scatter` "s" (points^2) at the [5th, 95th]
            percentile of every rendered subhalo's own `potential.rmax`
            across the whole movie (clipped outside that range) --
            i.e. marker size tracks each subhalo's own physical size,
            not just its mass.
        marker_alpha : float
            Per-marker transparency (0-1).
        dpi : int
            Resolution of each rendered frame.

        Returns
        -------
        str
            The path actually written.

        Requires matplotlib and imageio (``pip install imageio``).
        """
        import os
        import shutil
        import tempfile

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        import matplotlib.colors as mcolors

        z_grid = np.asarray(self.host.redshift, dtype=float)
        t_grid = np.asarray(self.host.cosmic_time, dtype=float)

        # Raises RuntimeError with an animate_accretion-specific message if
        # no trajectory was recorded -- _stitched_trajectory's own message
        # is generic (shared with plot_subhalo_properties), so translate it.
        try:
            stitched_frames = self._stitched_trajectory()
        except RuntimeError:
            raise RuntimeError(
                "Tree.animate_accretion() needs a recorded trajectory -- call "
                "tree.evolve(..., record_trajectory=True) first (re-running "
                "evolve() with the same seed reproduces the same evolution)."
            )

        if max_order_colored is None:
            # Default: the actual highest dynamical_order ever recorded
            # (always seen at a subhalo's own accretion step, since order
            # only ever decreases via Tree._maybe_release afterward) -- not
            # a fixed constant, so the colorbar never shows an order this
            # particular tree/run never reaches.
            all_orders_seen = [
                order for frame in stitched_frames.values()
                for (x, y, z, order, mass, sid) in frame
            ]
            max_order_colored = max(all_orders_seen) if all_orders_seen else 1

        # --- rmax lookup, for marker sizing -- rebuilt from the live
        # Subhalo objects (stitching above only needed positions).
        rmax_of_sid = {
            id(sub): (sub.potential.rmax if sub.potential is not None else np.nan)
            for sub in self.subhalos
        }

        # --- pick the render range.
        nonempty_iz = [iz for iz, frame in stitched_frames.items() if frame]
        if start_z is None:
            iz_start = max(nonempty_iz) if nonempty_iz else len(z_grid) - 1
        else:
            idx = int(np.searchsorted(z_grid, float(start_z), side="right")) - 1
            iz_start = int(np.clip(idx, 0, len(z_grid) - 1))
        rendered_iz = list(range(iz_start, -1, -1))

        # --- fixed spatial scale: 1.1x the host's OWN z=0 Rvir (see
        # docstring -- deliberately not rescaled to the much larger
        # high-z extent).
        host_rvir_z0 = float(self.host.potential_at(0.0).halo_radius)
        scale = 1.1 * host_rvir_z0 if np.isfinite(host_rvir_z0) and host_rvir_z0 > 0 else 1.0

        host_rvir = {
            iz: float(self.host.potential_at(z_grid[iz]).halo_radius) for iz in rendered_iz
        }
        host_rvir = {iz: (r if np.isfinite(r) else 0.0) for iz, r in host_rvir.items()}

        # --- marker-size scale: linear in rmax between its 5th/95th
        # percentile across every rendered frame's subhalos.
        all_rmax = []
        for iz in rendered_iz:
            for (sx, sy, sz, order, mass, sid) in stitched_frames.get(iz, []):
                r = rmax_of_sid.get(sid)
                if r is not None and np.isfinite(r) and r > 0:
                    all_rmax.append(r)
        if all_rmax:
            rmax_lo, rmax_hi = np.percentile(all_rmax, [5, 95])
            if rmax_hi <= rmax_lo:
                rmax_lo, rmax_hi = min(all_rmax), max(all_rmax) + 1e-6
        else:
            rmax_lo, rmax_hi = 0.0, 1.0
        s_lo, s_hi = marker_size_range

        def _marker_size(sid):
            r = rmax_of_sid.get(sid)
            if r is None or not np.isfinite(r) or r <= 0:
                return s_lo
            frac = np.clip((r - rmax_lo) / (rmax_hi - rmax_lo), 0.0, 1.0)
            return s_lo + frac * (s_hi - s_lo)

        # Same color convention as Tree.draw(): Pastel1's first N colors
        # taken DIRECTLY by order index (0=host->red, 1->blue, 2->green,
        # ...), via a BoundaryNorm rather than cm.get_cmap(name, lut) --
        # that resampled across the full 9-color palette and silently
        # broke the intended order->color mapping whenever
        # max_order_colored+1 != 9 (see Tree.draw()'s comment for the
        # concrete symptom). host_color feeds the Rvir circle below so
        # it matches the SAME scale the subhalo markers use.
        base_colors = cm.get_cmap("Pastel1").colors
        n_colors = max_order_colored + 1
        cmap = mcolors.ListedColormap([base_colors[i % len(base_colors)] for i in range(n_colors)])
        norm = mcolors.BoundaryNorm(np.arange(-0.5, n_colors + 0.5, 1), cmap.N)
        host_color = cmap(norm(0))

        frame_dir = tempfile.mkdtemp(prefix="arborist_animate_accretion_")
        n_written = 0
        try:
            for iz in rendered_iz:  # high z (early) -> z=0 (late)
                entries = sorted(
                    stitched_frames.get(iz, []), key=lambda e: e[3]
                )  # ascending order -> higher order drawn LAST (on top)
                fig, ax = plt.subplots(figsize=(6.5, 6.5))

                if entries:
                    xs = np.array([e[0] for e in entries])
                    ys = np.array([e[1] for e in entries])
                    orders = np.array([min(e[3], max_order_colored) for e in entries])
                    sizes = np.array([_marker_size(e[5]) for e in entries])
                    sc = ax.scatter(
                        xs, ys, c=orders, s=sizes, cmap=cmap, norm=norm, alpha=marker_alpha,
                        edgecolors="k", linewidths=0.3, zorder=3,
                    )
                else:
                    # Dummy, empty-data mappable sharing the same norm/cmap
                    # as every other frame -- keeps the colorbar (and the
                    # whole figure layout) identical whether or not this
                    # frame has any surviving subhalos.
                    sc = ax.scatter([], [], c=[], cmap=cmap, norm=norm)

                cbar = fig.colorbar(
                    sc, ax=ax, ticks=range(0, max_order_colored + 1),
                    fraction=0.045, pad=0.03, aspect=28,
                )
                cbar.set_label("order (0 = host)", fontsize=9)
                cbar.ax.tick_params(labelsize=8)

                rvir = host_rvir[iz]
                theta = np.linspace(0, 2 * np.pi, 200)
                ax.plot(
                    rvir * np.cos(theta), rvir * np.sin(theta), "--", color=host_color,
                    lw=1.6, label=r"host $R_{\rm vir}$", zorder=2,
                )
                ax.plot([0], [0], marker="+", color="k", ms=10, zorder=4)

                ax.set_xlim(-scale, scale)
                ax.set_ylim(-scale, scale)
                ax.set_aspect("equal")
                ax.set_xlabel("X [kpc/h] (host frame)")
                ax.set_ylabel("Y [kpc/h] (host frame)")
                z_here = float(z_grid[iz])
                t_here = float(t_grid[iz])
                ax.set_title(
                    f"z={z_here:.2f}  (log$_{{10}}$(1+z)={np.log10(1 + z_here):.2f}),  "
                    f"t={t_here:.2f} Gyr" + "\n" + f"{len(entries)} surviving subhalos"
                )
                ax.legend(loc="upper right", fontsize=8)
                ax.text(
                    0.02, 0.02,
                    r"marker size $\propto\ r_{\rm max}$" f" [{rmax_lo:.1f}–{rmax_hi:.1f} kpc/h]",
                    transform=ax.transAxes, fontsize=7, color="0.4", va="bottom", ha="left",
                )

                fig.tight_layout()
                fig.savefig(os.path.join(frame_dir, f"frame_{n_written:04d}.png"), dpi=dpi)
                plt.close(fig)
                n_written += 1

            import imageio.v2 as imageio

            frame_paths = [
                os.path.join(frame_dir, f"frame_{i:04d}.png") for i in range(n_written)
            ]
            root, ext = os.path.splitext(out_path)
            written_path = out_path

            if ext.lower() == ".mp4":
                try:
                    with imageio.get_writer(out_path, fps=fps) as writer:
                        for p in frame_paths:
                            writer.append_data(imageio.imread(p))
                except Exception:  # noqa: BLE001 -- ffmpeg plugin may be missing
                    written_path = root + ".gif"
                    with imageio.get_writer(written_path, fps=fps, loop=0) as writer:
                        for p in frame_paths:
                            writer.append_data(imageio.imread(p))
            else:
                with imageio.get_writer(out_path, fps=fps, loop=0) as writer:
                    for p in frame_paths:
                        writer.append_data(imageio.imread(p))

            log.info(
                "wrote %d-frame accretion movie (z=%.2f -> z=0) to %s",
                n_written, z_grid[iz_start], written_path,
            )
            return written_path
        finally:
            shutil.rmtree(frame_dir, ignore_errors=True)

    def plot_host_properties(self, ax=None):
        """
        Plot the host's own mass-accretion history: two panels sharing
        a log10(1+z) x-axis (this project's convention for any plot
        with redshift as an axis -- see `Tree.draw`). Top panel:
        Vmax(z), rebuilt fresh from `Host.potential_at(z)` at every
        sampled redshift (not cached -- matches that method's own
        "no persistent state" design). Bottom panel: host virial mass,
        with NFW concentration on a shared twin axis.

        Adapted from SatGen's `jsm_visualize.Tree_Vis.
        plot_host_properties` -- that version also shows stellar mass
        and intracluster light, which Arborist doesn't model (no
        baryons component wired up yet), so concentration takes their
        place as the other host quantity Arborist actually tracks over
        the same history.

        Parameters
        ----------
        ax : (matplotlib.axes.Axes, matplotlib.axes.Axes), optional
            A (top, bottom) pair of axes to draw onto; otherwise a new
            2-panel figure is created.

        Returns
        -------
        (matplotlib.axes.Axes, matplotlib.axes.Axes)

        Requires matplotlib (the ``viz`` extra).
        """
        import matplotlib.pyplot as plt

        z = self.host.redshift
        mass = self.host.mass
        conc = self.host.concentration

        # Host.mass/.concentration can be NaN at the earliest (highest-z)
        # grid points the tree-growth algorithm never tracked the host's
        # own progenitor back to -- skip those rather than feed NaN into
        # potential_at()/plotting.
        finite = np.isfinite(mass)
        if conc is not None:
            finite = finite & np.isfinite(conc)
        z, mass = z[finite], mass[finite]
        conc = conc[finite] if conc is not None else None
        log1pz = np.log10(1.0 + z)

        v_max = np.array([self.host.potential_at(float(zi)).v_max for zi in z])

        if ax is None:
            fig, axes = plt.subplots(2, 1, figsize=(6, 6.5), sharex=True,
                                      constrained_layout=True)
        else:
            axes = ax
            fig = axes[0].figure

        axes[0].plot(log1pz, v_max, color="k")
        axes[0].set_ylabel(r"$V_{\rm max}$ [kpc/Gyr]")
        axes[0].set_yscale("log")
        axes[0].set_title("host properties")

        axes[1].plot(log1pz, mass, color="k", label=r"$M_{\rm h}$")
        axes[1].axhline(self.host.z0_mass, color="grey", ls="-.", lw=0.8, alpha=0.5)
        axes[1].set_ylabel(r"$M_{\rm h}$ [$M_\odot/h$]")
        axes[1].set_yscale("log")
        axes[1].set_xlabel(r"$\log_{10}(1+z)$")

        if conc is not None and len(conc):
            ax_c = axes[1].twinx()
            ax_c.plot(log1pz, conc, color="C0", ls="--", lw=1.0, label="concentration")
            ax_c.set_ylabel("concentration", color="C0")
            ax_c.tick_params(axis="y", colors="C0")
            # Only the two actually-labeled lines -- get_lines() also
            # picks up the unlabeled axhline above, whose auto-assigned
            # "_childN" label would otherwise leak into this MANUALLY
            # built legend (ax.legend() with no args filters "_"-prefixed
            # labels automatically; passing explicit handles bypasses
            # that, so it has to be done here instead).
            lines = [ln for ln in (axes[1].get_lines() + ax_c.get_lines())
                     if not ln.get_label().startswith("_")]
            axes[1].legend(lines, [ln.get_label() for ln in lines], fontsize=8, loc="best")
        else:
            axes[1].legend(fontsize=8, loc="best")

        # log10(1+z) increases going BACK in time, so a plain axis would
        # read right-to-left chronologically -- invert so time flows
        # left (early) -> right (z=0, present), matching the reading
        # direction `Tree.draw()` already establishes for this same
        # axis convention (there: host/present at the bottom).
        for a in axes:
            a.invert_xaxis()

        return axes

    def plot_subhalo_properties(self, subhalo: Subhalo, ax=None):
        """
        Plot one subhalo's own history across four panels sharing a
        log10(1+z) x-axis (this project's redshift-axis convention --
        see `Tree.draw`): mass (the combined `full_mass_history`, host
        mass shown for scale), bound fraction, |r| from the host
        center (STITCHED into the host's own frame -- see
        `Tree.animate_accretion`'s docstring for why; needs
        `evolve()` to have been run, silently skipped otherwise),
        and structural order over time (stepping down at every
        `n_jump` release event). Adapted from SatGen's `jsm_visualize.
        Tree_Vis.plot_subhalo_properties` -- collapsed from 6 panels
        to 4 since Arborist doesn't (yet) model stellar mass, and
        combines pre-/post-infall mass into one panel via
        `full_mass_history` rather than SatGen's single post-infall-
        only mass track.

        Parameters
        ----------
        subhalo : Subhalo
            The subhalo to plot (e.g. from `tree.subhalos`).
        ax : array-like of 4 matplotlib.axes.Axes, optional
            A flat, length-4 sequence of axes (mass, bound fraction,
            radius, order); otherwise a new 2x2 figure is created.

        Returns
        -------
        ndarray of matplotlib.axes.Axes (length 4, flat)

        Requires matplotlib (the ``viz`` extra).
        """
        import matplotlib.pyplot as plt

        if ax is None:
            fig, axes = plt.subplots(2, 2, figsize=(10, 7))
            axes = axes.ravel()
        else:
            axes = np.asarray(ax).ravel()
            fig = axes[0].figure

        fig.suptitle(
            f"{subhalo!r}\n"
            f"z_acc={subhalo.z_acc:.2f}, z_acc_proper={subhalo.z_acc_proper:.2f}, "
            f"n_jump={subhalo.n_jump}"
        )

        # -- mass: the combined pre+post-infall trajectory.
        full_z = subhalo.full_redshift_history
        full_m = subhalo.full_mass_history
        axes[0].plot(np.log10(1.0 + full_z), full_m, color="k", label="subhalo")
        host_finite = np.isfinite(self.host.mass)
        axes[0].plot(np.log10(1.0 + self.host.redshift[host_finite]),
                     self.host.mass[host_finite], color="0.6", lw=0.8, ls=":", label="host")
        axes[0].axvline(np.log10(1.0 + subhalo.accretion_redshift), color="grey",
                         lw=0.6, ls="--")
        axes[0].set_yscale("log")
        axes[0].set_ylabel(r"mass [$M_\odot/h$]")
        axes[0].set_title("mass history")
        axes[0].legend(fontsize=7, loc="best")

        # -- bound fraction: post-infall only (pre-infall has no bound-mass concept).
        if subhalo.bound_redshift_history is not None and len(subhalo.bound_redshift_history):
            bz = subhalo.bound_redshift_history
            fb = subhalo.bound_mass_history / subhalo.accretion_mass
            axes[1].plot(np.log10(1.0 + bz), fb, color="k")
            axes[1].axhline(1.0, color="grey", lw=0.6, ls=":")
        axes[1].set_yscale("log")
        axes[1].set_ylabel(r"bound fraction, $m/m_{\rm acc}$")
        axes[1].set_title("tidal stripping")

        # -- position and order timeline: needs a recorded trajectory
        # (standard Subhalo state as of 2026-09-14 -- only absent for a
        # subhalo whose tree was grown but never evolved).
        has_traj = subhalo.position_history is not None
        if has_traj:
            stitched = self._stitched_trajectory()
            sid = id(subhalo)
            r_list, order_list, z_list = [], [], []
            for iz in sorted(stitched.keys()):
                for (x, y, zc, order, mass, this_sid) in stitched[iz]:
                    if this_sid == sid:
                        r_list.append(float(np.sqrt(x * x + y * y + zc * zc)))
                        order_list.append(order)
                        z_list.append(float(self.host.redshift[iz]))
                        break
            if r_list:
                log1pz_traj = np.log10(1.0 + np.array(z_list))
                axes[2].plot(log1pz_traj, r_list, color="k")
                r_peri, r_apo = subhalo.r_peri, subhalo.r_apo
                if np.isfinite(r_peri):
                    axes[2].axhline(r_peri, color="C0", ls="--", lw=0.8, label=r"$r_{\rm peri}$")
                if np.isfinite(r_apo):
                    axes[2].axhline(r_apo, color="C1", ls="--", lw=0.8, label=r"$r_{\rm apo}$")
                axes[2].legend(fontsize=7, loc="best")

                axes[3].step(log1pz_traj, order_list, where="post", color="k")
                axes[3].set_ylabel("dynamical order")
            else:
                for a in (axes[2], axes[3]):
                    a.text(0.5, 0.5, "not in recorded trajectory", ha="center", va="center",
                           transform=a.transAxes, fontsize=8, color="0.5")
        else:
            for a in (axes[2], axes[3]):
                a.text(0.5, 0.5, "requires evolve() to have been run",
                       ha="center", va="center", transform=a.transAxes, fontsize=8, color="0.5")

        axes[2].set_ylabel(r"$|\vec{r}|$ [kpc/h] (host frame)")
        axes[2].set_title("position")
        axes[2].set_yscale("log")

        axes[3].set_title("structural order")

        for a in axes:
            a.set_xlabel(r"$\log_{10}(1+z)$")
            # Same rationale as `Tree.plot_host_properties`: invert so
            # time reads early (left) -> present/z=0 (right).
            a.invert_xaxis()

        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
        return axes

    def plot3d(self, ax=None, max_order_colored: Optional[int] = None):
        """
        Static 3D plot of every subhalo's full host-frame trajectory,
        one line each -- mimics galpy's `Orbit.plot3d()`. Arborist's
        own per-subhalo `Orbit` only ever holds the CURRENT
        phase-space state (no retained trajectory history -- unlike
        galpy's `Orbit`), so this lives on `Tree` instead, the same
        way every other visualization here does (`draw`,
        `animate_accretion`, `plot_host_properties`,
        `plot_subhalo_properties`), reusing `_stitched_trajectory()`
        for the host-frame position data rather than re-deriving it.

        Unlike `animate_accretion()` (a frame-by-frame MOVIE), this is
        ONE static figure: each subhalo's whole recorded trajectory
        drawn as a single line, colored by that subhalo's STATIC
        `.order` (not the live, release-event-mutable
        `dynamical_order` that `animate_accretion` colors each frame
        by -- a static line needs one unambiguous color, and `.order`
        is what `draw()` already uses for the same reason). The host
        sits fixed at the origin (every position is already in its
        frame), marked with a star.

        Requires `evolve()` to have been run -- same requirement as
        `animate_accretion`/`plot_subhalo_properties`, raises the same
        `RuntimeError` otherwise (via `_stitched_trajectory`).

        Parameters
        ----------
        ax : mpl_toolkits.mplot3d.axes3d.Axes3D, optional
            Draw onto this 3D axes; otherwise create a new figure with
            one.
        max_order_colored : int, optional
            Same meaning as `draw()`/`animate_accretion()`: the
            colorbar's top band absorbs any order above this value.
            Defaults to the highest `.order` actually present among
            subhalos with a recorded trajectory.

        Returns
        -------
        mpl_toolkits.mplot3d.axes3d.Axes3D

        Requires matplotlib (the ``viz`` extra).
        """
        import matplotlib.cm as cm
        import matplotlib.colors as mcolors
        import matplotlib.pyplot as plt

        stitched = self._stitched_trajectory()

        # Invert {iz: [(x, y, z, dynamical_order, mass, sid), ...]} into
        # one (x, y, z) sequence per subhalo, walked chronologically
        # (high iz -> low iz, i.e. early accretion -> z=0/present).
        lines: dict = {}
        for iz in sorted(stitched.keys(), reverse=True):
            for (x, y, z, _dyn_order, _mass, sid) in stitched[iz]:
                lines.setdefault(sid, []).append((x, y, z))

        order_by_id = {id(s): int(s.order) for s in self.subhalos}
        raw_orders = [order_by_id.get(sid, 0) for sid in lines]
        if max_order_colored is None:
            # Same rationale as draw()/animate_accretion(): the actual
            # highest order drawn, not a fixed constant.
            max_order_colored = max(raw_orders) if raw_orders else 0

        # Same Pastel1/BoundaryNorm convention as draw()/animate_accretion()
        # -- see draw()'s own comment for why ListedColormap+BoundaryNorm
        # rather than cm.get_cmap(name, lut) (which resamples across the
        # full 9-color range whenever lut != 9, breaking the fixed
        # order->color mapping).
        base_colors = cm.get_cmap("Pastel1").colors
        n_colors = max_order_colored + 1
        cmap = mcolors.ListedColormap([base_colors[i % len(base_colors)] for i in range(n_colors)])
        norm = mcolors.BoundaryNorm(np.arange(-0.5, n_colors + 0.5, 1), cmap.N)

        if ax is None:
            fig = plt.figure(figsize=(8, 8))
            ax = fig.add_subplot(projection="3d")

        for sid, pts in lines.items():
            order = min(order_by_id.get(sid, 0), max_order_colored)
            color = cmap(norm(order))
            xs, ys, zs = zip(*pts)
            ax.plot(xs, ys, zs, color=color, lw=1.0, alpha=0.85)

        ax.scatter([0], [0], [0], color="k", marker="*", s=200, zorder=5, label="host")

        sm = cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cbar = ax.figure.colorbar(sm, ax=ax, ticks=range(0, max_order_colored + 1),
                                   fraction=0.045, pad=0.08, aspect=28)
        cbar.set_label("order (0 = host)")

        ax.set_xlabel(r"$x$ [kpc/h]")
        ax.set_ylabel(r"$y$ [kpc/h]")
        ax.set_zlabel(r"$z$ [kpc/h]")
        ax.set_title(f"{len(lines)} subhalo trajectories (host frame)")
        return ax

    def __repr__(self) -> str:
        return f"Tree(host={self.host!r}, n_subhalos={len(self)}, seed={self.seed})"
