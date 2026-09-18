"""
arborist.core.subhalo
======================

`Subhalo` is a single branch of a merger tree: one halo that formed,
optionally hosted its own sub-subhalos, and eventually either merged
with something more massive, survives to z=0, or was tidally
disrupted.

Compare to SatGen, where a "subhalo" was never a real object -- it was
an implicit row index into several parallel ``(Nmax, Nz)`` arrays
(``mass[id, :]``, ``order[id, :]``, ``ParentID[id, :]``, ...), and the
"has this subhalo survived / merged / disrupted" question had to be
inferred from ``-99`` sentinels and mass thresholds scattered across
`jsm_SubEvo.py`, `evolve.py`, and every downstream reader. Here that
status is an explicit, first-class attribute (`Subhalo.status`) set in
exactly one place, by exactly one method (`Subhalo.evolve_step`).
"""

from __future__ import annotations

from enum import Enum, auto
from typing import Optional

import numpy as np

from arborist.config import get_logger

log = get_logger(__name__)


class Status(Enum):
    """A subhalo's life stage, tracked explicitly instead of inferred
    post-hoc from mass thresholds or -99 sentinels."""

    UNBORN = auto()      # not yet accreted (before its accretion redshift)
    SURVIVING = auto()   # currently bound and being integrated
    DISRUPTED = auto()   # bound mass fell below the resolution floor
    MERGED = auto()      # merged with its parent/host before disruption


class Subhalo(object):
    """
    A single branch of a merger tree.

    Syntax
    ------
        s = Subhalo()
        tree.add_subhalo(s, parent=some_other_subhalo_or_None)
        # ... arborist.grow fills in the fields below as it grows this
        # branch's mass-accretion history ...
        s.accretion_redshift = za
        s.accretion_mass = ma
        s.accretion_concentration = ca
        s.phase_space_coords = xv

    A `Subhalo` is typically created and added to a `Tree` (so it's
    reachable as a parent for the next branch) *before* its own
    accretion properties are known -- `arborist.grow` grows a branch's
    full mass history first, then fills these fields in. All
    parameters are therefore optional at construction time.

    Parameters
    ----------
    accretion_redshift : float, optional
        Redshift at which this branch's root mass was drawn.
    accretion_mass : float, optional
        Halo mass [Msun/h] at accretion (the mass-history root -- NOT
        necessarily the peak mass reached later in its own history).
    accretion_concentration : float, optional
        NFW-equivalent concentration at accretion.
    phase_space_coords : array_like, shape (6,), optional
        Initial cylindrical phase-space coordinates
        [R, phi, z, VR, Vphi, Vz] at accretion, in [kpc/h, rad, kpc/h,
        kpc/Gyr, kpc/Gyr, kpc/Gyr] -- positions are h-scaled, velocities
        are physical (see `arborist.core.orbit.Orbit`).

    Attributes
    ----------
    parent : Host or Subhalo or None
        Set by `Tree.add_subhalo`; the *structural* (tree-graph) parent
        this subhalo was grown as a child of. Fixed forever once set --
        this is the merger-tree record, not a statement about who this
        subhalo is currently orbiting (see `current_host`).
    order : int
        *Structural* hierarchy depth, matching `parent`: 1 = accreted
        directly onto the host, 2 = accreted onto an order-1 subhalo,
        etc. Set once by `Tree.add_subhalo`, never changes afterward --
        see `dynamical_order` for the time-varying equivalent.
    current_host : Host or Subhalo or None
        The thing this subhalo is *currently* orbiting -- i.e. whose
        potential `Tree.evolve()` integrates this subhalo's `Orbit` in.
        Initialized to `parent` by `Tree.add_subhalo`, but unlike
        `parent`, this is MUTABLE: a higher-order (order>1) subhalo
        whose immediate host is disrupted, or that strays outside its
        immediate host's current tidal radius, gets "released" to its
        grandparent -- `current_host` is reassigned at that point (see
        `Tree`'s release logic), `parent`/`order` are not touched.
    dynamical_order : int
        The *current* hierarchy depth, following `current_host` rather
        than `parent` -- so it matches `order` until (and unless) a
        release event happens, then decreases. Computed on the fly
        (not stored), so it's always consistent with `current_host` by
        construction -- there's no separate counter to fall out of
        sync.
    status : Status
        Current life stage; see `Status`.
    termination_reason : str or None
        Which `ResolutionConfig` cutoff (if any) ended this subhalo's
        evolution -- e.g. ``"disruption_mass_resolution"`` -- set when
        `status` transitions away from `Status.SURVIVING`. `None`
        while still surviving. (SatGen's own equivalent spatial cutoff,
        ``Rres``, is commented "Defunct" in its own production
        `jsm_SubEvo.py` -- "we no longer use an Rres; all subhaloes are
        evolved until their mass falls below resolution limit" -- so
        Arborist doesn't wire `ResolutionConfig.spatial_resolution_kpc_h`
        up as an independent disruption trigger either; it's used only
        as `GvdBTidalTrack`'s tidal-radius search floor, matching
        SatGen's own remaining live use of `Rres`.)
    orbit : Orbit or None
        This subhalo's `Orbit` instance; created when it's accreted,
        and REPLACED (not mutated) by a release event, since the
        released subhalo's phase-space coordinates have to be
        recomposited into its new host's frame -- see `evolve_step`.
    potential : arborist.potentials.green.Green or None
        This subhalo's OWN structural profile once accreted -- both
        its own mass-loss bookkeeping (mutated in place by
        `tidal_track` every step, see `GvdBTidalTrack.structural_response`)
        AND, unchanged, exactly what any order+1 child's `Orbit` uses
        as `potential=` -- see `arborist.potentials.green.Green`'s
        module docstring for why one object can serve both roles.
        `None` before accretion.
    tidal_track : TidalTrack or None
        This subhalo's mass-loss-rate driver, e.g.
        `arborist.tidal.gvdb.GvdBTidalTrack` -- decides HOW MUCH mass
        `potential` loses each step (`potential` itself only knows
        how to reshape given a bound fraction, not how fast one
        should be applied).
    last_alpha : float or None
        Most recent stripping-efficiency value `tidal_track` actually
        used (see `GvdBTidalTrack`'s class docstring on keeping this
        an explicit, inspectable parameter rather than a silent
        internal). `None` before any tidal-track step has run.
    last_tidal_radius : float or None
        Most recent King62 tidal radius [kpc/h, NATIVE] `tidal_track`
        computed for this subhalo (set by `GvdBTidalTrack.tidal_radius`).
        Read by `Tree.evolve()`'s order-release check on this
        subhalo's OWN children -- SatGen's `VirialRadius[ip,iz]`
        (which is overloaded to store the tidal radius post-infall).
        `None` before any tidal-track step has run.
    last_tdyn_host : float or None
        Most recent host dynamical time [Gyr, physical] used in this
        subhalo's own tidal-radius/mass-loss calculation (set by
        `GvdBTidalTrack.tidal_radius`) -- SatGen's `tdyns[ip,iz]`. Read
        by `Tree.evolve()`'s order-release probability draw on this
        subhalo's OWN children (`dt / (tdyn_host / alpha)`). `None`
        before any tidal-track step has run.
    mass_history, redshift_history : array or None
    n_jump : int
        Number of times `current_host` has actually been reassigned by
        `Tree._maybe_release` -- i.e. how many times this subhalo's
        `dynamical_order` has changed since accretion. 0 until the
        first release event, regardless of structural `order`.
    z_acc : float (property)
        Alias for `accretion_redshift` -- the redshift this subhalo
        first became a subhalo of ITS OWN immediate parent (`parent`).
    z_acc_proper : float (property)
        The redshift this subhalo (or its structural lineage) first
        became a subhalo of the HOST specifically -- equal to `z_acc`
        for an order-1 subhalo, but for order>1 it's the earlier of
        "when I fell into my parent" and "when my parent (or ITS
        parent, ...) first fell into the host", i.e.
        ``min(accretion_redshift over self and every structural
        ancestor up to but not including the Host)``. See the property
        docstring for the recursive derivation.
    r_peri, r_apo : float (properties)
        Instantaneous pericenter/apocenter distance [kpc/h, native],
        assuming the CURRENT host potential and orbital state stay
        frozen (exact for a static potential; an approximation
        whenever the real potential is still evolving, e.g. the host
        is still growing or `current_host` is still being tidally
        stripped -- same instantaneous-orbit convention SatGen's own
        `orbit.find_pericenter_apocenter` uses). Needs a LIVE
        `self.orbit` (set by `Tree.evolve()`, in-memory only -- `None`
        after an HDF5 round-trip, see `arborist.io.hdf5`'s module
        docstring) -- both are `float('nan')` if `self.orbit` is
        `None`, or if the root-find doesn't converge (e.g. a
        near-radial or numerically marginal orbit).
    final_r_peri, final_r_apo : float or None
        PERSISTED pericenter/apocenter [kpc/h, native], frozen by
        `Tree.evolve()` at exactly the one physically meaningful
        moment for this subhalo's life: for a subhalo that disrupts or
        merges, at the step it does so (same instant as the last point
        on `bound_mass_history`); for one that survives to z0, at the
        tree's final step. Unlike `r_peri`/`r_apo` above, these are
        ordinary persisted attributes -- `arborist.io.hdf5` round-trips
        them like any other scalar, so they remain available after an
        HDF5 round-trip even though `orbit`/`potential` themselves are
        not reconstructed. `None` if this subhalo was never evolved
        (e.g. `Status.UNBORN` for the whole run) or if the underlying
        root-find didn't converge (see `apo_peri`). Deliberately
        computed ONCE, at that one instant, rather than re-derived
        later from `self.orbit` -- for an order>1 subhalo, `self.orbit.
        potential` is a LIVE reference to `current_host.potential`
        (see `Tree._potential_of`'s docstring), which keeps being
        mutated in place for as long as `current_host` itself remains
        `Status.SURVIVING`; computing `r_peri`/`r_apo` any later than
        the instant this subhalo itself stopped evolving would silently
        pick up the parent's SUBSEQUENT stripping instead of reflecting
        this subhalo's own state at disruption/merging.
    full_redshift_history, full_mass_history : array or None (properties)
        The COMBINED pre-infall + post-infall history on one shared,
        continuous time axis -- `redshift_history`/`mass_history`
        (formation down to accretion) concatenated with
        `bound_redshift_history`/`bound_mass_history` (accretion down
        to z=0 or disruption), descending in z (ascending in cosmic
        time) throughout, with the shared accretion point appearing
        exactly once. `None` if `mass_history` itself is `None` (i.e.
        before `arborist.grow.grow_tree` has run). Falls back to the
        pre-infall segment alone if `Tree.evolve()` hasn't run yet
        (`bound_mass_history` still `None`). See the property
        docstrings for why `mass_history`/`bound_mass_history` stay
        separate, unmerged, as the CANONICAL stored fields (`Tree.
        _potential_of` needs to query the pre-infall segment alone).
    full_concentration_history : array or None (property)
        Companion to `full_mass_history`: `concentration_history`
        (pre-infall) followed by `accretion_concentration` repeated
        for the post-infall segment's length (concentration is frozen
        at infall for the rest of a subhalo's life -- see
        `arborist.potentials.green`'s module docstring).
        This subhalo's own PRE-INFALL mass-accretion history, as grown
        by `arborist.grow` -- index 0 is `accretion_mass`/
        `accretion_redshift`, later indices go further back to this
        branch's own formation. Sized to however long the branch
        actually took to grow, NOT padded to the tree's full redshift
        grid the way SatGen's dense arrays are. Set once by
        `arborist.grow.grow_tree` and never touched again -- in
        particular, `Tree.evolve()` never writes to these.
    bound_mass_history, bound_redshift_history : array or None
        This subhalo's POST-INFALL bound-mass trajectory, filled in
        (and grown one entry at a time) by `Tree.evolve()`. Index 0 is
        `(accretion_mass, accretion_redshift)` -- the same values that
        `mass_history[0]`/`redshift_history[0]` already record, just
        as the starting point of a *forward*-in-time, monotonically
        non-increasing series instead of the backward-in-time growth
        record. `None` before `Tree.evolve()` has been run on this
        subhalo's tree.
    position_history, velocity_history : array or None
        This subhalo's POST-INFALL phase-space trajectory, index-
        aligned 1:1 with `bound_mass_history`/`bound_redshift_history`
        (same length, same index meaning -- index 0 is the accretion-
        time state). Cartesian, shape `(N, 3)`: `position_history` in
        [kpc/h], `velocity_history` in [kpc/Gyr] (physical). Recorded
        RELATIVE TO `current_host_history[i]` AT THAT SAME INDEX `i`
        (i.e. exactly the frame `self.orbit` was integrated in at that
        step) -- NOT the host's own frame for an order>1 subhalo
        currently (or formerly) orbiting another, still-alive, subhalo.
        `Tree._stitched_trajectory` (used by `Tree.animate_accretion`/
        `plot_subhalo_properties`/`plot3d`) is what stitches these,
        together with `current_host_history`, into an absolute host-
        frame trajectory -- see its docstring. `None` before
        `Tree.evolve()` has been run. Added 2026-09-14 -- previously
        this trajectory only existed ephemerally, in memory, opt-in
        via `evolve(record_trajectory=True)`, and was never saved;
        it's now standard, HDF5-persisted `Subhalo` state (see
        `arborist.io.hdf5`'s module docstring).
    current_host_history : array or None
        Integer array, index-aligned with `position_history`: which
        node `self` was orbiting (`current_host`) at each recorded
        step -- `-1` for the `Host`, otherwise another subhalo's own
        topological save-time index (same indexing scheme as
        `arborist.io.hdf5`'s `current_host_index` attr, just one
        value per step instead of only the final one). Needed because
        an order>1 subhalo's `current_host` can change mid-life (see
        `Tree._maybe_release`) -- this is what lets a loaded tree's
        trajectory be stitched into the host's frame correctly at
        every step, not just the final one.
    dynamical_order_history : array or None
        Integer array, index-aligned with `position_history`: this
        subhalo's live `dynamical_order` at each recorded step (see
        `dynamical_order` property) -- the same quantity, just also
        kept as a time series rather than only computable live (which
        needs a fully reconstructed `current_host` chain).
    artificially_disrupted : bool
        Whether `arborist.tidal.artificial_disruption.
        apply_artificial_disruption` -- run automatically as the last
        step of every `Tree.evolve()` call (2026-09-18; previously a
        separate, opt-in post-processing pass a caller had to remember
        to invoke) -- found `bound_mass_history` crossing below this
        subhalo's own stochastic artificial-disruption mass (Green, van
        den Bosch & Jiang 2021). Deliberately independent of `status`
        -- this is a prediction of where an N-body simulation would
        have spuriously lost this subhalo, not a statement about
        Arborist's own evolution. `False` if `evolve()` hasn't been run
        yet, OR if this subhalo's `accretion_mass` falls below
        `arborist.tidal.artificial_disruption.LOG_M_CALIBRATION_FLOOR`
        -- the model isn't calibrated there, so it's simply not applied
        rather than applying an uncalibrated extrapolation (same
        treatment as "never evaluated"; see `artificial_disruption_mass`).
    artificial_disruption_mass : float or None
        The drawn threshold [Msun/h] from that pass, or `None` if
        `evolve()` hasn't been run, this subhalo had no
        `bound_mass_history` to check, or its `accretion_mass` was
        below the model's calibration floor (see `artificially_disrupted`
        above) -- these three cases are indistinguishable from this
        attribute alone.
    artificial_disruption_redshift : float or None
        Redshift of the first `bound_mass_history` crossing below
        `artificial_disruption_mass`, or `None` if it never crossed (or
        `artificial_disruption_mass` is itself `None` -- see above).
    """

    def __init__(
        self,
        accretion_redshift: Optional[float] = None,
        accretion_mass: Optional[float] = None,
        accretion_concentration: Optional[float] = None,
        phase_space_coords: Optional[np.ndarray] = None,
    ):
        self.accretion_redshift = (
            float(accretion_redshift) if accretion_redshift is not None else None
        )
        self.accretion_mass = float(accretion_mass) if accretion_mass is not None else None
        self.accretion_concentration = (
            float(accretion_concentration) if accretion_concentration is not None else None
        )
        self.phase_space_coords = (
            np.asarray(phase_space_coords, dtype=float)
            if phase_space_coords is not None
            else None
        )

        self.parent = None
        self.current_host = None  # mutable "who I'm orbiting now" -- see class docstring
        self.order: int = 0
        self.status: Status = Status.UNBORN
        self.termination_reason: Optional[str] = None
        self.orbit = None
        self.potential = None  # this subhalo's OWN arborist.potentials.green.Green
                                # instance once accreted -- both its own mass-loss
                                # bookkeeping AND what any order+1 child's Orbit uses
                                # as potential= (see Green's module docstring). Set by
                                # Tree.evolve() at accretion, mutated in place every
                                # step after via self.tidal_track.
        self.tidal_track = None  # an arborist.tidal.TidalTrack instance, e.g.
                                  # arborist.tidal.gvdb.GvdBTidalTrack -- decides HOW
                                  # MUCH mass self.potential loses each step.
        self.last_alpha: Optional[float] = None  # most recent stripping-efficiency
                                  # value GvdBTidalTrack actually used (explicit,
                                  # loggable parameter -- see GvdBTidalTrack's class
                                  # docstring); None before any tidal-track step.
        self.last_tidal_radius: Optional[float] = None  # [kpc/h, native] -- see class
                                  # docstring; read by Tree.evolve()'s release check
                                  # on this subhalo's own children.
        self.last_tdyn_host: Optional[float] = None  # [Gyr, physical] -- see class
                                  # docstring; read alongside last_tidal_radius.
        self.n_jump: int = 0     # number of times current_host has been reassigned by
                                  # Tree._maybe_release (i.e. how many times this subhalo's
                                  # dynamical_order has actually changed) -- see class docstring.
                                  # 0 for a subhalo that has never been released, regardless of
                                  # its structural order.
        self.baryons = None      # TODO: an optional arborist.baryons.BaryonModel instance

        # Pre-infall growth record (arborist.grow, set once, immutable).
        self.mass_history: Optional[np.ndarray] = None
        self.redshift_history: Optional[np.ndarray] = None
        self.concentration_history: Optional[np.ndarray] = None

        # Post-infall bound-mass trajectory (Tree.evolve(), mutable/growing).
        self.bound_mass_history: Optional[np.ndarray] = None
        self.bound_redshift_history: Optional[np.ndarray] = None

        # Post-infall phase-space + structural-hierarchy trajectory,
        # index-aligned 1:1 with bound_mass_history/bound_redshift_history
        # -- see class docstring. Added 2026-09-14.
        self.position_history: Optional[np.ndarray] = None
        self.velocity_history: Optional[np.ndarray] = None
        self.current_host_history: Optional[np.ndarray] = None
        self.dynamical_order_history: Optional[np.ndarray] = None

        # Artificial-disruption flag (arborist.tidal.artificial_disruption,
        # run automatically as the last step of Tree.evolve() -- see
        # class docstring). Deliberately separate from status/termination_reason.
        self.artificially_disrupted: bool = False
        self.artificial_disruption_mass: Optional[float] = None
        self.artificial_disruption_redshift: Optional[float] = None

        # Persisted (pericenter, apocenter) at the one meaningful
        # "final" moment of this subhalo's life -- see class docstring.
        # Set once by Tree.evolve() (at disruption/merger, or at the
        # tree's final z0 step for a survivor); None until then.
        self.final_r_peri: Optional[float] = None
        self.final_r_apo: Optional[float] = None

    @property
    def dynamical_order(self) -> int:
        """The *current* hierarchy depth, following `current_host`
        rather than the fixed structural `parent`/`order` -- see the
        class docstring. Mirrors how `Tree.add_subhalo` computes the
        structural `order` (``getattr(parent, "order", 0) + 1``), just
        against `current_host` instead."""
        return 1 + getattr(self.current_host, "dynamical_order", 0)

    @property
    def bound_fraction(self) -> Optional[float]:
        """Current bound mass fraction m/m_acc, from the post-infall
        `bound_mass_history` -- None before `Tree.evolve()` has run."""
        if self.bound_mass_history is None or self.bound_mass_history.size == 0:
            return None
        return float(self.bound_mass_history[-1] / self.accretion_mass)

    @property
    def z_acc(self) -> Optional[float]:
        """Alias for `accretion_redshift` -- see class docstring."""
        return self.accretion_redshift

    @property
    def z_acc_proper(self) -> Optional[float]:
        """
        The redshift this subhalo's lineage first became a subhalo of
        the HOST specifically, not just of its own immediate `parent`
        -- see class docstring. Recursively,
        ``z_acc_proper(S) = z_acc(S)`` if `S.parent` is the `Host`
        (order 1), else ``min(z_acc(S), z_acc_proper(S.parent))`` --
        which unrolls to a plain minimum of `accretion_redshift` over
        `S` and every structural ancestor up to (not including) the
        `Host`, computed here by walking `parent` directly rather than
        recursing.
        """
        from arborist.core.host import Host

        z_min = self.accretion_redshift
        node = self.parent
        while node is not None and not isinstance(node, Host):
            if node.accretion_redshift is not None and node.accretion_redshift < z_min:
                z_min = node.accretion_redshift
            node = node.parent
        return z_min

    def apo_peri(self):
        """
        Instantaneous (`r_peri`, `r_apo`) [kpc/h, native] -- see class
        docstring for the frozen-potential caveat. Returns
        ``(nan, nan)`` if `self.orbit` is `None` (not yet evolved, or
        loaded from HDF5 -- see `arborist.io.hdf5`) or if the
        underlying root-find doesn't converge.
        """
        if self.orbit is None or self.orbit.potential is None:
            return float("nan"), float("nan")
        from arborist.core.orbit import find_pericenter_apocenter

        try:
            return find_pericenter_apocenter(self.orbit.xv, self.orbit.potential)
        except Exception:  # noqa: BLE001 -- root-find can fail on marginal orbits
            log.debug("%r: apo_peri root-find did not converge", self)
            return float("nan"), float("nan")

    @property
    def r_peri(self) -> float:
        """Instantaneous pericenter [kpc/h, native] -- see `apo_peri`."""
        return self.apo_peri()[0]

    @property
    def r_apo(self) -> float:
        """Instantaneous apocenter [kpc/h, native] -- see `apo_peri`."""
        return self.apo_peri()[1]

    @property
    def full_redshift_history(self) -> Optional[np.ndarray]:
        """Combined pre+post-infall redshift axis -- see class
        docstring. `None` if `redshift_history` itself is `None`."""
        if self.redshift_history is None:
            return None
        pre = self.redshift_history[::-1][:-1]  # formation -> just-before-accretion
        if self.bound_redshift_history is None:
            # Tree.evolve() hasn't run -- fall back to pre-infall + the
            # single accretion point already at redshift_history[0].
            return np.concatenate([pre, self.redshift_history[:1]])
        return np.concatenate([pre, self.bound_redshift_history])

    @property
    def full_mass_history(self) -> Optional[np.ndarray]:
        """Combined pre+post-infall mass axis, index-aligned with
        `full_redshift_history` -- see class docstring."""
        if self.mass_history is None:
            return None
        pre = self.mass_history[::-1][:-1]
        if self.bound_mass_history is None:
            return np.concatenate([pre, self.mass_history[:1]])
        return np.concatenate([pre, self.bound_mass_history])

    @property
    def full_concentration_history(self) -> Optional[np.ndarray]:
        """Combined pre+post-infall concentration axis, index-aligned
        with `full_redshift_history` -- frozen at `accretion_concentration`
        for the whole post-infall segment (see class docstring)."""
        if self.mass_history is None or self.concentration_history is None:
            return None
        pre = self.concentration_history[::-1][:-1]
        n_post = (
            len(self.bound_mass_history) if self.bound_mass_history is not None else 1
        )
        post = np.full(n_post, self.accretion_concentration)
        return np.concatenate([pre, post])

    def evolve_step(self, dt: float, host_potential) -> float:
        """
        Advance this subhalo by ONE timestep of length `dt` [Gyr]
        through `host_potential` (`current_host`'s potential at the
        START of this step -- a freshly-built `NFW` if `current_host`
        is the `Host`, or `current_host.potential` directly, already
        live-mutated, if `current_host` is itself a `Subhalo`; see
        `Tree.evolve()`, which determines this each step):

            1. Tidal mass loss: `self.tidal_track.mass_loss(self,
               host_potential, dt)`, using this subhalo's orbital state
               (position) as of the START of the step.
            2. `self.tidal_track.structural_response(...)` mutates
               `self.potential` IN PLACE to the new bound fraction --
               done BEFORE the orbit is advanced, so any order+1 child
               of THIS subhalo, processed later in the same outer
               step, already sees the post-loss structure (matching
               SatGen's own level-ascending causal ordering, without
               needing its one-step-delayed dense-array bookkeeping
               trick -- Arborist's live `Green` object achieves the
               same causality directly).
            3. The orbit is integrated over `dt` through
               `host_potential` (frozen for the whole step -- the
               "match SatGen exactly" choice), with dynamical friction
               computed from this subhalo's PRE-loss bound mass
               (SatGen's own `m_old` convention: the mass at the start
               of the step, before this step's own stripping is
               applied).
        This method does NOT itself decide disruption -- it only
        advances mass and orbit by one step. `Tree.evolve()` is
        expected to record the returned mass into `bound_mass_history`
        and then call `disrupt_if_below` immediately after, so that a
        disruption-crossing value is still the last point recorded on
        the trajectory (useful for plotting) before `status` flips
        away from `Status.SURVIVING` and future `evolve_step` calls on
        this subhalo become no-ops.

        Returns the new bound mass [Msun/h] (for the caller's
        `bound_mass_history` bookkeeping -- see class docstring: that
        array is filled in by `Tree.evolve()`, not written here).
        Does nothing (and returns the current mass unchanged) if
        `self.status` is not `Status.SURVIVING`.
        """
        if self.status != Status.SURVIVING:
            return self.potential.Mh if self.potential is not None else None

        m_old = self.potential.Mh
        dm = self.tidal_track.mass_loss(self, host_potential, dt)
        new_mass = max(m_old - dm, 0.0)
        new_bound_fraction = new_mass / self.potential.Minit
        self.tidal_track.structural_response(self, new_bound_fraction)

        self.orbit.potential = host_potential
        self.orbit.integrate(dt, mass=m_old)

        return self.potential.Mh

    def disrupt_if_below(self, resolution) -> bool:
        """
        Check this subhalo's CURRENT bound mass (`self.potential.Mh`)
        against `resolution.disruption_mass_resolution` and, if below
        it, transition `status` to `Status.DISRUPTED` (setting
        `termination_reason`). Returns True iff a transition just
        happened. Separated out from `evolve_step` so `Tree.evolve()`
        can call it right after recording the step's bound mass into
        `bound_mass_history` (so the disruption-crossing value itself
        is the last recorded point on that trajectory, useful for
        plotting).
        """
        if self.status != Status.SURVIVING:
            return False
        if self.potential.Mh < resolution.disruption_mass_resolution:
            self.status = Status.DISRUPTED
            self.termination_reason = "disruption_mass_resolution"
            log.debug(
                "%r disrupted: Mh=%.4e Msun/h < disruption_mass_resolution=%.4e Msun/h",
                self, self.potential.Mh, resolution.disruption_mass_resolution,
            )
            return True
        return False

    def merge_if_close(self, parent_rmax, parent_Vmax, merger_crit: float) -> bool:
        """
        Check this subhalo's CURRENT position/velocity relative to its
        immediate parent against `parent_rmax`/`parent_Vmax` (the
        parent's own characteristic scale -- Host.potential_at(z) for
        an order-1 subhalo, else the parent Subhalo's live `.potential`)
        and, if BOTH `log10(r/parent_rmax)` and `log10(V/parent_Vmax)`
        are below `merger_crit`, transition `status` to
        `Status.MERGED` (setting `termination_reason`). Returns True
        iff a transition just happened.

        Ported from this project's SatGen-lineage codebase's
        `jsm_ASH.py` (`mergers()`): a subhalo whose position AND
        velocity relative to its parent have both collapsed to within
        `10**merger_crit` of the parent's own rmax/Vmax has dynamically
        coalesced with it, not just passed close by. Implemented here
        as a LIVE, first-crossing transition (2026-09-14 decision) --
        the first step this is true, evolution for this subhalo stops,
        exactly like `disrupt_if_below` -- rather than SatGen's own
        post-hoc scan over a stored trajectory (see
        `arborist.config.PhysicsConfig.merger_crit`'s docstring for the
        full design discussion).

        Like `disrupt_if_below`, called from `Tree.evolve()` right
        after the step's position update, and skipped entirely if this
        subhalo already disrupted this same step (disruption takes
        priority -- a subhalo can't merge with a parent's potential
        anymore once it's below its own disruption floor).

        `self.orbit.xv` is already CURRENT-HOST-relative (native
        cylindrical, see `arborist.core.orbit`'s module docstring), so
        no extra frame conversion is needed here -- this is exactly
        SatGen's own `rmags`/`Vmags` (immediate-parent-relative, NOT
        `rmags_stitched`/host-frame-absolute).
        """
        if self.status is not Status.SURVIVING:
            return False
        if self.orbit is None or parent_rmax is None or parent_Vmax is None:
            return False
        if parent_rmax <= 0 or parent_Vmax <= 0:
            return False

        from arborist.core.orbit import _cylindrical_to_cartesian

        position, velocity = _cylindrical_to_cartesian(self.orbit.xv)
        r = float(np.linalg.norm(position))
        V = float(np.linalg.norm(velocity))
        if r <= 0 or V <= 0:
            return False

        r_kscaled = np.log10(r / parent_rmax)
        V_kscaled = np.log10(V / parent_Vmax)
        if r_kscaled < merger_crit and V_kscaled < merger_crit:
            self.status = Status.MERGED
            self.termination_reason = "merger_crit"
            log.debug(
                "%r merged into its parent: log10(r/parent_rmax)=%.3f, "
                "log10(V/parent_Vmax)=%.3f (merger_crit=%.2f)",
                self, r_kscaled, V_kscaled, merger_crit,
            )
            return True
        return False

    def __repr__(self) -> str:
        mass_str = f"{self.accretion_mass:.3e}" if self.accretion_mass is not None else "?"
        z_str = f"{self.accretion_redshift:.2f}" if self.accretion_redshift is not None else "?"
        return (
            f"Subhalo(order={self.order}, status={self.status.name}, "
            f"accretion_mass={mass_str} Msun/h, accretion_z={z_str})"
        )
