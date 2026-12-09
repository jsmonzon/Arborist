"""
arborist.config
================

Centralizes the handful of *resolution* parameters that determine what
gets truncated where in an Arborist run, plus a standard logger used
throughout the package.

Units
-----
All masses in Arborist are in Msun/h, and all lengths are in kpc/h
(peculiar velocities are the one exception -- they stay physical,
kpc/Gyr, per the usual N-body convention). The two resolution knobs
below are no different: they are absolute masses in Msun/h, not
fractions of some other mass in the tree. This is a deliberate choice
over SatGen's fractional convention -- an absolute Msun/h floor (in
practice usually set from a target particle mass, e.g.
``leaf_mass_resolution = Npart_min * m_particle``) is what you need to
reason about completeness later, e.g. when comparing to a satellite
luminosity function computed down to some Npart cut. A fraction of
M_host,0 or m_accretion can't answer "is this sample complete above N
particles?" without re-deriving the absolute mass anyway, so Arborist
asks for the absolute number up front instead.

Why this file exists
---------------------
SatGen has (at least) three independent truncation knobs that are easy
to confuse because they cut different things at different pipeline
stages:

    1. leaf mass resolution (SatGen: ``psi_res`` / ``Mres``, there a
       *fraction* of the host's z=0 mass)
       -- the minimum *branch* mass, in absolute Msun/h, below which
       the Parkinson+08 algorithm stops growing a branch when
       *building* the merger tree -- i.e. how far down in mass (and
       therefore how many branches) a tree resolves. Set this too low
       and tree generation is prohibitively slow / memory-hungry; set
       it too high and you silently lose real (if low-mass)
       progenitors before they ever exist as a `Subhalo`.

    2. disruption mass resolution (SatGen: ``phi_res``, there a
       *fraction* m/m_acc)
       -- the minimum bound mass, in absolute Msun/h, below which a
       subhalo is treated as fully tidally disrupted and its orbit
       integration stops -- i.e. how far down in mass a subhalo is
       ground before Arborist gives up on it. This is a statement
       about survival, not tree structure.

    3. spatial resolution (SatGen: ``Rres``)
       -- a minimum galactocentric radius (kpc/h) used as an alternate
       /additional stopping criterion for orbit integration in some
       evolution modes.

Conflating these (or not logging which one actually fired for a given
subhalo) makes it very hard to answer "why did this subhalo disappear
from my sample?" after the fact. `ResolutionConfig` names each one
explicitly, and every `Subhalo` records which criterion ended its
evolution (see `Subhalo.termination_reason`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional


@dataclass
class ResolutionConfig:
    """
    The full set of resolution / truncation parameters for one Arborist
    run, gathered in one place so a logged run always says exactly what
    was cut and why.

    ``leaf_mass_resolution`` and ``disruption_mass_resolution`` are
    required (no default): they're absolute masses in Msun/h, and
    what's appropriate depends entirely on the science case (e.g. a
    target particle mass), so there's no sane package-wide default the
    way there was for SatGen's fractional knobs.

    Attributes
    ----------
    leaf_mass_resolution : float
        Minimum branch mass [Msun/h] below which the merger-tree
        builder stops growing a branch -- effectively how many
        branches (leaves) the tree resolves. Analogous to SatGen's
        ``psi_res`` / ``Mres``, but an absolute mass rather than a
        fraction of the host's z=0 mass.
    disruption_mass_resolution : float
        Minimum bound mass [Msun/h] below which a subhalo is declared
        disrupted and orbit integration stops -- how far down a
        subhalo is ground before Arborist gives up on it. Analogous to
        SatGen's ``phi_res``, but an absolute mass rather than a
        fraction of the accretion mass.
    spatial_resolution_kpc_h : float
        Minimum galactocentric radius [kpc/h] used as an additional
        orbit-integration stopping criterion. Analogous to SatGen's
        ``Rres``.
    relative_disruption_fraction : float, optional
        If set, switches disruption to SatGen's RELATIVE criterion: a
        subhalo is disrupted once its bound mass falls to this fraction
        of its OWN accretion mass (SatGen's ``phi_res``, e.g. 1e-4),
        and `disruption_mass_resolution` is ignored. Default None: the
        fixed absolute floor above. Must be >= 1e-5, the floor of the
        DASH calibration behind the stripped (Green) profile.
    max_branches : int
        Hard cap on the number of branches a single tree is allowed to
        grow to, purely as a safety valve against runaway trees --
        NOT a physical resolution choice. Arborist trees are graphs,
        not pre-allocated dense arrays, so this no longer needs to be
        anywhere near SatGen's ``Nmax = 500000``.
    """

    leaf_mass_resolution: float
    disruption_mass_resolution: float
    spatial_resolution_kpc_h: float = 1e-3
    max_branches: int = 100_000
    relative_disruption_fraction: Optional[float] = None

    def __post_init__(self):
        f = self.relative_disruption_fraction
        if f is not None and not (1e-5 <= f < 1):
            # 1e-5: the floor of the DASH calibration the Green profile
            # interpolates (SatGen asserts the same for phi_res)
            raise ValueError(f"relative_disruption_fraction must be in [1e-5, 1), got {f!r}")

    def describe(self) -> str:
        """Return a one-line, log-friendly summary of every cutoff."""
        disruption = (
            f"relative_disruption_fraction={self.relative_disruption_fraction:.3g} (x m_acc), "
            if self.relative_disruption_fraction is not None
            else f"disruption_mass_resolution={self.disruption_mass_resolution:.3g} Msun/h, "
        )
        return (
            f"leaf_mass_resolution={self.leaf_mass_resolution:.3g} Msun/h, "
            + disruption +
            f"spatial_resolution_kpc_h={self.spatial_resolution_kpc_h:.3g}, "
            f"max_branches={self.max_branches}"
        )


@dataclass
class PhysicsConfig:
    """
    Every free parameter of Arborist's EVOLUTION physics (dynamical
    friction + tidal stripping) that isn't a truncation/resolution knob
    (see `ResolutionConfig`) or a tree-GROWTH calibration constant (see
    `arborist.grow.ParkinsonParams`). Threaded through `Tree.evolve()`
    exactly the way `ResolutionConfig` is threaded through `grow_tree()`
    -- one explicit object, logged and saved on every tree, no hidden
    module-constant or class-default fallback.

    Consolidates two previously-scattered knobs (2026-09-14 instruction:
    "I don't want to search around for all the free parameters in the
    code -- I would like one place... to consolidate this information
    for me"):

    Attributes
    ----------
    beta_DF : float
        Dynamical-friction Coulomb-log prefactor -- multiplies
        ln(M_host/m_satellite) in the Chandrasekhar drag formula
        (`arborist.core.orbit._df_coefficient`). Green+20's calibrated
        fiducial is 0.75; SatGen's own production runs (`jsm_SubEvo.py`)
        hardcode exactly that. Until 2026-09-14 this was a hardcoded
        module constant in `arborist.core.orbit` with NO way to change
        it from outside that file -- now a real parameter, threaded
        through `Orbit` -> its RHS functions -> the DF coefficient.
    A_tidal : float
        Tidal-stripping normalization -- `GvdBTidalTrack`'s own
        constructor argument (used when `alpha_mode == "conc"` to set
        the per-step stripping efficiency from the instantaneous
        host/subhalo concentration ratio, see
        `arborist.tidal.gvdb.alpha_from_concentration`). SatGen's own
        `evolve.alpha_from_c2` hardcodes this same constant to 0.55.
    alpha_mode : {"conc", "fixed"}
        See `GvdBTidalTrack`. "conc" (default) matches SatGen's own
        production runs.
    alpha_fixed : float
        See `GvdBTidalTrack`. Only used when `alpha_mode == "fixed"`.
    min_tidal_radius_kpc_h : float
        NATIVE kpc/h floor for the King62 tidal-radius search -- see
        `GvdBTidalTrack`. Should normally match
        `ResolutionConfig.spatial_resolution_kpc_h` (that class's own
        docstring says so) -- NOT silently left at `GvdBTidalTrack`'s
        own constructor default (0.1 kpc/h, two orders of magnitude
        looser than both current projects' spatial resolution) the way
        both projects' `run.py` scripts were doing until 2026-09-14.
    tidal_radius_choice : {"King62"}
        See `GvdBTidalTrack`. Only "King62" is implemented.
    merger_crit : float
        Merging threshold (log10, dimensionless) -- a SURVIVING subhalo
        transitions to `Status.MERGED` the first timestep BOTH its
        distance from, and velocity relative to, its immediate parent
        (Host for an order-1 subhalo, else the parent Subhalo's own
        live `Green` potential) fall below `10**merger_crit` of the
        parent's own characteristic scale (rmax, Vmax) -- i.e. it has
        dynamically coalesced with its parent, not just passed close
        by. See `Subhalo.merge_if_close`. Ported from this project's
        SatGen-lineage codebase's `jsm_ASH.py` (`mergers()`) --
        `-2.0` is that code's own calibrated default (within 1% of the
        parent's rmax AND Vmax); reimplemented here as a LIVE
        first-crossing transition (2026-09-14 decision) rather than
        SatGen's post-hoc scan over a stored trajectory + merge-vs-
        disruption priority contest.

    coulomb_log_floor : float or None
        Lower bound on the dynamical-friction Coulomb log
        ln(M_host/m) (`arborist.core.orbit._coulomb_log`). Default 0:
        a subhalo heavier than its host feels no dynamical friction,
        rather than SatGen's negative log (friction that ACCELERATES
        it). `None` reproduces SatGen's unclamped log.
    release_on_host_termination : bool
        Default True: the moment a subhalo is disrupted or merges, every
        surviving subhalo currently orbiting it is released to that
        subhalo's own host (phase-space coordinates vector-added), and
        a subhalo accreted later onto an already-terminated host is
        passed straight up to the nearest surviving one. False
        reproduces SatGen, where they keep orbiting the terminated
        host's frozen, floor-mass profile until the stochastic release
        draw frees them.

    `Tree.evolve(physics=...)` builds a `GvdBTidalTrack` from the
    tidal-track fields above (unless a `tidal_track=` object is passed
    explicitly, e.g. to swap in a different algorithm entirely -- see
    that method's docstring) and threads `beta_DF` into every `Orbit`
    it constructs, regardless of which tidal track is in use. The
    resolved `PhysicsConfig` is stored as `tree.physics_config` and
    saved on every tree (`arborist.io.hdf5`), the same way
    `tree.parkinson_params` records the growth-time calibration.
    """

    beta_DF: float = 0.75
    A_tidal: float = 0.55
    alpha_mode: str = "conc"
    alpha_fixed: float = 0.55
    min_tidal_radius_kpc_h: float = 1e-3
    tidal_radius_choice: str = "King62"
    merger_crit: float = -2.0
    coulomb_log_floor: Optional[float] = 0.0
    release_on_host_termination: bool = True

    def describe(self) -> str:
        """Return a one-line, log-friendly summary of every physics
        free parameter -- same spirit as `ResolutionConfig.describe`."""
        return (
            f"beta_DF={self.beta_DF:.3g}, A_tidal={self.A_tidal:.3g}, "
            f"alpha_mode={self.alpha_mode}, alpha_fixed={self.alpha_fixed:.3g}, "
            f"min_tidal_radius_kpc_h={self.min_tidal_radius_kpc_h:.3g}, "
            f"tidal_radius_choice={self.tidal_radius_choice}, "
            f"merger_crit={self.merger_crit:.3g}, "
            f"coulomb_log_floor={self.coulomb_log_floor}, "
            f"release_on_host_termination={self.release_on_host_termination}"
        )


def get_logger(name: str) -> logging.Logger:
    """
    Return a module-level logger configured the same way everywhere in
    Arborist, so log lines from tree generation, orbit integration, and
    tidal stripping are all formatted consistently and can be filtered
    by module name.

    Syntax
    ------
        log = get_logger(__name__)
        log.info("...")
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
