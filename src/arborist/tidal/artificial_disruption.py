"""
arborist.tidal.artificial_disruption
=====================================

Flags subhalos that would have been ARTIFICIALLY (numerically)
disrupted in an N-body simulation, IN ADDITION TO -- not instead of --
Arborist's own `Subhalo.status`/`disrupt_if_below` disruption (a fixed
absolute bound-mass floor per tree; see `Subhalo.disrupt_if_below` and
`arborist.config.ResolutionConfig`). The two are conceptually
different: `disrupt_if_below` is a statement about when Arborist stops
trusting its own tidal-track extrapolation, while this module tries to
predict where an N-body simulation of the SAME subhalo would have
spuriously lost it to finite force/mass resolution -- useful for
comparing an Arborist prediction against simulated populations (e.g.
for a lensing forecast) on equal footing.

`apply_artificial_disruption` runs AUTOMATICALLY as the last step of
every `Tree.evolve()` call (2026-09-18) -- there is no longer a
separate post-processing call a project script needs to remember to
make. Calling it directly (e.g. to re-flag an already-evolved tree
with a different seed) is still supported for standalone/advanced use.

Reference
---------
Green, S. B., van den Bosch, F. C., & Jiang, F. (2021), "The tidal
evolution of dark matter substructure -- II. The impact of artificial
disruption on subhalo mass functions and radial profiles", MNRAS 503,
4075. arXiv:2103.01227. Section 2.4, Eqs. 12-13: a per-subhalo
stochastic disruption bound-mass, calibrated against where subhalos
were spuriously disrupted in the Bolshoi simulation, as a log-normal
function of the subhalo's own concentration and mass AT ACCRETION.

This is a pure post-processing pass over an already-`Tree.evolve()`d
tree's `Subhalo.bound_mass_history` -- it does NOT require re-growing
or re-evolving anything, and never mutates `status`/`termination_reason`.

Ported from this project's SatGen-lineage codebase's
`jsm_ancillary.artificial_disruption()`. Verified against the
published paper on 2026-09-14 (Eq. 13's functional form and its
maximum-likelihood constants (A,B,C,D,E,F) = (3.08, -3.26, -8.89, 0.38,
-0.51, 0.40) both match exactly).

Calibration floor (2026-09-18 design decision -- SKIP, don't apply)
--------------------------------------------------------------------
The fit is against Bolshoi subhalos and doesn't probe much below
log10(m_acc [Msun/h]) ~ 10; below that, Eq. 13's raw formula is also
symmetric about log10(m)=8.89 and rises again -- an extrapolation
artifact, not a calibrated prediction.

An earlier version of this module (2026-09-14) drew a disruption mass
and set the flag anyway for a subhalo below this floor, just logging
an aggregate warning that the draw was an extrapolation -- the SatGen
port this was ported from instead hard-clips both mu and sigma at
their value AT the boundary (`sigma[mask] = 0.21760472...`, with a
matching `mu[mask] = ...` line present but commented out, so SatGen's
own actual behavior ends up inconsistent -- sigma clipped, mu not).

Sebastian, 2026-09-18, revising that 2026-09-14 choice now that this
pass runs automatically inside every `Tree.evolve()` call rather than
being an opt-in step a project script chooses to invoke: "if a
subhalo falls below the 1e10 floor we should not apply the model.
simple as that." `apply_artificial_disruption` below now does exactly
that: a subhalo with `log10(accretion_mass) < LOG_M_CALIBRATION_FLOOR`
is skipped entirely -- no draw is made, and it's left in exactly the
same state as a subhalo `evolve()` never reached
(`artificially_disrupted = False`, `artificial_disruption_mass =
None`, `artificial_disruption_redshift = None`). These two "not
evaluated" cases are deliberately indistinguishable from the saved
flags alone -- see `Subhalo`'s class docstring. An aggregate
`log.info` still reports how many subhalos were skipped this way per
call, so it's visible without being persisted per-subhalo.
`LOG_M_CALIBRATION_FLOOR` is public so standalone callers can make the
same check themselves.

In practice, this means cluster-mass hosts (`projects/cluster_lensing`)
get real, meaningful flags -- essentially all their subhalos clear the
floor -- while a typical Milky-Way-mass host's subhalo population
(`projects/symphony_mw`) mostly doesn't, since most MW subhalos accrete
below 1e10 Msun/h. That's an emergent consequence of where the
calibration floor happens to sit relative to each regime's typical
subhalo masses, not a per-project special case in the code -- the rare
high-mass MW subhalo (an LMC-mass accretion, say) still gets evaluated
like any other.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from arborist.config import get_logger

log = get_logger(__name__)

# Green, van den Bosch & Jiang (2021), Eq. 13 maximum-likelihood best-fit
# constants -- verified against the published values 2026-09-14.
_A, _B, _C = 3.08, -3.26, -8.89
_D, _E, _F = 0.38, -0.51, 0.40

# Below this log10(m_acc [Msun/h]), Eq. 13's fit is an extrapolation,
# not a calibrated prediction -- see module docstring's "Calibration
# floor" section. `apply_artificial_disruption` SKIPS (does not draw
# or apply) a subhalo below this. Public so standalone callers can
# make the same check.
LOG_M_CALIBRATION_FLOOR = 10.0


def _nfw_shape(x):
    """The NFW enclosed-mass shape function f(x) = ln(1+x) - x/(1+x),
    used (Eq. 12) to convert a dimensionless disruption-radius draw
    into an enclosed-mass fraction of the subhalo's own accretion-time
    NFW profile."""
    return np.log(1.0 + x) - x / (1.0 + x)


def _mu_sigma(log_m_acc):
    """mu(log10(m_acc)), sigma(log10(m_acc)) per Eq. 13 -- the raw
    formula, NO clipping in either direction (see module docstring's
    "Calibration floor" section: the boundary is handled by
    `apply_artificial_disruption` skipping the draw entirely below the
    floor, not by substituting a clipped value here)."""
    mu = _A + _B * (1.0 + (log_m_acc + _C) ** (-2)) ** (-0.5)
    sigma = _D + _E * mu + _F * mu**2
    return mu, sigma


def draw_disruption_mass(m_acc, c_acc, rng: np.random.Generator):
    """
    Draw a stochastic artificial-disruption bound mass [Msun/h] for a
    subhalo of accretion mass `m_acc` [Msun/h] and concentration at
    accretion `c_acc`, per Green, van den Bosch & Jiang (2021)
    Eqs. 12-13. Scalar in, scalar out (this module calls it once per
    subhalo -- see `apply_artificial_disruption`); also accepts numpy
    arrays for standalone use.

    `rng` is a `numpy.random.Generator` -- pass one seeded explicitly
    for reproducibility.
    """
    m_acc = np.asarray(m_acc, dtype=float)
    c_acc = np.asarray(c_acc, dtype=float)
    mu, sigma = _mu_sigma(np.log10(m_acc))
    f_dis_draw = rng.lognormal(mean=mu, sigma=sigma)
    scale = _nfw_shape(f_dis_draw) / _nfw_shape(c_acc)
    return m_acc * scale


def apply_artificial_disruption(tree, seed: Optional[int] = None) -> int:
    """
    Post-process an EVOLVED `tree` (`Tree.evolve()` must already have
    been called -- and, as of 2026-09-18, already calls this
    automatically as its own last step; this function stays available
    separately for standalone/advanced use, e.g. re-flagging an
    already-evolved tree with a different seed). Flags every subhalo
    whose `bound_mass_history` ever fell below its own drawn
    artificial-disruption mass. Sets, on each `Subhalo`:

        artificial_disruption_mass      : float or None -- the drawn
                                           threshold [Msun/h]. `None`
                                           if this subhalo has no
                                           bound_mass_history to check
                                           (never reached its own
                                           accretion step, or evolve()
                                           was never run), OR if its
                                           accretion_mass falls below
                                           LOG_M_CALIBRATION_FLOOR --
                                           the model isn't calibrated
                                           there, so it's SKIPPED
                                           entirely rather than applied
                                           as an uncalibrated
                                           extrapolation (see module
                                           docstring's "Calibration
                                           floor" section; these two
                                           `None` cases are
                                           indistinguishable from this
                                           attribute alone).
        artificially_disrupted          : bool -- True iff
                                           bound_mass_history crossed
                                           below artificial_disruption_mass
                                           at any recorded step. `False`
                                           in both `None` cases above.
        artificial_disruption_redshift  : float or None -- redshift of
                                           the FIRST such crossing, else
                                           None

    Deliberately does NOT touch `status`/`termination_reason` -- see
    this module's docstring for why the two are kept separate.

    Parameters
    ----------
    tree : Tree
        An already-evolved tree.
    seed : int, optional
        Seeds the per-subhalo disruption-mass draws (one draw each, in
        `Tree.__iter__`'s topological order -- the same order
        `arborist.io.hdf5` assigns save-time indices in) so the same
        seed always reproduces the same flags on the same tree.
        Subhalos skipped for being below the calibration floor don't
        consume a draw, so they don't shift the RNG stream any
        differently than if they weren't in the tree at all. `None`
        draws from fresh entropy (not reproducible).

    Returns
    -------
    int
        Number of subhalos flagged `artificially_disrupted = True`.
    """
    rng = np.random.default_rng(seed)
    n_flagged = 0
    n_drawn = 0
    n_skipped_uncalibrated = 0

    for sub in tree.subhalos:
        if sub.bound_mass_history is None or len(sub.bound_mass_history) == 0:
            sub.artificial_disruption_mass = None
            sub.artificially_disrupted = False
            sub.artificial_disruption_redshift = None
            continue

        if np.log10(sub.accretion_mass) < LOG_M_CALIBRATION_FLOOR:
            # Below the model's calibration floor -- SKIP (no draw),
            # same state as "never evaluated". See module docstring's
            # "Calibration floor" section (2026-09-18 decision).
            n_skipped_uncalibrated += 1
            sub.artificial_disruption_mass = None
            sub.artificially_disrupted = False
            sub.artificial_disruption_redshift = None
            continue

        n_drawn += 1
        m_dis = float(draw_disruption_mass(
            sub.accretion_mass, sub.accretion_concentration, rng,
        ))
        sub.artificial_disruption_mass = m_dis

        below = np.asarray(sub.bound_mass_history) < m_dis
        if np.any(below):
            idx = int(np.argmax(below))  # first True (bound_mass_history is
                                          # monotonically non-increasing, but
                                          # argmax-of-first-True doesn't
                                          # depend on that)
            sub.artificially_disrupted = True
            sub.artificial_disruption_redshift = float(sub.bound_redshift_history[idx])
            n_flagged += 1
        else:
            sub.artificially_disrupted = False
            sub.artificial_disruption_redshift = None

    if n_skipped_uncalibrated:
        log.info(
            "artificial_disruption: skipped %d/%d evolved subhalo(s) with "
            "log10(accretion mass [Msun/h]) below %.1f -- Green, van den "
            "Bosch & Jiang (2021)'s Eq. 13 fit is not calibrated below this "
            "mass (fit against Bolshoi subhalos), so the model is simply not "
            "applied to them rather than extrapolated (see this module's "
            "docstring).",
            n_skipped_uncalibrated, n_drawn + n_skipped_uncalibrated, LOG_M_CALIBRATION_FLOOR,
        )

    log.info(
        "artificial disruption: flagged %d/%d subhalos (%d drawn, %d below "
        "calibration floor, seed=%s)",
        n_flagged, len(tree.subhalos), n_drawn, n_skipped_uncalibrated, seed,
    )
    return n_flagged
