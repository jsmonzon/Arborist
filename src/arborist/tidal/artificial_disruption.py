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

`arborist.evolve.evolve_tree` draws each subhalo's disruption mass
(`draw_disruption_mass`) when it is accreted and sets the flag the
first step its bound mass falls below it. This is the only place the
flag is set. The flag never changes the evolution: a flagged subhalo
keeps evolving, and an analysis that wants N-body-like populations masks
flagged subhalos out afterwards (e.g. ``canopy["artificially_disrupted"]``).

Reference
---------
Green, S. B., van den Bosch, F. C., & Jiang, F. (2021), "The tidal
evolution of dark matter substructure -- II. The impact of artificial
disruption on subhalo mass functions and radial profiles", MNRAS 503,
4075. arXiv:2103.01227. Section 2.4, Eqs. 12-13: a per-subhalo
stochastic disruption bound-mass, calibrated against where subhalos
were spuriously disrupted in the Bolshoi simulation, as a log-normal
function of the subhalo's own concentration and mass AT ACCRETION.

The flag never mutates `status`/`termination_reason`.

Ported from this project's SatGen-lineage codebase's
`jsm_ancillary.artificial_disruption()`, and checked against the
published paper (Eq. 13's functional form and its
maximum-likelihood constants (A,B,C,D,E,F) = (3.08, -3.26, -8.89, 0.38,
-0.51, 0.40) both match exactly).

Calibration floor: the model is not applied below it
------------------------------------------------------
The fit is against Bolshoi subhalos and doesn't probe much below
log10(m_acc [Msun/h]) ~ 10; below that, Eq. 13's raw formula is also
symmetric about log10(m)=8.89 and rises again -- an extrapolation
artifact, not a calibrated prediction.

So the model is not applied below the floor: a subhalo with `log10(accretion_mass) < LOG_M_CALIBRATION_FLOOR`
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

In practice, this means cluster-mass hosts
get real, meaningful flags -- essentially all their subhalos clear the
floor -- while a typical Milky-Way-mass host's subhalo population
mostly doesn't, since most MW subhalos accrete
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
# floor" section. `evolve_tree` skips (does not draw for) a subhalo
# below this. Public so standalone callers can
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
    `evolve_tree` skipping the draw entirely below the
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
    subhalo -- see `evolve_tree`); also accepts numpy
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
