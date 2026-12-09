"""
arborist.constraints
====================

Constrained merger trees: grow a tree that is guaranteed to contain a
chosen event. One kind of constraint is implemented,
`MergerConstraint`: a satellite of mass m_sat falls into the host's main
branch at redshift z_m (an LMC-like accretion)::

    tree = grow_tree(cosmology, 1e12, resolution=res, seed=1,
                     constraint=MergerConstraint(satellite_mass=1.5e11, redshift=0.1))
    tree.constrained_subhalo        # the forced satellite

How the event is imposed
------------------------
The idea follows Nadler et al. (2023), who pin an extended Press-Schechter
(EPS) branch at a chosen mass and redshift. Arborist conditions its own
Parkinson et al. (2008) process instead of replacing its rates, so the
constrained branch reduces to an ordinary branch far from the pin and no
recalibration is needed. In three steps:

1. **Host mass at the merger.** The main branch's mass M_pin just after
   the merger (satellite included) is drawn from
   p(M_pin | event) ~ p(M_pin) R(m_sat | M_pin, z_m),
   where p(M_pin) is the distribution of the main-branch mass at z_m in
   unconstrained Parkinson+08 trees (sampled once per constraint and
   cached) and R is the Parkinson+08 rate, per unit satellite mass, of
   splitting off a progenitor of mass m_sat from a halo of mass M_pin at
   z_m.

2. **Main branch from z_0 to z_m.** The main branch is grown with the
   Parkinson+08 rates conditioned on reaching M_pin exactly at z_m (a
   Doob h-transform). With S = sigma^2(M) and W = delta_c / D(z) the
   Parkinson+08 time variable, the probability density that a branch at
   (S, W) has its main progenitor of mass M_pin at W_pin is the EPS
   first-crossing density

       h(S, W) = (W_pin - W) / sqrt(2 pi) (S_pin - S)^(-3/2)
                 exp[-(W_pin - W)^2 / (2 (S_pin - S))],

   and the conditioned rate of a split that leaves the main branch at
   mass M' is the Parkinson+08 rate times h(S(M'), W) / h(S(M), W).
   Splits that would take the main branch below M_pin have zero rate.
   Unresolved accretion is reweighted the same way.

3. **The merger and after.** At z_m the main branch (mass M_pin) splits
   into M_pin - m_sat and the satellite m_sat, and both are grown on
   with the ordinary Parkinson+08 algorithm, as is every other branch.

Two numerical guards keep the branch on its pin: unresolved accretion may
not take the main branch below M_pin within one step (it then stays at
M_pin until z_m), and whatever mass is left above M_pin at the last step is
removed as one more merger (or as accretion, if below the resolution).
`grow_tree` reports how often each acted in `tree.constraint_diagnostics`.

References
----------
- Nadler, E. O., Benson, A., Driskell, T., Du, X., & Gluscevic, V. 2023,
  MNRAS, 521, 3201 (arXiv:2212.08584) -- constrained EPS trees.
- Parkinson, H., Cole, S., & Helly, J. 2008, MNRAS, 383, 557.
- Lacey, C., & Cole, S. 1993, MNRAS, 262, 627 -- the EPS first-crossing
  distribution.
- Doob, J. L. 1957, Bull. Soc. Math. France, 85, 431 -- h-transforms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from arborist.config import get_logger

log = get_logger(__name__)

__all__ = ["MergerConstraint"]


@dataclass
class MergerConstraint:
    """
    A satellite of `satellite_mass` [Msun/h] falls into the host's main
    branch at `redshift`.

    Syntax
    ------
        MergerConstraint(satellite_mass=1.5e11, redshift=0.1)

    Attributes
    ----------
    satellite_mass : float
        Mass of the infalling satellite at infall [Msun/h]. Must be above
        the tree's leaf mass and below half the host's mass at infall.
    redshift : float
        Infall redshift (between the tree's z0 and zmax).
    host_mass : float or None
        Set by `grow_tree`: the main branch's mass at `redshift` just
        after the infall (satellite included) [Msun/h], drawn as
        described in the module docstring.
    n_pilot : int
        Number of unconstrained main branches used to sample the host
        mass at infall (once per constraint and process).
    """

    satellite_mass: float
    redshift: float
    host_mass: Optional[float] = None
    n_pilot: int = 400

    def describe(self) -> str:
        """One-line, log-friendly summary."""
        return (f"satellite of {self.satellite_mass:.3e} Msun/h at z={self.redshift:g}"
                + ("" if self.host_mass is None else f" (host {self.host_mass:.3e} Msun/h)"))


# ---------------------------------------------------------------------
# Step 1: host mass at infall
# ---------------------------------------------------------------------

def _mass_at(M, z, z_pin):
    """Main-branch mass entering the step that crosses z_pin."""
    i = int(np.searchsorted(z, z_pin, side="right")) - 1
    return float(M[max(i, 0)])


def _split_rate(cosmology, params, M, z, m, Mres, Mmin):
    """Parkinson+08 rate density dN/dq dW of splitting off a progenitor
    of mass m = q M from a halo of mass M at redshift z (q <= 1/2)."""
    from arborist.grow import _R_factor, _update_branch_state

    q = m / M
    state = _update_branch_state(cosmology, params, M, z, Mres, Mmin)
    if not (state.qres <= q <= 0.5):
        return 0.0
    # NupperOverdW = A * I with I the integral of q^(eta-1) over [qres, 1/2]
    eps = 1e-3
    if abs(state.eta) > eps:
        I = (0.5**state.eta - state.qres**state.eta) / state.eta
    else:
        I = -np.log(2.0 * state.qres)
    A = state.NupperOverdW / I
    return A * q ** (state.eta - 1.0) * _R_factor(state, params, cosmology, q)


_PILOT_CACHE: dict = {}


def _pilot_host_masses(key, cosmology, params, jures, z_of_W):
    """Main-branch masses at z_pin in `n` unconstrained trees (host
    branch only), from a fixed seed so every process draws the same
    sample; NumPy's global random state is restored afterwards. Cached
    per constraint (`key`)."""
    if key in _PILOT_CACHE:
        return _PILOT_CACHE[key]
    from arborist.grow import _grow_branch_history

    M0, z0, z_pin, Mres, Mmin, zmax, n = key[-7:]
    saved = np.random.get_state()
    np.random.seed(20230309)
    try:
        masses = []
        for _ in range(n):
            M, z, _, _ = _grow_branch_history(cosmology, params, jures, z_of_W, M0, z0,
                                              Mres, Mmin, max(zmax, z_pin + 0.5))
            masses.append(_mass_at(M, z, z_pin))
    finally:
        np.random.set_state(saved)
    _PILOT_CACHE[key] = np.array(masses)
    return _PILOT_CACHE[key]


def draw_host_mass(constraint, cosmology, params, jures, z_of_W, M0, z0, Mres, Mmin, zmax):
    """Draw the main branch's mass at the infall (step 1 of the module
    docstring), from NumPy's global random state."""
    key = (round(cosmology.h, 6), round(cosmology.Om0, 6), round(cosmology.sigma8, 6),
           round(cosmology.ns, 6), params.G0, params.gamma1, params.gamma2, params.gamma3,
           float(M0), float(z0), float(constraint.redshift), float(Mres), float(Mmin),
           float(zmax), int(constraint.n_pilot))
    pilot = _pilot_host_masses(key, cosmology, params, jures, z_of_W)
    m = constraint.satellite_mass
    # rate per unit satellite mass: dN/dm = (dN/dq) / M_pin
    w = np.array([_split_rate(cosmology, params, Mp, constraint.redshift, m, Mres, Mmin) / Mp
                  if Mp > 2.0 * m else 0.0 for Mp in pilot])
    if not np.any(w > 0):
        raise ValueError(
            f"MergerConstraint: none of {len(pilot)} unconstrained main branches is massive "
            f"enough at z={constraint.redshift:g} to accrete a {m:.3e} Msun/h satellite "
            "(host mass must exceed twice the satellite mass); choose a lower redshift or mass")
    return float(pilot[np.random.choice(len(pilot), p=w / w.sum())])


# ---------------------------------------------------------------------
# Step 2: the main branch conditioned on its pin
# ---------------------------------------------------------------------

def _log_h(S, W, S_pin, W_pin):
    """log of the EPS first-crossing density h(S, W), up to a constant."""
    T = S_pin - S
    b = W_pin - W
    with np.errstate(divide="ignore", invalid="ignore"):
        out = -1.5 * np.log(T) - b**2 / (2.0 * T)
    return np.where(T > 0, out, -np.inf)


def _sigma2(cosmology, M):
    from colossus.lss import peaks

    return cosmology.sigma(peaks.lagrangianR(np.asarray(M, float)), z=0.0) ** 2


def grow_pinned_main_branch(cosmology, params, jures, z_of_W, M0, z0, M_pin, z_pin, Mres, Mmin):
    """
    Grow the main branch from (M0, z0) to exactly (M_pin, z_pin) with the
    conditioned Parkinson+08 rates (step 2 of the module docstring).

    Returns
    -------
    M, z : ndarray
        Fine-step main-branch history, ending at (M_pin, z_pin).
    children : list of (mass, redshift)
        Resolved progenitors split off on the way.
    diagnostics : dict
        Number of steps, how often the linear-approach guard acted, and
        the mass removed at the last step.
    """
    from arborist.cosmology import deltac
    from arborist.grow import _R_factor, _smooth_accretion_fraction, _update_branch_state

    W_pin = deltac(cosmology, z_pin)
    S_pin = float(_sigma2(cosmology, M_pin))
    W = deltac(cosmology, z0)
    M_cur, z_cur = float(M0), float(z0)
    M_hist, z_hist, children = [M_cur], [z_cur], []
    diag = {"steps": 0, "guard": 0, "final_merger": 0.0, "final_accretion": 0.0}
    q_grid = np.geomspace(1e-6, 0.5, 160)

    while W_pin - W > 1e-9 * W_pin and M_cur > M_pin * (1.0 + 1e-9):
        b = W_pin - W
        state = _update_branch_state(cosmology, params, M_cur, z_cur, Mres, Mmin)
        S = state.S0
        T = S_pin - S
        logh0 = _log_h(S, W, S_pin, W_pin)

        # h-ratio for every split that leaves the main branch at M (1 - q)
        qs = q_grid[q_grid >= min(state.qres, 0.5) * 0.999]
        rho = np.exp(_log_h(_sigma2(cosmology, M_cur * (1.0 - qs)), W, S_pin, W_pin) - logh0)
        rho = np.where(M_cur * (1.0 - qs) >= M_pin, rho, 0.0)
        rho_max = 1.2 * float(rho.max()) if rho.size else 0.0

        dW = min(state.dW, 0.25 * b, 0.1 * T / max(b, 1e-12))
        if rho_max > 0:
            dW = min(dW, 0.1 / (state.NupperOverdW * rho_max))
        dW = max(dW, 1e-6 * b) if b > 1e-6 else b
        state.dW = dW

        # unresolved accretion, reweighted by h over q in (0, qres)
        q_acc = state.qres * np.linspace(0.02, 1.0, 12) ** 2
        rho_acc = np.exp(_log_h(_sigma2(cosmology, M_cur * (1.0 - q_acc)), W, S_pin, W_pin) - logh0)
        wts = q_acc ** state.eta * np.gradient(q_acc)
        F = _smooth_accretion_fraction(state, params, jures) * float(np.sum(wts * rho_acc) / np.sum(wts))
        F = min(F, 0.5)

        M_new, m_child = M_cur * (1.0 - F), 0.0
        if rho_max > 0 and np.random.random() < state.NupperOverdW * dW * rho_max:
            r2 = np.random.random()
            q = (state.qres**state.eta
                 + r2 * (2.0 ** (-state.eta) - state.qres**state.eta)) ** (1.0 / state.eta)
            rho_q = float(np.interp(np.log(q), np.log(qs), rho)) if qs.size else 0.0
            if M_cur * (1.0 - q) < M_pin:
                rho_q = 0.0
            if np.random.random() < _R_factor(state, params, cosmology, q) * rho_q / rho_max:
                M_new, m_child = M_cur * (1.0 - F - q), M_cur * q

        # never below the pin (accretion can overshoot within one step)
        if M_new < M_pin:
            diag["guard"] += 1
            M_new = M_pin

        W += dW
        z_cur = float(z_of_W(W))
        M_cur = M_new
        if m_child > Mres:
            children.append((m_child, z_cur))
        M_hist.append(M_cur)
        z_hist.append(z_cur)
        diag["steps"] += 1

    # land exactly on the pin
    rest = M_cur - M_pin
    if rest > Mres:
        children.append((rest, z_pin))
        diag["final_merger"] = rest
    elif rest > 0:
        diag["final_accretion"] = rest
    M_hist[-1], z_hist[-1] = M_pin, z_pin
    return np.array(M_hist), np.array(z_hist), children, diag
