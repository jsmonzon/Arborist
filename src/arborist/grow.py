"""
arborist.grow
==============

Grows a `Tree`: draws a stochastic dark-matter merger history using
the extended Press-Schechter algorithm of Parkinson, Cole & Hatton
(2008), with the Benson et al. (2021) recalibration, and initializes
each subhalo's orbit at accretion using the Li et al. (2020) infall
velocity/angle model. This is a from-scratch reimplementation of
SatGen's ``treegen.py`` against Colossus's own cosmology object and the
`Tree`/`Host`/`Subhalo` object model, rather than dense, pre-allocated,
``-99``-padded arrays indexed by an integer branch id.

That indexing scheme is what produced the "row 1" bug this project
grew out of: a branch-id bookkeeping counter (``Nbranch``) was
incremented before being used to label a new branch, permanently
skipping array index 1 in every tree. Here, a branch is a `Subhalo`
object added directly to the `Tree`'s graph via `Tree.add_subhalo`,
which assigns its order/parent itself -- there is no separate integer
id to get out of sync with anything, so that entire bug class isn't
representable.

References
----------
- Parkinson, Cole & Hatton (2008), MNRAS 383, 557 -- the core algorithm.
- Benson, Ludlow & Cole (2021), MNRAS -- the (G0, gamma1, gamma2, gamma3)
  recalibration used here.
- Li, Zhao, Jing, Han & Dong (2020), ApJ 905, 177 -- the infall
  velocity/angle model used for orbit initialization at accretion
  (`_sample_infall_orbit`).
- Zhao, Jing, Mo & Börner (2009), ApJ 707, 354 -- the concentration-
  from-mass-history relation used here (`_concentration_from_history`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import interp1d
from scipy.stats import lognorm

from colossus.halo import mass_so
from colossus.lss import peaks

from arborist.config import ResolutionConfig, get_logger
from arborist.core.host import Host
from arborist.core.subhalo import Status, Subhalo
from arborist.core.tree import Tree
from arborist.cosmology import build_deltac_interpolator, deltac
from arborist.potentials.nfw import NFW

log = get_logger(__name__)

_DELTA_C = 1.686


@dataclass
class ParkinsonParams:
    """
    The Parkinson+08 algorithm's own calibration constants -- distinct
    from Colossus's own cosmology, since these describe the tree
    algorithm's fit to N-body merger trees, not the cosmological model.

    Defaults are the Benson, Ludlow & Cole (2021) recalibration.
    """

    G0: float = 0.943
    gamma1: float = -0.158
    gamma2: float = 0.0488
    gamma3: float = 0.202


@dataclass
class _BranchState:
    """Intermediate quantities for drawing one branch's next progenitor
    masses, recomputed at every timestep (replaces SatGen's mutable
    ``cfg.*`` globals -- kept as an explicit, short-lived local object
    instead)."""

    M0: float
    z0: float
    W0: float
    qres: float
    sigma0: float
    sigmah: float
    S0: float
    Sh: float
    alphah: float
    ures: float
    beta: float
    B: float
    mu: float
    eta: float
    NupperOverdW: float
    dW: float


def _update_branch_state(cosmology, params: ParkinsonParams, M0, z0, Mres, Mmin) -> _BranchState:
    """Port of SatGen's ``cosmo.UpdateGlobalVariables``."""
    eps = 1e-3
    W0 = deltac(cosmology, z0)
    qres = min(Mres / M0, 0.499) if M0 > Mres else min(Mmin / M0, 0.499)
    # Batched into ONE vectorized colossus call instead of 3 separate
    # scalar ones (verified bit-for-bit identical across 5000 random
    # masses spanning 1e5-1e13 Msun/h, 2026-09-23 -- unlike `deltac`'s
    # `growthFactor` below, colossus's `sigma()` has no scalar-vs-array
    # interpolation mismatch, so this is safe). `deltac`/`growthFactor`
    # is deliberately left as a scalar call -- see this module's `deltac`
    # docstring in arborist.cosmology for the documented bug that fix
    # avoids; batching it here would reintroduce exactly that.
    sigmares, sigma0, sigmah = cosmology.sigma(
        np.array([
            peaks.lagrangianR(qres * M0),
            peaks.lagrangianR(M0),
            peaks.lagrangianR(0.5 * M0),
        ]),
        z=0.0,
    )
    S0 = sigma0**2
    Sh = sigmah**2
    Sres = sigmares**2
    alphah = -cosmology.sigma(
        peaks.lagrangianR(0.5 * M0), z=0.0, derivative=True
    ) / 3.0
    ures = sigma0 / np.sqrt(Sres - S0)
    Vres = Sres / (Sres - S0) ** 1.5
    Vh = Sh / (Sh - S0) ** 1.5
    beta = np.log(Vres / Vh) / np.log(2.0 * qres)
    B = 2.0**beta * Vh
    if params.gamma1 >= 0.0:
        mu = alphah
    else:
        mu = -np.log(sigmares / sigmah) / np.log(2.0 * qres)
    eta = beta - 1.0 - params.gamma1 * mu

    A = (
        np.sqrt(2.0 / np.pi) * B * alphah * params.G0
        / 2.0 ** (mu * params.gamma1)
        * (W0 / sigma0) ** params.gamma2
        * (sigmah / sigma0) ** params.gamma1
    )
    if qres >= 0.5 - eps:
        I = eps
    elif abs(eta) > eps:
        I = (0.5**eta - qres**eta) / eta
    else:
        I = -np.log(2.0 * qres)
    NupperOverdW = A * I

    dW1 = 0.1 * np.sqrt(2.0) * np.sqrt(Sh - S0)
    dW2 = 0.1 / NupperOverdW
    dW = min(dW1, dW2)

    return _BranchState(
        M0=M0, z0=z0, W0=W0, qres=qres, sigma0=sigma0, sigmah=sigmah, S0=S0, Sh=Sh,
        alphah=alphah, ures=ures, beta=beta, B=B, mu=mu, eta=eta,
        NupperOverdW=NupperOverdW, dW=dW,
    )


def _R_factor(state: _BranchState, params: ParkinsonParams, cosmology, q):
    """Port of SatGen's ``cosmo.R`` -- Parkinson+08 Eq. (A3)."""
    M1 = q * state.M0
    R1 = peaks.lagrangianR(M1)
    S1 = cosmology.sigma(R1, z=0.0) ** 2
    V = S1 / (S1 - state.S0) ** 1.5
    V = V * (1.0 - state.S0 / S1) ** params.gamma3  # Benson+21 modification
    dlnsigma_dlnM = cosmology.sigma(R1, z=0.0, derivative=True) / 3.0
    fac1 = -dlnsigma_dlnM / state.alphah
    fac2 = V / (state.B * q**state.beta)
    fac3 = ((2.0 * q) ** state.mu * cosmology.sigma(R1, z=0.0) / state.sigmah) ** params.gamma1
    return fac1 * fac2 * fac3


@dataclass
class _JuresTable:
    """Tabulated J(u_res) (Parkinson+08 Eq. A7), built once per
    `ParkinsonParams` and reused across every branch/timestep."""

    interp: object

    @classmethod
    def build(cls, params: ParkinsonParams) -> "_JuresTable":
        def dJdu(u):
            return (1.0 + 1.0 / u**2) ** (params.gamma1 / 2.0)

        def J(ures):
            return quad(dJdu, 0.0, ures, epsabs=1e-7, epsrel=1e-6, limit=50)[0]

        ures_grid = np.logspace(-6.0, 6.0, 1000)
        J_grid = np.array([J(u) for u in ures_grid])
        return cls(interp=interp1d(ures_grid, J_grid, kind="linear"))

    def __call__(self, ures):
        return float(self.interp(ures))


def _smooth_accretion_fraction(state: _BranchState, params: ParkinsonParams, jures: _JuresTable):
    """Port of SatGen's ``cosmo.F`` -- Parkinson+08 Eq. (A6)."""
    return min(
        0.5,
        np.sqrt(2.0 / np.pi) * jures(state.ures) * params.G0 / state.sigma0
        * (state.W0 / state.sigma0) ** params.gamma2 * state.dW,
    )


def _draw_progenitors(state: _BranchState, params: ParkinsonParams, cosmology, jures, Mres):
    """Port of SatGen's ``cosmo.DrawProgenitors``."""
    r1 = np.random.random()
    Nupper = state.NupperOverdW * state.dW
    if r1 > Nupper:
        M1 = state.M0 * (1.0 - _smooth_accretion_fraction(state, params, jures))
        M2 = 0.0
    else:
        r2 = np.random.random()
        q = (
            state.qres**state.eta
            + r2 * (2.0 ** (-state.eta) - state.qres**state.eta)
        ) ** (1.0 / state.eta)
        r3 = np.random.random()
        if r3 < _R_factor(state, params, cosmology, q):
            F = _smooth_accretion_fraction(state, params, jures)
            tmp1 = state.M0 * (1.0 - F - q)
            tmp2 = state.M0 * q
            M1, M2 = max(tmp1, tmp2), min(tmp1, tmp2)
        else:
            M1 = state.M0 * (1.0 - _smooth_accretion_fraction(state, params, jures))
            M2 = 0.0
    Np = int(M1 > Mres) + int(M2 > Mres)
    return M1, M2, Np


def _find_nearest_index(arr, value):
    return int(np.abs(np.asarray(arr) - value).argmin())


def _find_closest_indices(arr, values):
    """For each of `values`, the index into sorted `arr` closest to it."""
    idx = np.searchsorted(arr, values)
    idx = np.clip(idx, 1, len(arr) - 1)
    left = arr[idx - 1]
    right = arr[idx]
    idx = idx - (values - left < right - values)
    return idx


def _downsample(y, x, xgrid):
    """
    Resample fine-timestep values `y(x)` onto the nearest points of a
    coarser `xgrid` (both `x` and `xgrid` sorted ascending). Returns
    (y_on_grid, x_on_grid).
    """
    x = np.asarray(x)
    y = np.asarray(y)
    idx1 = _find_nearest_index(xgrid, x[0])
    idx2 = _find_nearest_index(xgrid, x[-1])
    xsample = xgrid[idx1 : idx2 + 1]
    xsample = xsample[xsample >= x[0]]
    if len(xsample) == 0:
        xsample = xgrid[idx1 + 1 : idx1 + 2]
    idx = _find_closest_indices(x, xsample)
    return y[idx], xsample


def _concentration_from_history(mass_history, time_history, version="zhao"):
    """
    NFW concentration from a branch's own mass-accretion history,
    following Zhao et al. (2009), https://arxiv.org/abs/0811.0828.
    `mass_history`/`time_history` must be in decreasing-time order
    (index 0 = the current/instantaneous mass and time).
    """
    coeff1, coeff2 = (3.40, 6.5) if version == "vdb" else (3.75, 8.4)
    idx = _find_nearest_index(mass_history, 0.04 * mass_history[0])
    return 4.0 * (1.0 + (time_history[0] / (coeff1 * time_history[idx])) ** coeff2) ** 0.125


def _sample_infall_orbit(host_potential: NFW, subhalo_mass, z, cosmology, sample_unbound=False):
    """
    Sample a subhalo's infall velocity and angle following the
    Li et al. (2020) universal infall-kinematics model, then convert
    to phase-space coordinates at the host's virial radius. Returns a
    6-vector [R, phi, z, VR, Vphi, Vz] in [kpc/h, rad, kpc/h, kpc/Gyr,
    kpc/Gyr, kpc/Gyr] -- positions are h-scaled, velocities are physical
    (the usual N-body convention: peculiar velocities aren't h-scaled).
    """
    Mhost = host_potential.mass
    zeta = subhalo_mass / Mhost
    sigma_Mhost = cosmology.sigma(peaks.lagrangianR(Mhost), z=z)
    nu = peaks.collapseOverdensity() / sigma_Mhost
    A = 0.30 * nu - 3.33 * zeta**0.43 + 0.56 * nu * zeta**0.43
    B = -1.44 + 9.60 * zeta**0.43

    r0 = host_potential.halo_radius
    if not sample_unbound:
        v_by_vvir_max = np.sqrt(2.0 * np.abs(host_potential.potential(r0))) / host_potential.circular_velocity(r0)
        while True:
            v_by_vvir = lognorm.rvs(s=0.22, scale=1.2)
            if v_by_vvir < v_by_vvir_max:
                break
    else:
        v_by_vvir = lognorm.rvs(s=0.20, scale=1.20)

    eta = 0.89 * np.exp(-np.log(v_by_vvir / 1.04) ** 2.0 / (2.0 * 0.20**2.0)) + A * (v_by_vvir + 1) + B
    if eta <= 0:
        one_minus_cos2t = np.random.uniform()
    else:
        cum = np.random.uniform(0.0, 0.9999)
        one_minus_cos2t = (-1.0 / eta) * np.log(1.0 - cum * (1.0 - np.exp(-eta)))
    theta = np.arccos(np.sqrt(1.0 - one_minus_cos2t))
    gamma = np.pi if np.isnan(theta) else np.pi - theta

    V0 = v_by_vvir * host_potential.circular_velocity(r0)
    theta_pos = np.arccos(2.0 * np.random.random() - 1.0)  # isotropic position angle
    zeta_v = 2.0 * np.pi * np.random.random()  # azimuthal angle of velocity vector
    sin_t, cos_t = np.sin(theta_pos), np.cos(theta_pos)
    sin_g, cos_g = np.sin(gamma), np.cos(gamma)
    sin_z, cos_z = np.sin(zeta_v), np.cos(zeta_v)
    return np.array([
        r0 * sin_t,
        np.random.random() * 2.0 * np.pi,
        r0 * cos_t,
        V0 * (sin_g * cos_z * cos_t + cos_g * sin_t),
        V0 * sin_g * sin_z,
        V0 * (cos_g * cos_t - sin_g * cos_z * sin_t),
    ])


def _build_time_grid(cosmology, z0=0.0, zmax=20.0, max_dt=0.06, dt_fraction=0.1):
    """
    Build the shared output redshift/time grid every branch in a tree
    is downsampled onto: starting at `z0`, step forward in lookback
    time by min(`max_dt`, `dt_fraction` * local dynamical time) until
    `zmax` is reached.
    """
    zsample = [z0]
    z = z0
    age0 = cosmology.age(0.0)
    while z <= zmax:
        tlkbk = cosmology.lookbackTime(z)
        t_dyn = np.sqrt(2.0 / mass_so.deltaVir(z)) / (cosmology.Hz(z) / 977.8)
        dt = min(max_dt, dt_fraction * t_dyn)
        z = cosmology.age(age0 - (tlkbk + dt), inverse=True)
        zsample.append(z)
    zsample = np.array(zsample)
    tsample = cosmology.age(zsample)
    return zsample, tsample


def _grow_branch_history(cosmology, params, jures, z_of_W, M0, z0, Mres, Mmin, zmax):
    """
    Grow one branch's fine-timestep mass-accretion history from
    (M0, z0) down to Mmin, drawing secondary progenitors along the way
    with `_draw_progenitors`. Returns (M_fine, z_fine, zleaf, children)
    where `children` is a list of (mass, redshift) pairs for any
    secondary progenitors massive enough to become their own branches.
    """
    M = [M0]
    z = [z0]
    cur_M0, cur_z0 = M0, z0
    zleaf = z0
    children = []
    while cur_M0 > Mmin:
        if cur_M0 > Mres:
            zleaf = cur_z0
        state = _update_branch_state(cosmology, params, cur_M0, cur_z0, Mres, Mmin)
        M1, M2, Np = _draw_progenitors(state, params, cosmology, jures, Mres)
        cur_M0 = M1
        cur_z0 = float(z_of_W(state.W0 + state.dW))
        if cur_z0 > zmax:
            break
        if Np > 1 and cur_M0 > Mres:
            children.append((M2, cur_z0))
        M.append(cur_M0)
        z.append(cur_z0)
    return np.array(M), np.array(z), zleaf, children


def _finalize_branch(M_fine, z_fine, zleaf, z_grid, t_grid, cosmology):
    """
    Downsample a branch's fine-timestep history onto the shared output
    grid and compute its concentration at each of those output times
    (via `_concentration_from_history`, up to the branch's leaf point).
    Returns (M_sample, z_sample, concentration_sample, grid_indices).

    `concentration_sample` can legitimately be ONE SHORTER than
    `M_sample`/`z_sample` -- no concentration is computed at a branch's
    very last (highest-z / formation) grid point, since there's nothing
    earlier to look back on there. Callers already handle that (frozen
    at the last available value for any later query -- see `grow_tree`).

    It must NEVER come back completely EMPTY, though, when `M_fine` is
    non-empty: a branch that accretes close enough to `zmax` can have
    its `_grow_branch_history` loop exit after exactly one fine-timestep
    sample (`len(M_fine) == 1`), and that one sample's exact redshift
    can land a hair on the wrong side of its nearest `z_grid` point
    (`mask = z_fine >= z_grid[i]` failing on iteration 0) -- which used
    to leave `concentration_sample` empty, `accretion_concentration`
    NaN (see `grow_tree`'s `else: float(...) if len(c_sample) > 0 else
    float("nan")` fallback), and every later DASH-table lookup on that
    subhalo's `Green` potential silently NaN from birth (root cause of
    the 2026-09-24 zmax-edge-case failures -- both the `concentration_
    history` IndexError and the `Green.update_rmax` non-convergence
    traced back to this). Guard against it directly here: if the masked
    loop produces nothing, fall back to `_concentration_from_history`
    on the branch's own FULL (unmasked) history -- well-defined even
    for a single point (Zhao+09 evaluated with no measurable growth
    converges to ~4.0, the expected concentration of a halo at the
    instant it forms, before any subsequent accretion has lowered it --
    not an arbitrary patch, just not skipping the one data point that
    was actually available).
    """
    M_sample, z_sample = _downsample(M_fine, z_fine, z_grid)
    grid_indices = _find_closest_indices(z_grid, z_sample)
    izleaf = _find_nearest_index(z_grid, zleaf)

    t_fine = cosmology.age(z_fine)
    concentrations = []
    for i in grid_indices:
        if i > izleaf + 1:
            break
        mask = z_fine >= z_grid[i]
        if not np.any(mask):
            break
        concentrations.append(_concentration_from_history(M_fine[mask], t_fine[mask]))
    if not concentrations and len(M_fine) > 0:
        concentrations.append(_concentration_from_history(M_fine, t_fine))
    concentration_sample = np.array(concentrations)
    return M_sample, z_sample, concentration_sample, grid_indices


def grow_tree(
    cosmology,
    target_mass: float,
    resolution: ResolutionConfig,
    seed: Optional[int] = None,
    z0: float = 0.0,
    zmax: float = 20.0,
    params: Optional[ParkinsonParams] = None,
) -> Tree:
    """
    Grow a new `Tree`: a stochastic merger history for a host of
    `target_mass` [Msun/h] at redshift `z0`, using the Parkinson+08
    algorithm, down to `resolution.leaf_mass_resolution`.

    Syntax
    ------
        cosmology = build_cosmology()
        resolution = ResolutionConfig(
            leaf_mass_resolution=1e8, disruption_mass_resolution=1e6,
        )
        tree = grow_tree(cosmology, target_mass=1e12, resolution=resolution, seed=1234)

    Parameters
    ----------
    cosmology : colossus.cosmology.cosmology.Cosmology
        The (Colossus) cosmology to grow the tree in -- see
        `arborist.cosmology.build_cosmology`.
    target_mass : float
        The host's mass [Msun/h] at redshift `z0`.
    resolution : ResolutionConfig
        Truncation parameters; see `arborist.config.ResolutionConfig`.
        Required -- `leaf_mass_resolution` and `disruption_mass_resolution`
        are absolute masses in Msun/h with no sane package-wide default.
    seed : int, optional
        Random seed. Stored on the returned `Tree` so `Tree.regrow()`
        can reproduce the same tree later.
    z0 : float
        The redshift the host's `target_mass` is defined at (default 0).
    zmax : float
        Stop growing branches once they'd be older than this redshift.
    params : ParkinsonParams, optional
        The Parkinson+08 algorithm's own calibration constants.
        Defaults to the Benson+21 recalibration.

    Returns
    -------
    Tree
        A tree with a fully-grown `Host` and every `Subhalo` branch
        massive enough to clear `resolution.leaf_mass_resolution`, each
        already carrying its own pre-infall mass-accretion history
        (`Subhalo.mass_history`) and an orbit initialized at accretion
        (`Subhalo.phase_space_coords`). No orbit *integration* or tidal
        stripping has happened yet -- see `Tree.evolve()`.
    """
    params = params or ParkinsonParams()
    if seed is not None:
        np.random.seed(seed)

    Mres = resolution.leaf_mass_resolution
    Mmin = 0.04 * Mres
    log.info(
        "growing tree: target_mass=%.3e Msun/h, z0=%.2f, %s",
        target_mass, z0, resolution.describe(),
    )

    z_grid, t_grid = _build_time_grid(cosmology, z0=z0, zmax=zmax)
    jures = _JuresTable.build(params)
    # Always tabulated out to z=200 regardless of this tree's zmax --
    # the Parkinson+08 dW step can overshoot z=zmax by enough that a
    # table built only to zmax runs out of interpolation range right
    # at the boundary.
    z_of_W = build_deltac_interpolator(cosmology)

    host = Host(
        redshift=z_grid,
        cosmic_time=t_grid,
        mass=np.full(z_grid.shape, np.nan),
        concentration=np.full(z_grid.shape, np.nan),
        cosmology=cosmology,
    )
    tree = Tree(host, resolution=resolution, seed=seed)
    tree.cosmology = cosmology
    tree.target_mass = target_mass
    tree.z0 = z0
    tree.zmax = zmax
    # Recorded so arborist.io.hdf5 can self-document, on every saved
    # tree, the Parkinson+08 calibration this tree was actually grown
    # with -- see the 2026-09-14 "free parameters" discussion.
    tree.parkinson_params = params

    # level-by-level branch queue: each entry is (mass, redshift, parent_node)
    # where parent_node is the Host or a Subhalo already registered in the
    # tree's graph. The main (host) branch is level 0; direct accretions
    # are level 1, etc. -- Tree.add_subhalo assigns `order` automatically.
    current_level = [(target_mass, z0, None)]

    while current_level:
        next_level = []
        for M0, z_branch, parent_node in current_level:
            if parent_node is None:
                # the host's own mass-accretion history
                M_fine, z_fine, zleaf, children = _grow_branch_history(
                    cosmology, params, jures, z_of_W, M0, z_branch, Mres, Mmin, zmax
                )
                M_sample, z_sample, c_sample, idx = _finalize_branch(
                    M_fine, z_fine, zleaf, z_grid, t_grid, cosmology
                )
                host.mass[idx] = M_sample
                host.concentration[idx[: len(c_sample)]] = c_sample
                branch_node = host
            else:
                sub = Subhalo()
                tree.add_subhalo(sub, parent=parent_node)
                if len(tree) > resolution.max_branches:
                    raise RuntimeError(
                        f"tree exceeded resolution.max_branches={resolution.max_branches}; "
                        "raise it or raise resolution.leaf_mass_resolution."
                    )
                M_fine, z_fine, zleaf, children = _grow_branch_history(
                    cosmology, params, jures, z_of_W, M0, z_branch, Mres, Mmin, zmax
                )
                M_sample, z_sample, c_sample, _idx = _finalize_branch(
                    M_fine, z_fine, zleaf, z_grid, t_grid, cosmology
                )
                sub.mass_history = M_sample
                sub.redshift_history = z_sample
                sub.concentration_history = c_sample
                sub.accretion_mass = float(M_sample[0])
                sub.accretion_redshift = float(z_sample[0])
                if len(c_sample) == 0:
                    # `_finalize_branch` guarantees this can't happen any
                    # more (2026-09-24 fix) -- kept as a loud, immediate
                    # failure instead of a silent NaN, so if some other
                    # degenerate branch shape ever slips past that
                    # guarantee, it's caught HERE (seconds into grow_tree,
                    # with the offending subhalo's own state in hand)
                    # instead of resurfacing 100+ seconds later as an
                    # unrelated-looking `Green.update_rmax` non-convergence
                    # deep inside `Tree.evolve()`.
                    raise RuntimeError(
                        f"grow_tree: branch has no concentration samples at all "
                        f"(accretion_mass={M_sample[0]:.4e}, accretion_redshift="
                        f"{z_sample[0]:.4f}, len(M_fine)={len(M_fine)}) -- this "
                        "should be impossible after the 2026-09-24 _finalize_branch "
                        "fix; please report this tree's grow_seed."
                    )
                sub.accretion_concentration = float(c_sample[0])
                if not np.isfinite(sub.accretion_concentration):
                    raise RuntimeError(
                        f"grow_tree: non-finite accretion_concentration "
                        f"({sub.accretion_concentration!r}) at accretion_redshift="
                        f"{sub.accretion_redshift:.4f} -- would silently poison this "
                        "subhalo's Green potential (ch=nan) and fail much later, "
                        "inside Tree.evolve()'s root-finder, instead of here."
                    )

                # host potential at this subhalo's accretion time, from
                # its parent's own (already-fully-grown, since the tree
                # is grown level-by-level) mass/concentration history
                if isinstance(parent_node, Host):
                    p_idx = _find_nearest_index(parent_node.redshift, sub.accretion_redshift)
                    Mp = parent_node.mass[p_idx]
                    cp = parent_node.concentration[p_idx]
                else:
                    # `parent_node.concentration_history` can be SHORTER
                    # than `parent_node.redshift_history`/`mass_history`
                    # -- `_finalize_branch` stops computing concentration
                    # once the parent branch reaches its own leaf point
                    # (see its docstring), but `mass_history`/
                    # `redshift_history` keep going. A child can accrete
                    # onto this parent at a redshift past that leaf point
                    # (the parent, once leafed, just persists to z0 while
                    # children keep accreting onto it) -- searching
                    # `redshift_history` for the nearest index and then
                    # indexing `concentration_history` with it can
                    # therefore go out of bounds (seed-dependent; this is
                    # what caused 7/45 symphony_mw hosts to crash with
                    # IndexError -- fixed 2026-09-24). Restrict the
                    # search to the redshifts that actually HAVE a
                    # concentration value, so `p_idx` indexes both arrays
                    # consistently -- physically: the parent's
                    # concentration is taken to be frozen at its own
                    # leaf-point value for any later accretion time.
                    n_c = len(parent_node.concentration_history)
                    p_idx = _find_nearest_index(
                        parent_node.redshift_history[:n_c], sub.accretion_redshift
                    )
                    Mp = parent_node.mass_history[p_idx]
                    cp = parent_node.concentration_history[p_idx]
                delta = mass_so.deltaVir(sub.accretion_redshift)
                host_potential_at_accretion = NFW(
                    mass=Mp, concentration=cp, delta=delta, z=sub.accretion_redshift,
                    cosmology=cosmology,
                )
                sub.phase_space_coords = _sample_infall_orbit(
                    host_potential_at_accretion, sub.accretion_mass,
                    sub.accretion_redshift, cosmology,
                )
                sub.status = Status.SURVIVING
                branch_node = sub

            for child_mass, child_z in children:
                next_level.append((child_mass, child_z, branch_node))
        current_level = next_level

    log.info("grew tree with %d subhalos", len(tree))
    return tree
