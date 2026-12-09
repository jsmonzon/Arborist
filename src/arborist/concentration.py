"""
arborist.concentration
======================

The NFW concentration of every halo in a tree, from one of three models.
`grow_tree` calls `assign_concentrations` after the merger history is
grown; choose the model with ``grow_tree(..., concentration=...)``.

``"zhao09"`` (default)
    Zhao et al. (2009): c from the time at which the halo's own main
    branch had 4% of its current mass.
``"correa15"``
    Correa et al. (2015c): c from the halo's mass and redshift only,
    through the analytic mean mass-accretion history of Correa et al.
    (2015a). Every halo of a given mass at a given redshift gets the
    same c, so this model carries no assembly bias.
``"ludlow16"``
    Ludlow et al. (2016): the mean density inside r_{-2} is C times the
    critical density at the redshift z_{-2} at which the halo's
    collapsed mass history (all progenitors above f M) first reached
    M(<r_{-2}). The collapsed mass history is read off the tree itself.

Every model returns c_vir = R_vir / r_{-2} for the Bryan & Norman virial
masses the tree uses, at every grid point where the tree has a mass for
that halo, so the host potentials and subhalo profiles are unchanged in
form and only the concentration differs.

Correa+15 in detail
-------------------
For a halo of mass M at z_i (Correa et al. 2015c, eqs. 2-8, 15-18)::

    M(z) = M (1 + z - z_i)^a exp[b (z - z_i)]                (mean MAH)
    a = [1.686 sqrt(2/pi) (dD/dz) / D^2 + 1] f(M),   b = -f(M)
    f = [sigma^2(M/q) - sigma^2(M)]^(-1/2),   q = 4.137 z_f^-0.9476
    z_f = -0.0064 (log10 M)^2 + 0.0237 log10 M + 1.8837   (M in Msun)
    200 c^3 Y(1)/Y(c) = A E^2(z_{-2}) / E^2(z_i),   Y(u) = ln(1+u) - u/(1+u)
    Y(1)/Y(c) = (1 + z_{-2} - z_i)^a exp[b (z_{-2} - z_i)]

which is solved for c_200c. Masses and concentrations are converted
between M_vir and M_200c with the NFW profile of the solution itself.
The model has no tree dependence, so it is tabulated once per cosmology
on a (log M, log(1+z)) grid and interpolated (`Correa15Table`). The
normalization A depends on cosmology (Correa et al. 2015c, App. B): 880
for Planck 2013/2015, 887 for WMAP5/7, 950 for WMAP9.

Ludlow+16 in detail
-------------------
For a halo identified at grid point i, its progenitors are the halos
that merged into it, directly or through intermediate halos, before i.
Its collapsed mass history CMH(z) is the summed mass of the progenitors
that are still distinct halos at z and heavier than f M(z_i). With
M_{-2} = M Y(1)/Y(c), z_{-2} solves CMH(z_{-2}) = M_{-2}, and c solves::

    Delta_vir(z_i) c^3 Y(1)/Y(c) = C rho_crit(z_{-2}) / rho_crit(z_i)

by fixed-point iteration (Ludlow et al. 2016, Sec. 4.3 and App. A;
f = 0.02, and C = 400 for Monte Carlo trees built with the Parkinson
et al. 2008 algorithm).

A tree only contains progenitors above its leaf mass resolution, so the
collapsed mass history of a halo lighter than (leaf mass) / f is
incomplete. With ``ludlow16_cmh="auto"`` (default) such halos use the
analytic collapsed mass history of Ludlow et al. (2016, eq. 7) instead::

    CMH(z) / M = erfc{ [delta_c(z) - delta_c(z_i)] / sqrt(2 [sigma^2(f M) - sigma^2(M)]) }

with its own normalization, C = 650. ``"tree"`` and ``"analytic"`` force
one form for every halo.

References
----------
- Zhao, D. H., Jing, Y. P., Mo, H. J., & Borner, G. 2009, ApJ, 707, 354.
- Correa, C. A., Wyithe, J. S. B., Schaye, J., & Duffy, A. R. 2015a,
  MNRAS, 450, 1514 (mass-accretion history).
- Correa, C. A., Wyithe, J. S. B., Schaye, J., & Duffy, A. R. 2015c,
  MNRAS, 452, 1217 (concentration).
- Ludlow, A. D., Bose, S., Angulo, R. E., et al. 2016, MNRAS, 460, 1214.
- Bryan, G. L., & Norman, M. L. 1998, ApJ, 495, 80 (virial overdensity).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.special import erfcinv

from arborist.config import get_logger

log = get_logger(__name__)

__all__ = ["ConcentrationConfig", "MODELS", "zhao09", "correa15_cvir", "Correa15Table",
           "assign_concentrations"]

MODELS = ("zhao09", "correa15", "ludlow16")

_Y1 = np.log(2.0) - 0.5


def _Y(u):
    """NFW mass profile shape, Y(u) = ln(1 + u) - u / (1 + u)."""
    return np.log1p(u) - u / (1.0 + u)


def _sigma0(cosmology, mass_h):
    """Linear rms fluctuation at z=0 on the Lagrangian scale of
    `mass_h` [Msun/h], computed in `cosmology` itself (Colossus's
    `peaks.lagrangianR` would use the global current cosmology)."""
    r_mpc_h = (3.0 * np.asarray(mass_h, float) / (4.0 * np.pi * cosmology.rho_m(0.0))) ** (1.0 / 3.0) / 1e3
    return cosmology.sigma(r_mpc_h, 0.0)


def _use(cosmology):
    """Make `cosmology` Colossus's current cosmology (`mass_so` reads it)."""
    from colossus.cosmology import cosmology as colossus_cosmology

    colossus_cosmology.setCurrent(cosmology)


@dataclass
class ConcentrationConfig:
    """
    Choice of concentration model and its constants.

    Syntax
    ------
        ConcentrationConfig()                       # Zhao+09
        ConcentrationConfig(model="correa15", correa15_A=880.0)
        ConcentrationConfig(model="ludlow16")

    Attributes
    ----------
    model : {"zhao09", "correa15", "ludlow16"}
        See the module docstring.
    correa15_A : float
        Normalization of <rho>(<r_{-2}) = A rho_crit(z_{-2}) in Correa+15.
        880 suits Planck cosmologies; see the module docstring for others.
    ludlow16_f : float
        Ludlow+16 progenitor threshold, in units of the halo's mass.
    ludlow16_C_tree : float
        Ludlow+16 normalization for a collapsed mass history read off a
        Parkinson+08 tree.
    ludlow16_C_analytic : float
        Ludlow+16 normalization for the analytic collapsed mass history.
    ludlow16_cmh : {"auto", "tree", "analytic"}
        Which collapsed mass history Ludlow+16 uses: from the tree where
        it is complete (halo mass >= leaf mass / f) and analytic
        otherwise ("auto"), or one form for every halo.
    """

    model: str = "zhao09"
    correa15_A: float = 880.0
    ludlow16_f: float = 0.02
    ludlow16_C_tree: float = 400.0
    ludlow16_C_analytic: float = 650.0
    ludlow16_cmh: str = "auto"

    def __post_init__(self):
        if self.model not in MODELS:
            raise ValueError(f"concentration model must be one of {MODELS}, not {self.model!r}")
        if self.ludlow16_cmh not in ("auto", "tree", "analytic"):
            raise ValueError(f"ludlow16_cmh must be 'auto', 'tree' or 'analytic', "
                             f"not {self.ludlow16_cmh!r}")

    @classmethod
    def coerce(cls, value) -> "ConcentrationConfig":
        """A `ConcentrationConfig` from None, a model name or a config."""
        if value is None:
            return cls()
        if isinstance(value, str):
            return cls(model=value)
        if isinstance(value, cls):
            return value
        raise TypeError(f"concentration must be a model name or ConcentrationConfig, not {value!r}")

    def describe(self) -> str:
        """One-line, log-friendly summary."""
        if self.model == "correa15":
            return f"correa15 (A={self.correa15_A:g})"
        if self.model == "ludlow16":
            return (f"ludlow16 (f={self.ludlow16_f:g}, C_tree={self.ludlow16_C_tree:g}, "
                    f"C_analytic={self.ludlow16_C_analytic:g}, cmh={self.ludlow16_cmh})")
        return "zhao09"


# ---------------------------------------------------------------------
# Zhao+09
# ---------------------------------------------------------------------

def zhao09(mass_history, time_history):
    """
    Zhao et al. (2009) concentration from a halo's own main-branch history.

    Parameters
    ----------
    mass_history, time_history : ndarray
        Main-branch masses and cosmic times [Gyr], latest first (index 0
        is the time at which c is wanted).

    Returns
    -------
    float
        c = 4 [1 + (t / (3.75 t_0.04))^8.4]^(1/8), with t_0.04 the time
        at which the branch had 4% of its current mass.
    """
    idx = int(np.argmin(np.abs(mass_history - 0.04 * mass_history[0])))
    return 4.0 * (1.0 + (time_history[0] / (3.75 * time_history[idx])) ** 8.4) ** 0.125


# ---------------------------------------------------------------------
# NFW concentration conversion (vectorized bisection)
# ---------------------------------------------------------------------

def _solve_monotonic(fun, lo, hi, increasing, n_iter=60):
    """Vectorized bisection in log space for a monotonic `fun` with a
    root in [lo, hi] (arrays). Returns NaN where there is no sign
    change."""
    lo, hi = np.log(lo), np.log(hi)
    f_lo, f_hi = fun(np.exp(lo)), fun(np.exp(hi))
    ok = np.sign(f_lo) != np.sign(f_hi)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        f_mid = fun(np.exp(mid))
        go_up = (f_mid < 0) if increasing else (f_mid > 0)
        lo = np.where(go_up, mid, lo)
        hi = np.where(go_up, hi, mid)
    return np.where(ok, np.exp(0.5 * (lo + hi)), np.nan)


def convert_concentration(c1, delta1, delta2):
    """
    Concentration of the same NFW halo under another overdensity, both
    with respect to the critical density at one redshift: solves
    delta1 c1^3 Y(x) / (Y(c1) x^3) = delta2 for x (vectorized).
    """
    c1, delta1, delta2 = np.broadcast_arrays(*(np.asarray(v, dtype=float)
                                               for v in (c1, delta1, delta2)))
    fun = lambda x: delta1 * c1**3 * _Y(x) / (_Y(c1) * x**3) - delta2  # noqa: E731
    return _solve_monotonic(fun, 1e-3 * c1, 1e3 * c1, increasing=False)


_C_TAB = np.exp(np.linspace(np.log(0.3), np.log(500.0), 6000))
_LOG_G_TAB = np.log(_C_TAB**3 * _Y1 / _Y(_C_TAB))  # monotonic increasing


def _c_from_density_ratio(ratio):
    """c solving c^3 Y(1)/Y(c) = ratio, by interpolation in log space
    (relative error ~1e-6); NaN outside 0.3 < c < 500."""
    return np.exp(np.interp(np.log(ratio), _LOG_G_TAB, np.log(_C_TAB),
                            left=np.nan, right=np.nan))


# ---------------------------------------------------------------------
# Correa+15
# ---------------------------------------------------------------------

def _correa_mah_indices(m200_h, z, cosmology):
    """a~, b~ of the Correa+15a mean MAH for M_200c [Msun/h] at z."""
    h = cosmology.h
    lgm = np.log10(m200_h / h)  # the z_f fit is in Msun
    zf = -0.0064 * lgm**2 + 0.0237 * lgm + 1.8837
    q = 4.137 * zf ** (-0.9476)
    sig = _sigma0(cosmology, m200_h)
    sig_q = _sigma0(cosmology, m200_h / q)
    f = (sig_q**2 - sig**2) ** -0.5
    D = cosmology.growthFactor(z)
    dD = cosmology.growthFactor(z, derivative=1)
    a = (1.686 * np.sqrt(2.0 / np.pi) * dD / D**2 + 1.0) * f
    return a, -f


def correa15_c200c(m200_h, z, cosmology, A=880.0):
    """
    Correa+15 c_200c for M_200c [Msun/h] at redshift z (vectorized).

    Returns
    -------
    c200c, z_m2 : ndarray
        Concentration and formation redshift z_{-2} (NaN where no root).
    """
    m200_h, z = np.broadcast_arrays(np.asarray(m200_h, float), np.asarray(z, float))
    a, b = _correa_mah_indices(m200_h, z, cosmology)
    Om, OL = cosmology.Om0, 1.0 - cosmology.Om0

    def z_m2(c):
        rho_m2 = 200.0 * c**3 * _Y1 / _Y(c)
        x = ((1.0 + z) ** 3 + OL / Om) * rho_m2 / A - OL / Om
        return np.maximum(np.cbrt(x) - 1.0, z)

    def residual(c):
        dz = z_m2(c) - z
        return _Y1 / _Y(c) - (1.0 + dz) ** a * np.exp(b * dz)

    c = _solve_monotonic(residual, np.full(z.shape, 1.01), np.full(z.shape, 1000.0),
                         increasing=True)
    return c, z_m2(np.where(np.isfinite(c), c, 1.01))


def correa15_cvir(mvir_h, z, cosmology, A=880.0, n_iter=10):
    """
    Correa+15 concentration c_vir for Bryan & Norman virial masses
    [Msun/h] at redshift z, solving self-consistently for M_200c with the
    NFW profile of the solution (vectorized; no table).
    """
    from colossus.halo import mass_so

    _use(cosmology)
    mvir_h, z = np.broadcast_arrays(np.asarray(mvir_h, float), np.asarray(z, float))
    dvir = np.asarray(mass_so.deltaVir(z), float)
    m200 = mvir_h.copy()
    for _ in range(n_iter):
        c200, _ = correa15_c200c(m200, z, cosmology, A)
        cvir = convert_concentration(c200, 200.0, dvir)
        m200 = np.where(np.isfinite(cvir), mvir_h * _Y(c200) / _Y(cvir), m200)
    c200, _ = correa15_c200c(m200, z, cosmology, A)
    return convert_concentration(c200, 200.0, dvir)


class Correa15Table:
    """
    Correa+15 c_vir tabulated on (log10 M_vir, log(1+z)) for one
    cosmology, and interpolated bilinearly.

    Syntax
    ------
        table = Correa15Table.for_cosmology(cosmology, A=880.0)
        c = table(mvir_h, z)

    Masses outside the table (10^5-10^16.5 Msun/h) are clamped to its
    edges; redshifts run from 0 to 30.
    """

    LGM = np.arange(5.0, 16.51, 0.05)
    LOG1PZ = np.linspace(0.0, np.log(31.0), 90)

    def __init__(self, cosmology, A=880.0):
        lgm, l1z = np.meshgrid(self.LGM, self.LOG1PZ, indexing="ij")
        c = correa15_cvir(10.0**lgm, np.expm1(l1z), cosmology, A)
        if not np.all(np.isfinite(c)):  # fill rare unbracketed cells
            good = np.isfinite(c)
            for j in range(c.shape[1]):
                col = c[:, j]
                ok = good[:, j]
                if ok.any():
                    c[:, j] = np.interp(self.LGM, self.LGM[ok], col[ok])
        self.A = A
        self.table = c
        self._interp = RegularGridInterpolator((self.LGM, self.LOG1PZ), c)

    @classmethod
    def for_cosmology(cls, cosmology, A=880.0) -> "Correa15Table":
        """A cached table for this cosmology and A."""
        key = (round(cosmology.h, 6), round(cosmology.Om0, 6), round(cosmology.Ob0, 6),
               round(cosmology.sigma8, 6), round(cosmology.ns, 6), float(A))
        return _correa_table_cached(key, cosmology)

    def __call__(self, mvir_h, z):
        lgm = np.clip(np.log10(np.asarray(mvir_h, float)), self.LGM[0], self.LGM[-1])
        l1z = np.clip(np.log1p(np.asarray(z, float)), self.LOG1PZ[0], self.LOG1PZ[-1])
        return self._interp(np.stack(np.broadcast_arrays(lgm, l1z), axis=-1))


@functools.lru_cache(maxsize=8)
def _correa_table_cached(key, cosmology):
    log.info("building Correa+15 concentration table (A=%g)", key[-1])
    return Correa15Table(cosmology, A=key[-1])


# ---------------------------------------------------------------------
# Ludlow+16
# ---------------------------------------------------------------------

def _z_where_cmh_falls_to(frac, z, target):
    """First redshift (going back in time) at which a monotonized
    collapsed-mass fraction falls to `target`, linear in z between grid
    points; the last z if it never does."""
    frac = np.minimum.accumulate(frac)
    if target >= frac[0]:
        return z[0]
    below = np.nonzero(frac < target)[0]
    if below.size == 0:
        return z[-1]
    j = below[0]
    f0, f1 = frac[j - 1], frac[j]
    return z[j - 1] + (target - f0) * (z[j] - z[j - 1]) / (f1 - f0)


def _ludlow_fixed_point(c0, z_m2_of_F, ratio_of_zm2, tol=1e-3, maxiter=50):
    """Iterate c -> z_{-2}(F(c)) -> c until converged. Returns (c, ok)."""
    c = c0
    for _ in range(maxiter):
        z_m2 = z_m2_of_F(_Y1 / _Y(c))
        c_new = float(_c_from_density_ratio(ratio_of_zm2(z_m2)))
        if not np.isfinite(c_new):
            return c0, False
        if abs(c_new - c) < tol:
            return c_new, True
        c = c_new
    return c0, False


def _ludlow_analytic_c(mass, z, c0, cosmology, f, C, z_of_deltac):
    """Ludlow+16 c with the analytic (erfc) collapsed mass history,
    vectorized over many (mass, z) points."""
    from colossus.halo import mass_so

    from arborist.cosmology import deltac

    _use(cosmology)
    mass, z, c = (np.asarray(v, float) for v in (mass, z, c0))
    width = np.sqrt(2.0 * (_sigma0(cosmology, f * mass) ** 2 - _sigma0(cosmology, mass) ** 2))
    dc_i = deltac(cosmology, z)
    rho_i = cosmology.rho_c(z)
    dvir = mass_so.deltaVir(z)
    ok = np.zeros(mass.shape, bool)
    for _ in range(50):
        F = _Y1 / _Y(c)
        z_m2 = z_of_deltac(dc_i + width * erfcinv(F))
        c_new = _c_from_density_ratio(C * cosmology.rho_c(z_m2) / (dvir * rho_i))
        done = np.abs(c_new - c) < 1e-3
        c = np.where(np.isfinite(c_new), c_new, c)
        ok |= done
        if np.all(done | ~np.isfinite(c_new)):
            break
    return np.where(ok, c, c0), ok


def _ludlow16_tree(tree, nodes, grid_idx, masses, accretion_idx, parent, need, zhao_c,
                   cfg, cosmology):
    """Ludlow+16 concentrations from collapsed mass histories read off
    the tree. Returns {node index: array of c at its `need` points} and
    the number of points that fell back to Zhao+09."""
    from colossus.halo import mass_so

    z_grid = np.asarray(tree.host.redshift, float)
    n_grid = len(z_grid)
    children = [[] for _ in nodes]
    for k, p in enumerate(parent):
        if p >= 0:
            children[p].append(k)
    out, n_fail = {}, 0
    for b in range(len(nodes)):
        if not need[b].size:
            continue
        # the subtree of b, with the first index at which each member's
        # chain of mergers into b is complete
        members, chain = [b], {b: n_grid}
        stack = list(children[b])
        while stack:
            k = stack.pop()
            p = parent[k]
            chain[k] = accretion_idx[k] if p == b else min(accretion_idx[k], chain[p])
            members.append(k)
            stack.extend(children[k])
        dense = np.zeros((len(members), n_grid))
        distinct = np.zeros((len(members), n_grid), bool)
        for r, k in enumerate(members):
            dense[r, grid_idx[k]] = masses[k]
            start = 0 if k == b else accretion_idx[k]
            distinct[r, start:] = True
        chain_arr = np.array([chain[k] for k in members])
        is_b = np.zeros(len(members), bool)
        is_b[0] = True
        c_b = zhao_c[b].copy()
        for n_pt, i in enumerate(need[b]):
            m_i = dense[0, i]
            prog = is_b | (chain_arr > i)
            counted = prog[:, None] & distinct & (dense >= cfg.ludlow16_f * m_i)
            cmh = np.where(counted, dense, 0.0).sum(axis=0)[i:]
            frac, zs = np.minimum.accumulate(cmh / m_i), z_grid[i:]
            ratio0 = cfg.ludlow16_C_tree / (mass_so.deltaVir(zs[0]) * cosmology.rho_c(zs[0]))
            c, ok = _ludlow_fixed_point(
                c_b[n_pt],
                lambda F: _z_where_cmh_falls_to(frac, zs, F),
                lambda zm2: ratio0 * cosmology.rho_c(zm2),
            )
            c_b[n_pt] = c
            n_fail += not ok
        out[b] = c_b
    return out, n_fail


def assign_concentrations(tree, config: Optional[ConcentrationConfig] = None) -> dict:
    """
    Replace the Zhao+09 concentrations `grow_tree` computed with those of
    `config.model`, in place: `tree.host.concentration` and every
    subhalo's `concentration_history` and `accretion_concentration`.
    Points where Zhao+09 has no value (before a branch formed) are left
    as they are.

    Returns
    -------
    dict
        Diagnostics: number of points computed, and of points that kept
        their Zhao+09 value because the model did not converge.
    """
    config = ConcentrationConfig.coerce(config)
    if config.model == "zhao09":
        return {"model": "zhao09", "points": 0, "fallbacks": 0}

    from arborist.cosmology import build_deltac_interpolator

    cosmology = tree.cosmology
    _use(cosmology)
    host = tree.host
    z_grid = np.asarray(host.redshift, float)

    # one row per halo: host first, then subhalos in tree order
    nodes = [host] + list(tree.subhalos)
    index = {node: k for k, node in enumerate(nodes)}
    grid_idx, masses, need, zhao_c, accretion_idx, parent = [], [], [], [], [], []
    for node in nodes:
        if node is host:
            ok = np.isfinite(host.mass) & (host.mass > 0)
            gi = np.nonzero(ok)[0]
            m = host.mass[gi]
            c = np.asarray(host.concentration, float)
            have_c = np.nonzero(np.isfinite(c) & ok)[0]
            need.append(have_c)
            zhao_c.append(c[have_c].copy())
            accretion_idx.append(-1)
            parent.append(-1)
        else:
            gi = np.array([int(np.argmin(np.abs(z_grid - zz))) for zz in node.redshift_history])
            m = np.asarray(node.mass_history, float)
            n_c = len(node.concentration_history)
            need.append(gi[:n_c])
            zhao_c.append(np.asarray(node.concentration_history, float).copy())
            accretion_idx.append(int(gi[0]))
            parent.append(index[node.parent] if node.parent is not None else 0)
        grid_idx.append(gi)
        masses.append(m)

    if config.model == "correa15":
        table = Correa15Table.for_cosmology(cosmology, config.correa15_A)
        new = {b: table(masses[b][np.searchsorted(grid_idx[b], need[b])], z_grid[need[b]])
               for b in range(len(nodes)) if need[b].size}
        n_fail = 0
    else:
        mres = tree.resolution.leaf_mass_resolution / config.ludlow16_f
        z_of_deltac = build_deltac_interpolator(cosmology)
        use_tree = []
        for b in range(len(nodes)):
            m_need = masses[b][np.searchsorted(grid_idx[b], need[b])]
            if config.ludlow16_cmh == "tree":
                use_tree.append(np.ones(len(m_need), bool))
            elif config.ludlow16_cmh == "analytic":
                use_tree.append(np.zeros(len(m_need), bool))
            else:
                use_tree.append(m_need >= mres)
        tree_need = [need[b][use_tree[b]] for b in range(len(nodes))]
        tree_c0 = [zhao_c[b][use_tree[b]] for b in range(len(nodes))]
        from_tree, n_fail = _ludlow16_tree(tree, nodes, grid_idx, masses, accretion_idx,
                                           parent, tree_need, tree_c0, config, cosmology)
        # analytic points, all halos at once
        sel = [(b, np.nonzero(~use_tree[b])[0]) for b in range(len(nodes))]
        sel = [(b, s) for b, s in sel if s.size]
        new = {b: zhao_c[b].copy() for b in range(len(nodes)) if need[b].size}
        if sel:
            m_a = np.concatenate([masses[b][np.searchsorted(grid_idx[b], need[b][s])]
                                  for b, s in sel])
            z_a = np.concatenate([z_grid[need[b][s]] for b, s in sel])
            c0_a = np.concatenate([zhao_c[b][s] for b, s in sel])
            c_a, ok_a = _ludlow_analytic_c(m_a, z_a, c0_a, cosmology, config.ludlow16_f,
                                           config.ludlow16_C_analytic, z_of_deltac)
            n_fail += int((~ok_a).sum())
            start = 0
            for b, s in sel:
                new[b][s] = c_a[start:start + s.size]
                start += s.size
        for b, c in from_tree.items():
            new[b][use_tree[b]] = c

    n_points = 0
    for b, c in new.items():
        c = np.where(np.isfinite(c), c, zhao_c[b])
        n_points += c.size
        node = nodes[b]
        if node is host:
            host.concentration[need[b]] = c
        else:
            node.concentration_history = c
            node.accretion_concentration = float(c[0])
    log.info("concentrations: %s for %d points (%d kept Zhao+09: no solution)",
             config.describe(), n_points, n_fail)
    return {"model": config.model, "points": n_points, "fallbacks": n_fail}
