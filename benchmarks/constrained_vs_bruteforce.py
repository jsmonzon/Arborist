"""
Constrained merger trees against brute force (see docs/user_guide/constrained.md).

Grow unconstrained trees, keep those in which a satellite of about
`M_SAT` fell into the host at about `Z_SAT`, and compare them with trees
grown with `MergerConstraint(M_SAT, Z_SAT)`.

usage:
    python benchmarks/constrained_vs_bruteforce.py unconstrained FIRST_SEED N_TREES NCPUS
    python benchmarks/constrained_vs_bruteforce.py constrained   FIRST_SEED N_TREES NCPUS
    python benchmarks/constrained_vs_bruteforce.py mainbranch    FIRST_SEED N_BRANCHES NCPUS
    python benchmarks/constrained_vs_bruteforce.py plot

Each run appends a pickle of per-tree summaries to local_data/benchmarks/constrained/.
"""

import glob
import logging
import os
import pickle
import sys

import numpy as np

logging.disable(logging.INFO)

M0, M_SAT, Z_SAT = 1e12, 1e11, 0.5
MASS_WINDOW = (0.8, 1.25)   # brute-force selection, in units of M_SAT
Z_WINDOW = (0.4, 0.6)
LEAF, DISRUPT = 2e9, 2e8
OUT = "local_data/benchmarks/constrained"


def _setup():
    from arborist import ResolutionConfig, build_cosmology

    cosmology = build_cosmology(h=0.7, Om0=0.286, Ob0=0.048, sigma8=0.82, ns=0.96)
    return cosmology, ResolutionConfig(leaf_mass_resolution=LEAF, disruption_mass_resolution=DISRUPT)


def _summary(tree, sat):
    """Observables of one tree, relative to its (forced or selected) satellite."""
    host = tree.host
    z, m = np.asarray(host.redshift), np.asarray(host.mass)
    ok = np.isfinite(m)
    i_sat = int(np.argmin(np.abs(z - sat.accretion_redshift)))
    half = np.nonzero(ok & (m < 0.5 * m[0]))[0]
    others = [s for s in tree.subhalos if s.order == 1 and s is not sat]
    big = [s for s in others if s.accretion_mass > 1e10]

    def m_at(zz):
        return float(np.interp(zz, z[ok], m[ok]) / m[0])

    return dict(
        sat_mass=sat.accretion_mass, sat_z=sat.accretion_redshift,
        host_after=float(m[max(i_sat - 1, 0)]),     # host just after the infall (satellite included)
        z50=float(z[half[0]]) if half.size else np.nan,
        m_z025=m_at(0.25), m_z1=m_at(1.0), m_z2=m_at(2.0),
        n_order1_gt1e10=len(big),
        n_before=sum(s.accretion_redshift > sat.accretion_redshift for s in big),
        n_after=sum(s.accretion_redshift < sat.accretion_redshift for s in big),
        largest_other=max([s.accretion_mass for s in others], default=0.0),
        sat_children=sum(1 for s in tree.subhalos if s.parent is sat),
        sat_c=sat.accretion_concentration,
        n_sub=len(tree),
    )


def _unconstrained(seed):
    from arborist import grow_tree

    cosmology, resolution = _setup()
    tree = grow_tree(cosmology, M0, resolution=resolution, seed=seed)
    hits = [s for s in tree.subhalos if s.order == 1
            and MASS_WINDOW[0] * M_SAT < s.accretion_mass < MASS_WINDOW[1] * M_SAT
            and Z_WINDOW[0] < s.accretion_redshift < Z_WINDOW[1]]
    if not hits:
        return None
    return _summary(tree, max(hits, key=lambda s: s.accretion_mass))


def _constrained(seed):
    from arborist import grow_tree
    from arborist.constraints import MergerConstraint

    cosmology, resolution = _setup()
    tree = grow_tree(cosmology, M0, resolution=resolution, seed=seed,
                     constraint=MergerConstraint(satellite_mass=M_SAT, redshift=Z_SAT))
    out = _summary(tree, tree.constrained_subhalo)
    out.update(pin=tree.merger_constraint.host_mass, **{f"diag_{k}": v for k, v in
                                                         tree.constraint_diagnostics.items()})
    return out


def _mainbranch(seed):
    """Host main branch only (cheap): the pre-merger host mass for every
    satellite in the selection window. Checks step 1 (the host mass at
    infall) with far better statistics than whole trees."""
    from arborist.cosmology import build_deltac_interpolator
    from arborist.grow import ParkinsonParams, _JuresTable, _grow_branch_history

    global _MB_CACHE
    if "_MB_CACHE" not in globals():  # built once per worker process
        cosmology, _ = _setup()
        params = ParkinsonParams()
        _MB_CACHE = (cosmology, params, _JuresTable.build(params), build_deltac_interpolator(cosmology))
    cosmology, params, jures, z_of_W = _MB_CACHE
    np.random.seed(seed)
    M, z, _, children = _grow_branch_history(cosmology, params, jures, z_of_W,
                                             M0, 0.0, LEAF, 0.04 * LEAF, 3.0)
    rows = []
    for m, zc in children:
        if MASS_WINDOW[0] * M_SAT < m < MASS_WINDOW[1] * M_SAT and Z_WINDOW[0] < zc < Z_WINDOW[1]:
            rows.append(dict(pre_merger_host=float(M[np.searchsorted(z, zc) - 1]), sat_mass=m, sat_z=zc))
    return rows


Z_GRID = np.linspace(0.0, 3.0, 61)


def _mah_tables():
    global _MB_CACHE
    if "_MB_CACHE" not in globals():  # built once per worker process
        from arborist.cosmology import build_deltac_interpolator
        from arborist.grow import ParkinsonParams, _JuresTable

        cosmology, _ = _setup()
        params = ParkinsonParams()
        _MB_CACHE = (cosmology, params, _JuresTable.build(params), build_deltac_interpolator(cosmology))
    return _MB_CACHE


def _on_grid(M, z):
    ok = np.isfinite(M) & (M > 0)
    return np.interp(Z_GRID, z[ok], np.log10(M[ok] / M0), right=np.nan)


def _mah_bruteforce(seed):
    """Host MAH of one unconstrained main branch, flagged if a satellite
    in the selection window merged into it."""
    from arborist.grow import _grow_branch_history

    cosmology, params, jures, z_of_W = _mah_tables()
    np.random.seed(seed)
    M, z, _, children = _grow_branch_history(cosmology, params, jures, z_of_W,
                                             M0, 0.0, LEAF, 0.04 * LEAF, 3.5)
    hit = any(MASS_WINDOW[0] * M_SAT < m < MASS_WINDOW[1] * M_SAT and Z_WINDOW[0] < zc < Z_WINDOW[1]
              for m, zc in children)
    return dict(hit=hit, logm=_on_grid(np.asarray(M), np.asarray(z)))


def _mah_constrained(seed):
    """Host MAH of one constrained main branch."""
    from types import SimpleNamespace

    from arborist.constraints import MergerConstraint
    from arborist.grow import _grow_constrained_host

    cosmology, params, jures, z_of_W = _mah_tables()
    np.random.seed(seed)
    M, z, _, _ = _grow_constrained_host(
        SimpleNamespace(), MergerConstraint(satellite_mass=M_SAT, redshift=Z_SAT),
        cosmology, params, jures, z_of_W, M0, 0.0, LEAF, 0.04 * LEAF, 3.5)
    return dict(hit=True, logm=_on_grid(np.asarray(M), np.asarray(z)))


def run_mah(first, n, ncpus):
    """Brute-force and constrained host MAHs for the MAH comparison figure."""
    from arborist.parallel import run_in_parallel

    os.makedirs(OUT, exist_ok=True)
    for kind, worker in (("bruteforce", _mah_bruteforce), ("constrained", _mah_constrained)):
        nk = n if kind == "bruteforce" else max(n // 10, 1)
        res = [r for r in run_in_parallel(worker, list(range(first, first + nk)), ncpus=ncpus,
                                          catch_exceptions=True) if isinstance(r, dict)]
        path = f"{OUT}/mah_{kind}_{first}_{nk}.pkl"
        pickle.dump(dict(z=Z_GRID, hit=np.array([r["hit"] for r in res]),
                         logm=np.array([r["logm"] for r in res])), open(path, "wb"))
        print(f"mah {kind}: {len(res)} branches -> {path}")


def plot_mah():
    """One panel: host MAH of brute-force-selected vs constrained trees."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = os.path.expanduser("~/Research/SatGen/notebooks/paper1/paper.mplstyle")
    if not os.path.exists(style):
        style = os.path.join(os.path.dirname(__file__), "..", "..", "SatGen", "notebooks", "paper1", "paper.mplstyle")
    if os.path.exists(style):
        plt.style.use(style)

    def load(kind):
        files = glob.glob(f"{OUT}/mah_{kind}_*.pkl")
        d = [pickle.load(open(f, "rb")) for f in files]
        return np.concatenate([x["hit"] for x in d]), np.concatenate([x["logm"] for x in d])

    hit_b, logm_b = load("bruteforce")
    _, logm_c = load("constrained")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bands = [
        (logm_b, "0.6", f"all unconstrained ({len(logm_b)})", ":"),
        (logm_b[hit_b], "k", f"brute-force selected ({hit_b.sum()})", "-"),
        (logm_c, "C3", f"constrained ({len(logm_c)})", "--"),
    ]
    for logm, color, label, ls in bands:
        lo, med, hi = np.nanpercentile(logm, [16, 50, 84], axis=0)
        ax.plot(Z_GRID, med, color=color, ls=ls, lw=2, label=label)
        if color != "0.6":
            ax.fill_between(Z_GRID, lo, hi, color=color, alpha=0.15, lw=0)
    ax.axvline(Z_SAT, color="0.4", lw=0.8)
    ax.text(Z_SAT + 0.04, -1.55, f"satellite infall, $z={Z_SAT}$", fontsize=9, color="0.3")
    ax.set_xlabel("redshift $z$")
    ax.set_ylabel(r"$\log_{10}\,M_{\rm host}(z)/M_0$")
    ax.set_xlim(0, 3)
    ax.set_ylim(-1.7, 0.05)
    ax.legend(fontsize=9, loc="upper right")
    ax.set_title(rf"$M_0=10^{{12}}$, satellite $10^{{{np.log10(M_SAT):.0f}}}\,M_\odot/h$ at $z={Z_SAT}$",
                 fontsize=10)
    fig.tight_layout()
    os.makedirs("docs/_static/validation", exist_ok=True)
    fig.savefig("docs/_static/validation/constrained_mah.png", dpi=150)
    print("wrote docs/_static/validation/constrained_mah.png")


def run(kind, first, n, ncpus):
    from arborist.parallel import run_in_parallel

    os.makedirs(OUT, exist_ok=True)
    worker = {"unconstrained": _unconstrained, "constrained": _constrained,
              "mainbranch": _mainbranch}[kind]
    results = run_in_parallel(worker, list(range(first, first + n)), ncpus=ncpus,
                              catch_exceptions=True)
    if kind == "mainbranch":
        rows = [r for res in results if isinstance(res, list) for r in res]
    else:
        rows = [r for r in results if isinstance(r, dict)]
    path = f"{OUT}/{kind}_{first}_{n}.pkl"
    pickle.dump(dict(n_trees=n, rows=rows), open(path, "wb"))
    print(f"{kind}: {len(rows)} of {n} trees kept -> {path}")


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import ks_2samp

    style = os.path.expanduser("~/Research/SatGen/notebooks/paper1/paper.mplstyle")
    if os.path.exists(style):
        plt.style.use(style)
    data = {}
    for kind in ("unconstrained", "constrained", "mainbranch"):
        rows, n = [], 0
        for f in glob.glob(f"{OUT}/{kind}_*.pkl"):
            d = pickle.load(open(f, "rb"))
            rows += d["rows"]
            n += d["n_trees"]
        data[kind] = (rows, n)
    u, nu = data["unconstrained"]
    c, nc = data["constrained"]
    mb, nmb = data["mainbranch"]
    print(f"brute force: {len(u)} matches in {nu} trees ({100 * len(u) / max(nu, 1):.1f}%); "
          f"constrained: {len(c)} trees")
    panels = [
        ("host_after", r"host mass just after infall [$M_\odot/h$]", True),
        ("z50", r"host $z_{50}$", False),
        ("m_z1", r"$M_{\rm host}(z=1)/M_0$", False),
        ("m_z2", r"$M_{\rm host}(z=2)/M_0$", False),
        ("n_order1_gt1e10", r"other order-1 accretions, $m>10^{10}$", False),
        ("n_after", r"... of which after the satellite", False),
        ("largest_other", r"largest other accretion [$M_\odot/h$]", True),
        ("sat_children", "satellite's own subhalos", False),
        ("sat_c", "satellite concentration at infall", False),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(13, 10.5))
    lines = []
    for ax, (key, label, logx) in zip(axes.flat, panels):
        a = np.array([r[key] for r in u], float)
        b = np.array([r[key] for r in c], float)
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        for x, col, lab in ((a, "k", f"brute force ({len(a)})"), (b, "C3", f"constrained ({len(b)})")):
            xs = np.sort(x)
            ax.step(xs, np.arange(1, len(xs) + 1) / len(xs), color=col, lw=2, where="post", label=lab)
        p = ks_2samp(a, b).pvalue
        ax.set_title(f"KS p = {p:.2f}", fontsize=10)
        ax.set_xlabel(label)
        if logx:
            ax.set_xscale("log")
        lines.append(f"| {label} | {np.median(a):.3g} | {np.median(b):.3g} | {p:.2f} |")
    if mb:
        x = np.sort([r["pre_merger_host"] for r in mb])
        ax = axes.flat[0]
        ax.step(x, np.arange(1, len(x) + 1) / len(x), color="C0", lw=1.5, ls="--", where="post",
                label=f"brute force, main branch only ({len(x)})")
        pins = np.array([r["pin"] for r in c])
        p = ks_2samp(x, pins).pvalue
        ax.set_title(ax.get_title() + f"  |  main branch vs pins: p = {p:.2f}", fontsize=10)
        print(f"main-branch brute force: {len(x)} events in {nmb} branches; median pre-merger host "
              f"{np.median(x):.3g} vs drawn pins {np.median(pins):.3g} (KS p = {p:.2f})")
    axes.flat[0].legend(fontsize=8, loc="upper left")
    axes.flat[0].set_ylabel("cumulative fraction")
    fig.suptitle(rf"$M_0=10^{{12}}\,M_\odot/h$ host with a $10^{{{np.log10(M_SAT):.0f}}}\,M_\odot/h$ satellite falling in at $z={Z_SAT}$",
                 fontsize=12)
    fig.tight_layout()
    os.makedirs("docs/_static/validation", exist_ok=True)
    fig.savefig("docs/_static/validation/constrained_vs_bruteforce.png", dpi=140)
    print("| quantity | brute force median | constrained median | KS p |\n|---|---|---|---|")
    print("\n".join(lines))
    if c and "diag_steps" in c[0]:
        print("constrained diagnostics: median steps %d, floor used in %d trees, extra merger at pin in %d trees"
              % (np.median([r["diag_steps"] for r in c]), sum(r["diag_guard"] > 0 for r in c),
                 sum(r["diag_final_merger"] > 0 for r in c)))


if __name__ == "__main__":
    if sys.argv[1] == "plot":
        plot()
    elif sys.argv[1] == "plot_mah":
        plot_mah()
    elif sys.argv[1] == "mah":
        run_mah(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    else:
        run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
