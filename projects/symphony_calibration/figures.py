"""
The figures of the Symphony calibration, drawn in figures.ipynb.

Every function returns matplotlib figures and writes nothing to disk. They read
measurements.h5 (measure_trees.py) and targets.h5 (extract_targets.py).

`compare`: one figure per merger-tree calibration against Symphony, with
three panels: dN/dlog m and N(<r/R_vir) at z=0, and the host's
mass-accretion history, M(z)/M_0.

`satgen`: the same figure for the older SatGen trees of the same hosts, one per value
of beta_DF. Reads measurements_satgen.h5 (measure_satgen.py).

`survival`: what falls in and what is left of it, for the set used in the
evolution runs. Three panels, all for direct infalls (order 1 in Arborist, not
`preprocessed` in Symphony): dN/dlog m_peak of everything that fell in; the fraction still
alive at z=0 (more than 100 particles, anywhere); and the distribution of m/m_acc of the
survivors with m_acc above 4,000 particles, as a density per dex. The last two do
not depend on how many subhalos fall in, so they test the evolution alone. m_acc is
the mass at infall; in Arborist it is also the peak mass, in Symphony it is lower.

`evolution`: one figure per evolution parameter (`evolution_runs` in params.yaml), the
others at their reference values, with the first two panels of `compare` and the
last two of `survival`. Lines run from light to dark with increasing value. The
reference, the settings every other run differs from, is dashed and has the band.

`rank`: a table of every evolution run, with chi2 against Symphony.

In `compare`, the subhalos are all those within R_vir of the host at z=0, whatever
their order. (measurements.h5 also has the splashback subhalos and the split by
order k; they are not plotted.) The mass history is the mass inside R_vir at each
time, without splashback subhalos, as a halo finder measures it in Symphony
(`mah_inside`; `mah` in the file is the tree's own mass, with them).

Top: the mean over Symphony's hosts (black) and over Arborist's trees
(coloured). The band is Arborist's host-to-host scatter, +/- 1 standard
deviation over all trees of all hosts: every tree is one possible host. The mass
histories are averaged in log M. Bottom: log of the ratio Arborist /
Symphony. Only the Symphony hosts that have trees in every set are used.
Subhalos below 300 particles (grey) are only partly counted, because of the cut
on peak mass.
"""

import warnings
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

from common import evolution_runs, satgen_runs, targets_path
from measure_trees import MASS_LEFT, infall_counts

warnings.filterwarnings("ignore", message="Mean of empty slice|Degrees of freedom", category=RuntimeWarning)

STYLES = {"parkinson08": ("Parkinson 08", "#1f77b4"),           # legend name, colour
          "benson17": ("Benson 17", "#d95f02"),
          "delos26": ("Delos 26", "#1b9e77")}
SATGEN_COLORS = ("#e7298a", "#7570b3", "#a6761d")
PANELS = ("shmf", "radial", "mah")
NO_RUNS = "no evolution runs measured yet: run_evolution.py, then measure_trees.py"
LABELS = {"A_tidal": r"$A_{\rm tidal}$", "beta_DF": r"$\beta_{\rm DF}$", "release_rate": "release rate"}


def read_trees(params, names, file="measurements.h5") -> tuple:
    """(bins, {name: curves}, hosts); every curve has one row per tree. Only
    hosts that have trees under every name are kept."""
    with h5py.File(Path(params["output_dir"]) / file, "r") as f:
        bins = {key: f[key][()] for key in ("mass_edges", "radii", "z_grid")}
        inside = bins["radii"] < 1 + 1e-9
        bins["radii"] = bins["radii"][inside]
        runs = {name: dict(host=f[name]["host"][()], tree=f[name]["tree"].asstr()[()],
                           shmf=f[name]["shmf"][:, 0].sum(1) / np.diff(bins["mass_edges"]),        # all k
                           radial=f[name]["n_within"][()].sum(1)[:, inside].astype(float),
                           outside=f[name]["shmf"][:, 1].sum((1, 2)), nested=f[name]["shmf"][:, 0, 1:].sum((1, 2)),
                           mah=f[name]["mah_inside"][()])
                for name in names if name in f}
        for name, run in runs.items():
            if f"infall/{name}" in f:                               # rows in the order of run["tree"]
                g = f[f"infall/{name}"]
                row = {tree: i for i, tree in enumerate(g["tree"].asstr()[()])}
                if not set(run["tree"]) <= set(row):
                    continue                                        # not measured for every tree yet
                order = [row[tree] for tree in run["tree"]]
                run.update({key: g[key][()][order].astype(float) for key in ("n_infall", "n_alive", "mass_left")})
    if not runs:
        raise ValueError("no measured trees yet; run measure_trees.py first")
    hosts = sorted(set.intersection(*(set(run["host"]) for run in runs.values())))
    for name, run in runs.items():
        keep = np.isin(run["host"], hosts)
        runs[name] = dict({key: v[keep] for key, v in run.items()}, edges=bins["mass_edges"][2:])
    return bins, runs, hosts


def read_symphony(params, hosts, bins) -> dict:
    """The same curves for Symphony, one row per host."""
    a, edges = params["analysis"], bins["mass_edges"]
    rows = dict(shmf=[], radial=[], outside=[], n_infall=[], n_alive=[], mass_left=[])
    with h5py.File(targets_path(params), "r") as f:
        m_p = float(f.attrs["particle_mass_msun_h"])
        for i in hosts:
            g = f[f"subhalos/{i:02d}"]
            m, x = g["m_z0"][()], g["r_z0"][()] / f["hosts/rvir_z0"][i]
            keep = (g["m_peak"][()] > a["mpeak_min_particles"] * m_p) & (m > a["mz0_min_particles"] * m_p)
            rows["outside"].append(np.sum(keep & (x >= 1)))
            keep &= x < 1
            rows["shmf"].append(np.histogram(np.log10(m[keep]), edges)[0] / np.diff(edges))
            rows["radial"].append(np.searchsorted(np.sort(x[keep]), bins["radii"], side="right"))
            direct = ~g["preprocessed"][()].astype(bool)
            m_acc = g["m_infall"][()][direct] if "m_infall" in g else None       # else m_peak: rerun extract_targets.py
            for key, value in infall_counts(g["m_peak"][()][direct], g["z_infall_host"][()][direct], m[direct],
                                            m_p, params, m_acc).items():
                rows[key].append(value)
        return dict({key: np.array(v, float) for key, v in rows.items()}, mah=f["hosts/mah"][()][hosts], edges=edges[2:])


def curve(run, panel) -> tuple:
    """(mean, mean - 1 std, mean + 1 std) over the rows of a panel. Histories
    are stored as log10 M/M_0 and averaged that way. For fractions the mean
    is the fraction of all subhalos together."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if panel == "alive":
            alive, infall = run["n_alive"].sum(1), run["n_infall"].sum(1)
            mean, std = alive.sum(0) / infall.sum(0), np.nanstd(alive / infall, axis=0)
        elif panel == "left":
            left, width = run["mass_left"], np.diff(MASS_LEFT)
            mean = left.sum(0) / left.sum() / width
            std = np.nanstd(left / left.sum(1, keepdims=True), axis=0) / width
        else:
            rows = run["n_infall"].sum(1) / np.diff(run["edges"]) if panel == "infall" else run[panel]
            mean, std = np.nanmean(rows, axis=0), np.nanstd(rows, axis=0)
    out = mean, mean - std, mean + std
    return tuple(10**y for y in out) if panel == "mah" else out


def make_axes(bins, panels=PANELS, code="Arborist"):
    """The figure's axes and labels: {panel: (x, top axes, bottom axes)}."""
    fig, axes = plt.subplots(2, len(panels), figsize=(4.1 * len(panels), 4.9), sharex="col", squeeze=False,
                             gridspec_kw=dict(height_ratios=[2.6, 1], hspace=0, wspace=0.3))
    edges, radii, log_z = bins["mass_edges"], bins["radii"], np.log10(1 + bins["z_grid"])
    out = {}
    for panel, (top, bottom) in zip(panels, axes.T):
        if panel == "shmf":
            x = 0.5 * (edges[1:] + edges[:-1])
            top.set(xlim=(edges[0], edges[-1]), ylim=(0.05, 1000), ylabel=r"$\mathrm{d}N\,/\,\mathrm{d}\log m$")
            bottom.set_xlabel(r"$\log(m\,/\,h^{-1}{\rm M}_\odot)$")
            for ax in (top, bottom):
                ax.axvspan(edges[0], edges[2], color="0.92", lw=0, zorder=0)
            top.text(0.5 * (edges[0] + edges[2]), 0.08, "$<300$ particles", rotation=90, fontsize=9, color="0.35",
                     ha="center", va="bottom")
        elif panel == "radial":
            x = radii
            top.set(xlim=(0.05, 1), xscale="log", ylim=(0.12, 500), ylabel=r"$N(<r/R_{\rm vir})$")
            bottom.set_xlabel(r"$r/R_{\rm vir}$")
            bottom.set_xticks([0.1, 1], ["0.1", "1"])
        elif panel in ("infall", "alive"):
            x = 0.5 * (edges[3:] + edges[2:-1])
            top.set(xlim=(edges[2], edges[-1]))
            if panel == "infall":
                top.set(ylim=(0.3, 1000), ylabel=r"$\mathrm{d}N\,/\,\mathrm{d}\log m_{\rm peak}$, direct infalls")
            else:
                top.set(ylim=(0, 1.1), ylabel=r"fraction alive at $z=0$")
            bottom.set_xlabel(r"$\log(m_{\rm peak}\,/\,h^{-1}{\rm M}_\odot)$")
        elif panel == "left":
            x = 0.5 * (MASS_LEFT[1:] + MASS_LEFT[:-1])
            top.set(xlim=(MASS_LEFT[0], 0), ylim=(0, 3), ylabel=r"$P(\log m/m_{\rm acc})$ of survivors")
            bottom.set_xlabel(r"$\log(m\,/\,m_{\rm acc})$")
        else:
            x = log_z
            top.set(xlim=(0, log_z[-1]), ylim=(8e-3, 1.5), ylabel=r"$M(z)\,/\,M_0$")
            bottom.set_xlabel(r"$\log(1+z)$")
        if panel not in ("alive", "left"):
            top.set_yscale("log")
        bottom.axhline(0, color="k", lw=1.3)
        bottom.set_ylim(-0.4, 0.4)
        out[panel] = x, top, bottom
    axes[1, 0].set_ylabel(rf"$\log\left(\frac{{\rm {code}}}{{\rm Symphony}}\right)$")
    fig.align_ylabels()
    return fig, out


def draw_symphony(axes, sym):
    for panel, (x, top, _) in axes.items():
        top.plot(x, curve(sym, panel)[0], color="k", lw=1.6, marker="" if panel == "mah" else "o", ms=3.5,
                 zorder=5, label="Symphony")


def draw_trees(axes, sym, run, label, color, band=True, **line):
    line = dict(dict(lw=1.8), **line)
    for panel, (x, top, bottom) in axes.items():
        mean, low, high = curve(run, panel)
        reference = curve(sym, panel)[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = [np.log10(np.maximum(y, 1e-9) / reference) for y in (mean, low, high)]
        ratio = [np.where((reference > 0) & (mean > 0), y, np.nan) for y in ratio]
        top.plot(x, np.where(mean > 0, mean, np.nan), color=color, label=label, **line)
        bottom.plot(x, ratio[0], color=color, **line)
        if band:
            top.fill_between(x, np.maximum(low, 1e-9), high, color=color, alpha=0.2, lw=0)
            bottom.fill_between(x, ratio[1], ratio[2], color=color, alpha=0.2, lw=0)


def compare(params, styles=None, file="measurements.h5", code="Arborist") -> list:
    """One figure per parameter set in params.yaml, or per group of `file` in
    `styles`, {name: (legend name, colour)}."""
    bins, runs, hosts = read_trees(params, styles or params["sets"], file)
    styles = styles or STYLES
    sym, figures = read_symphony(params, hosts, bins), []
    print(f"{len(hosts)} hosts; mean number of subhalos within R_vir: Symphony {sym['radial'][:, -1].mean():.1f}")
    for name, run in runs.items():
        label, color = styles.get(name, (name, "#7b3294"))
        n = run["radial"][:, -1]
        print(f"  {label}: {n.mean():.1f} +/- {n.std():.1f} ({len(n)} trees)")
        fig, axes = make_axes(bins, code=code)
        draw_symphony(axes, sym)
        draw_trees(axes, sym, run, label, color)
        axes["shmf"][1].legend(frameon=False, fontsize=11, loc="upper right")
        figures.append(fig)
    return figures


def satgen(params) -> list:
    """The figure of `compare` for the older SatGen trees, one per value of beta_DF."""
    file = "measurements_satgen.h5"
    if not (Path(params["output_dir"]) / file).exists():
        print(f"no {file} yet; run measure_satgen.py")
        return []
    styles = {name: (rf"SatGen, $\beta_{{\rm DF}}={beta:g}$", color)
              for (name, (beta, _)), color in zip(satgen_runs(params).items(), SATGEN_COLORS)}
    return compare(params, styles, file, code="SatGen")


def _error(sym, panel) -> np.ndarray:
    """Error on Symphony's curve, from resampling its hosts."""
    n, rng = len(sym["n_infall"]), np.random.default_rng(0)
    draws = []
    for _ in range(300):
        pick = rng.integers(0, n, n)
        draws.append(curve({key: v if key == "edges" else v[pick] for key, v in sym.items()}, panel)[0])
    return np.nanstd(draws, axis=0)


def survival(params, names=None) -> list:
    """What falls in directly and what is left of it at z=0: one figure per
    set, by default the one used for the evolution runs."""
    names = names or [params["evolution_runs"]["trees_from"]]
    bins, runs, hosts = read_trees(params, names)
    if not all("n_infall" in run for run in runs.values()):
        print("no infall measurement in measurements.h5 yet; run measure_trees.py again")
        return []
    sym, figures = read_symphony(params, hosts, bins), []
    print("direct infalls per host, and the fraction alive at z=0, by particles at peak:")
    cuts = ((">300", 0), (">900", 2), (">4700", 5))                          # first mass bin
    for label, run in [("Symphony", sym)] + [(STYLES.get(name, (name,))[0], run) for name, run in runs.items()]:
        infall, alive = run["n_infall"].sum(1), run["n_alive"].sum(1)
        error = infall[:, 0:].sum(1).std() / np.sqrt(len(infall))
        print(f"  {label:13s}" + "   ".join(f"{cut}: {infall[:, i:].sum(1).mean():6.1f}, {alive[:, i:].sum() / infall[:, i:].sum():.3f}"
                                             for cut, i in cuts) + f"   (error on the first: {error:.1f})")
    for name, run in runs.items():
        label, color = STYLES.get(name, (name, "#7b3294"))
        fig, axes = make_axes(bins, ("infall", "alive", "left"))
        draw_symphony(axes, sym)
        draw_trees(axes, sym, run, label, color)
        axes["infall"][1].legend(frameon=False, fontsize=11, loc="upper right")
        figures.append(fig)
    return figures


def read_evolution(params) -> tuple:
    """(bins, {name: curves}, Symphony's curves, {name: settings}) of the
    evolution runs and their reference set, for the trees they have in common."""
    settings, reference = evolution_runs(params), params["evolution_runs"]["trees_from"]
    bins, runs, hosts = read_trees(params, [reference, *settings])
    same = set.intersection(*(set(run["tree"]) for run in runs.values()))
    for name, run in runs.items():
        keep = np.isin(run["tree"], list(same))
        runs[name] = {key: v if key == "edges" else v[keep] for key, v in run.items()}
    return bins, runs, read_symphony(params, hosts, bins), {name: s for name, s in settings.items() if name in runs}


def evolution(params) -> list:
    """One figure per evolution parameter, the others at their reference values."""
    bins, runs, sym, settings = read_evolution(params)
    if not settings:
        print(NO_RUNS)
        return []
    reference, figures = params["evolution_runs"]["trees_from"], []
    for key in dict.fromkeys([*(params["evolution_runs"].get("grid") or {}), *(params["evolution_runs"].get("vary") or {})]):
        fiducial = params["evolution"][key]
        chosen = {s[key]: name for name, s in settings.items() if s == {**params["evolution"], key: s[key]}}
        if not chosen:
            continue
        values = sorted([*chosen, fiducial])
        fig, axes = make_axes(bins, ("shmf", "radial", "alive", "left"))
        draw_symphony(axes, sym)
        for value, color in zip(values, plt.get_cmap("plasma_r")(np.linspace(0.15, 0.9, len(values)))):
            is_reference = value == fiducial
            draw_trees(axes, sym, runs[reference if is_reference else chosen[value]], f"{value}", color,
                       band=is_reference, ls="--" if is_reference else "-")
        axes["shmf"][1].legend(frameon=False, fontsize=10, loc="upper right", title=LABELS.get(key, key),
                               title_fontsize=10)
        figures.append(fig)
    return figures


def chi2(run, sym) -> dict:
    """{panel: mean squared distance between the two curves, in errors on Symphony's}."""
    out = {}
    for panel in ("shmf", "radial", "alive", "left"):
        counts = dict(alive=sym["n_infall"].sum(1), left=sym["mass_left"]).get(panel, sym.get(panel))
        ok = np.sum(counts > 0, axis=0) >= 10                        # at least 10 hosts with something in the bin
        if panel == "shmf":
            ok[:2] = False                                           # below 300 particles
        out[panel] = float(np.nanmean(((curve(run, panel)[0] - curve(sym, panel)[0]) / _error(sym, panel))[ok] ** 2))
    return out


def rank(params):
    """Print every evolution run, best first. Numbers of subhalos per host:
    within R_vir with more than 300 particles, of all within R_vir those with
    order k >= 2 now, and outside R_vir. `alive` is the fraction of direct
    infalls that survive. Then chi2 / N against Symphony for each panel of the
    evolution figures, and their mean, by which the runs are sorted. The
    points of one curve are correlated, so chi2 ranks the runs; it is not a
    probability."""
    bins, runs, sym, settings = read_evolution(params)
    if not settings:
        print(NO_RUNS)
        return
    width = np.diff(bins["mass_edges"])[2:]

    def numbers(run):
        return (f"{(run['shmf'][:, 2:] * width).sum(1).mean():7.1f} {run['radial'][:, -1].mean():7.1f} "
                f"{run['nested'].mean() if 'nested' in run else np.nan:7.1f} {run['outside'].mean():8.1f} "
                f"{run['n_alive'].sum() / run['n_infall'].sum():6.3f}")

    print(f"{'':32s}  >300p  <R_vir  k >= 2  outside  alive | chi2:  shmf  radial  alive   left | mean")
    print(f"{'Symphony':32s}{numbers(sym)}")
    rows = [(chi2(run, sym), name) for name, run in runs.items()]
    for c, name in sorted(rows, key=lambda row: np.mean(list(row[0].values()))):
        label = name.split("/")[-1] if "/" in name else f"{name} (reference)"
        print(f"{label:32s}{numbers(runs[name])} | {'':5s}" + " ".join(f"{v:6.1f}" for v in c.values())
              + f" | {np.mean(list(c.values())):5.1f}")
