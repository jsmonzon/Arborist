"""
The figures of the Symphony calibration, drawn in figures.ipynb.

Every function returns one matplotlib figure and writes nothing to disk. They read
measurements.h5 (measure_trees.py) and targets.h5 (extract_targets.py).

`compare`: the merger-tree calibrations against Symphony in one figure, a row for each
and three columns: dN/dlog m and N(<r/R_vir) at z=0, and the host's
mass-accretion history, M(z)/M_0.

`satgen`: the same figure for the older SatGen trees of the same hosts, a row for each value
of beta_DF. Reads measurements_satgen.h5 (measure_satgen.py).

`survival`: what falls in and what is left of it, for the set used in the
evolution runs. This one needs the mass at infall, m_acc, so it is not one of the
standard figures. Three panels, all for direct infalls (order 1 in Arborist, not
`preprocessed` in Symphony): dN/dlog m_acc of everything that fell in; the fraction that
still has more than 300 particles at z=0, anywhere; and the distribution of m/m_acc of
the survivors with m_acc above 4,000 particles, as a density per dex. The last two do
not depend on how many subhalos fall in, so they test the evolution alone.

`evolution`: the same three columns, with a row for each evolution parameter (`evolution_runs` in
params.yaml), the others at their reference values. Lines run from light to dark with increasing value. The
reference, the settings every other run differs from, is dashed and has the band.

`rank`: a table of every evolution run, with chi2 against Symphony.

`fbound`: how much of their mass at infall the subhalos of the SHMF keep, bound mass at z=0
over mass at infall (Symfind at both ends in Symphony), as P(<f_bound) with a column per
parameter set, drawn like the stellar f_bound of the SatGen paper, at its scale. Reads
fbound.h5 (measure_fbound.py).

In `compare`, the subhalos are all those within R_vir of the host at z=0 that have more
than 300 particles at z=0 (`min_particles` in params.yaml), whatever their order. Both
panels show the same subhalos, in all codes. Every function takes `particles=100` or 300 to
switch the cut; below 300 Symphony is not converged, and its catalogue leaves out halos that
never had 300 particles, so they are left out of the other codes too.
(measurements.h5 also has the splashback subhalos and the split by order k; they are not
plotted.) The mass history is the mass inside R_vir at each
time, without splashback subhalos, as a halo finder measures it in Symphony
(`mah_inside`; `mah` in the file is the tree's own mass, with them).

Top: the mean over Symphony's hosts (black) and over Arborist's trees
(coloured). The band is Arborist's host-to-host scatter, +/- 1 standard
deviation over all trees of all hosts: every tree is one possible host. The mass
histories are averaged in log M. Bottom: log of the ratio Arborist /
Symphony. Only the Symphony hosts that have trees in every set are used.
"""

import warnings
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

from common import evolution_runs, satgen_runs, targets_path
from measure_trees import CUTS, MASS_LEFT, N_INSIDE, infall_counts, present_counts

warnings.filterwarnings("ignore", message="Mean of empty slice|Degrees of freedom", category=RuntimeWarning)

STYLES = {"parkinson08": ("Parkinson 08", "#1f77b4"),           # legend name, colour
          "benson17": ("Benson 17", "#d95f02"),
          "delos26": ("Delos 26", "#1b9e77")}
SATGEN_COLORS = ("#e7298a", "#7570b3", "#a6761d")
PANELS = ("shmf", "radial", "mah")
NO_RUNS = "no evolution runs measured yet: run_evolution.py, then measure_trees.py"
LABELS = {"A_tidal": r"$A_{\rm tidal}$", "beta_DF": r"$\beta_{\rm DF}$", "release_rate": "release rate"}


def read_trees(params, names, file="measurements.h5", particles=None) -> tuple:
    """(bins, {name: curves}, hosts); every curve has one row per tree. Only
    hosts that have trees under every name are kept."""
    with h5py.File(Path(params["output_dir"]) / file, "r") as f:
        cut = CUTS.index(particles or params["min_particles"])
        first = 2 * cut                                             # mass bin that starts at the cut
        bins = dict(cut=cut, mass_edges=f["canopy_edges"][first:], infall_edges=f["canopy_edges"][2:],
                    radii=f["radii"][:N_INSIDE], z_grid=f["z_grid"][()])
        width, runs = np.diff(bins["mass_edges"]), {}
        for name in names:
            if name not in f or f"canopy/{name}" not in f:
                continue
            full, g = f[name], f[f"canopy/{name}"]
            row = {tree: i for i, tree in enumerate(g["tree"].asstr()[()])}         # put the rows in the order of `full`
            tree = full["tree"].asstr()[()]
            here = np.array([t in row for t in tree])
            order = [row[t] for t in tree[here]]
            now = {key: g[key][()][order].astype(float) for key in ("shmf", "n_within", "n_infall", "n_alive", "mass_left")}
            now.update({key: now[key][:, cut] for key in ("n_within", "n_alive", "mass_left")}, shmf=now["shmf"][..., first:])
            runs[name] = dict(tree=tree[here], host=full["host"][()][here], mah=full["mah_inside"][()][here],
                              shmf=now["shmf"].sum(1) / width, radial=now["n_within"].sum(1),                 # all k
                              **{key: now[key] for key in ("n_infall", "n_alive", "mass_left")})
    if not runs:
        raise ValueError("no measured trees yet; run measure_trees.py (or measure_satgen.py) first")
    hosts = sorted(set.intersection(*(set(run["host"]) for run in runs.values())))
    for name, run in runs.items():
        keep = np.isin(run["host"], hosts)
        runs[name] = dict({key: v[keep] for key, v in run.items()}, edges=bins["infall_edges"])
    return bins, runs, hosts


def read_symphony(params, hosts, bins) -> dict:
    """The same curves for Symphony, one row per host."""
    cut, rows = bins["cut"], dict(shmf=[], radial=[], n_infall=[], n_alive=[], mass_left=[])
    with h5py.File(targets_path(params), "r") as f:
        m_p = float(f.attrs["particle_mass_msun_h"])
        for i in hosts:
            g = f[f"subhalos/{i:02d}"]
            m, x = g["m_z0"][()], g["r_z0"][()] / f["hosts/rvir_z0"][i]
            now = present_counts(m, x, np.ones(len(m), int), g["m_peak"][()], m_p)   # Symphony's k is not known
            rows["shmf"].append(now["shmf"].sum(0)[2 * cut:] / np.diff(bins["mass_edges"]))
            rows["radial"].append(now["n_within"][cut].sum(0))
            direct = ~g["preprocessed"][()].astype(bool)
            for key, value in infall_counts(g["m_infall"][()][direct], g["z_infall_host"][()][direct], m[direct], m_p).items():
                rows[key].append(value if key == "n_infall" else value[cut])
        return dict({key: np.array(v, float) for key, v in rows.items()}, mah=f["hosts/mah"][()][hosts], edges=bins["infall_edges"])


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


def make_rows(bins, n, panels=PANELS, code="Arborist") -> tuple:
    """A figure with `n` rows of panels, the x labels below the last: (figure, [axes of a row])."""
    fig = plt.figure(figsize=(4.1 * len(panels), 0.9 + 4.0 * n))
    grid = fig.add_gridspec(n, 1, hspace=0.1)
    rows = [make_axes(grid[i], bins, panels, code, labels=i == n - 1) for i in range(n)]
    fig.align_ylabels()
    return fig, rows


def make_axes(spec, bins, panels, code, labels=True) -> dict:
    """The axes of one row, {panel: (x, top axes, bottom axes)}, in the cell `spec` of a grid."""
    axes = spec.subgridspec(2, len(panels), height_ratios=[2.6, 1], hspace=0, wspace=0.3).subplots(sharex="col", squeeze=False)
    edges, radii, log_z = bins["mass_edges"], bins["radii"], np.log10(1 + bins["z_grid"])
    out = {}
    for panel, (top, bottom) in zip(panels, axes.T):
        if panel == "shmf":
            x = 0.5 * (edges[1:] + edges[:-1])
            top.set(xlim=(edges[0], edges[-1]), ylim=(0.05, 1000), ylabel=r"$\mathrm{d}N\,/\,\mathrm{d}\log m$")
            bottom.set_xlabel(r"$\log(m\,/\,h^{-1}{\rm M}_\odot)$")
        elif panel == "radial":
            x = radii
            top.set(xlim=(0.05, 1), xscale="log", ylim=(0.12, 500), ylabel=r"$N(<r/R_{\rm vir})$")
            bottom.set_xlabel(r"$r/R_{\rm vir}$")
            bottom.set_xticks([0.1, 1], ["0.1", "1"])
        elif panel in ("infall", "alive"):
            edges = bins["infall_edges"]
            x = 0.5 * (edges[1:] + edges[:-1])
            top.set(xlim=(edges[0], edges[-1]))
            if panel == "infall":
                top.set(ylim=(0.3, 1000), ylabel=r"$\mathrm{d}N\,/\,\mathrm{d}\log m_{\rm acc}$, direct infalls")
            else:
                top.set(ylim=(0, 1.1), ylabel=r"fraction alive at $z=0$")
            bottom.set_xlabel(r"$\log(m_{\rm acc}\,/\,h^{-1}{\rm M}_\odot)$")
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
    if not labels:
        for ax in axes[1]:
            ax.set_xlabel("")
            ax.tick_params(labelbottom=False, which="both")
    return out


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


def compare(params, styles=None, file="measurements.h5", code="Arborist", particles=None):
    """The parameter sets in params.yaml, or the groups of `file` in `styles`,
    {name: (legend name, colour)}, against Symphony in one figure, a row for each."""
    bins, runs, hosts = read_trees(params, styles or params["sets"], file, particles)
    styles = styles or STYLES
    sym = read_symphony(params, hosts, bins)
    fig, rows = make_rows(bins, len(runs), code=code)
    for axes, (name, run) in zip(rows, runs.items()):
        label, color = styles.get(name, (name, "#7b3294"))
        print(f"{label}: {len(run['host'])} trees of {len(hosts)} hosts")
        draw_symphony(axes, sym)
        draw_trees(axes, sym, run, label, color)
        axes["shmf"][1].legend(frameon=False, fontsize=11, loc="upper right")
    return fig


def satgen(params, particles=None):
    """The figure of `compare` for the older SatGen trees, a row for each value of beta_DF."""
    file = "measurements_satgen.h5"
    if not (Path(params["output_dir"]) / file).exists():
        print(f"no {file} yet; run measure_satgen.py")
        return None
    styles = {name: (rf"SatGen, $\beta_{{\rm DF}}={beta:g}$", color)
              for (name, (beta, _)), color in zip(satgen_runs(params).items(), SATGEN_COLORS)}
    return compare(params, styles, file, "SatGen", particles)


def _error(sym, panel) -> np.ndarray:
    """Error on Symphony's curve, from resampling its hosts."""
    n, rng = len(sym["shmf"]), np.random.default_rng(0)
    draws = []
    for _ in range(300):
        pick = rng.integers(0, n, n)
        draws.append(curve({key: v if key == "edges" else v[pick] for key, v in sym.items()}, panel)[0])
    return np.nanstd(draws, axis=0)


def survival(params, names=None, particles=None):
    """What falls in directly and what is left of it at z=0, by default for
    the set used for the evolution runs."""
    names = names or [params["evolution_runs"]["trees_from"]]
    bins, runs, hosts = read_trees(params, names, particles=particles)
    sym = read_symphony(params, hosts, bins)
    print("direct infalls per host, and the fraction alive at z=0, by particles at infall:")
    cuts = ((">300", 0), (">900", 2), (">4700", 5))                          # first mass bin
    for label, run in [("Symphony", sym)] + [(STYLES.get(name, (name,))[0], run) for name, run in runs.items()]:
        infall, alive = run["n_infall"].sum(1), run["n_alive"].sum(1)
        error = infall[:, 0:].sum(1).std() / np.sqrt(len(infall))
        print(f"  {label:13s}" + "   ".join(f"{cut}: {infall[:, i:].sum(1).mean():6.1f}, {alive[:, i:].sum() / infall[:, i:].sum():.3f}"
                                             for cut, i in cuts) + f"   (error on the first: {error:.1f})")
    fig, rows = make_rows(bins, len(runs), ("infall", "alive", "left"))
    for axes, (name, run) in zip(rows, runs.items()):
        draw_symphony(axes, sym)
        draw_trees(axes, sym, run, *STYLES.get(name, (name, "#7b3294")))
        axes["infall"][1].legend(frameon=False, fontsize=11, loc="upper right")
    return fig


def read_evolution(params, particles=None) -> tuple:
    """(bins, {name: curves}, Symphony's curves, {name: settings}) of the
    evolution runs and their reference set, for the trees they have in common."""
    settings, reference = evolution_runs(params), params["evolution_runs"]["trees_from"]
    bins, runs, hosts = read_trees(params, [reference, *settings], particles=particles)
    same = set.intersection(*(set(run["tree"]) for run in runs.values()))
    for name, run in runs.items():
        keep = np.isin(run["tree"], list(same))
        runs[name] = {key: v if key == "edges" else v[keep] for key, v in run.items()}
    return bins, runs, read_symphony(params, hosts, bins), {name: s for name, s in settings.items() if name in runs}


def evolution(params, particles=None):
    """One row of panels per evolution parameter, the others at their reference values."""
    bins, runs, sym, settings = read_evolution(params, particles)
    if not settings:
        print(NO_RUNS)
        return None
    spec, reference, varied = params["evolution_runs"], params["evolution_runs"]["trees_from"], {}
    for key in dict.fromkeys([*(spec.get("grid") or {}), *(spec.get("vary") or {})]):
        chosen = {s[key]: name for name, s in settings.items() if s == {**params["evolution"], key: s[key]}}
        if chosen:
            varied[key] = chosen
    fig, rows = make_rows(bins, len(varied))
    for (key, chosen), axes in zip(varied.items(), rows):
        fiducial = params["evolution"][key]
        values = sorted([*chosen, fiducial])
        draw_symphony(axes, sym)
        for value, color in zip(values, plt.get_cmap("plasma_r")(np.linspace(0.15, 0.9, len(values)))):
            is_reference = value == fiducial
            draw_trees(axes, sym, runs[reference if is_reference else chosen[value]], f"{value}", color,
                       band=is_reference, ls="--" if is_reference else "-")
        axes["shmf"][1].legend(frameon=False, fontsize=10, loc="upper right", title=LABELS.get(key, key),
                               title_fontsize=10)
    return fig


def chi2(run, sym) -> dict:
    """{panel: mean squared distance between the two curves, in errors on Symphony's}."""
    out = {}
    for panel in PANELS:
        error = _error(sym, panel)
        ok = error > 0                                               # the histories are all 1 at z=0
        if panel != "mah":
            ok &= np.sum(sym[panel] > 0, axis=0) >= 10               # at least 10 hosts with something in the bin
        out[panel] = float(np.nanmean(((curve(run, panel)[0] - curve(sym, panel)[0])[ok] / error[ok]) ** 2))
    return out


def rank(params, particles=None):
    """Print every evolution run, best first: chi2 / N against Symphony for the SHMF, the radial
    distribution and the mass history, and their mean, by which the runs are sorted. The points of one
    curve are correlated, so chi2 ranks the runs; it is not a probability."""
    bins, runs, sym, settings = read_evolution(params, particles)
    if not settings:
        print(NO_RUNS)
        return
    print(f"{'chi2':32s}   shmf  radial     mah |  mean")
    rows = [(list(chi2(run, sym).values()), name) for name, run in runs.items()]
    for c, name in sorted(rows, key=lambda row: np.mean(row[0])):
        label = name.split("/")[-1] if "/" in name else f"{name} (reference)"
        print(f"{label:32s} {c[0]:6.1f}  {c[1]:6.1f}  {c[2]:6.1f} | {np.mean(c):5.1f}")


#: f_bound grid of the cumulative distributions, as in Fig. 2 of the SatGen paper (Riley et al.).
FBOUND_GRID = np.linspace(0, 1, 201)


def _cdf(values) -> np.ndarray:
    values = np.sort(values[np.isfinite(values)])
    return np.searchsorted(values, FBOUND_GRID, side="right") / max(len(values), 1)


def fbound(params, names=None, particles=None, file="fbound.h5", change_limits=None):
    """
    f_bound of the dark matter, bound mass at z=0 / mass at infall, for the subhalos of the SHMF
    (inside R_vir at z=0, more than 300 particles today, or `particles`). Made by
    measure_fbound.py; its docstring has the definitions.

    Drawn like the stellar f_bound of the SatGen paper (Fig. 2 of Riley et al.), at the same
    size and scale: one column per parameter set. Top: the cumulative P(<f_bound) of all
    subhalos of all hosts together, Symphony in black, the set in its colour, with a band from
    the 16th to the 84th percentile of the distributions of single trees (Arborist's
    host-to-host scatter: every tree is one possible host). Bottom: Arborist minus Symphony,
    in percentage points. Symphony uses only the hosts with trees; all its masses are Symfind's.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    names = names or list(STYLES)
    with h5py.File(Path(params["output_dir"]) / file, "r") as f:
        m_p = float(f.attrs["particle_mass_msun_h"])
        cut = (particles or params["min_particles"]) * m_p
        names = [n for n in names if n in f]
        hosts = sorted(set.intersection(*(set(f[n]["host"][()]) for n in names)))
        s = f["symphony"]
        keep = (s["m_z0"][()] > cut) & np.isin(s["host"][()], hosts)
        sym = _cdf((s["m_z0"][()] / s["m_infall"][()])[keep])
        runs = {}
        for n in names:
            g = f[n]
            keep = (g["m_z0"][()] > cut) & np.isin(g["host"][()], hosts)
            runs[n] = ((g["m_z0"][()] / g["m_infall"][()])[keep], g["tree"][()][keep])

    fig, ax = plt.subplots(2, len(names), figsize=(7.0, 3.9), sharex=True, sharey="row", squeeze=False,
                           gridspec_kw=dict(height_ratios=[3, 1], hspace=0.08, wspace=0.08))
    for j, n in enumerate(names):
        label, color = STYLES.get(n, (n, "#7b3294"))
        fb, tree = runs[n]
        order = np.argsort(tree, kind="stable")
        groups = np.split(fb[order], np.flatnonzero(np.diff(tree[order])) + 1)
        low, high = np.percentile([_cdf(g) for g in groups if len(g)], [16, 84], axis=0)
        top, bottom = ax[0, j], ax[1, j]
        top.fill_between(FBOUND_GRID, low, high, color=color, alpha=0.15, lw=0)
        top.plot(FBOUND_GRID, sym, color="k", lw=1.5)
        top.plot(FBOUND_GRID, _cdf(fb), color=color, lw=2)
        top.set_title(label, fontsize=12)
        top.legend(handles=[Line2D([], [], color="k", lw=1.5, label="Symphony"),
                            Line2D([], [], color=color, lw=2, label="Arborist"),
                            Patch(color=color, alpha=0.15, lw=0, label=r"$1\sigma$")],
                   frameon=False, fontsize=10, loc="lower right")
        bottom.axhline(0, color="0.6", lw=1)
        bottom.plot(FBOUND_GRID, 100 * (_cdf(fb) - sym), color=color, lw=2)
    ax[0, 0].set(xlim=(0, 1), ylim=(0, 1), ylabel=r"$P(<f_{\rm bound})$")
    ax[1, 0].set_ylabel("Arborist $-$\nSymphony\n[% pts]")
    if change_limits is not None:
        ax[1, 0].set_ylim(*change_limits)
    ax[1, 0].set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax[1, len(names) // 2].set_xlabel(r"$f_{\rm bound} = m\,/\,m_{\rm infall}$")
    fig.align_ylabels(ax[:, 0])
    return fig
