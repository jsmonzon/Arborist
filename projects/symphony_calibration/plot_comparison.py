"""
The standard comparison: one figure per merger-tree calibration, against Symphony.

    python plot_comparison.py

Run measure_trees.py first. Writes comparison_<set>.pdf and .png to
<output_dir>/figures, each with three panels:

- dN/dlog m at z=0;
- N(<r/R_vir) at z=0;
- the host's mass-accretion history, M(z)/M_0.

The subhalos are all those within R_vir of the host at z=0, whatever their
order. (measurements.h5 also has the splashback subhalos and the split by
order k; they are not plotted.) The host mass is the merger tree's own.

Top: the mean over Symphony's hosts (black) and over Arborist's trees
(coloured). The band is Arborist's host-to-host scatter, +/- 1 standard
deviation over all trees of all hosts: every tree is one possible host. The mass
histories are averaged in log M. Bottom: log of the ratio Arborist /
Symphony. Only the Symphony hosts that have trees in every set are used.
Subhalos below 300 particles (grey) are only partly counted, because of the cut
on peak mass.
"""

import argparse
import warnings
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import arborist  # noqa: E402
from common import load_params, targets_path  # noqa: E402

STYLES = {"parkinson08": ("Parkinson 08", "#1f77b4"),           # legend name, colour
          "benson17": ("Benson 17", "#d95f02"),
          "delos26": ("Delos 26", "#1b9e77")}
PANELS = ("shmf", "radial", "mah")


def read_trees(params, names) -> tuple:
    """(bins, {name: curves}, hosts); every curve has one row per tree. Only
    hosts that have trees under every name are kept."""
    with h5py.File(Path(params["output_dir"]) / "measurements.h5", "r") as f:
        bins = {key: f[key][()] for key in ("mass_edges", "radii", "z_grid")}
        inside = bins["radii"] < 1 + 1e-9
        bins["radii"] = bins["radii"][inside]
        runs = {name: dict(host=f[name]["host"][()], tree=f[name]["tree"].asstr()[()],
                           shmf=f[name]["shmf"][:, 0].sum(1) / np.diff(bins["mass_edges"]),        # all k
                           radial=f[name]["n_within"][()].sum(1)[:, inside].astype(float),
                           mah=f[name]["mah"][()])
                for name in names if name in f}
    if not runs:
        raise SystemExit("no measured trees yet; run measure_trees.py first")
    hosts = sorted(set.intersection(*(set(run["host"]) for run in runs.values())))
    for name, run in runs.items():
        keep = np.isin(run["host"], hosts)
        runs[name] = {key: v[keep] for key, v in run.items()}
    return bins, runs, hosts


def read_symphony(params, hosts, bins) -> dict:
    """The same curves for Symphony, one row per host."""
    a, edges = params["analysis"], bins["mass_edges"]
    rows = dict(shmf=[], radial=[])
    with h5py.File(targets_path(params), "r") as f:
        m_p = float(f.attrs["particle_mass_msun_h"])
        for i in hosts:
            g = f[f"subhalos/{i:02d}"]
            m, x = g["m_z0"][()], g["r_z0"][()] / f["hosts/rvir_z0"][i]
            keep = (g["m_peak"][()] > a["mpeak_min_particles"] * m_p) & (m > a["mz0_min_particles"] * m_p) & (x < 1)
            rows["shmf"].append(np.histogram(np.log10(m[keep]), edges)[0] / np.diff(edges))
            rows["radial"].append(np.searchsorted(np.sort(x[keep]), bins["radii"], side="right"))
        return dict({key: np.array(v, float) for key, v in rows.items()}, mah=f["hosts/mah"][()][hosts])


def curve(rows, panel) -> tuple:
    """(mean, mean - 1 std, mean + 1 std) over the rows. Histories are
    stored as log10 M/M_0 and averaged that way."""
    mean, std = np.nanmean(rows, axis=0), np.nanstd(rows, axis=0)
    out = mean, mean - std, mean + std
    return tuple(10**y for y in out) if panel == "mah" else out


def make_axes(bins, panels=PANELS):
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
        else:
            x = log_z
            top.set(xlim=(0, log_z[-1]), ylim=(8e-3, 1.5), ylabel=r"$M(z)\,/\,M_0$")
            bottom.set_xlabel(r"$\log(1+z)$")
        top.set_yscale("log")
        bottom.axhline(0, color="k", lw=1.3)
        bottom.set_ylim(-0.4, 0.4)
        out[panel] = x, top, bottom
    axes[1, 0].set_ylabel(r"$\log\left(\frac{\rm Arborist}{\rm Symphony}\right)$")
    return fig, out


def draw_symphony(axes, sym):
    for panel, (x, top, _) in axes.items():
        top.plot(x, curve(sym[panel], panel)[0], color="k", lw=1.6, marker="" if panel == "mah" else "o", ms=3.5,
                 zorder=5, label="Symphony")


def draw_trees(axes, sym, run, label, color, band=True, **line):
    line = dict(dict(lw=1.8), **line)
    for panel, (x, top, bottom) in axes.items():
        mean, low, high = curve(run[panel], panel)
        reference = curve(sym[panel], panel)[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = [np.log10(np.maximum(y, 1e-9) / reference) for y in (mean, low, high)]
        ratio = [np.where((reference > 0) & (mean > 0), y, np.nan) for y in ratio]
        top.plot(x, np.where(mean > 0, mean, np.nan), color=color, label=label, **line)
        bottom.plot(x, ratio[0], color=color, **line)
        if band:
            top.fill_between(x, np.maximum(low, 1e-9), high, color=color, alpha=0.2, lw=0)
            bottom.fill_between(x, ratio[1], ratio[2], color=color, alpha=0.2, lw=0)


def save(fig, params, name):
    out = Path(params["output_dir"]) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.align_ylabels()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"wrote {out / name}.pdf and .png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default=None, help="settings file (default: params.yaml)")
    args = ap.parse_args()

    params = load_params(args.params)
    bins, runs, hosts = read_trees(params, params["sets"])
    sym = read_symphony(params, hosts, bins)
    warnings.filterwarnings("ignore", category=RuntimeWarning)         # redshifts no history reaches
    arborist.use_style()
    print(f"{len(hosts)} hosts; mean number of subhalos within R_vir: Symphony {sym['radial'][:, -1].mean():.1f}")
    for name, run in runs.items():
        label, color = STYLES.get(name, (name, "#7b3294"))
        n = run["radial"][:, -1]
        print(f"  {label}: {n.mean():.1f} +/- {n.std():.1f} ({len(n)} trees)")
        fig, axes = make_axes(bins)
        draw_symphony(axes, sym)
        draw_trees(axes, sym, run, label, color)
        axes["shmf"][1].legend(frameon=False, fontsize=11, loc="upper right")
        save(fig, params, f"comparison_{name}")


if __name__ == "__main__":
    main()
