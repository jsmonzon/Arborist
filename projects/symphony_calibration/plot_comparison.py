"""
The standard comparison figures: every parameter set against Symphony.

    python plot_comparison.py                 # medians
    python plot_comparison.py --stat mean     # means +/- 1 standard deviation

Run measure_trees.py first. Three figures:

- comparison_shmf: dN/dlog m at z=0;
- comparison_radial: N(<r/R_vir) at z=0;
- comparison_mah: the host's M(z)/M_0.

The subhalos are all those within R_vir of the host at z=0, whatever their
order. (measurements.h5 also has the splashback subhalos and the split by
order k; they are not plotted here.) The host mass is the merger tree's own.

Top: the median over trees, and over hosts for Symphony; the band is
Symphony's 16th-84th percentile range from host to host. Bottom: log of the
ratio Symphony / model; the band is the error on Symphony's median, from
resampling its hosts. Only the Symphony hosts that have trees in every set
are used. Subhalos below 300 particles (grey) are only partly counted,
because of the cut on peak mass.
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

PURPLE = "#800080"                                                   # Symphony
STYLES = {"parkinson08": ("Parkinson 08", "#1f77b4", "-"),           # legend name, colour, line
          "benson17": ("Benson 17", "#d95f02", "--"),
          "delos26": ("Delos 26", "#1b9e77", "-.")}


def read_sets(params) -> tuple:
    """(bins, {set: curves}, hosts); every curve has one row per tree."""
    with h5py.File(Path(params["output_dir"]) / "measurements.h5", "r") as f:
        bins = {key: f[key][()] for key in ("mass_edges", "radii", "z_grid")}
        inside = bins["radii"] < 1 + 1e-9
        bins["radii"] = bins["radii"][inside]
        sets = {name: dict(host=f[name]["host"][()],
                           shmf=f[name]["shmf"][:, 0].sum(1) / np.diff(bins["mass_edges"]),        # all k
                           radial=f[name]["n_within"][()].sum(1)[:, inside].astype(float),
                           mah=f[name]["mah"][()])
                for name in params["sets"] if name in f}
    hosts = sorted(set.intersection(*(set(s["host"]) for s in sets.values())))
    for name, s in sets.items():
        keep = np.isin(s["host"], hosts)
        sets[name] = {key: v[keep] for key, v in s.items()}
    return bins, sets, hosts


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


def center(rows, stat):
    return np.nanmedian(rows, axis=0) if stat == "median" else np.nanmean(rows, axis=0)


def band(rows, stat):
    if stat == "median":
        return np.nanpercentile(rows, [16, 84], axis=0)
    mean, std = np.nanmean(rows, axis=0), np.nanstd(rows, axis=0)
    return mean - std, mean + std


def figure(x, sym, sets, key, stat):
    """One figure; returns (figure, top axes, bottom axes)."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(4.4, 4.9), sharex=True,
                                      gridspec_kw=dict(height_ratios=[2.6, 1], hspace=0))

    def log(rows):                                    # log10 of the central curve; the histories already are logs
        y = center(rows, stat)
        with np.errstate(divide="ignore"):
            return y if key == "mah" else np.where(y > 0, np.log10(y), np.nan)

    low, high = band(sym[key], stat)
    if key == "mah":
        low, high = 10**low, 10**high
    log_sym = log(sym[key])
    top.fill_between(x, np.maximum(low, 1e-4), high, color=PURPLE, alpha=0.18, lw=0)
    top.plot(x, 10**log_sym, color=PURPLE, marker="*", ms=6.5, lw=1.3, markevery=8 if key == "mah" else 1, label="Symphony")
    picks = np.random.default_rng(0).integers(0, len(sym[key]), (300, len(sym[key])))
    error = np.nanstd([log(sym[key][p]) for p in picks], axis=0)
    ok = np.isfinite(log_sym)
    bottom.fill_between(x[ok], -error[ok], error[ok], color=PURPLE, alpha=0.18, lw=0)
    bottom.axhline(0, color=PURPLE, lw=1)
    for name, s in sets.items():
        label, color, line = STYLES.get(name, (name, None, "-"))
        y = log(s[key])
        drawn, = top.plot(x, 10**y, color=color, ls=line, lw=1.6, label=label)
        bottom.plot(x, log_sym - y, color=drawn.get_color(), ls=line, lw=1.6)
    top.set_yscale("log")
    bottom.set(ylim=(-0.4, 0.4), ylabel=r"$\log\left(\frac{\rm Symphony}{\rm model}\right)$")
    top.legend(frameon=False, fontsize=10, loc=dict(shmf="upper right", radial="upper left", mah="lower left")[key])
    return fig, top, bottom


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stat", choices=("median", "mean"), default="median")
    ap.add_argument("--params", default=None, help="settings file (default: params.yaml)")
    args = ap.parse_args()

    params = load_params(args.params)
    bins, sets, hosts = read_sets(params)
    sym = read_symphony(params, hosts, bins)
    edges, radii, z = bins["mass_edges"], bins["radii"], bins["z_grid"]
    sets = {name: sets[name] for name in params["sets"] if name in sets}         # in the order of params.yaml
    print(f"{len(hosts)} hosts; subhalos within R_vir ({args.stat}): Symphony {center(sym['radial'], args.stat)[-1]:.1f}")
    for name, s in sets.items():
        print(f"  {name}: {center(s['radial'], args.stat)[-1]:.1f} ({len(s['host'])} trees)")

    warnings.filterwarnings("ignore", category=RuntimeWarning)         # bins where every median is zero
    arborist.use_style()
    out = Path(params["output_dir"]) / "figures"
    out.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.align_ylabels()
        path = out / f"comparison_{name}{'' if args.stat == 'median' else '_mean'}"
        for ext in ("pdf", "png"):
            fig.savefig(f"{path}.{ext}", bbox_inches="tight", dpi=300)
        plt.close(fig)
        print(f"wrote {path}.pdf and .png")

    fig, top, bottom = figure(0.5 * (edges[1:] + edges[:-1]), sym, sets, "shmf", args.stat)
    for ax in (top, bottom):
        ax.axvspan(edges[0], edges[2], color="0.92", lw=0, zorder=0)
    top.set(ylim=(0.3, 500), xlim=(edges[0], edges[-1]), ylabel=r"$\mathrm{d}N\,/\,\mathrm{d}\log m$")
    top.text(0.5 * (edges[0] + edges[2]), 0.42, "$<300$ particles", rotation=90, fontsize=9, color="0.35", ha="center", va="bottom")
    bottom.set_xlabel(r"$\log(m\,/\,h^{-1}{\rm M}_\odot)$")
    save(fig, "shmf")

    fig, top, bottom = figure(radii, sym, sets, "radial", args.stat)
    top.set(ylim=(0.3, 500), xlim=(0.05, 1), xscale="log", ylabel=r"$N(<r/R_{\rm vir})$")
    bottom.set_xlabel(r"$r/R_{\rm vir}$")
    bottom.set_xticks([0.1, 1], ["0.1", "1"])
    save(fig, "radial")

    fig, top, bottom = figure(np.log10(1 + z), sym, sets, "mah", args.stat)
    top.set(ylim=(8e-3, 1.5), xlim=(0, np.log10(1 + z[-1])), ylabel=r"$M(z)\,/\,M_0$")
    bottom.set_xlabel(r"$\log(1+z)$")
    save(fig, "mah")


if __name__ == "__main__":
    main()
