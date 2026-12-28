"""
Compare Arborist grid points with the Symphony targets.

    python compare.py --stage 1                  # score every finished point
    python compare.py --stage 2 --plot 12        # also plot point 12 against Symphony

The same cuts are applied to both (params.yaml `analysis`):

- sample: subhalos that fell into the host with peak mass above
  `mpeak_min_particles` particles;
- direct infall: members of the sample that fell in on their own, not
  inside a larger subhalo (Arborist order 1; Symphony subhalos not flagged
  as preprocessed). Arborist's higher orders include every halo that ever
  merged into a group, many gone before the group reached the host, while
  Symphony lists only objects that still existed when they crossed the
  host's virial radius. So "everything that fell in" is compared for
  direct infall only;
- z=0 population: members of the sample (every order) with a bound mass
  above `mz0_min_particles` particles at z=0 and within `r_max_rvir` host
  virial radii.

Statistics, each averaged over hosts (Symphony) or over hosts and trees
(Arborist). The score of a grid point uses only the first two; the others
are printed next to it as checks:

- `shmf_z0`: N(> m_z0 / M_host) of the z=0 population;
- `radial`: N(< r / R_vir) / N of the z=0 population;
- `mah`: log10 M(z)/M(0) of the host;
- `shmf_infall`: N(> m_peak / M_host) of direct infall, surviving or
  not;
- `n_infall`, `m_infall`: number of direct infalls, and their summed peak
  mass in units of M_host;
- `shmf_peak`: N(> m_peak / M_host) of the z=0 population;
- `n_z0`: number of subhalos in the z=0 population;
- `f_stripped`: 1 - sum(m_z0) / sum(m_peak) over direct infall (disrupted
  and merged subhalos count with m_z0 = 0).

Each statistic gets a chi-square per bin, using the host-to-host scatter
of both sides divided by their sample sizes. The score of a point is the
sum of the per-bin-averaged chi-squares of `shmf_z0` and `radial`. Stage 2 is scored twice: raw
Arborist, and with subhalos flagged as artificially disrupted (Green, van
den Bosch & Jiang 2021) counted as disrupted, the way an N-body
simulation would lose them.
"""

from __future__ import annotations

import argparse
import os
import glob
import json
from pathlib import Path

import h5py
import numpy as np

from common import grid_points, linspace, load_params, mpeak_cut, stage_dir, targets_path

STATS = ("shmf_z0", "radial", "mah", "shmf_infall", "shmf_peak", "f_stripped",
         "n_infall", "m_infall", "n_z0")
FIT_STATS = ("shmf_z0", "radial")                    # the score of a grid point
CHECKS = ("n_infall", "m_infall", "n_z0", "f_stripped")  # printed as values


def host_stats(m_peak, m_z0, r_z0, direct, m_host, r_host, mah, cuts) -> dict:
    """All statistics for one host (or one tree). `direct` marks the subhalos
    that fell in on their own rather than inside a larger subhalo."""
    sample = m_peak > cuts["mpeak"]
    infall = sample & direct
    alive = sample & (m_z0 > cuts["mz0"]) & (r_z0 < cuts["r_max"] * r_host)
    x_bins = 10.0 ** cuts["mass_ratio_bins"]
    cum = lambda v: (v[:, None] > x_bins[None, :]).sum(axis=0)  # noqa: E731
    r = np.sort(r_z0[alive] / r_host)
    radial = np.searchsorted(r, cuts["radius_bins"], side="right") / max(len(r), 1)
    total = m_peak[infall].sum()
    return dict(
        mah=mah,
        shmf_infall=cum(m_peak[infall] / m_host),
        shmf_peak=cum(m_peak[alive] / m_host),
        shmf_z0=cum(m_z0[alive] / m_host),
        radial=radial if len(r) else np.full(len(cuts["radius_bins"]), np.nan),
        n_infall=np.array([infall.sum()]),
        m_infall=np.array([total / m_host]),
        n_z0=np.array([alive.sum()]),
        f_stripped=np.array([1.0 - m_z0[infall].sum() / total if total > 0 else np.nan]),
    )


def cuts_for(params, particle_mass) -> dict:
    a = params["analysis"]
    return dict(mpeak=mpeak_cut(params, particle_mass), mz0=a["mz0_min_particles"] * particle_mass,
                r_max=a["r_max_rvir"], mass_ratio_bins=linspace(a["mass_ratio_bins"]),
                radius_bins=linspace(a["radius_bins"]))


def symphony_stats(params) -> tuple:
    with h5py.File(targets_path(params), "r") as f:
        if f.attrs["finder"] != params["finder"]:
            raise SystemExit(f"targets.h5 was made with {f.attrs['finder']}, params.yaml says "
                             f"{params['finder']}: rerun extract_targets.py")
        cuts = cuts_for(params, float(f.attrs["particle_mass_msun_h"]))
        per_host = []
        for i, mah in enumerate(f["hosts/mah"][:]):
            g = f[f"subhalos/{i:02d}"]
            per_host.append(host_stats(g["m_peak"][:], g["m_z0"][:], g["r_z0"][:], ~g["preprocessed"][:],
                                       float(f["hosts/mvir_z0"][i]), float(f["hosts/rvir_z0"][i]), mah, cuts))
    return per_host, cuts


def arborist_stats(files, cuts, artificial: bool) -> list:
    """Statistics of every tree in a grid point's summary files."""
    per_tree = []
    for path in files:
        d = np.load(path)
        for t in range(len(d["mah"])):
            sel = d["sub_tree"] == t
            m_z0 = np.nan_to_num(d["sub_m_z0"][sel], nan=0.0)
            if artificial:
                m_z0 = np.where(d["sub_artificially_disrupted"][sel], 0.0, m_z0)
            per_tree.append(host_stats(d["sub_m_peak"][sel], m_z0, d["sub_r_z0"][sel],
                                       d["sub_order"][sel] == 1,
                                       float(d["host_mvir_z0"][t]), float(d["host_rvir_z0"][t]),
                                       d["mah"][t], cuts))
    return per_tree


def summarize(per_unit) -> dict:
    out = {}
    for name in STATS:
        a = np.array([u[name] for u in per_unit], float)
        out[name] = (np.nanmean(a, axis=0), np.nanstd(a, axis=0), np.sum(np.isfinite(a), axis=0))
    return out


def score(sym, arb, stages=FIT_STATS) -> dict:
    """Per-bin-averaged chi-square of each statistic."""
    result = {}
    for name in stages:
        (ms, ss, ns), (ma, sa, na) = sym[name], arb[name]
        var = ss**2 / np.maximum(ns, 1) + sa**2 / np.maximum(na, 1)
        ok = np.isfinite(ms) & np.isfinite(ma) & (var > 0)
        result[name] = float(np.mean((ms[ok] - ma[ok]) ** 2 / var[ok])) if ok.any() else np.nan
    return result


def plot(params, stage, point, sym, arb, arb_ad, cuts, out):
    import os

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = os.path.expanduser("~/Research/SatGen/notebooks/paper1/paper.mplstyle")
    if os.path.exists(style):
        plt.style.use(style)
    z = linspace(params["analysis"]["z_grid"])
    x = cuts["mass_ratio_bins"]
    panels = [("mah", z, "redshift $z$", r"$\log_{10} M(z)/M_0$", False),
              ("shmf_infall", x, r"$\log_{10} m_{\rm peak}/M_{\rm host}$, direct infall", r"$N(>)$", True),
              ("shmf_peak", x, r"$\log_{10} m_{\rm peak}/M_{\rm host}$", r"$N(>)$", True),
              ("shmf_z0", x, r"$\log_{10} m_{z=0}/M_{\rm host}$", r"$N(>)$", True),
              ("radial", cuts["radius_bins"], r"$r/R_{\rm vir}$", r"$N(<r)/N$", False)]
    fig, axes = plt.subplots(1, 6, figsize=(26, 4.2))
    for ax, (name, xs, xl, yl, logy) in zip(axes, panels):
        for stats, color, label in ((sym, "k", "Symphony"), (arb, "C0", "Arborist"),
                                    (arb_ad, "C3", "Arborist, art. disruption")):
            if stats is None:
                continue
            m, s, _ = stats[name]
            ax.plot(xs, m, color=color, label=label)
            ax.fill_between(xs, m - s, m + s, color=color, alpha=0.15, lw=0)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        if logy:
            ax.set_yscale("log")
    for stats, color in ((sym, "k"), (arb, "C0"), (arb_ad, "C3")):
        if stats is not None:
            m, s, _ = stats["f_stripped"]
            axes[5].errorbar([{"k": 0, "C0": 1, "C3": 2}[color]], m, s, fmt="o", color=color)
    axes[5].set_xticks([0, 1, 2], ["Symphony", "Arborist", "Arb. AD"])
    axes[5].set_ylabel("stripped mass fraction")
    axes[0].legend(fontsize=9)
    fig.suptitle(f"stage {stage}, point {point}: {json.dumps(grid_points(params, stage)[point])}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, choices=(1, 2), required=True)
    ap.add_argument("--plot", type=int, default=None, help="grid point to plot against Symphony")
    args = ap.parse_args(argv)

    params = load_params(os.environ.get('SYMCAL_PARAMS'))
    sym_units, cuts = symphony_stats(params)
    sym = summarize(sym_units)
    stats = FIT_STATS
    points = grid_points(params, args.stage)
    rows = []
    for k, point in enumerate(points):
        files = sorted(glob.glob(str(stage_dir(params, args.stage, k) / "host_*.npz")))
        if not files:
            continue
        arb = summarize(arborist_stats(files, cuts, artificial=False))
        varied = {name: point[name] for name in sorted(params[f"stage{args.stage}"]["grid"])}
        row = dict(point=k, n_hosts=len(files), **varied, **score(sym, arb, stats),
                   **{name: float(arb[name][0][0]) for name in CHECKS})
        if args.stage == 2:
            arb_ad = summarize(arborist_stats(files, cuts, artificial=True))
            row.update({f"{n}_ad": v for n, v in score(sym, arb_ad, stats).items()})
            row["total_ad"] = float(np.nansum([row[f"{n}_ad"] for n in stats]))
        row["total"] = float(np.nansum([row[n] for n in stats]))
        rows.append(row)
    if not rows:
        print("no finished grid points yet")
        return

    out_dir = Path(params["output_dir"]) / f"stage{args.stage}"
    key = "total_ad" if args.stage == 2 else "total"
    rows.sort(key=lambda r: r[key])
    (out_dir / "scores.json").write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} points scored, best first (score: {key}, from {' + '.join(FIT_STATS)})")
    columns = list(rows[0])
    print("".join(f"{c:>11s}" for c in columns))
    values = {name: float(sym[name][0][0]) for name in CHECKS}
    for r in [dict(values, point="Symphony", n_hosts=len(sym_units))] + rows:
        print("".join(f"{r[c]:11.3f}" if isinstance(r.get(c), float) else f"{r.get(c, ''):>11}" for c in columns))

    if args.plot is not None:
        files = sorted(glob.glob(str(stage_dir(params, args.stage, args.plot) / "host_*.npz")))
        arb = summarize(arborist_stats(files, cuts, artificial=False))
        arb_ad = summarize(arborist_stats(files, cuts, artificial=True)) if args.stage == 2 else None
        plot(params, args.stage, args.plot, sym, arb, arb_ad, cuts, out_dir / f"point_{args.plot:04d}.png")


if __name__ == "__main__":
    main()
