"""
The effect of each evolution parameter, against Symphony.

    python plot_evolution.py

Run run_evolution.py and measure_trees.py first. Writes one figure per parameter
in `evolution_runs: vary` (params.yaml), evolution_<parameter>.pdf and .png, with
two panels: dN/dlog m and N(<r/R_vir) at z=0. (The host's mass-accretion history
does not depend on the evolution.) Lines run from light to dark with increasing
value; the reference, the settings every other run differs from, is dashed and has
the band, its host-to-host scatter. Symphony is the mean of its hosts, in black.
See plot_comparison.py for the definitions.

Also prints, for every run including those of the `grid`, the mean number of
subhalos within R_vir and chi2 / N against Symphony's means (dN/dlog m above
300 particles and N(<r/R_vir)), with the error on Symphony's mean. The
points of one curve are correlated, so use it to rank runs, not as a probability.
"""

import argparse
import warnings

import matplotlib.pyplot as plt
import numpy as np

import arborist
from common import evolution_runs, load_params
from plot_comparison import draw_symphony, draw_trees, make_axes, read_symphony, read_trees, save

LABELS = {"A_tidal": r"$A_{\rm tidal}$", "beta_DF": r"$\beta_{\rm DF}$", "merger_crit": "merger_crit",
          "release_on_host_termination": "release on\nhost termination"}


def chi2(run, sym) -> float:
    """Mean squared distance between the two means, in errors on Symphony's mean."""
    total = []
    for key, first in (("shmf", 2), ("radial", 0)):                 # the first two mass bins are below 300 particles
        s, y = sym[key][:, first:], run[key].mean(0)[first:]
        error = s.std(0, ddof=1) / np.sqrt(len(s))
        ok = np.sum(s > 0, axis=0) >= 10                             # at least 10 hosts with something in the bin
        total += [((y - s.mean(0)) / error)[ok] ** 2]
    return float(np.mean(np.concatenate(total)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default=None, help="settings file (default: params.yaml)")
    args = ap.parse_args()

    params = load_params(args.params)
    spec, settings = params["evolution_runs"], evolution_runs(params)
    reference = spec["trees_from"]
    bins, runs, hosts = read_trees(params, [reference, *settings])
    settings = {name: s for name, s in settings.items() if name in runs}
    sym = read_symphony(params, hosts, bins)
    same = set.intersection(*(set(run["tree"]) for run in runs.values()))        # the same trees in every run
    runs = {name: {key: v[np.isin(run["tree"], list(same))] for key, v in run.items()} for name, run in runs.items()}
    print(f"{len(hosts)} hosts; mean number of subhalos within R_vir: Symphony {sym['radial'][:, -1].mean():.1f}")
    for name in [reference, *settings]:
        run = runs[name]
        print(f"  {name}: {run['radial'][:, -1].mean():.1f}, chi2/N {chi2(run, sym):.2f} ({len(run['host'])} trees)")

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    arborist.use_style()
    for key in spec["vary"]:
        fiducial = params["evolution"][key]
        chosen = {s[key]: name for name, s in settings.items() if s == {**params["evolution"], key: s[key]}}
        if not chosen:
            continue
        values = sorted([*chosen, fiducial])
        colors = plt.get_cmap("plasma_r")(np.linspace(0.15, 0.9, len(values)))
        fig, axes = make_axes(bins, ("shmf", "radial"))
        draw_symphony(axes, sym)
        for value, color in zip(values, colors):
            is_reference = value == fiducial
            draw_trees(axes, sym, runs[reference if is_reference else chosen[value]], f"{value}", color,
                       band=is_reference, ls="--" if is_reference else "-")
        axes["shmf"][1].legend(frameon=False, fontsize=10, loc="upper right", title=LABELS.get(key, key),
                               title_fontsize=10)
        save(fig, params, f"evolution_{key}")


if __name__ == "__main__":
    main()
