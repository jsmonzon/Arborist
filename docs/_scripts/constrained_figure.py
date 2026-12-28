"""
Constrained merger trees against brute force: the Validation figure.

    python docs/_scripts/constrained_figure.py [DATA_DIR]

DATA_DIR holds the pickles of the 2026-12 brute-force run (default
``local_data/benchmarks/constrained``, not in the repository): a
1e12 Msun/h host at z = 0, a 1e11 Msun/h satellite forced in at z = 0.5,
against unconstrained trees in which a satellite of 0.8-1.25 x 1e11 fell in
at 0.4 < z < 0.6.

* ``mainbranch_*``: 6,000 unconstrained host main branches (cheap), every
  satellite in the selection window and the host mass just after it fell in.
* ``unconstrained_*``: 2,140 whole unconstrained trees; 151 have such a
  satellite.
* ``constrained_*``: 220 constrained trees.
"""
import glob
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ks_2samp

import arborist.visualization as viz

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "local_data",
                                                           "benchmarks", "constrained")
OUT = os.path.join(HERE, "..", "_static", "validation", "constrained_vs_bruteforce.png")
M_SAT, Z_SAT = 1e11, 0.5
MASS_WINDOW, Z_WINDOW = (0.8, 1.25), (0.4, 0.6)


def load(kind):
    rows = []
    for f in sorted(glob.glob(os.path.join(DATA, f"{kind}_*.pkl"))):
        rows += pickle.load(open(f, "rb"))["rows"]
    return rows


mb, full, con = load("mainbranch"), load("unconstrained"), load("constrained")
m_bf = np.array([r["sat_mass"] for r in mb])
z_bf = np.array([r["sat_z"] for r in mb])
host_bf = np.array([r["pre_merger_host"] for r in mb])   # just after the infall, satellite included
host_c = np.array([r["pin"] for r in con])               # the same, as drawn for each constrained tree

viz.use_style()
fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), constrained_layout=True)

ax = axes[0]
ax.add_patch(plt.Rectangle((Z_WINDOW[0], MASS_WINDOW[0]), np.diff(Z_WINDOW)[0],
                           np.diff(MASS_WINDOW)[0], color="0.9", lw=0, zorder=0))
ax.scatter(z_bf, m_bf / M_SAT, s=10, color="k", alpha=0.5, lw=0,
           label=f"brute force: {len(m_bf)} satellites in the window")
ax.scatter([Z_SAT], [1.0], s=160, marker="*", color="C3", zorder=5,
           label=f"constrained: all {len(con)} trees")
ax.set(xlabel="satellite accretion redshift", ylabel=r"satellite accretion mass [$10^{11}\,M_\odot/h$]",
       xlim=(0.38, 0.62), ylim=(0.75, 1.4))
ax.legend(frameon=False, loc="upper left", fontsize=10)

ax = axes[1]
for x, col, lab in ((host_bf, "k", "brute force"), (host_c, "C3", "constrained")):
    xs = np.sort(x)
    ax.step(xs, np.arange(1, len(xs) + 1) / len(xs), where="post", color=col, lw=2, label=lab)
ax.set(xscale="log", xlabel=r"host mass just after the infall [$M_\odot/h$]",
       ylabel="cumulative fraction", title=f"KS p = {ks_2samp(host_bf, host_c).pvalue:.2f}")
ax.legend(frameon=False, loc="upper left", fontsize=10)

ax = axes[2]
a = np.array([r["z50"] for r in full], float)
b = np.array([r["z50"] for r in con], float)
a, b = a[np.isfinite(a)], b[np.isfinite(b)]
for x, col, lab in ((a, "k", f"brute force ({len(a)} trees)"), (b, "C3", f"constrained ({len(b)})")):
    xs = np.sort(x)
    ax.step(xs, np.arange(1, len(xs) + 1) / len(xs), where="post", color=col, lw=2, label=lab)
ax.set(xlabel=r"host half-mass redshift $z_{50}$", ylabel="cumulative fraction",
       title=f"KS p = {ks_2samp(a, b).pvalue:.2f}")
ax.legend(frameon=False, loc="lower right", fontsize=10)

fig.savefig(OUT, dpi=150, bbox_inches="tight")
print("wrote", OUT)
