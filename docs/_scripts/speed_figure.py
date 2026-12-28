"""
Arborist vs SatGen: time per tree against leaf-mass resolution.

    python docs/_scripts/speed_figure.py

Measured points only, from the benchmark ladders of 2026-12-19 (one tree
per point, a 1e12 Msun host at z = 0, one core of the same 2-core Linux
VM, the leaf mass equal to the disruption floor):

* SatGen: the public shergreen/SatGen code (TreeGen_Sub.py, SubEvo.py).
* Arborist: commit 786bb61 (after the speed-up), PhysicsConfig.satgen().
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import arborist.visualization as viz

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "_static", "validation", "speed.png")

# log10 psi, grow [s], evolve [s]
SATGEN = np.array([(-2.0, 0.17, 0.16), (-2.5, 0.44, 0.76), (-3.0, 1.24, 2.21),
                   (-3.5, 3.79, 7.61), (-4.0, 10.98, 22.23)])
ARBORIST = np.array([(-2.0, 0.07, 0.13), (-3.0, 0.34, 0.53), (-3.5, 0.97, 1.27),
                     (-4.0, 2.69, 3.34)])

viz.use_style()
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, constrained_layout=True)
for ax, col, title in ((axes[0], 1, "growing the tree"), (axes[1], 2, "evolving it")):
    for data, label, style in ((SATGEN, "SatGen", dict(color="0.4", marker="s", ls="--")),
                               (ARBORIST, "Arborist", dict(color="C0", marker="o", ls="-"))):
        ax.plot(10.0 ** data[:, 0], data[:, col], label=label, ms=6, **style)
    ax.set(xscale="log", yscale="log", title=title,
           xlabel=r"leaf mass and disruption floor, $\psi = m/M_{\rm host}$")
    ax.invert_xaxis()
axes[0].set_ylabel("time per tree [s]")
axes[0].legend(frameon=False, loc="upper left")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=150, bbox_inches="tight")
print("wrote", OUT)
