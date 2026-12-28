"""
Make the figures on the Analysis and plotting page.

    python docs/_scripts/analysis_figures.py [path/to/cluster_evolved.h5] [--no-map]

Every figure uses the Arborist style (``viz.use_style()``) and the docs'
reference halo: the cluster host of the cluster-lensing project,
Mvir = 1.8e15 Msun/h at z0 = 0.439 in Bolshoi-Planck, default physics.

* Population figures (host growth, mass functions, radial distribution, one
  subhalo's history, the surface-density map) come from the saved 1e-6 run
  (156,039 subhalos). Loading it takes ~4 minutes and ~2 GB of memory.
* The merger-tree diagram (``plot_merger_tree``) would be unreadable at
  1e-6, so it uses the same host grown here at psi = 1e-3 (a few hundred
  subhalos, seconds).

A pickle of the loaded 1e-6 tree (``.pkl``) is accepted too, to skip the
slow load when remaking figures.
"""
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import arborist.visualization as viz
from arborist import PhysicsConfig, ResolutionConfig, Status, Tree, build_cosmology, grow_tree

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "_static", "analysis")
os.makedirs(OUT, exist_ok=True)
DEFAULT_RUN = os.path.join(  # Sebastian's private projects/ folder (gitignored)
    HERE, "..", "..", "projects", "cluster_lensing", "data", "cluster_3",
    "cluster_lgM15.26_z0.439_lgpsi-6.0_seed20261220_evolved.h5")

# The reference cluster: the defaults of projects/cluster_single_tree.
MVIR, Z0, SEED = 1.8e15, 0.439, 20261220
BOLSHOIP = dict(h=0.678, Om0=0.307, Ob0=0.048, sigma8=0.823, ns=0.96)

viz.use_style()


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name, flush=True)


# ---- the same host at psi = 1e-3: figures that draw every branch -------------
cosmology = build_cosmology(**BOLSHOIP)
m_floor = 1e-3 * MVIR
small = grow_tree(cosmology, MVIR, ResolutionConfig(leaf_mass_resolution=m_floor,
                                                     disruption_mass_resolution=m_floor),
                  seed=SEED, z0=Z0)
small.evolve(physics=PhysicsConfig(), seed=SEED + 1, ad_seed=SEED + 2)  # fixed: the same figure every time
print(f"psi=1e-3 tree: {len(small)} subhalos", flush=True)

fig, ax = plt.subplots(figsize=(6, 5))
viz.plot_merger_tree(small, ax=ax)
ax.set_title(r"cluster host, leaf mass $10^{-3}\,M_{\rm vir}$")
save(fig, "draw.png")

# ---- the 1e-6 run: population figures -------------------------------------
args = [a for a in sys.argv[1:] if not a.startswith("--")]
path = args[0] if args else DEFAULT_RUN
t0 = time.perf_counter()
if path.endswith(".pkl"):
    import pickle

    sys.setrecursionlimit(100000)
    with open(path, "rb") as f:
        tree = pickle.load(f)
else:
    tree = Tree.load(path)
print(f"loaded {len(tree)} subhalos in {time.perf_counter() - t0:.0f} s", flush=True)
M = tree.host.z0_mass

fig, ax = plt.subplots(figsize=(5.5, 4.5))
viz.plot_unevolved_shmf(tree, ax=ax)
save(fig, "unevolved_shmf.png")

axes = viz.plot_host_mah(tree)
save(np.atleast_1d(axes).ravel()[0].figure, "host_properties.png")

ax = viz.plot_branch_growth(tree)
save(ax.figure, "growth.png")

axes = viz.plot_host_growth(tree)
save(np.atleast_1d(axes).ravel()[0].figure, "host_growth.png")
axes = viz.plot_host_growth(tree, normalized=True)
save(np.atleast_1d(axes).ravel()[0].figure, "host_growth_normalized.png")

# fell in as a sub-subhalo, was released, stripped hard, still alive
axes = viz.plot_subhalo_history(tree, viz.example_subhalo(tree))
save(np.atleast_1d(axes).ravel()[0].figure, "subhalo_properties.png")

alive = tree.canopy(status=Status.SURVIVING)
ax = viz.plot_mass_function(tree, mass="accretion", color="k",
                            label=f"accretion mass, all {len(tree):,} (unevolved)")
viz.plot_mass_function(alive, mass="bound", ax=ax, color="C3",
                       label=rf"bound mass, {len(alive):,} alive at $z={Z0}$")
ax.legend(frameon=False, loc="lower left")
save(ax.figure, "mass_functions.png")

ax = viz.plot_radial_distribution(alive, mass_cuts=(1e-6, 1e-5, 1e-4))
save(ax.figure, "radial_distribution.png")

axes = viz.plot_orbits(tree)
save(axes[0, 0].figure, "orbits.png")

if "--no-map" in sys.argv:  # keep the existing map (it takes a while)
    sys.exit(0)
t0 = time.perf_counter()
ax = viz.plot_surface_density(tree)
save(ax.figure, "surface_density.png")
print(f"surface density in {time.perf_counter() - t0:.0f} s", flush=True)
