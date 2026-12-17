"""Make the figures on the Analysis and plotting page: python docs/_scripts/analysis_figures.py"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from arborist import Canopy, PhysicsConfig, ResolutionConfig, Status, build_cosmology, grow_tree, rings

OUT = os.path.join(os.path.dirname(__file__), "..", "_static", "analysis")
os.makedirs(OUT, exist_ok=True)
style = os.path.expanduser("~/Research/SatGen/notebooks/paper1/paper.mplstyle")
if os.path.exists(style):
    plt.style.use(style)

cosmology = build_cosmology(h=0.7, Om0=0.286, Ob0=0.048, sigma8=0.82, ns=0.96)
resolution = ResolutionConfig(leaf_mass_resolution=1e9, disruption_mass_resolution=1e7)
tree = grow_tree(cosmology, 1e12, resolution=resolution, seed=42)
tree.evolve(physics=PhysicsConfig(), seed=1)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=120)
    plt.close(fig)


fig, ax = plt.subplots(figsize=(6, 4.5))
tree.draw(ax=ax)
save(fig, "draw.png")

fig, ax = plt.subplots(figsize=(5.5, 4.5))
tree.plot_unevolved_shmf(ax=ax)
save(fig, "unevolved_shmf.png")

ax = tree.plot_host_properties()
save(np.atleast_1d(ax).ravel()[0].figure, "host_properties.png")

survivors = [s for s in tree.subhalos if s.status is Status.SURVIVING and s.order == 1 and s.accretion_redshift > 1.0]
ax = tree.plot_subhalo_properties(max(survivors, key=lambda s: s.accretion_mass))
save(np.atleast_1d(ax).ravel()[0].figure, "subhalo_properties.png")

ax = rings.plot_growth(tree, max_subhalos=40)
save(ax.figure, "growth.png")

snap = Canopy(tree, status=Status.SURVIVING)
m_z0 = np.array([s.bound_mass_history[-1] for s in tree.subhalos if s.status is Status.SURVIVING])
fig, ax = plt.subplots(figsize=(5.5, 4.5))
for m, label in ((snap.masses, "accretion mass"), (m_z0, "bound mass at $z=0$")):
    x = np.sort(m)[::-1]
    ax.step(x, np.arange(1, len(x) + 1), where="post", label=label)
ax.set(xscale="log", yscale="log", xlabel=r"$m\ [M_\odot/h]$", ylabel=r"$N(>m)$", title="surviving subhalos")
ax.legend()
save(fig, "mass_functions.png")

ax = tree.plot3d()
save(ax.figure, "plot3d.png")
ax = rings.plot_host_growth(tree)
ax[0].figure.savefig(os.path.join(OUT, "host_growth.png"), dpi=130)
plt.close(ax[0].figure)

ax = tree.plot_surface_density()
save(ax.figure, "surface_density.png")
print("done", os.listdir(OUT))
