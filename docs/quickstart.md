# Quickstart

This page grows one tree, evolves it, saves it, and reads it back. Every
step is one call. The halo is the docs' reference cluster,
$M_{\rm vir}=1.8\times10^{15}\,M_\odot/h$ at $z_0=0.439$ in Bolshoi-Planck,
here at a leaf mass of $10^{-3}M_{\rm vir}$ so it runs in seconds. The
{doc}`tutorials <tutorials/00_getting_started>` and the figures on
{doc}`user_guide/analysis` use the same host.

## 1. Choose a cosmology and resolution

```python
from arborist import build_cosmology, ResolutionConfig

cosmology = build_cosmology(h=0.678, Om0=0.307, Ob0=0.048, sigma8=0.823, ns=0.96)

MVIR, Z0 = 1.8e15, 0.439
resolution = ResolutionConfig(
    leaf_mass_resolution=1e-3 * MVIR,        # smallest progenitor grown [Msun/h]
    disruption_mass_resolution=1e-3 * MVIR,  # subhalos stripped below this are disrupted [Msun/h]
)
```

All masses in Arborist are in $M_\odot/h$ and all lengths in kpc/$h$;
velocities are physical, in kpc/Gyr. See {doc}`user_guide/configuration`.

## 2. Grow a tree

```python
from arborist import grow_tree

tree = grow_tree(cosmology, target_mass=MVIR, resolution=resolution, seed=20261220, z0=Z0)
print(len(tree), "subhalos")          # 223
```

The tree is a graph: `tree.host` is the central halo and `tree.subhalos`
lists every branch with its accretion mass, concentration, redshift and
initial orbit. The seed is stored, so `tree.regrow()` rebuilds exactly the
same tree.

## 3. Evolve it

```python
from arborist import PhysicsConfig, Status

tree.evolve(physics=PhysicsConfig(), seed=20261221, ad_seed=20261222)

survivors = [s for s in tree.subhalos if s.status is Status.SURVIVING]
print(len(survivors), "survive to z0")   # 34
```

Each subhalo now has its post-infall histories as NumPy arrays:

| attribute | meaning |
|---|---|
| `bound_mass_history` | bound mass [Msun/h] at each step |
| `bound_redshift_history` | redshift of each step |
| `position_history`, `velocity_history` | Cartesian position [kpc/h] and velocity [kpc/Gyr] relative to the current host |
| `rmax_history`, `vmax_history` | radius and value of peak circular velocity |
| `tidal_radius_history` | King (1962) tidal radius [kpc/h] |
| `status` | `SURVIVING`, `DISRUPTED` or `MERGED` |

Row 0 of every history is the moment of accretion and the last row is
the subhalo's final state. For a subhalo that was disrupted or merged, that
last row's position and velocity are NaN.

## 4. Save and load

```python
from arborist import Tree

tree.save("my_tree.h5")
tree = Tree.load("my_tree.h5")
```

The file holds the tree, every history and every configuration value used
to make it (see {doc}`user_guide/output`).

## 5. Look at it

```python
import numpy as np

alive = tree.canopy(status=Status.SURVIVING)   # the subhalos alive at z0, as arrays
alive["bound_mass"], alive["r"]                # bound mass [Msun/h], distance [kpc/h]
bins = np.logspace(12, 15, 30)
M, N = alive.mass_function(bins, mass="bound") # cumulative N(>m) of the survivors
alive.save("my_tree_canopy.h5")                # flat file, loads in a blink

import arborist.visualization as viz
viz.use_style()                                # the Arborist figure style
viz.plot_merger_tree(tree)                     # merger-tree diagram
viz.plot_mass_function(alive, mass="bound")    # the survivors' mass function
viz.plot_subhalo_history(tree, survivors[0])
```

## Next

- Every plot: {doc}`user_guide/analysis`.
- Run many trees in parallel: {doc}`user_guide/many_trees`.
- Change the physics, or reproduce SatGen exactly: {doc}`user_guide/configuration`.
- What happens inside `evolve`: {doc}`user_guide/evolving`.

The repository's `tutorial_notebooks/single_tree.py` is this page as a
script, and the tutorial notebooks in `tutorial_notebooks/` (also under
Tutorials in these docs) walk through each step with plots.
