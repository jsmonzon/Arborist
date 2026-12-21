# Growing a tree

```python
tree = grow_tree(cosmology, target_mass=1e12, resolution=resolution,
                 seed=42, z0=0.0, zmax=20.0)
```

{func}`~arborist.grow.grow_tree` builds the tree in three parts.

**Merger history.** Starting from the host's mass at `z0`, the extended
Press–Schechter algorithm of Parkinson, Cole & Helly (2008), with the
Benson, Ludlow & Cole (2021) calibration, splits each branch into
progenitors going back in time. A branch stops when it drops below
`leaf_mass_resolution` or reaches `zmax`. Each progenitor that merges
into a larger one becomes a {class}`~arborist.core.subhalo.Subhalo`.

**Concentrations.** Every halo gets an NFW concentration at every output
time, from one of three models: Zhao et al. (2009, default), Correa et al.
(2015) or Ludlow et al. (2016); see {doc}`configuration`. Because Ludlow+16
needs each halo's full set of progenitors, the concentrations are assigned
after the whole merger history is grown.

**Orbits at infall.** Last, each subhalo starts at its parent's virial radius,
in a random direction, with a speed and infall angle drawn from the
distributions of Li et al. (2020). These draws use their own random
stream, so the merger history for a given seed does not depend on the
concentration model.

## Reproducibility

The seed, cosmology, target mass, `z0`, `zmax`, resolution and
calibration are stored on the tree. `tree.regrow()` rebuilds the same
unevolved tree, so a tree never needs to be saved twice (unevolved and
evolved), and the same merger history can be evolved with different
physics:

```python
for beta in (0.5, 0.75, 1.0):
    t = tree.regrow()
    t.evolve(physics=PhysicsConfig(beta_DF=beta), seed=1)
    t.save(f"tree_beta{beta}.h5")
```

## Inspecting an unevolved tree

```python
tree.host.redshift                 # the tree's time grid
tree.host.mass                     # host mass history [Msun/h]
tree.branches_at_order(1)          # subhalos that fell into the host
tree.children_of(tree.host)        # the same
viz.plot_unevolved_shmf(tree)      # unevolved subhalo mass function (import arborist.visualization as viz)
viz.plot_merger_tree(tree)         # the merger tree
```
