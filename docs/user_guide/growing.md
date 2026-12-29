# Growing a tree

```python
tree = grow_tree(cosmology, target_mass=1e12, resolution=resolution,
                 z0=0.0, zmax=20.0)
```

{func}`~arborist.grow.grow_tree` builds the tree in three parts.

**Merger history.** Starting from the host's mass at `z0`, the extended
Press–Schechter algorithm of Parkinson, Cole & Helly (2008) splits each
branch into progenitors going back in time. Its four constants are fitted to
simulations; {doc}`configuration` lists the published values. A branch stops when it drops below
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

(reproducibility)=
## Reproducibility

Three seeds control every random part of a run, and none has to be given:

| Seed | Set by | Controls | Stored as |
|---|---|---|---|
| `seed` | `grow_tree(seed=...)` | the merger history and the orbits at infall | `tree.seed` |
| `seed` | `tree.evolve(seed=...)` | the release draws (one uniform number per subhalo per step, so the outcome does not depend on the order subhalos are processed in) | `tree.evolve_seed` |
| `ad_seed` | `tree.evolve(ad_seed=...)` | the artificial-disruption masses | `tree.ad_seed` |

A seed you leave out is drawn at random and stored on the tree and in its
files, so every run is different by default and every run can be repeated
exactly. A {class}`~arborist.forest.Forest` gives tree `i` the seeds
`base + i`, drawing the bases at random if you don't give them.

The seed, cosmology, target mass, `z0`, `zmax`, resolution and calibration
are all stored on the tree, so `tree.regrow()` rebuilds the same unevolved
tree and a tree never needs to be saved twice (unevolved and evolved). See
{doc}`evolving` for evolving one merger history with different physics.

## What a grown tree looks like

```{image} ../_figures/merger_tree.png
:alt: A merger tree of the reference cluster at a leaf mass of 1e-3 of the host.
:width: 60%
```
```{image} ../_figures/before_infall.png
:alt: Mass histories of the host and its five largest subhalos before infall, and the unevolved subhalo mass function.
:width: 100%
```

A tree of the reference cluster at a leaf mass of $10^{-3}M_{\rm vir}$, from
{doc}`../tutorials/01_growing_a_tree`. Top: each subhalo at its accretion redshift,
coloured by order. Bottom: the host and its five largest branches before infall, and
the unevolved subhalo mass function, the number of subhalos per dex in accretion
mass.

## Inspecting an unevolved tree

```python
tree.host.redshift                 # the tree's time grid
tree.host.mass                     # host mass history [Msun/h]
tree.branches_at_order(1)          # subhalos that fell into the host
tree.children_of(tree.host)        # the same
viz.plot_unevolved_shmf(tree)      # unevolved subhalo mass function (import arborist.visualization as viz)
viz.plot_merger_tree(tree)         # the merger tree
```
