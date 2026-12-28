# Arborist

**Semi-analytic dark matter subhalo merger trees, with orbits and tidal
stripping, one HDF5 file per tree.**

Arborist grows a host halo's merger tree with the extended Press–Schechter
algorithm of Parkinson, Cole & Helly (2008), then follows every subhalo
after it falls in: its orbit under gravity and dynamical friction, its
tidal stripping and the response of its density profile, and its release,
merging or disruption. It is a class-based successor to
[SatGen](https://github.com/JiangFangzhou/SatGen) (Jiang et al. 2021) and
reproduces SatGen's evolution when run with the same physics (see
{doc}`validation`).

```python
from arborist import build_cosmology, grow_tree, ResolutionConfig, PhysicsConfig

cosmology = build_cosmology(h=0.7, Om0=0.286, Ob0=0.048, sigma8=0.82, ns=0.96)
resolution = ResolutionConfig(leaf_mass_resolution=1e8, disruption_mass_resolution=1e7)

tree = grow_tree(cosmology, target_mass=1e12, resolution=resolution)   # seed drawn and recorded
tree.evolve(physics=PhysicsConfig())
tree.save("tree.h5")
```

```{image} _static/arborist_workflow.svg
:alt: The Arborist workflow: configure, grow, evolve, save and analyze.
:width: 100%
```

## Where to start

- **New to Arborist?** {doc}`installation`, then the {doc}`quickstart`.
- **How the pieces fit together:** {doc}`workflow`.
- **What the code computes, and from which papers:** {doc}`physics`.
- **How we know it is right:** {doc}`validation`.
- **Every setting and its default:** {doc}`parameters`.
- **Every class and function:** {doc}`api/index`.

```{toctree}
:hidden:
:caption: Getting started

installation
quickstart
workflow
```

```{toctree}
:hidden:
:caption: User guide

user_guide/concepts
user_guide/configuration
user_guide/growing
user_guide/evolving
user_guide/output
user_guide/analysis
user_guide/many_trees
user_guide/resolution
user_guide/constrained
```

```{toctree}
:hidden:
:caption: Tutorials

tutorials/00_getting_started
tutorials/01_growing_a_tree
tutorials/02_evolving_a_tree
tutorials/03_visualizing_a_tree
tutorials/04_constrained_merger_trees
tutorials/05_making_movies
```

```{toctree}
:hidden:
:caption: Background

physics
validation
references
```

```{toctree}
:hidden:
:caption: Reference

parameters
api/index
contributing
changelog
```
