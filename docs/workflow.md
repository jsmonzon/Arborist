# How the code fits together

An Arborist run has four stages. Each stage is one call, and each takes
plain configuration objects, so a run is easy to read top to bottom and
easy to reproduce.

```{image} _static/arborist_workflow.svg
:alt: The Arborist workflow.
:width: 100%
```

## 1. Configure

| Object | Module | Holds |
|---|---|---|
| Colossus `Cosmology` | {mod}`arborist.cosmology` | $h$, $\Omega_m$, $\Omega_b$, $\sigma_8$, $n_s$; built with {func}`~arborist.cosmology.build_cosmology` |
| {class}`~arborist.config.ResolutionConfig` | {mod}`arborist.config` | the resolution limits: leaf mass and disruption mass |
| {class}`~arborist.grow.ParkinsonParams` | {mod}`arborist.grow` | calibration of the merger-tree algorithm |
| {class}`~arborist.concentration.ConcentrationConfig` | {mod}`arborist.concentration` | which concentration model (Zhao+09 by default) |
| {class}`~arborist.config.PhysicsConfig` | {mod}`arborist.config` | every free parameter of the orbit and stripping physics |

None of these has hidden global state. Each is stored with the tree and
written to its HDF5 file.

## 2. Grow

{func}`~arborist.grow.grow_tree` draws a merger history for one host and
returns an unevolved {class}`~arborist.core.tree.Tree`: a
[networkx](https://networkx.org) graph whose root is the
{class}`~arborist.core.host.Host` and whose other nodes are
{class}`~arborist.core.subhalo.Subhalo` objects, each knowing its parent,
its accretion mass, concentration and redshift, and its orbit at infall.

{class}`~arborist.forest.Forest` grows many independent trees, optionally
in parallel.

## 3. Evolve

{meth}`Tree.evolve <arborist.core.tree.Tree.evolve>` (a wrapper around
{func}`~arborist.evolve.evolve_tree`) steps every subhalo forward from its
accretion to the end of the host's time grid. Each step runs six steps for
every subhalo (accretion, profile update, tidal stripping, orbit, release,
record), in rounds, parents before children; the tidal radii and orbits of
one round are computed together in compiled code:

```{image} _static/evolution_step.svg
:alt: One evolution step, split into rounds.
:width: 100%
```

See {doc}`user_guide/evolving` for the details.

## 4. Save and analyze

{meth}`Tree.save <arborist.core.tree.Tree.save>` writes the tree's *rings
file* (one HDF5 file per tree, {mod}`arborist.io.rings`), and
{meth}`Tree.load <arborist.core.tree.Tree.load>` reads it back.
For analysis:

- {class}`~arborist.io.canopy.Canopy` (`tree.canopy()`): the subhalo population
  at one snapshot as flat arrays (status, bound mass, host-frame position,
  accretion properties, ...), with its own fast-loading file
  (`Canopy.save` / `Canopy.load`);
- {mod}`arborist.io.rings`: the rings file, and growth histories, smooth
  host and formation redshift read from a loaded tree;
- {mod}`arborist.visualization`: every figure and movie (merger tree,
  histories, mass functions, radial distribution, surface-density maps,
  orbits, profiles); see {doc}`user_guide/analysis`.

## Package layout

```text
src/arborist/
├── __init__.py          public API (Tree, grow_tree, configs, …)
├── config.py            ResolutionConfig, PhysicsConfig, G, new_seed
├── cosmology.py         build_cosmology, collapse barrier
├── concentration.py     Zhao+09, Correa+15 and Ludlow+16 concentrations
├── grow.py              grow_tree: Parkinson+08 trees, Li+20 orbits
├── constraints.py       MergerConstraint: constrained merger trees
├── evolve.py            evolve_tree: the evolution loop
├── forest.py            Forest and run_in_parallel: many trees at once
├── core/
│   ├── tree.py          Tree: the graph container
│   ├── host.py          Host: the central halo
│   ├── subhalo.py       Subhalo: one branch and its histories
│   └── orbit.py         Orbit and integrate_orbits (numba, spherical hosts)
├── io/
│   ├── hdf5.py          shared HDF5 helpers (run attributes)
│   ├── rings.py         the full tree: save_tree / load_tree, growth histories
│   └── canopy.py        Canopy: one snapshot as flat arrays, and its file
├── potentials/
│   ├── base.py          Potential interface, native ↔ physical, PackedPotentials
│   ├── nfw.py           NFW profile
│   └── green.py         Green & van den Bosch (2019) stripped profile
├── tidal/
│   ├── base.py          TidalTrack interface, king62_tidal_radii (numba)
│   ├── gvdb.py          Green & van den Bosch transfer function and tidal track
│   ├── artificial_disruption.py   Green, van den Bosch & Jiang (2021)
│   └── etc/             DASH calibration tables
├── visualization/       every figure and movie, and the figure style
│   ├── trees.py, histories.py, populations.py, maps.py, orbits.py, profiles.py
│   └── style.py, arborist.mplstyle
└── baryons/
    └── base.py          BaryonModel interface (no model yet)
```

Outside the package: `tests/` (the quick installation check),
`tutorial_notebooks/` (the tutorials, also shown in these docs), and
`docs/` (this site).
