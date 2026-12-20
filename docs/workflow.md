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
| {class}`~arborist.config.ResolutionConfig` | {mod}`arborist.config` | the three resolution limits: leaf mass, disruption mass, spatial resolution |
| {class}`~arborist.grow.ParkinsonParams` | {mod}`arborist.grow` | calibration of the merger-tree algorithm |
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
accretion to $z=0$ on the host's time grid. At each step it computes the
tidal radius, strips mass, updates the stripped density profile, moves the
subhalo along its orbit, and decides whether it is released to its
grandparent, disrupted or merged.

Subhalos are processed in dependency rounds, so all orbits that do not
depend on each other in a step are integrated together:

```{image} _static/evolution_step.svg
:alt: One evolution step, split into rounds.
:width: 100%
```

See {doc}`user_guide/evolving` for the details.

## 4. Save and analyze

{meth}`Tree.save <arborist.core.tree.Tree.save>` writes one HDF5 file per
tree, and {meth}`Tree.load <arborist.core.tree.Tree.load>` reads it back.
For analysis:

- {class}`~arborist.canopy.Canopy` (`tree.canopy()`): the subhalo population
  at one snapshot as flat arrays (status, bound mass, host-frame position,
  accretion properties, ...), with its own fast-loading file
  (`Canopy.save` / `Canopy.load`);
- {mod}`arborist.rings`: growth histories and formation redshift;
- the `Tree` plotting methods: `draw`, `plot3d`, `animate_accretion`,
  `plot_host_properties`, `plot_subhalo_properties`;
- {mod}`arborist.projection`: projected surface-density maps and movies
  (`tree.surface_density`, `tree.animate_surface_density`).

## Package layout

```text
src/arborist/
├── __init__.py          public API (Tree, grow_tree, configs, …)
├── config.py            ResolutionConfig, PhysicsConfig
├── constants.py         physical constants
├── cosmology.py         build_cosmology, collapse barrier
├── grow.py              grow_tree: Parkinson+08 trees, Li+20 orbits
├── concentration.py     Zhao+09, Correa+15 and Ludlow+16 concentrations
├── evolve.py            evolve_tree: the evolution loop
├── constraints.py       MergerConstraint: constrained merger trees
├── forest.py            Forest: many trees
├── parallel.py          run_in_parallel: multiprocessing helper
├── canopy.py            Canopy: the population at one snapshot, as arrays + its file
├── rings.py             growth-history tools
├── projection.py        surface-density maps and movies
├── core/
│   ├── tree.py          Tree: the graph container, save/load, plots
│   ├── host.py          Host: the central halo
│   ├── subhalo.py       Subhalo: one branch and its histories
│   ├── orbit.py         Orbit: one orbit (scipy DOPRI5, reference)
│   └── orbit_batch.py   integrate_orbits: many orbits at once (numba)
├── potentials/
│   ├── base.py          Potential interface, native ↔ physical units
│   ├── nfw.py           NFW profile
│   ├── green.py         Green & van den Bosch (2019) stripped profile
│   ├── packed.py        PackedPotentials: many profiles as arrays
│   └── etc/             DASH calibration tables
├── tidal/
│   ├── base.py          TidalTrack interface
│   ├── gvdb.py          King62 tidal radius and mass-loss rate
│   ├── batch.py         king62_tidal_radii: compiled, batched
│   └── artificial_disruption.py   Green, van den Bosch & Jiang (2021)
├── baryons/
│   └── base.py          BaryonModel interface (no model yet)
└── io/
    └── hdf5.py          save_tree / load_tree, save_canopy / load_canopy
```

Outside the package: `tests/` (pytest), `tutorials/`, `projects/`
(production run scripts; see {doc}`user_guide/many_trees`), `benchmarks/`,
and `docs/` (this site).
