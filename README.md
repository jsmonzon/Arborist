# Arborist

Semi-analytic dark matter subhalo merger trees, with orbits and tidal
stripping, one HDF5 file per tree.

Arborist grows a host halo's merger tree with the extended
Press-Schechter algorithm of Parkinson, Cole & Helly (2008), then follows
every subhalo after it falls in: its orbit under gravity and dynamical
friction, its tidal stripping and the response of its density profile
(Green & van den Bosch 2019), and its release, merging or disruption. It
is a class-based successor to [SatGen](https://github.com/JiangFangzhou/SatGen)
(Jiang et al. 2021) and reproduces SatGen's evolution when run with the
same physics.

**Documentation:** https://arborist.readthedocs.io (source in `docs/`).

![The Arborist workflow](docs/_static/arborist_workflow.svg)

## Installing

```bash
git clone https://github.com/jsmonzon/Arborist.git
cd Arborist
pip install -e .
pytest tests                 # optional install check (~1 min)
```

Everything comes with the standard install, including plotting, movies, tests and
the docs tools.

## Quickstart

```python
from arborist import build_cosmology, grow_tree, ResolutionConfig, PhysicsConfig, Status

cosmology = build_cosmology(h=0.678, Om0=0.307, Ob0=0.048, sigma8=0.823, ns=0.96)
M = 1.8e15                                         # the docs' reference cluster, at z0 = 0.439
resolution = ResolutionConfig(leaf_mass_resolution=1e-3 * M, disruption_mass_resolution=1e-3 * M)

tree = grow_tree(cosmology, target_mass=M, resolution=resolution, seed=20261220, z0=0.439)
tree.evolve(physics=PhysicsConfig(), seed=1)       # PhysicsConfig.satgen() for SatGen's physics
tree.save("tree.h5")                              # the full tree

alive = tree.canopy(status=Status.SURVIVING)       # the subhalos alive at z0, as arrays
alive["bound_mass"], alive["position"]             # [Msun/h], host frame [kpc/h]
alive.save("tree_canopy.h5")                       # flat file, fast to load

import arborist.visualization as viz               # every figure and movie
viz.use_style()
viz.plot_mass_function(alive, mass="bound")
```

More: the notebooks in `tutorial_notebooks/` (growing, evolving,
visualizing, constrained trees, movies) and `tutorial_notebooks/single_tree.py`.

## Status

Implemented, tested and validated against SatGen's own code:

- cosmology (Colossus), NFW and Green & van den Bosch (2019) profiles;
- tree growth (Parkinson+08 with any published calibration of its constants,
  Zhao+09, Correa+15 or Ludlow+16 concentrations, Li+20 infall orbits);
- evolution: King (1962) tidal stripping, dynamical friction, releases,
  merging, disruption, artificial-disruption flags; batched and compiled,
  stepping only the subhalos that still matter; a Milky-Way tree at a leaf
  mass of 1e-4 of the host takes ~5 s on one core, and the 1e-6 reference
  cluster (156,039 subhalos) about an hour (see the "Resolution and cost"
  page); hosts are spherical (no disc yet);
- compressed HDF5 output in single or double precision (the full tree, and the
  flat `Canopy` file of the population at one snapshot), multiprocessing, plotting, surface-density maps and
  movies.

In progress: a comparison with the Symphony Milky-Way simulations
(`projects/symphony_calibration`), to choose the default merger-tree calibration.

Not yet implemented: baryons (`arborist.baryons.BaryonModel` is an
interface only) and non-spherical host potentials. Planned: the
galaxy-halo models and the inference pipelines built on evolved trees
(SHMR, luminosity functions, likelihoods) may be written in JAX, for
gradients and HMC sampling; the tree growth and evolution stay in
NumPy/numba.

See `docs/validation.md` for the SatGen comparison and
`docs/changelog.md` for what changed.

## Design principles

- **Everything that's conceptually an object is a class.** `Host`,
  `Subhalo`, and `Orbit` are real objects with state and methods, not
  rows in a shared array. A subhalo's status (surviving / merged /
  disrupted) is an explicit attribute (`Subhalo.status`), not inferred
  downstream from `-99` sentinels and mass thresholds.
- **The tree is a graph, natively.** `Tree` wraps a `networkx.DiGraph`
  of `Host`/`Subhalo` nodes, built directly by `Tree.add_subhalo` as
  each branch is grown -- there's no integer branch-id counter to get
  out of sync with anything, so the bug class this project grew out of
  (see `arborist/grow.py`'s docstring) isn't representable here.
- **One file per tree, always.** A tree's random seed and growth
  parameters are recorded on it, so its unevolved skeleton can be
  deterministically regrown (`Tree.regrow()`) on demand -- including
  holding a mass-accretion history fixed across repeated evolution
  runs -- instead of needing a separately-saved unevolved copy.
- **Resolution parameters are named, not conflated.** `ResolutionConfig`
  (`arborist/config.py`) gives the three independent truncation knobs
  SatGen has (leaf-mass resolution, disruption-mass resolution, spatial
  resolution) distinct names. Unlike SatGen, `leaf_mass_resolution` and
  `disruption_mass_resolution` are required, absolute masses in Msun/h
  (not fractions of some other mass) -- see the next bullet.
- **Absolute units throughout: Msun/h for mass, kpc/h for length.**
  Every mass in Arborist (host/subhalo masses, `ResolutionConfig`'s two
  mass knobs, ...) is Msun/h; every length (radii, phase-space
  positions, `spatial_resolution_kpc_h`) is kpc/h. Peculiar velocities
  are the one exception -- they stay physical (kpc/Gyr), the usual
  N-body convention. Absolute, h-scaled masses (rather than SatGen's
  mix of physical Msun and mass fractions) are what let a later
  completeness cut -- e.g. "resolved down to N particles" for a
  satellite luminosity function -- be stated directly, without
  re-deriving an absolute mass from a fraction first.
- **Cosmology comes from [Colossus](https://bdiemer.bitbucket.io/colossus/)
  directly, not a hand-rolled port, and not an Arborist wrapper
  either.** `arborist.cosmology.build_cosmology()` returns Colossus's
  own `Cosmology` object; the rest of Arborist calls Colossus's API
  (and `colossus.lss.peaks` / `colossus.halo.mass_so`) directly rather
  than through Arborist-specific methods -- deliberately, after an
  early wrapper's unit-conversion bug (Msun vs Colossus's Msun/h)
  showed that hiding the conversion was worse than writing it out at
  each call site. See `cosmology.py`'s module docstring for the couple
  of things (the growing collapse barrier and its inverse) Colossus
  doesn't provide and that still live there as plain functions.
- **Tidal tracks and baryonic physics are pluggable, and optional.**
  `arborist.tidal.TidalTrack` and `arborist.baryons.BaryonModel` are
  small interfaces; SatGen's existing prescriptions (`evolve.py`'s
  `GvdB_19`/`g_EPW18`/`Dekel` tracks, `galhalo.py`'s empirical
  stellar-mass/disc/feedback relations) become implementations behind
  them instead of branches in an evolution loop. A dark-matter-only run
  never has to know `BaryonModel` exists.
- **Tree-themed module names, agreed on deliberately, not by default.**
  `arborist.grow` grows one tree; `arborist.forest` grows a batch of
  them; `arborist.io.canopy` is the population at a single (by default the
  final) snapshot, as flat arrays with their own file, a lighter version of
  `arborist.io.rings`, the full tree and its growth history. `tidal`/`baryons`
  deliberately kept their standard astrophysics names instead, since
  those are what a reader from the field will already recognize.
- **Light dependencies, detailed docstrings.** Core dependencies are
  `numpy`, `scipy`, `numba`, `h5py`, `networkx`, `colossus`, plus
  `matplotlib` and `imageio` (with ffmpeg) for plots and movies. Docstrings are NumPy style
  with a `Syntax` usage section; see `docs/contributing.md`.

## Layout

```text
src/arborist/         the package (see docs/workflow.md for a module map)
tests/                quick installation check (pytest tests)
tutorial_notebooks/   the tutorials (also on Read the Docs) and a single-tree script
docs/                 documentation (Read the Docs)
```

## License

MIT (see `LICENSE`).

## Citing

If you use Arborist, please cite the papers behind the models you rely
on (see `docs/physics.md`), at least Parkinson, Cole & Helly (2008),
Green & van den Bosch (2019) and Jiang et al. (2021), and the Arborist
paper (in preparation).
