# Changelog

## 0.0.1 (unreleased)

Arborist has not been released. So far it has been validated only against
SatGen's own code, not against simulations or the literature, so it starts
at 0.0.1. The entries below record the development so far, newest first.

### Symphony calibration: one cut, on the mass today (2027-01-01)

- The SHMF and the radial distribution count every subhalo inside R_vir with more than
  300 particles at z=0, in Arborist, SatGen and Symphony alike. `measure_trees.py` takes
  both from the canopies, and the same function counts the subhalos of all three codes.
- Everything is also saved for more than 100 particles; `particles=100` switches the
  figures, to look for effects of numerical resolution.
- The evolution runs are compared and ranked on the same three panels as the
  merger-tree sets: SHMF, radial distribution and mass history. `figures.survival` is a side check.
- The docs say which of the two infalls of a group's subhalo the accretion mass belongs to.

### Symphony calibration: Parkinson 08, and infall against survival (2026-12-31)

- Of the three published merger-tree calibrations, Parkinson 08 matches the 45
  Symphony Milky-Way hosts best (13,500 trees). Its trees are used for the
  evolution runs: a grid of `A_tidal` and `beta_DF`, and two values of `release_rate`.
- `measure_trees.py` also measures the direct infalls of every tree from its canopy:
  how many fall in, how many survive and how much mass they keep.
  `extract_targets.py` saves the mass at infall for Symphony. `figures.survival`
  compares them, and the evolution runs are ranked on them too.
- The mass-accretion histories in the comparison count only the mass inside R_vir,
  as Symphony does.

### New setting `release_rate` (2026-12-29)

- `PhysicsConfig(release_rate=...)` multiplies the probability that a subhalo
  outside its host's tidal radius is released to the next host up. The default,
  1, changes nothing; 0 switches these random releases off and `inf` releases a
  subhalo as soon as it is outside. Saved with the tree.
- Symphony calibration: the evolution runs vary `A_tidal`, `beta_DF` and
  `release_rate`. `merger_crit` and `release_on_host_termination` barely changed the
  population and are no longer varied. The ranking table also lists the subhalos
  outside R_vir and those of order k >= 2.

### No figure files (2026-12-29)

- Nothing in the repository saves a figure to a file any more. Plotting
  functions return their axes and scripts write only data.
- The figures on the documentation pages are now the outputs of the tutorial
  notebooks (cells tagged `figure:<name>`), unpacked when the docs are built. The
  PNG files in `docs/_static` and the three scripts that made them are gone. The timing
  figure moved to the "Evolving a tree" tutorial and the brute-force test to
  "Constrained merger trees".
- `animate_accretion` draws its frames in memory instead of writing temporary PNG
  files, and no longer switches matplotlib's backend.

### Standard plots and definitions, and evolution runs for the calibration (2026-12-29)

- **Mass functions are now dN/dlog m** instead of the cumulative N(>m):
  `Canopy.mass_function` returns bin centres and dN/dlog m, and
  `plot_mass_function` and `plot_unevolved_shmf` draw it against
  log(m/M_host). `cumulative=True` gives the old N(>m).
- **Radial distributions are now N(<r/R_vir)**, a number of subhalos, on
  logarithmic axes. `normalized=True` divides by the number within R_vir and
  adds the host's mass profile, as before.
- **Histories** are drawn against log(1+z) with the present on the left (it was on
  the right).
- Concepts page: definitions of accretion and peak mass, order and order k at a
  given time, unevolved and evolved mass functions, mass-accretion history, virial
  radius, and which subhalos count as splashback, checked against the papers they
  come from.
- **The default merger-tree constants have no published source.** The docs cited
  "Benson, Ludlow & Cole (2021)", but no such paper was found. They now say that the values
  come from SatGen's code and list the published sets. The values are unchanged.
- The stripping efficiency, the friction prefactor and the release rule are now
  attributed to Green, van den Bosch & Jiang (2021), where they were calibrated.
- A tree read from a file can be evolved again (`Tree.load(path).evolve(...)`)
  without growing it; now documented and tested.
- Symphony calibration: `run_evolution.py` evolves the saved trees of one set with other
  evolution parameters. `figures.ipynb` has one figure per merger-tree calibration,
  with means and Arborist's host-to-host scatter, and one per evolution parameter.
- All documentation figures and tutorials remade.

### Smaller output files, in single or double precision (2026-12-29)

- The rings file now stores one compressed array per quantity for the whole
  tree, with offsets marking each subhalo's part of a history, instead of one
  HDF5 group per subhalo. Canopy files are compressed too.
- New `precision` argument of `Tree.save`, `Forest.save` and `Canopy.save`:
  `"single"` (the new default) or `"double"`. A Milky-Way tree of 4,209
  subhalos went from 53 MB to 6.5 MB in single and 13.7 MB in double
  precision, and loads in 0.3 s instead of 6 s. Everything that was saved
  still is, and loading always gives double-precision arrays.
- **Files saved by earlier versions can no longer be read.**

### Fix: subhalos thrown out of the host at huge speeds (2026-12-29)

- Orbits were integrated in polar coordinates in the orbital plane, which
  are singular at r = 0. A subhalo that had sunk to the centre of its host on
  a radial orbit could step across the centre and leave at any speed: one
  subhalo in about 1 of 1,000 Milky-Way trees ended up millions of virial radii
  away. The plane's coordinates are now Cartesian. Other orbits agree with
  the old ones to within the integration tolerance.
- New install test: radial orbits through the centre conserve energy.

### Fix: `gamma3` was missing from the smooth accretion (2026-12-29)

- The $\gamma_3$ factor of the merger-rate correction was applied to resolved
  mergers only, as in SatGen. It now also enters the smooth accretion below
  the leaf mass (`grow._JuresTable`), as in Benson's Galacticus. Without it,
  halos lost too much mass to smooth accretion going back in time, most of
  all near the leaf mass: small halos formed too late, with concentrations
  that were too low, and their histories depended on the leaf mass.
- **Trees with $\gamma_3 \neq 0$ change, including the defaults** (0.202), and
  no longer match SatGen's with the same parameters. Trees with
  $\gamma_3 = 0$ are the same apart from rounding.
- New install test: a halo's average growth rate does not depend on the
  leaf mass.

### Symphony calibration scripts tracked in the repo (2026-12-28)

- `projects/symphony_calibration` is tracked again, scripts only. The rest
  of `projects/`, and all data, stay out of the repo.
- New `download_symphony_mw.py`: resumable download and check of the
  Symphony Milky Way catalogues.
- `extract_targets.py` takes n_s = 0.96 from `params.yaml` (symlib lists
  0.95 for this suite), and the fallback particle mass is now in Msun/h
  (2.82e5).
- `compare.py` compares the infall mass function and the stripped fraction
  for direct infall only (order 1 against Symphony subhalos that were not
  preprocessed). Counting every order compared different populations.
- Stage 1 now varies `G0` and `gamma1` with evolution at its defaults, and
  is scored on the z=0 bound mass function and radial distribution. The
  z=0 subhalos come from Symfind. Leaf and disruption mass are one limit,
  100 Symphony particles, and the same cut defines survival in Symphony.
- `run_grid.py --all` runs a whole stage on one node (16 trees per host on
  16 cores by default) and continues where it stopped.

### Fix: `grow_tree` could hang forever (2026-12-28)

- A subhalo falling onto the host at the host's earliest snapshot (near
  `zmax`) met a host without a concentration, and the infall-velocity draw
  never ended. Before its history starts, the host now keeps its earliest
  known mass and concentration, as a subhalo's parent already did
  (`Host.nearest_known_index`, also used by `Host.potential_at`). Trees
  that grew before are unchanged.
- A non-finite parent potential now raises an error instead of looping.

### Symphony calibration: published merger-tree parameter sets (2026-12-29)

- `projects/symphony_calibration` now compares published parameter sets
  (Parkinson et al. 2008, Benson 2017, Delos et al. 2026) instead of
  scanning a grid. The sets are in `params.yaml`; the grid scripts and the
  SLURM job files are gone.
- New `run_trees.py`: one job per tree, saved as a rings file with its z=0
  canopy, one forest per set. It continues where it stopped, retries failed
  trees, and gives up on a tree after `timeout_minutes`.
- New `plot_comparison.py`: the SHMF, the radial distribution and the host
  mass-accretion histories of every set against Symphony, for the subhalos
  within R_vir at z=0. `measure_trees.py` measures them from the full trees,
  along with the splashback subhalos and the split by order k.

### Forests in the workflow figure and the output docs (2026-12-28)

- The landing-page workflow figure now has `forest.evolve(physics, ncpus)`
  in the Evolve column, next to `Forest.grow` in the Grow column.
- Output files: a new section says trees and forests share one format (a
  forest on disk is a folder of rings files, one per tree); also on Many
  trees and in the `Forest.save` / `Forest.load` docstrings. Fixed a
  sentence that read "there is no separate rings file" (it meant "tree file").

### Docs review (2026-12-28)

Changes from Sebastian's review of the docs (45 comments).

**Code**
- **Seeds are optional everywhere.** `grow_tree`, `Tree.evolve` and
  `Forest.grow` / `Forest.evolve` draw a random seed from the operating
  system when none is given (`arborist.config.new_seed`), and record it as
  before (`tree.seed`, `tree.evolve_seed`, `tree.ad_seed`, and in the
  files). Runs are random by default and every run can be repeated.
- **No peak mass.** Arborist's peak mass equalled the accretion mass for
  every subhalo (all 156,039 in the 1e-6 cluster), so the canopy's
  `peak_mass` column and `mass="peak"` are gone. Older canopy files still
  load (the column is just carried along).
- **One mass function.** `plot_unevolved_shmf` now plots N(>m_acc) against
  m_acc/M_host, like `plot_mass_function`: accretion mass for the unevolved
  function, bound mass for the evolved one.
- **Orbits:** `plot_orbits` replaces `plot_orbits_3d`: a few orbits (by
  default 4 survivors spread in accretion time), each projected onto its
  orbital plane and as r(t) with the pericentres and the host's r_vir.
- `example_subhalo(tree)`: the subhalo the docs show (fell in as a
  sub-subhalo, was released, lost at least 90% of its mass, still alive).
- `plot_subhalo_history`: readable fonts, a short title, distance on a
  linear axis, integer order ticks.
- `plot_branch_growth` draws the 5 largest branches by default (was 50).
- Fixed: `plot_host_mah` drew time running right to left (its two shared
  axes were each inverted, so the shared axis flipped twice); its legend no
  longer covers the concentration.
- `plot_radial_distribution`: legend top left; r_vir drawn dashed and
  labelled.
- `arborist.visualization.style.latex_sci` formats numbers for figure labels.
- Packaging: no optional extras; pytest and Sphinx install with Arborist.

**Docs**
- New figures: Arborist vs SatGen time per tree (Evolving a tree,
  Validation), constrained trees against brute force (Constrained merger
  trees), the orbits figure, and a figure on Growing a tree and on
  Evolving a tree. The workflow and evolution-step diagrams are redrawn in
  one style (`docs/_scripts/diagrams.py`); the step diagram follows the six
  steps of "One step".
- Inclusive masses and splashback subhalos explained in the Quickstart and
  Core concepts. The full-tree file is called the *rings file* everywhere.
  Seeds and reproducibility are in one place (Growing a tree). The output
  tables explain n (steps before infall) and N (steps after).
- Removed: "Reproducing SatGen", "Physics changes relative to SatGen",
  "Plotting style", the single-integrator note, the extrapolated rows of
  the cost table, and "Optional extras".
- Tutorials: no seeds in the examples; `03_visualizing_a_tree` and
  `05_making_movies` use the reference run at 1e-6 when
  `ARBORIST_REFERENCE_RUN` points to it, and grow a 1e-4 tree otherwise.
  The movies notebook is not run when the docs are built.
- The host-concentration sawtooth is explained (Zhao+09 on a stochastic
  history; finding t_0.04 by interpolation gives the same curve).
- References in the physics table link to NASA ADS. "Using Arborist in a
  paper" asks for the Arborist paper only.

### Smooth host in the host growth plot (2026-12-24)

- `arborist.io.rings.direct_subhalo_mass(tree)`: bound mass in subhalos
  orbiting the host directly, at every snapshot (inclusive masses, so
  nothing nested is counted twice; splashback subhalos included).
- `plot_host_growth` adds the smooth host, the host mass minus that, as a
  dashed line, and its x-axis now ends at the tree's final redshift instead
  of z = 0.
- Its bottom panel also shows the fraction of the host's mass in
  subhalos (1 - smooth/host), and `normalized=True` plots every history
  as M_vir(z) / M_vir(z_final).

### Movies and the positions of ended subhalos (2026-12-21)

- The step a subhalo is disrupted or merges on is now saved with NaN
  position and velocity. Until now a disrupted subhalo's last row held
  SatGen's placeholder `[r_res, 0, 0]` (its host's centre), and the
  accretion movie and `plot_orbits_3d` drew it there: 37 of 1,339 markers
  in the tutorial movie, false points at host centres. The evolution is
  unchanged (masses, hosts, fates and flags identical; internally the orbit
  still takes SatGen's placeholder). `Tree.load` reads older files the
  same way.
- `animate_accretion`: marker size follows each subhalo's r_max at that
  frame (`rmax_history`, on a log scale), so subhalos shrink as they are
  stripped; before, every marker used its final r_max, and a loaded tree
  drew every marker at the minimum size. The frame title counts
  "subhalos in the host" (it said "surviving").
- Checked: every point either movie draws is the subhalo's stitched
  host-frame position (independent check of 17,771 positions, 3,428 of
  them nested, to 3e-13 kpc/h). A new install test checks the NaN rows.

### Restructure (2026-12-21)

A reorganization; code written before it needs its imports and plotting
calls updated (table below). Trees and canopy files written before it
still load.

**Package layout (2026-12-21).**

- `arborist.constants` is folded into `arborist.config` (`G`), and
  `arborist.parallel` into `arborist.forest` (`run_in_parallel`).
- **One orbit integrator.** `core/orbit_batch.py` is merged into
  `core/orbit.py`; the compiled (numba) integrator is the only one, and
  `Orbit.integrate` is a batch of one. The pure-Python reference path,
  `Tree.evolve(integrator=..., backend=...)` and the axisymmetric 3D path
  are gone. Hosts are spherical; the docs now say so where it matters.
- `potentials/packed.py` is merged into `potentials/base.py`, and
  `tidal/batch.py` into `tidal/base.py`. The DASH tables moved from
  `potentials/etc/` to `tidal/etc/`.
- `io/` holds the two files: `io/rings.py` (the full tree: `save_tree`,
  `load_tree` and the growth-history readers, formerly `arborist.rings`),
  `io/canopy.py` (`Canopy`, any snapshot, the final one by default, and its
  file; formerly `arborist.canopy`), and `io/hdf5.py` (shared helpers).
- **`arborist.visualization`** holds every figure and movie as functions
  of a tree, canopy or potential, and the figure style. The `Tree` and
  `Potential` plotting methods are removed:

  | before | after |
  |---|---|
  | `tree.draw()` | `viz.plot_merger_tree(tree)` |
  | `tree.plot_unevolved_shmf()` | `viz.plot_unevolved_shmf(tree)` |
  | — | `viz.plot_mass_function(tree_or_canopy, mass=...)` |
  | — | `viz.plot_radial_distribution(canopy)` |
  | `tree.plot_host_properties()` | `viz.plot_host_mah(tree)` |
  | `rings.plot_host_growth(tree)` | `viz.plot_host_growth(tree)` |
  | `rings.plot_growth(tree)` | `viz.plot_branch_growth(tree)` |
  | `tree.plot_subhalo_properties(s)` | `viz.plot_subhalo_history(tree, s)` |
  | `tree.plot3d()` | `viz.plot_orbits_3d(tree)` |
  | `tree.surface_density(z)`, `tree.plot_surface_density(z)` | `viz.surface_density(tree, z)`, `viz.plot_surface_density(tree)` |
  | `tree.animate_accretion(p)`, `tree.animate_surface_density(p)` | `viz.animate_accretion(tree, p)`, `viz.animate_surface_density(tree, p)` |
  | `potential.plot_density()`, `potential.plot_circular_velocity()` | `viz.plot_density_profile(potential)`, `viz.plot_circular_velocity(potential)` |
  | `arborist.projection` | `arborist.visualization.maps` |
  | `arborist.styles` | `arborist.visualization.style` (`arborist.use_style` still works) |

  with `import arborist.visualization as viz`.
- **One artificial-disruption path**: the flag `evolve` sets from the Green
  et al. (2021) probabilistic model. A flagged subhalo keeps evolving; mask
  it out afterwards if you want N-body-like populations. The
  post-processing `apply_artificial_disruption` is removed.
- `PhysicsConfig.min_tidal_radius_kpc_h` is removed. It was recorded but
  never used: the tidal-radius floor is SatGen's r_res =
  min(0.1 kpc, 1e-4 r_vir), saved as `tree.tidal_radius_floor_kpc_h`.
- `beta_DF = 0.75` is credited to Green et al.
- MIT license.

**Tutorials and tests (2026-12-21).** Six notebooks in
`tutorial_notebooks/` (getting started, growing, evolving, visualizing,
constrained trees, movies), all on the reference cluster, shown under
Tutorials on this site (copied in at build time). `tests/` is now a quick
installation check (about a minute; see Installation); the physics and
regression tests, the benchmark scripts and the project run scripts are
kept outside the public repository.

### Development, 2026-12-09 to 2026-12-21

**One figure style and one reference halo for the docs (2026-12-21).**
Arborist ships the SatGen/StellarHalo paper style as
`arborist/styles/arborist.mplstyle`, with Times-like fallback fonts and
STIX math. Turn it on with `arborist.use_style()` or
`with arborist.style_context():`, or pass `arborist.STYLE_PATH` to
matplotlib; importing Arborist changes nothing. Every docs and tutorial
figure now uses it. The docs' reference halo is the cluster of
`projects/cluster_single_tree` (1.8e15 Msun/h at z0 = 0.439,
Bolshoi-Planck): the Analysis page and the start-up tutorial show its
1e-6 run for population results and the same host at 1e-3 for tree
diagrams and orbits, and the quickstart and `tutorials/single_tree.py`
grow it at 1e-3. The tutorial was rewritten for the current API (it
still passed `record_trajectory`, which `evolve` no longer takes) and
lives only in `docs/tutorials/`; the old copy in `tutorials/notebooks/`
is gone. The benchmark plotting scripts use the shipped style instead
of a path to a SatGen checkout.

**Canopy: the population at one snapshot, with its own file (2026-12-20).**
`Canopy` now holds every subhalo at one snapshot as flat, index-aligned
arrays: accretion properties for any tree, and for an evolved tree each
subhalo's status at the snapshot, bound and peak mass, host-frame position
(stitched as in the plotting functions), distance and splashback flag,
r_max, V_max, tidal radius, what it orbits and the artificial-disruption
flag. New: `tree.canopy(z=None, status=None)`, `Canopy(tree, z=...)` for
any snapshot, `canopy["column"]`, `canopy.select(mask)`,
`mass_function(mass="accretion"|"bound"|"peak")`, and
`Canopy.save` / `Canopy.load`: one columnar HDF5 file that loads in well
under a second where the tree file is slow to read at fine resolution.
`Canopy(tree)`, `status=`, `.masses`, `.orders`, `.mass_function()` and
`.table()` keep working. This replaces the short-lived
`Tree.save_snapshot` (same columns); `Canopy.load` still reads its files.

**Plotting in the standard install (2026-12-20).** matplotlib, imageio
and imageio-ffmpeg are regular dependencies, so plots and movies work
after `pip install -e .`; the `viz` extra is kept but empty.
`environment.yml` pins Python 3.12. `cm.get_cmap` (removed in
matplotlib 3.9) replaced by `matplotlib.colormaps` in the tree diagram,
`animate_accretion` and `plot3d`.

**Movies off by default in the project scripts (2026-12-21).**
`projects/cluster_single_tree` no longer makes movies unless asked
(`SAVE_MOVIES=true`, or `--movies`): at 1e-6 of the host the
surface-density movie took about 2.5 h, much longer than the run. No
Arborist function makes movies on its own; the `animate_*` methods are
unchanged.

**Linear-time tree growth (2026-12-20).** `len(tree)` now counts graph
nodes instead of building the subhalo list; `grow_tree` calls it after
every branch (the `max_branches` check), so growth had an O(N²) term that
was ~10% of the time at 3e-5 of the host but about half at 1.6e5 branches.
Scalar table lookups (sigma(M), W(z), z(W), J(u_res)) use a NumPy-free
`interp_scalar` with exactly `np.interp`'s arithmetic. Trees are
bit-identical to before; growth now costs a flat ~1.3 ms per branch down
to 3e-6 of the host (1.3x faster at 1e-4, ~2.3x for a 1.6e5-branch tree).

**Quieter surface-density movies (2026-12-20).** `animate_surface_density`
warns once per halo that has no smooth part to draw (its nested subhalos
outweigh it), instead of once per frame, and logs a count at the end.

**Docs (2026-12-20).** New page {doc}`user_guide/resolution`; the canopy
file in {doc}`user_guide/output`; `projects/cluster_single_tree` in
{doc}`user_guide/many_trees`; a GitHub workflow builds the docs with
warnings as errors and runs the fast tests on every push.

**Speed-up at fine resolution (2026-12-19).** About 4x faster per tree than
before at a leaf mass of 1e-4 of the host (8 s vs 30 s for a 1e12 Msun host),
and the cost now scales more gently with resolution (~psi^-0.9 vs ~psi^-1.1).

- Tree growth: sigma(M) and its log-slope are tabulated once per cosmology
  (`arborist.cosmology.SigmaTable`), and W(z) is read from the same grid as
  z(W) (`deltac_from_table`). This replaces the scalar Colossus calls in every
  Parkinson+08 step, which took ~2/3 of `grow_tree`. `z(W)` and J(u_res) use
  `np.interp`. About 5.8x faster. The tables agree with Colossus to ~1e-7, but
  trees for a given seed are not bit-identical to before: the same topology
  and statuses, with masses and redshifts differing by up to ~1e-2 where a
  branch lands on the other side of an output-grid point.
- Evolution: each step now only visits live subhalos, those accreting that
  step, and terminated subhalos that still host someone. Previously every
  subhalo ever accreted was stepped until z=0. Single-point DASH spline
  lookups call FITPACK's `bispev` directly, after an import-time check that
  it matches the public call exactly (falling back to the public call
  otherwise). About 3x faster, and bit-identical to before for the same
  tree and seeds.
- `ResolutionConfig.max_branches` default raised from 100,000 to 2,000,000
  (a 1e12 host at 1e-6 of the host has ~1.1e5 branches).

**Faster evolution, same results.**

- Orbits are integrated in batches: `arborist.core.orbit_batch.integrate_orbits`
  runs the Dormand–Prince 5(4) method with scipy's DOPRI5 step control on
  many orbits at once, compiled with numba (a plain-NumPy reference backend
  is kept for cross-checks).
- Tidal radii are found in batches: `arborist.tidal.batch.king62_tidal_radii`,
  a compiled port of scipy's `brentq`.
- `arborist.potentials.packed.PackedPotentials` evaluates many NFW and
  stripped Green profiles at once; the DASH tables are evaluated as one
  tensor-product spline.
- `evolve_tree` processes each step in dependency rounds. New arguments
  `integrator="batched"|"scalar"` and `backend="numba"|"numpy"`.
- Release draws are pre-drawn, one per subhalo per step, so results no
  longer depend on processing order. Runs with releases on give different
  (statistically equivalent) realizations from the first version for the same seed.
- Result: 4× faster on a Milky Way-mass tree; batched and scalar runs agree
  to ~1e-14.
- Three concentration models: `grow_tree(..., concentration="zhao09" | "correa15" | "ludlow16")`
  (`arborist.concentration`). For a given seed every model has the same
  merger history. Production `params.yaml` files have a `concentration`
  block.
- Infall orbits are drawn from their own random stream, after the merger
  history and the concentrations. Trees for a given seed therefore differ
  from the first version (same merger history, different orbits).
- Constrained merger trees: `grow_tree(..., constraint=MergerConstraint(satellite_mass, redshift))`
  forces a satellite into the main branch (`arborist.constraints`),
  validated against brute-force selection of unconstrained trees.
- Tests consolidated into one file per part of the package, with a `slow`
  marker (`pytest -m "not slow"` takes about ten seconds).
- Surface density maps and movies: `Tree.surface_density()`,
  `Tree.plot_surface_density()` and `Tree.animate_surface_density()`
  (`arborist.projection`), and `Green.truncation_radius`.
- Host mass histories with or without splashback subhalos:
  `rings.host_growth_track(tree, splashback=False)`,
  `rings.splashback_mass` and `rings.plot_host_growth`.
- `Tree.animate_accretion()` and `Tree.plot3d()` take `splashback=False` to
  hide subhalos while they are outside the host's virial radius.
- Fixed: `animate_accretion`, `plot3d` and the position panel of
  `plot_subhalo_properties` placed a higher-order subhalo at the host's
  centre until its parent fell in. It now appears when its group does.
- `Tree.regrow()` now passes the tree's `ParkinsonParams` (it silently
  used the defaults before) and its concentration model.
- `PhysicsConfig.satgen()` gives SatGen's physics in one call.
- `ResolutionConfig`, `PhysicsConfig`, `ParkinsonParams` and `Status` are
  importable from `arborist`.
- numba is a required dependency. New `docs` extra; tests moved to `tests/`
  and tracked.
- Documentation site (Read the Docs).

### First working version

- First version: tree growth, the evolution loop ported from SatGen's
  `jsm_SubEvo.py`, HDF5 output, production scripts for the Symphony-MW
  and cluster-lensing projects.
