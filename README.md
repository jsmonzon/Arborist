# Arborist

A class-based, HDF5-native successor to [SatGen](../SatGen) for growing
and evolving dark matter subhalo merger trees, integrating subhalo
orbits, and (optionally) attaching light, empirical baryonic physics.

Arborist is a ground-up reorganization of SatGen's physics (Jiang,
Green, Monzon et al.) around three real objects -- `Host`, `Subhalo`,
`Orbit` -- assembled into a `Tree`, rather than parallel dense numpy
arrays indexed by an integer branch id. It exists because that array
convention was directly responsible for several recurring pain points
in SatGen: a permanently dead array row from an off-by-one branch-id
bug that every downstream reader had to independently patch around,
duplicate "unevolved" + "_evo" copies of every tree on disk, no native
tree structure or visualization, and machine-specific hardcoded paths
instead of an installable package.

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
  them; `arborist.canopy` looks at a single (by default z=0) snapshot;
  `arborist.rings` looks at the full growth history. `tidal`/`baryons`
  deliberately kept their standard astrophysics names instead, since
  those are what a reader from the field will already recognize.
- **Light dependencies, detailed docstrings.** Core dependencies are
  `numpy`, `scipy`, `h5py`, `networkx`, `colossus`; `matplotlib` is
  optional (`pip install arborist[viz]`). Every public class/method
  docstring follows the SatGen convention of `Syntax:` / `Parameters:`
  / `Attributes:` sections. (Pre-release housekeeping note: docstrings
  right now explain design choices by contrasting with SatGen -- useful
  while we're building, but due for a pass before a PyPI release so
  nothing requires SatGen familiarity to understand. See project memory.)

## Free parameters

Every free parameter needed to grow and evolve a tree is consolidated into
two explicit, named objects -- `arborist.grow`'s arguments (cosmology,
`target_mass`/`z0`/`zmax`, `arborist.grow.ParkinsonParams`,
`arborist.config.ResolutionConfig`) for growth, and
`arborist.config.PhysicsConfig` for evolution -- rather than scattered
module-level constants. Both are logged in full (`.describe()`) every time
they're used, and both are saved on every tree (`arborist.io.hdf5`), so a
saved `.h5` file always records exactly what it was grown/evolved with.

### Growing a tree (`arborist.grow.grow_tree`)

- **Cosmology** (`h`, `Om0`, `Ob0`, `sigma8`, `ns`) -- passed to
  `arborist.cosmology.build_cosmology()` (a thin wrapper around
  [Colossus](https://bdiemer.bitbucket.io/colossus/)). Sets the background
  expansion history and linear power spectrum everything else (collapse
  barrier, growth factor, halo mass function) is built from. Each project
  under `projects/` records its own values in `params.yaml` -- e.g. the
  cosmology a given simulation suite (Symphony, a cluster-lensing target,
  ...) was actually run with.
- **`target_mass`, `z0`, `zmax`** -- the host halo mass [Msun/h] at `z0`
  (usually 0) and how far back in redshift the tree is grown. Initial
  conditions for this specific run, not physics.
- **`ParkinsonParams`: `G0`, `gamma1`, `gamma2`, `gamma3`** -- the
  extended-Press-Schechter merger-tree branching-rate calibration.
  *Parkinson, Cole & Hatton (2008), MNRAS 383, 557* -- the core algorithm
  Arborist ports. Defaults to the *Benson, Ludlow & Cole (2021), MNRAS*
  recalibration of these four coefficients (SatGen's own production
  default), rather than Parkinson+08's original fit.
- **`ResolutionConfig`: `leaf_mass_resolution`, `disruption_mass_resolution`,
  `spatial_resolution_kpc_h`, `max_branches`** -- the truncation knobs: how
  small a branch's mass can be before growth stops (`leaf_mass_resolution`),
  how small a bound mass can get before `Tree.evolve()` calls a subhalo
  disrupted (`disruption_mass_resolution`), a numerical floor used by the
  King (1962) tidal-radius root-search (`spatial_resolution_kpc_h`), and a
  branching-factor cap per node (`max_branches`). These are numerical/
  implementation choices tuned per-run, not values from a specific paper --
  unlike SatGen, Arborist requires the two mass knobs as absolute Msun/h
  (not fractions of some other mass), see "Design principles" above.
- **`seed`** -- random seed for the stochastic branching draws (and, via
  *Li, Zhao, Jing, Han & Dong (2020), ApJ 905, 177*'s universal infall-
  kinematics model, each subhalo's initial orbit) -- see
  `arborist.grow`'s module docstring. Concentrations follow
  *Zhao, Jing, Mo & Börner (2009), ApJ 707, 354*.

### Evolving a tree (`Tree.evolve`, via `arborist.config.PhysicsConfig`)

- **`beta_DF`** (default 0.75) -- the Coulomb-logarithm prefactor in the
  dynamical-friction deceleration applied to every orbit, i.e. the
  *Chandrasekhar (1943), ApJ 97, 255* dynamical-friction formula for a
  Maxwellian background, with Coulomb log fixed to
  `ln(M_host/m_satellite)`. The fiducial `beta_DF=0.75` (rather than the
  "textbook" 1.0) is the calibrated value from
  *Green & van den Bosch (2020), MNRAS 491, 2091* (also cited as "Green &
  van den Bosch 2019" for its arXiv preprint date elsewhere in this
  codebase -- same paper).
- **`A_tidal`** (default 0.55), **`alpha_mode`** (`"conc"` or `"fixed"`),
  **`alpha_fixed`** -- together set the tidal-stripping efficiency `alpha`
  each step (`arborist.tidal.gvdb.alpha_from_concentration`):
  `alpha_mode="conc"` (SatGen's own production default) computes it from
  the instantaneous host/subhalo concentration ratio with `A_tidal` as the
  overall normalization; `alpha_mode="fixed"` uses `alpha_fixed` directly
  instead. Both the normalization and the underlying tidally-stripped
  density-profile model (`arborist.potentials.green.Green`'s transfer
  function -- see below) are from *Green & van den Bosch (2020), MNRAS
  491, 2091*.
- **`tidal_radius_choice`** (`"King62"`) -- the tidal-radius formula used
  to decide how much mass is stripped each step. *King (1962), AJ 67,
  471* -- the classic Jacobi/tidal-radius equation, `(M/r^3)(2 -
  dlnM/dlnr) + Omega^2/G` in this codebase's fully-physical-units form
  (see `arborist.tidal.gvdb`'s module docstring for the derivation).
- **`min_tidal_radius_kpc_h`** (default 1e-3) -- a numerical floor on that
  root-search, not from a specific reference.
- **`merger_crit`** (default -2.0) -- log10 threshold: a subhalo merges
  with its immediate parent the first step its position AND velocity,
  relative to that parent, both fall within `10**merger_crit` of the
  parent's own `rmax`/`Vmax` (see `Subhalo.merge_if_close`). This is an
  internal calibration from this project's own SatGen-lineage code
  (`jsm_ASH.py`/`run_ASH.py`, Jiang, Green, Monzon et al.), not a value
  from a separate published paper -- flagged here explicitly rather than
  attributed to a reference that doesn't exist.
- **`seed`** -- random seed for the stochastic order-release ejection draw
  (`Tree._maybe_release`), independent of the growth-time `seed` above.

### Density-profile evolution (not a free parameter, but worth noting here)

Every subhalo's density profile at any recorded step is fully determined
by `accretion_mass`, `accretion_concentration`, `accretion_redshift`
(frozen at infall) and its current bound fraction -- the
*Green & van den Bosch (2020)* transfer function `H(x | f_b, c_s)`
(`arborist.potentials.green.Green.transfer`). Nothing about the profile
itself is a free knob beyond `A_tidal`/`alpha_mode`/`alpha_fixed` above,
which govern how fast `f_b` decreases, not the profile shape at a given
`f_b`. `Tree.reconstruct_potential(subhalo, step)` rebuilds this exactly
from what's already persisted to disk.

### Not yet exposed as free parameters (hardcoded)

- The Coulomb logarithm's functional form itself, `ln(M_host/
  m_satellite)` -- only the prefactor (`beta_DF`) is a knob; SatGen's
  other `lnL_type` options were never ported (this is the only one its
  own production runs use).
- The `scipy.integrate.ode` (dopri5) integrator's tolerances --
  `nsteps=500`, `max_step=0.1`, `rtol=1e-5`, `atol=1e-5`
  (`arborist.core.orbit`).
- `arborist.tidal.artificial_disruption`'s Eq. 13 fit constants (A-F,
  *Green, van den Bosch & Jiang (2021)*) -- calibration constants, not
  meant to be tunable. `LOG_M_CALIBRATION_FLOOR` (the log10(m_acc) below
  which that model is calibration-floor-warned rather than clipped -- see
  that module's docstring) is technically adjustable in code but not yet
  exposed in any `params.yaml`.

## Layout

Everything under `src/arborist/` is the one thing you actually need
installed to run any notebook or script below -- it's the real,
`pip install`-able package (`import arborist`). Nothing else in the
repo is imported as a package; `notebooks/tutorials/` just imports
`arborist` normally, like any other user of the library would.
`validation/` (scripts, tests, and past validation-run notebooks) is
gitignored -- it's the dev-time record of how this code was checked
against SatGen and the literature, not something a new user needs.

    src/arborist/                    # <-- the installable package; everything else in this
                                      #     repo is notebooks/scripts/tests that USE it
        config.py                    # ResolutionConfig, get_logger
        constants.py                 # shared physical constants (G, ...)
        cosmology.py                 # build_cosmology() (Colossus) + deltac(z)/its inverse
        grow.py                      # Parkinson+08 tree growth + Li+2020 orbit init -> a Tree
        forest.py                    # Forest: a batch of independently-grown Trees
        canopy.py                    # Canopy: a single-snapshot view of a Tree's subhalos
        rings.py                     # full growth-history inspection + plotting
        parallel.py                  # run_in_parallel: optional multiprocessing.Pool
                                      # backing for Forest.grow(ncpus=...) and
                                      # projects/*/run.py's --ncpus
        core/
            tree.py                  # Tree: graph container, evolve/save/load/draw/animate/plot3d
            host.py                  # Host: central halo, MAH, global time axis
            subhalo.py               # Subhalo: one branch, status, own time series
            orbit.py                 # Orbit: phase-space integration (+ 1D spherical fast path)
        potentials/
            base.py                  # Potential ABC + @physical decorator + plot_density/plot_circular_velocity
            nfw.py                   # NFW potential (validated against SatGen's profiles.NFW)
            green.py                 # Green & van den Bosch (2019) tidally-stripped NFW profile
            etc/                     # DASH-calibration interpolation tables Green needs at runtime
        tidal/
            base.py                  # TidalTrack ABC
            gvdb.py                  # GvdBTidalTrack: Green & van den Bosch (2019) mass-loss driver
        baryons/
            base.py                  # BaryonModel ABC (stellar mass, disc growth, feedback -- not yet implemented)
        io/
            hdf5.py                  # save_tree / load_tree, single-file-per-tree schema

    notebooks/
        tutorials/
            start_up.ipynb           # walkthrough: cosmology -> grow -> evolve -> visualize -> forest

    validation/                      # gitignored -- everything used to check this code against
                                      # SatGen and the literature; not part of the tracked repo
                                      # and not needed to use arborist as a new user
        scripts/                     # one-off validation/comparison/figure scripts, run from the
                                      # repo root (`python validation/scripts/<name>.py`);
                                      # validate_against_satgen.py and stress_test_resolution.py
                                      # are loaded by file path from the two notebooks below
            validate_against_satgen.py   # statistical cross-check vs SatGen's own machinery
            build_mw_trees.py            # grow+evolve+save a batch of trees to local_data/trees/
            ...                          # (see the script itself for what each one does/produces)
        tests/                       # pytest suite -- imports `arborist` like any other user
            test_core.py                 # object-model smoke tests
            test_grow.py                 # tree-growth invariants (determinism, monotonic MAH, regrow)
            test_nfw.py / test_green.py / test_gvdb.py / test_orbit.py
        notebooks/
            validate_cosmology.ipynb # Colossus vs. SatGen: barrier/variance/time/population + speed tests
            validation_suite.ipynb   # runs the validation/scripts scripts and shows their output

    local_data/                      # gitignored -- generated trees/figures land here, nothing
                                      # under it is committed; safe to delete and regenerate anytime

## Status

Cosmology (via Colossus, called directly -- `build_cosmology()`), the
NFW potential, and tree growth (`grow_tree`, via the Parkinson+08
algorithm + Li+2020 orbit initialization) are implemented, unit-tested,
and validated:

- `NFW` was checked directly against SatGen's own `profiles.NFW`
  output for the same (mass, concentration, z) -- agree to ~1e-4
  relative.
- `grow_tree` was checked statistically against SatGen's actual
  `cosmo`/`init`/`aux`/`profiles` machinery (not a re-derivation --
  the real functions, run side by side): matched branch-count
  statistics (mean/std within 1-2%) and a KS test on the accretion-mass
  distribution that doesn't reject "same distribution" (p~0.2-0.3 across
  repeated runs). Run `validation/scripts/validate_against_satgen.py` to reproduce.
  Exact per-draw agreement isn't expected or checked, since Colossus's
  growth factor is a different (more exact) computation than SatGen's
  CPT92 fitting-formula approximation. See `validation/notebooks/validate_cosmology.ipynb`
  for the full metric-by-metric comparison (deltac/sigma/age/dynamical-time
  agreement, plus speed tests).
- Not yet validated: absolute wall-clock speed. In the same comparison,
  Arborist's tree growth ran modestly *slower* than SatGen's own code at
  matched resolution (Arborist ~1.5x SatGen's per-tree wall time for 12
  trees at `leaf_mass_resolution` = 1e-3 of the host mass, run to run) --
  Colossus's `sigma()` call does more work per evaluation than SatGen's
  flat interpolation lookup. Worth profiling before relying on this
  being faster in practice.

Orbit *integration*, tidal stripping, HDF5 I/O, and baryonic physics are
still `NotImplementedError` stubs -- see each module's docstring for
exactly what's stubbed and what SatGen source it should be ported from.

## Roadmap

1. ~~`Tree`/`Host`/`Subhalo` graph container + HDF5 I/O~~ (container done; HDF5 I/O still stubbed)
2. ~~Cosmology (Colossus, called directly) + `NFW` potential + `grow_tree`~~ **done, tested, validated**
3. Port the rest of `profiles.py` (Green, Dekel, ...) and the `orbit.py`
   integrator into `arborist.potentials` / `Orbit`, including the 1D
   spherical fast path
4. `TidalTrack` and `BaryonModel` implementations, ported from
   `evolve.py` / `galhalo.py`
5. Performance + correctness passes: profile `grow_tree` against SatGen
   (see Status above -- currently slower, not faster), the order-release
   prescription (testable in isolation now that a subhalo is a real
   object), HDF5 save/load

## Installing

Dependencies are declared once, in `pyproject.toml` -- that stays the
single source of truth no matter how you manage your Python
environment.

Into an existing environment (conda, venv, or otherwise -- e.g. the
same environment already used for SatGen):

    pip install -e ".[viz,dev]"
    pytest validation/tests/

Or, a dedicated conda environment for Arborist:

    conda env create -f environment.yml
    conda activate arborist
    pip install -e ".[viz,dev]"
    pytest validation/tests/

`environment.yml` only provisions Python + pip; it deliberately doesn't
duplicate the dependency list from `pyproject.toml`, so there's one
place for that list to go stale instead of two. Either path ends with
the same `pip install -e .`, so `arborist` is only ever actually
installed by pip.

    # optional: cross-check against SatGen's own machinery (needs
    # SatGen's src/ + requirements.txt installed; edit SATGEN_SRC at
    # the top of the script if SatGen isn't a sibling directory)
    python validation/scripts/validate_against_satgen.py

    # walkthrough
    jupyter notebook notebooks/tutorials/start_up.ipynb

    # validation notebooks (re-run past cross-checks against SatGen/literature)
    jupyter notebook validation/notebooks/validate_cosmology.ipynb
    jupyter notebook validation/notebooks/validation_suite.ipynb
