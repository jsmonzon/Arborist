# Changelog

## 0.2.0 (unreleased)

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
  (statistically equivalent) realizations from 0.1 for the same seed.
- Result: 4× faster on a Milky Way-mass tree; batched and scalar runs agree
  to ~1e-14.
- Three concentration models: `grow_tree(..., concentration="zhao09" | "correa15" | "ludlow16")`
  (`arborist.concentration`). For a given seed every model has the same
  merger history. Production `params.yaml` files have a `concentration`
  block.
- Infall orbits are drawn from their own random stream, after the merger
  history and the concentrations. Trees for a given seed therefore differ
  from 0.1 (same merger history, different orbits).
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

## 0.1.0

- First version: tree growth, the evolution loop ported from SatGen's
  `jsm_SubEvo.py`, HDF5 output, production scripts for the Symphony-MW
  and cluster-lensing projects.
