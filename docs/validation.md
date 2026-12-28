# Validation

## Installation check

`pytest tests` (see {doc}`installation`) grows, evolves, saves and loads one
small tree and makes every plot. It checks that an install works, not the
physics.

## Physics tests

The physics tests -- growth, concentrations, potentials and their DASH
tables, orbits and conservation laws, tidal radii and mass loss, the
evolution loop, HDF5 round trips and parallel runs -- are kept with the
validation scripts outside the public repository and run before each
release.

## Against SatGen

With `PhysicsConfig.satgen()` and SatGen's relative disruption criterion,
Arborist reproduces SatGen's own evolution code subhalo by subhalo (fates,
masses and orbits agree to $10^{-5}$–$10^{-3}$). What Arborist adds is
speed: all orbits of a time step are integrated together by a compiled
integrator.

```{image} _static/validation/speed.png
:alt: Time per tree for Arborist and SatGen against resolution.
:width: 100%
```

Measured time per tree on one core of the same machine, for a
$10^{12}\,M_\odot$ host with the leaf mass equal to the disruption floor
(`docs/_scripts/speed_figure.py`).

## Constrained merger trees

Trees with a forced satellite infall reproduce a brute-force selection of
unconstrained trees; see {doc}`user_guide/constrained`.
