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
release. Until the 2026-12-21 restructure they also checked that the compiled integrator matched
a pure-Python reference to $10^{-10}$; the reference path has since been
removed.

## Against SatGen

With `PhysicsConfig.satgen()` and SatGen's relative disruption criterion,
Arborist reproduces SatGen's own evolution code subhalo by subhalo (fates,
masses and orbits agree to $10^{-5}$–$10^{-3}$). What Arborist adds is
speed: all orbits of a time step are integrated together by a compiled
integrator. A timing comparison against SatGen on identical trees will be
added here.
