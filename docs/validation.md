# Validation

## Installation check

`pytest tests` (see {doc}`installation`) grows, evolves, saves and loads one
small tree and makes every plot. It checks that an install works, not the
physics.

## Physics tests

The physics tests -- growth, concentrations, potentials and their DASH
tables, orbits and conservation laws, tidal radii and mass loss, the
evolution loop, HDF5 round trips and parallel runs -- are kept with the
validation scripts outside the public repository. They were written for an
earlier version of the code and have to be updated before the first release;
the installation check covers a few of the same points (radial orbits through
the centre conserve energy, average growth does not depend on the leaf mass, a
saved tree evolves again to the same result).

## Against SatGen

With `PhysicsConfig.satgen()` and SatGen's relative disruption criterion,
Arborist reproduces SatGen's own evolution code subhalo by subhalo (fates,
masses and orbits agree to $10^{-5}$–$10^{-3}$). What Arborist adds is
speed: all orbits of a time step are integrated together by a compiled
integrator.

Two later corrections make Arborist differ from SatGen on purpose. The
$\gamma_3$ factor also applies to the smooth accretion, so trees grown with
$\gamma_3\neq0$ are not SatGen's; and orbits are integrated in Cartesian
coordinates, which changes only orbits that pass very close to the centre of
their host (see the {doc}`changelog`).

```{image} _figures/speed.png
:alt: Time per tree for Arborist and SatGen against resolution.
:width: 100%
```

Measured time per tree on one core of the same machine, for a
$10^{12}\,M_\odot$ host with the leaf mass equal to the disruption floor
(figure from {doc}`tutorials/02_evolving_a_tree`).

## Against simulations

A comparison with the 45 Milky-Way hosts of the Symphony suite (Nadler et al.
2023) is under way: the subhalo mass function and radial distribution at $z=0$ and
the host mass-accretion histories, for three published merger-tree calibrations.
The scripts are in `projects/symphony_calibration`.

## Constrained merger trees

Trees with a forced satellite infall reproduce a brute-force selection of
unconstrained trees; see {doc}`user_guide/constrained`.
