# Validation

## Unit tests

`pytest` runs the whole suite (about a minute); `pytest -m "not slow"`
skips the ten tests that grow or evolve whole trees and finishes in about
ten seconds. One file per part of the package:

| File | Tests |
|---|---|
| `test_grow.py` | `grow_tree` terminates, is deterministic, has monotonic histories; `regrow`; `Forest` gives the same trees for any number of processes |
| `test_concentration.py` | Correa+15 against COMMAH, Ludlow+16 against Colossus, shared merger histories, save/load/regrow |
| `test_potentials.py` | NFW h-scaling against a first-principles calculation; the Green profile and its DASH tables; packed potentials equal the scalar methods to 1e-13 |
| `test_orbits.py` | the batched integrator matches `Orbit.integrate` to 1e-10; NumPy and numba agree; conservation laws; friction; circular and radial orbits |
| `test_tidal.py` | tidal radius and mass loss; the compiled tidal radius equals the scalar one in every branch |
| `test_evolve.py` | Coulomb-log floor, release on host termination, disruption floors; batched vs scalar evolution of a grown tree |
| `test_tree.py` | tree structure, HDF5 round trips (including older files), trajectories, `reconstruct_potential`, pericentres |
| `test_parallel.py` | `run_in_parallel` ordering, callbacks and error handling; one numba thread per worker; `Forest.evolve`, `save` and `load` give the same trees for any number of processes |

## Against SatGen

With `PhysicsConfig.satgen()` and SatGen's relative disruption criterion,
Arborist reproduces SatGen's own evolution code subhalo by subhalo (fates,
masses and orbits agree to $10^{-5}$–$10^{-3}$). What Arborist adds is
speed: all orbits of a time step are integrated together by a compiled
integrator. A timing comparison against SatGen on identical trees will be
added here.
