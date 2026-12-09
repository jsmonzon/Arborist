# Validation

Arborist is checked at three levels: against SatGen's own code, against
its own reference (scalar) integrator, and by unit tests of each
component. The scripts are in `validation/` and `benchmarks/`, and the
unit tests in `tests/`.

## 1. Against SatGen

The evolution loop was compared with SatGen's production loop
(`jsm_SubEvo.py`), running **SatGen's own source code** on the same
unevolved trees, with `PhysicsConfig.satgen()` and SatGen's relative
disruption criterion.

| Level | Test | Result |
|---|---|---|
| One step | 600 random (subhalo, step) states: host profile, Green profile, tidal radius, stripping, one orbit step | every quantity agrees to ≲ 1e-4; the residual comes from the root-finder and integrator tolerances and from ρ_crit,0 (277.5 in SatGen vs 277.537 in Colossus) |
| One subhalo | 7 subhalos over their whole lives (disrupting, heavily and lightly stripped, order 2, low mass) | identical fates at identical snapshots; mass and orbit agree to 1e-5–1e-3 with no drift over 9 orbits |
| Full tree, releases off | 1565 subhalos, $10^{13}\,M_\odot$ host | 99.4 % identical fates; median $|\Delta \log m|$ at $z=0$ of 6e-6 |
| Full trees, releases on | six hosts, $10^{13}$–$10^{14}\,M_\odot$, five seeds | survivor counts, release counts, $f_{\rm sub}$ and the mass function agree within seed-to-seed scatter |

The only systematic difference (9 of 1565 subhalos) is a failure of
SatGen's cylindrical integrator for exactly radial orbits through a
disrupted parent's centre: it clamps the radius at the axis and creates
energy. Arborist's in-plane integrator handles those orbits correctly.

## 2. Batched against scalar integration

The batched evolution (default) is checked subhalo by subhalo against the
scalar path (`integrator="scalar"`: one scipy DOPRI5 call per orbit) on a
$8\times10^{11}\,M_\odot/h$ tree with 1545 subhalos. The restructured
evolution loop itself was first checked against the previous loop: with
the scalar integrator the two are **bit-identical** for every subhalo.

```{image} _static/validation/batched_vs_scalar.png
:alt: Batched versus scalar evolution of one tree.
:width: 100%
```

| Comparison (1545 subhalos) | same fate | max $|\Delta\log m|$, median / worst | median $|\Delta x|/r$, median / worst |
|---|---|---|---|
| new loop vs previous loop (scalar) | 1545 | 0 / 0 | 0 / 0 |
| batched NumPy vs scalar | 1545 | 1e-14 / 1e-10 | 2e-15 / 5e-13 |
| batched numba vs scalar | 1545 | 1e-14 / 1e-10 | 2e-15 / 5e-13 |
| batched numba vs scalar, releases on | 1545 | 1e-14 / 3e-11 | 2e-15 / 5e-13 |

All event counts (disruptions, mergers, releases, artificial disruptions)
are identical. The differences are round-off: the batched integrator uses
the same Dormand–Prince method, error norm and step-size controller as the
Fortran code behind scipy, so it takes the same steps.

Wall time for this tree (4 cores):

| integrator | time |
|---|---|
| scalar (scipy, one orbit at a time) | 49 s |
| batched, NumPy | 28 s |
| batched, numba | 12 s |

After batching, most of the remaining time is the per-subhalo bookkeeping
and the pericentre/apocentre calculation at disruption.

## 3. Unit tests

`pytest tests` runs, among others:

- `test_packed.py`: packed potentials and DASH tables equal the scalar
  `NFW`/`Green` methods to 1e-13.
- `test_orbit_batch.py`: the batched integrator matches `Orbit.integrate`
  to 1e-10 for NFW and stripped hosts, with and without friction; the
  NumPy and numba backends agree; an orbit's result does not depend on its
  batch; energy and angular momentum are conserved without friction;
  friction removes angular momentum, faster for heavier satellites;
  circular orbits stay circular; radial orbits pass through the centre.
- `test_tidal_batch.py`: the compiled tidal radius equals
  `GvdBTidalTrack.tidal_radius` through every branch of its logic.
- `test_evolve_batched.py`: full evolution, batched vs scalar, releases on
  and off.
- `test_evolve.py`, `test_gvdb.py`, `test_green.py`, `test_nfw.py`,
  `test_orbit.py`, `test_grow.py`, `test_core.py`, `test_forest.py`,
  `test_parallel.py`: the physics rules, profiles, tree growth, the object
  model and parallel execution.

To reproduce the batched-vs-scalar comparison:

```bash
python benchmarks/batched_vs_scalar_run.py grow 8e11 1e-4 1
for label in scalar numpy numba; do
  for release in 0 1; do
    python benchmarks/batched_vs_scalar_run.py run 8e11 1 $label $release
  done
done
python benchmarks/batched_vs_scalar_plot.py
```
