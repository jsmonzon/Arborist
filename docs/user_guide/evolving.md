# Evolving a tree

```python
tree.evolve(physics=PhysicsConfig())
```

{func}`~arborist.evolve.evolve_tree` steps every subhalo from its accretion
to the end of the host's time grid. It is a step-for-step port of SatGen's
production loop (`jsm_SubEvo.py`).

## One step

For a step from $z_i$ to $z_{i-1}$ (duration $\Delta t$), every subhalo,
parent before child:

1. **Accretion.** On its accretion step a subhalo gets a
   {class}`~arborist.potentials.green.Green` profile (from its accretion
   mass and concentration) and an {class}`~arborist.core.orbit.Orbit` in
   its parent's potential.
2. **Profile update.** The bound mass found on the previous step is
   applied to its Green profile. The update is deferred to here so that
   its own subhalos, later in the same step, still see the profile from
   the start of the step.
3. **Tidal stripping.** The King (1962) tidal radius $l_t$ is found at the
   subhalo's position, and the bound mass drops by
   $$\Delta m = \alpha\,[m - m(<l_t)]\,\frac{\Delta t}{t_{\rm dyn}}$$
   where $t_{\rm dyn}$ is the host's dynamical time at that radius and
   $\alpha$ depends on the host and subhalo concentrations (as in SatGen,
   Jiang et al. 2021). The new mass is floored at the disruption
   mass.
4. **Orbit.** If the subhalo survives, its orbit is integrated over
   $\Delta t$ in the host potential, frozen for the step, under gravity and
   Chandrasekhar (1943) dynamical friction computed with the mass from the
   start of the step. If it is disrupted, its orbit stops (internally it is
   parked at SatGen's placeholder position, so everything downstream
   behaves as in SatGen), and the saved row of that step has NaN position
   and velocity.
5. **Release.** A subhalo outside its parent's tidal radius is released
   to its grandparent with probability $\alpha\,\Delta t / t_{\rm dyn}$; its
   coordinates are added to its parent's.
6. **Record.** The new state is appended to its histories; merging and the
   artificial-disruption flag are checked.

## Speed

```{image} ../_static/validation/speed.png
:alt: Time per tree for Arborist and SatGen, growing and evolving, against resolution.
:width: 100%
```

Time per tree against resolution, measured on one core of the same machine
for a $10^{12}\,M_\odot$ host, with the leaf mass equal to the disruption
floor (Arborist with `PhysicsConfig.satgen()`; one tree per point). See
{doc}`resolution` for the cost at finer resolution.

All host potentials are frozen within a step, so the only dependency
between subhalos in a step is parent → child. The loop therefore splits the
subhalos of each step into **rounds**: round 1 holds every subhalo whose
host is already done (at first, those orbiting the main host), round 2
those orbiting round-1 subhalos, and so on. Within a round:

- the tidal radii are found together, by a compiled port of scipy's
  Brent root-finder ({func}`~arborist.tidal.base.king62_tidal_radii`);
- the orbits are integrated together
  ({func}`~arborist.core.orbit.integrate_orbits`, compiled with numba),
  each with its own adaptive step size, by the Dormand–Prince 5(4) method
  with the step control of the DOPRI5 code that SatGen calls through scipy;
- the bookkeeping (stripping, releases, records) runs in parent-before-child
  order, one subhalo at a time.

```{image} ../_static/evolution_step.svg
:alt: One evolution step, split into rounds.
:width: 100%
```

### Why the orbit is integrated in its plane

In a spherical host, gravity is radial and dynamical friction is
anti-parallel to the velocity, so neither has a component out of the
orbital plane: the plane does not precess, even though friction removes
energy and angular momentum. Arborist therefore integrates

$$
\dot r = v_r,\quad \dot\theta = \frac{v_\theta}{r},\quad
\dot v_r = \frac{v_\theta^2}{r} + g_r(r) + k\,v_r,\quad
\dot v_\theta = -\frac{v_r v_\theta}{r} + k\,v_\theta
$$

with $k$ the friction coefficient. This is exact, not an approximation,
and unlike SatGen's cylindrical coordinates it has no singular axis: a
radial orbit passes cleanly through the centre.

```{note}
**Spherical hosts only.** Every host potential in Arborist (NFW, and the
stripped Green profile) is spherical, and the integrator relies on it for
its speed. A baryonic disc (e.g. a Miyamoto–Nagai profile, as in SatGen)
would make the host non-spherical: orbits would precess out of their plane
and would need full 3D integration in the compiled kernel. A disc is
planned together with the rest of the baryonic physics, not yet available.
```

## One history, different physics

Because a grown tree can be rebuilt from its seed, the same merger history
can be evolved with different physics:

```python
for beta in (0.5, 0.75, 1.0):
    t = tree.regrow()
    t.evolve(physics=PhysicsConfig(beta_DF=beta))
    t.save(f"tree_beta{beta}.h5")
```

Seeds and reproducibility are described in {ref}`reproducibility`.

## What an evolved tree looks like

```{image} ../_static/analysis/mass_functions.png
:alt: Accretion- and bound-mass functions of the reference cluster at 1e-6.
:width: 49%
```
```{image} ../_static/analysis/subhalo_properties.png
:alt: The history of one subhalo: mass, stripping, distance and order.
:width: 49%
```

Left: the reference cluster's subhalo mass function at $10^{-6}M_{\rm vir}$,
before (accretion mass, every subhalo ever accreted) and after evolution
(bound mass of the survivors at $z_0$). Right: one subhalo that fell in as a
sub-subhalo, was released to the host, and lost most of its mass
({func}`~arborist.visualization.histories.example_subhalo`).
