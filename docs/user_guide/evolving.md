# Evolving a tree

```python
tree.evolve(physics=PhysicsConfig())
```

{func}`~arborist.evolve.evolve_tree` steps every subhalo from its accretion
to the end of the host's time grid. The steps are those of SatGen (Jiang et
al. 2021; Green, van den Bosch & Jiang 2021).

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

   $$
   \Delta m = \alpha\,[m - m(<l_t)]\,\frac{\Delta t}{t_{\rm dyn}(r)},\qquad
   t_{\rm dyn}(r) = \sqrt{\frac{3\pi}{16\,G\,\bar\rho_{\rm host}(<r)}},
   $$

   with the stripping efficiency (Green, van den Bosch & Jiang 2021)

   $$
   \alpha = A_{\rm tidal}
   \left(\frac{c_{\rm sub}/c_{\rm host}}{2}\right)^{-1/3},
   $$

   where $c_{\rm sub}$ is the subhalo's concentration at accretion and
   $c_{\rm host}$ the current one of its host. $A_{\rm tidal}=0.55$ was
   calibrated on the DASH simulations. The new mass is floored at the
   disruption mass.
4. **Orbit.** If the subhalo survives, its orbit is integrated over
   $\Delta t$ in the host potential, frozen for the step, under gravity and
   Chandrasekhar (1943) dynamical friction computed with the mass from the
   start of the step. The Coulomb logarithm is
   $\beta_{\rm DF}\ln(M_{\rm host}/m)$; $\beta_{\rm DF}=0.75$ was calibrated on
   the Bolshoi simulation (Green, van den Bosch & Jiang 2021). If it is disrupted, its orbit stops (internally it is
   parked at SatGen's placeholder position, so everything downstream
   behaves as in SatGen), and the saved row of that step has NaN position
   and velocity.
5. **Release.** A subhalo outside its parent's tidal radius is released
   to its grandparent with probability $\alpha\,\Delta t / t_{\rm dyn}$, with the
   parent's own $\alpha$ and $t_{\rm dyn}$ (Green, van den Bosch & Jiang 2021), times
   `release_rate` (1 by default). Its coordinates are added to its parent's.
6. **Record.** The new state is appended to its histories; merging and the
   artificial-disruption flag are checked.

## Speed

```{image} ../_figures/speed.png
:alt: Time per tree for Arborist and SatGen, growing and evolving, against resolution.
:width: 100%
```

Time per tree against resolution, measured on one core of the same machine
for a $10^{12}\,M_\odot$ host, with the leaf mass equal to the disruption
floor (Arborist with `PhysicsConfig.satgen()`; one tree per point), from
{doc}`../tutorials/02_evolving_a_tree`. See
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
\dot x = v_x,\quad \dot y = v_y,\quad
\dot v_x = g_r(r)\,\frac{x}{r} + k\,v_x,\quad
\dot v_y = g_r(r)\,\frac{y}{r} + k\,v_y
$$

with $x, y$ the coordinates in the plane and $k$ the friction coefficient.
This is exact, not an approximation, and unlike SatGen's cylindrical
coordinates it has no singular axis: a radial orbit passes cleanly through
the centre.

```{note}
**Spherical hosts only.** Every host potential in Arborist (NFW, and the
stripped Green profile) is spherical, and the integrator relies on it for
its speed. A baryonic disc (e.g. a Miyamoto–Nagai profile, as in SatGen)
would make the host non-spherical: orbits would precess out of their plane
and would need full 3D integration in the compiled kernel. A disc is
planned together with the rest of the baryonic physics, not yet available.
```

## One history, different physics

`evolve` always starts again from accretion, so one merger history can be
evolved any number of times, also when the tree is read from a file. There is
no need to grow it again:

```python
tree = Tree.load("tree.h5")
for beta in (0.5, 0.75, 1.0):
    tree.evolve(physics=PhysicsConfig(beta_DF=beta), seed=1, ad_seed=2)
    tree.save(f"tree_beta{beta}.h5")
```

The same seeds in every run leave the physics as the only difference. From a
double-precision file the result is identical to evolving the original tree;
from a single-precision file, masses differ by a few parts in $10^{6}$.

Seeds and reproducibility are described in {ref}`reproducibility`.

## What an evolved tree looks like

```{image} ../_figures/mass_functions.png
:alt: Accretion- and bound-mass functions of the reference cluster at 1e-6.
:width: 49%
```
```{image} ../_figures/one_subhalo.png
:alt: The history of one subhalo: mass, stripping, distance and order.
:width: 49%
```

Left: the reference cluster's subhalo mass function at $10^{-6}M_{\rm vir}$,
unevolved (accretion mass, every subhalo ever accreted) and evolved
(bound mass of the survivors at $z_0$). Right: one subhalo that fell in as a
sub-subhalo, was released to the host, and lost most of its mass
({func}`~arborist.visualization.histories.example_subhalo`). Both are from
{doc}`../tutorials/03_visualizing_a_tree`.
