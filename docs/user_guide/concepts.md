# Core concepts

The words the rest of these docs use, in one place.

## Objects

| Term | Meaning |
|---|---|
| {class}`~arborist.core.tree.Tree` | One merger tree: the host and every subhalo that fell into it. Grown, evolved, saved and loaded as one unit. |
| {class}`~arborist.core.host.Host` | The central halo at the root of the tree. Its redshift grid is the tree's time grid. |
| {class}`~arborist.core.subhalo.Subhalo` | One branch of the tree: a halo that fell into the host or into another subhalo. |
| {class}`~arborist.core.orbit.Orbit` | A subhalo's position and velocity relative to the halo it orbits. |
| {class}`~arborist.forest.Forest` | Many independent trees of the same host mass, run one tree per core. |

## Words used for subhalos

order
: How deep in the tree a subhalo sits. Order 1 fell straight into the host,
  order 2 into an order-1 subhalo, and so on.

accretion (infall)
: The moment a subhalo falls into its parent. Its *accretion mass* and
  *accretion redshift* are recorded then.

current host
: The halo a subhalo is orbiting right now. It starts as the parent, but a
  subhalo can be *released* to its grandparent during evolution.

bound mass
: The mass a subhalo keeps after tidal stripping.

inclusive mass
: Every halo mass in Arborist includes the subhalos inside it. The host's
  mass includes all its subhalos; a subhalo's accretion and bound masses
  include its own sub-subhalos. So the host without its substructure (the
  *smooth host*) is its mass minus the subhalos orbiting it directly, never
  minus all subhalos (that would count nested ones twice).

splashback subhalo
: A subhalo that has passed through the host and is, for now, outside its
  virial radius. It is still part of the host's mass. Canopies flag it with
  the `outside_rvir` column.

status
: What happened to a subhalo by the end of the run:
  `SURVIVING`, `DISRUPTED` (stripped below the disruption mass), `MERGED`
  (sank into the centre of its host) or `UNBORN` (not yet accreted).

## Two steps

1. **Grow** ({func}`~arborist.grow.grow_tree`): build the merger history
   (who fell into whom, when, with what mass and concentration) and give each
   subhalo an orbit at infall.
2. **Evolve** ({meth}`Tree.evolve <arborist.core.tree.Tree.evolve>`): follow
   every orbit under gravity and dynamical friction, strip mass with tides,
   and decide each subhalo's fate.

## Inclusive masses and splashback subhalos

Because masses are inclusive, the mass of a halo is its *smooth* part plus
the masses of the subhalos orbiting it directly. The cluster used in these
docs keeps about 30% of its mass in subhalos at $z_0$ (about 69% is smooth),
and a few per cent of its mass is in splashback subhalos, outside $r_{\rm
vir}$. {func}`~arborist.visualization.histories.plot_host_growth` shows all
three histories: everything accreted, only what is inside $r_{\rm vir}$, and
the smooth host. Maps and movies draw each halo with its smooth mass only, so
nothing is drawn twice.

## Units

Masses are in $M_\odot/h$, lengths in kpc/$h$, velocities in kpc/Gyr
(physical) and times in Gyr. See {doc}`output` for every stored quantity.
