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

## Units

Masses are in $M_\odot/h$, lengths in kpc/$h$, velocities in kpc/Gyr
(physical) and times in Gyr. See {doc}`output` for every stored quantity.
