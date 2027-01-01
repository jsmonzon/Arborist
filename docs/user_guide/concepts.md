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

accretion (infall)
: The moment a halo crosses the virial radius of its parent and becomes a
  subhalo. The two words mean the same thing here. Its *accretion mass*
  $m_{\rm acc}$ and *accretion redshift* $z_{\rm acc}$ are recorded then.
  A subhalo of a group is accreted twice: by the group, and later with the
  group by the host. $m_{\rm acc}$ and $z_{\rm acc}$ are those of the first time, onto its
  own parent; the redshift of the second is `accretion_redshift_proper`. For a direct
  infall (order 1) they are the same.
  A branch of a merger tree only grows until it is accreted, so in Arborist
  the accretion mass is also the *peak mass*. In simulations the peak mass is
  usually larger, because halos can lose mass before they cross the virial
  radius (typically about 30% larger in Symphony, Nadler et al. 2023).

order
: How deep in the hierarchy a subhalo was when it was accreted: order 1
  fell straight into the host (a *direct infall*, or first-order subhalo),
  order 2 into an order-1 subhalo, and so on. The host itself is order 0. It is
  fixed at accretion (`order`).

order $k$ at a given time
: How deep a subhalo is at that moment: $k=1$ orbits the host, $k=2$ orbits a
  $k=1$ subhalo. It starts equal to the order and drops when the subhalo, or
  one that carries it, is released. Every step is saved
  (`dynamical_order_history`), and a canopy holds the value at its snapshot
  (`dynamical_order`).

current host
: The halo a subhalo is orbiting right now. It starts as the parent, but a
  subhalo can be *released* to its grandparent during evolution.

bound mass
: The mass $m$ a subhalo keeps after tidal stripping.

inclusive mass
: Every halo mass in Arborist includes the subhalos inside it. The host's
  mass includes all its subhalos; a subhalo's accretion and bound masses
  include its own sub-subhalos. So the host without its substructure (the
  *smooth host*) is its mass minus the subhalos orbiting it directly, never
  minus all subhalos (that would count nested ones twice).

splashback subhalo
: A subhalo that has been inside the host's virial radius and is, for now,
  outside it (also called *backsplash*). It is still part of the host's mass.
  Canopies flag every subhalo that is outside with `outside_rvir`; see
  [below](#splashback).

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

## Functions of the population

These are the forms used in every plot and in these docs. $\log$ is always
base 10.

subhalo mass function (SHMF)
: ${\rm d}N/{\rm d}\log m$, the number of subhalos per host per dex in mass.
  (Some papers use ${\rm d}N/{\rm d}\ln m$, which is smaller by a factor
  $\ln 10 = 2.30$, or the cumulative $N(>m)$.) The *unevolved* SHMF counts every
  subhalo ever accreted at its accretion mass; the *evolved* SHMF counts the
  survivors at their bound mass (van den Bosch, Tormen & Giocoli 2005; Jiang &
  van den Bosch 2016). Both count every order unless a page says otherwise.

radial distribution
: $N(<r/R_{\rm vir})$, the number of surviving subhalos within a distance $r$
  of the host's centre, in units of its virial radius.

mass-accretion history (MAH)
: $M(z)$, the host's mass along its main branch, or $M(z)/M_0$ with $M_0$ its
  mass at the final redshift, against $\log(1+z)$.

virial radius
: $R_{\rm vir}$, inside which the mean density is $\Delta_{\rm vir}(z)$ times the
  critical density, with $\Delta_{\rm vir}$ from Bryan & Norman (1998). All halo
  masses are the mass inside it, $M_{\rm vir}$.

## Inclusive masses

Because masses are inclusive, the mass of a halo is its *smooth* part plus
the masses of the subhalos orbiting it directly. The cluster used in these
docs keeps about 30% of its mass in subhalos at $z_0$ (about 69% is smooth),
and a few per cent of its mass is in subhalos outside $R_{\rm vir}$. {func}`~arborist.visualization.histories.plot_host_growth` shows all
three histories: everything accreted, only what is inside $R_{\rm vir}$, and
the smooth host. Maps and movies draw each halo with its smooth mass only, so
nothing is drawn twice.

(splashback)=
## Splashback subhalos

Which subhalos count matters when you compare with a simulation:

- Arborist follows every subhalo wherever it goes, so a canopy contains those
  outside $R_{\rm vir}$. For the population inside, cut on
  `canopy["r"] < canopy.host_rvir` (or `~canopy["outside_rvir"]`). The
  radial-distribution plot does this; the mass functions count every subhalo
  you pass them.
- When a group falls into the host, its subhalos count as accreted with it,
  though some of them are still outside $R_{\rm vir}$ and may never cross it.
  Halo catalogues list a splashback subhalo only if it has crossed. For the same
  definition, keep the subhalos that were inside at least once
  (`projects/symphony_calibration/measure_trees.py` does this).
- The host's mass in a merger tree includes everything accreted. A halo finder
  counts only what is inside $R_{\rm vir}$:
  `rings.host_growth_track(tree, splashback=False)`.

## Units

Masses are in $M_\odot/h$, lengths in kpc/$h$, velocities in kpc/Gyr
(physical) and times in Gyr. See {doc}`output` for every stored quantity.
