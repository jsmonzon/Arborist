# Core concepts

Arborist models a merger tree with four kinds of object.

```{list-table}
:header-rows: 1
:widths: 18 82

* - Object
  - What it is
* - {class}`~arborist.core.tree.Tree`
  - One merger tree: a [networkx](https://networkx.org) directed graph
    whose root is the host and whose other nodes are subhalos. Edges
    point from a host to the subhalos that fell directly into it. It
    also stores the configuration it was grown and evolved with, and
    has the save, load and plotting methods.
* - {class}`~arborist.core.host.Host`
  - The central halo: its mass-accretion history and concentration on
    the tree's redshift grid, and its {class}`~arborist.potentials.nfw.NFW`
    potential at any of those redshifts (`Host.potential_at`). The
    host's redshift grid is the time grid of the whole tree.
* - {class}`~arborist.core.subhalo.Subhalo`
  - One branch: its parent, its mass history before infall, its
    accretion mass, concentration and redshift, its orbit at infall,
    and, after evolution, its histories and final `status`.
* - {class}`~arborist.core.orbit.Orbit`
  - One subhalo's phase-space position relative to its current host,
    and the integrator that moves it.
```

## Order and hosts

A subhalo's **order** is its depth in the tree at accretion: order 1 fell
directly into the host, order 2 into an order-1 subhalo, and so on. During
evolution a subhalo can be *released* from its parent to its grandparent,
so its **current host** and **dynamical order** can change;
`Subhalo.current_host` and `Subhalo.dynamical_order` track that, and
`current_host_history` records it at every step.

## Status

{class}`~arborist.core.subhalo.Status` is an explicit attribute rather
than something inferred from sentinel values:

| Status | Meaning |
|---|---|
| `UNBORN` | not yet accreted (before evolution, or before its accretion step) |
| `SURVIVING` | bound mass above the disruption floor |
| `DISRUPTED` | stripped to the disruption floor; evolution stopped |
| `MERGED` | coalesced with its host (`PhysicsConfig.merger_crit`); evolution stopped |

`Subhalo.termination_reason` says which rule ended a subhalo's evolution.

## Units

| Quantity | Unit |
|---|---|
| mass | $M_\odot/h$ |
| length, position | kpc/$h$ |
| velocity | kpc/Gyr, physical (not $h$-scaled) |
| time | Gyr |

Potentials have *native* methods (`density`, `enclosed_mass`, `fgrav`, …)
that work in these units, and generated `*_physical` twins
(`density_physical`, …) that take and return physical kpc and $M_\odot$.
The orbit integrator works in physical units internally.

## Potentials

Every density profile implements {class}`~arborist.potentials.base.Potential`.
Two exist:

- {class}`~arborist.potentials.nfw.NFW` (Navarro, Frenk & White 1997):
  the host, and subhalos before infall.
- {class}`~arborist.potentials.green.Green` (Green & van den Bosch 2019):
  an NFW halo after tidal stripping, as a function of its bound fraction.
  Every subhalo carries one from accretion on, and it is the potential its
  own subhalos orbit in.

Both are spherical, which lets the orbit be integrated in its orbital
plane (see {doc}`evolving`).
