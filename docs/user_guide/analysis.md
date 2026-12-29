# Visualization

Every figure and movie Arborist makes is a function in
{mod}`arborist.visualization`. Each takes a `Tree`, a
{class}`~arborist.io.canopy.Canopy` (one snapshot, from a tree or from its
own file) or a potential, and an optional matplotlib `ax`. The plotting
packages are installed with Arborist. The {doc}`../tutorials/03_visualizing_a_tree`
tutorial runs every one of them.

```python
import arborist.visualization as viz
from arborist import Status

viz.use_style()                     # the Arborist figure style (optional)
alive = tree.canopy(status=Status.SURVIVING)
viz.plot_mass_function(alive, mass="bound")
```

| What | Function | Takes |
|---|---|---|
| merger tree | `plot_merger_tree` | tree |
| host history | `plot_host_mah`, `plot_host_growth` | tree |
| branches before infall | `plot_branch_growth` | tree |
| one subhalo | `plot_subhalo_history`, `example_subhalo` | evolved tree, subhalo |
| mass functions | `plot_mass_function`, `plot_unevolved_shmf` | tree or canopy |
| radial distribution | `plot_radial_distribution` | evolved tree or canopy |
| surface density | `surface_density`, `plot_surface_density` | evolved tree |
| orbits | `plot_orbits` | evolved tree |
| profiles | `plot_density_profile`, `plot_circular_velocity` | potential |
| movies | `animate_accretion`, `animate_surface_density` | evolved tree |

The plots share three conventions (defined in {doc}`concepts`; $\log$ is base 10):

- **Mass functions** are ${\rm d}N/{\rm d}\log m$ against $\log(m/M_{\rm host})$: of
  accretion mass for the unevolved function (every subhalo ever accreted), and of
  bound mass for the evolved one (the survivors). `relative=False` puts
  $m$ in $h^{-1}M_\odot$ on the axis, `cumulative=True` gives $N(>m)$.
- **Radial distributions** are $N(<r/R_{\rm vir})$, the number of survivors within
  each radius. `normalized=True` divides by the number within $R_{\rm vir}$ and
  adds the host's own mass profile.
- **Histories** are drawn against $\log(1+z)$, from the tree's final redshift on the
  left back in time.

Masses are inclusive (see {doc}`concepts`).

The figures on this page come from the tutorials
{doc}`../tutorials/01_growing_a_tree` and {doc}`../tutorials/03_visualizing_a_tree`.
They show the docs' reference halo, a cluster with
$M_{\rm vir}=1.8\times10^{15}\,M_\odot/h$ at $z_0=0.439$ (Bolshoi-Planck,
default physics). Population figures come from its run at a leaf mass and
disruption floor of $10^{-6}M_{\rm vir}$ (156,039 subhalos). The tree
diagram would be unreadable at that resolution, so it and the branches before
infall show another tree of the same host at $10^{-3}M_{\rm vir}$ (a couple of
hundred subhalos).

No function writes a figure to a file. Each returns its axes, so saving one is up to
you: `ax.figure.savefig("name.pdf")`.

## The merger tree

```python
viz.plot_merger_tree(tree)          # every subhalo by accretion redshift, coloured by order
viz.plot_merger_tree(tree, z=2)     # only what had been accreted by z = 2
viz.plot_unevolved_shmf(tree)       # dN/dlog m_acc against log(m_acc / M_host)
```

```{image} ../_figures/merger_tree.png
:alt: The merger tree drawn by accretion redshift and order.
:width: 60%
```

## Histories

```python
viz.plot_host_mah(tree)             # host Vmax, mass and concentration
viz.plot_branch_growth(tree)        # the host and its 5 largest branches before infall
viz.plot_host_growth(tree)          # all accreted, inside R_vir only, and the smooth host (evolved trees)
viz.plot_host_growth(tree, normalized=True)   # the same, as M(z) / M_0

from arborist.io import rings       # the numbers behind them
z, m = rings.host_growth_track(tree)
z, m_inside = rings.host_growth_track(tree, splashback=False)
m_smooth = tree.host.mass - rings.direct_subhalo_mass(tree)   # host minus its direct subhalos
z_half = rings.formation_redshift(tree, fraction=0.5)
```

```{image} ../_figures/before_infall.png
:alt: Mass histories of the host and its five largest subhalos before infall, and the unevolved subhalo mass function.
:width: 100%
```
```{image} ../_figures/host_history.png
:alt: Host mass, concentration and Vmax histories.
:width: 48%
```
```{image} ../_figures/host_growth.png
:alt: Host mass history: everything accreted, only inside the virial radius, and the smooth host.
:width: 48%
```

The host's concentration is a sawtooth: it rises between mergers and drops
at each major merger. Zhao et al. (2009) tie $c$ to $t/t_{0.04}$, the age
of the halo over the time it had 4% of its current mass, and a merger that
raises the mass suddenly moves $t_{0.04}$ later. It is not a sampling
artefact: finding $t_{0.04}$ by interpolation instead of from the nearest
snapshot gives the same curve.

Masses in Arborist are inclusive: a subhalo's bound mass contains every
subhalo orbiting inside it. So the smooth host, the host without its
substructure, is the host's mass minus the bound masses of the subhalos
orbiting it directly at each snapshot; their own subhalos are already in
those masses. A subhalo released from its host counts as direct from then
on. The bottom panel of `plot_host_growth` shows the fractions of the host's mass outside
$R_{\rm vir}$ and in subhalos.

## One subhalo

```python
subhalo = viz.example_subhalo(tree)       # fell in as a sub-subhalo, was released, stripped hard, alive
viz.plot_subhalo_history(tree, subhalo)   # mass, stripping, distance and order over its life
```

```{image} ../_figures/one_subhalo.png
:alt: Mass, stripping, position and order of one subhalo.
:width: 90%
```

## The population at one snapshot

`tree.canopy()` returns a {class}`~arborist.io.canopy.Canopy`: every subhalo at
one snapshot (by default the final one, $z_0$), one array per quantity. On an
evolved tree it includes each subhalo's status at that snapshot, bound mass,
host-frame position, $r_{\max}$, $V_{\max}$ and more (every column is listed
in {doc}`output`). It is a lighter version of the full tree, and the
population plots read it directly:

```python
import numpy as np
from arborist import Canopy, Status

alive = tree.canopy(status=Status.SURVIVING) # only those alive at z0
alive["bound_mass"], alive["position"], alive["r"]
m, dn = alive.mass_function(np.logspace(9.5, 15, 23), mass="bound")   # dN/dlog m, or cumulative=True
inner = alive.select(alive["r"] < 100.0)     # any cut gives a smaller canopy
tree.canopy(z=1.0)                           # the population at z = 1

alive.save("tree_canopy.h5")                 # one flat, fast-loading file
alive = Canopy.load("tree_canopy.h5")        # later, without the tree

ax = viz.plot_mass_function(tree, mass="accretion", label="unevolved")
viz.plot_mass_function(alive, mass="bound", ax=ax, label="evolved")
viz.plot_radial_distribution(alive, mass_cuts=(1e-6, 1e-5, 1e-4))
```

```{image} ../_figures/mass_functions.png
:alt: Unevolved (accretion-mass) and evolved (bound-mass) subhalo mass functions.
:width: 48%
```
```{image} ../_figures/radial_distribution.png
:alt: Number of surviving subhalos within each radius, above three mass cuts.
:width: 48%
```

## Orbits

```python
viz.plot_orbits(tree)                       # 4 survivors, spread from early to late accretion
viz.plot_orbits(tree, subhalos=[s1, s2])    # your own choice
```

Positions in `position_history` are relative to each subhalo's current
host; `plot_orbits` puts each orbit in the host's frame. Each row shows one
subhalo: its orbit projected onto its orbital plane, with the host's virial
radius as a dashed circle, and its distance from the host against cosmic
time, with the pericentres marked.

```{image} ../_figures/orbits.png
:alt: Four orbits in the host frame, each projected on its plane and as r(t) with pericentres.
:width: 80%
```

## Surface density maps

```python
viz.plot_surface_density(tree)                       # host and subhalos at the final snapshot
smap = viz.surface_density(tree, z=0.5, line_of_sight="x", npix=800)
smap.total, smap.host, smap.subhalos                 # maps [h Msun / kpc^2]
smap.physical                                        # total [Msun / kpc^2]
smap.plot(component="subhalos")
```

```{image} ../_figures/surface_density.png
:alt: Surface density of the host and its subhalos, and of the subhalos only.
:width: 100%
```

Halo masses include their subhalos, so the host is drawn with its smooth
mass, $M_{\rm smooth} = M_{\rm host} - \sum M_{\rm sub}$, and likewise every
subhalo that hosts others. A subhalo can be stripped harder than the subhalos it
carries, so that they outweigh it; it is then drawn without a smooth part
(only its subhalos), with a warning. A movie reports each such halo once,
not once per frame, and ends with a count. Each subhalo is a stripped Green & van den Bosch
(2019) profile out to its virial radius at accretion.

The host's mass also includes splashback subhalos, which are outside its
virial radius at that moment. They are never part of the smooth host;
`splashback=False` leaves them off the map, which then adds up to the mass
inside the virial radius. See {func}`~arborist.visualization.maps.surface_density`
for the other options.

## Profiles

```python
host = tree.host.potential_at(0.0)
viz.plot_density_profile(host)
viz.plot_circular_velocity(host)
```

## Movies

```python
viz.animate_accretion(tree, "orbits.mp4")          # the subhalos orbiting the host
viz.animate_surface_density(tree, "halo.mp4")      # one map per snapshot
```

Both draw subhalos in the host's frame: a subhalo orbiting another
subhalo is placed at its host's position plus its own offset, for the
host it had at that frame. A subhalo disappears after its last position
before it is disrupted or merges. In `animate_accretion`, colour is the
order at that frame (it changes when a subhalo is released) and marker
size follows each subhalo's $r_{\max}$ at that frame, so stripped
subhalos shrink.

Both draw every subhalo in every frame, so they are slow at fine resolution:
at $10^{-6}M_{\rm vir}$ the surface-density movie of the reference cluster
took about 2.5 hours. Arborist never makes a movie unless asked. See
{doc}`../tutorials/05_making_movies`.
