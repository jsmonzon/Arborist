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

viz.use_style()
alive = tree.canopy(status=Status.SURVIVING)
viz.plot_mass_function(alive, mass="bound")
```

| What | Function | Takes |
|---|---|---|
| merger tree | `plot_merger_tree` | tree |
| host history | `plot_host_mah`, `plot_host_growth` | tree |
| branches before infall | `plot_branch_growth` | tree |
| one subhalo | `plot_subhalo_history` | tree, subhalo |
| mass functions | `plot_mass_function`, `plot_unevolved_shmf` | tree or canopy |
| radial distribution | `plot_radial_distribution` | evolved tree or canopy |
| surface density | `surface_density`, `plot_surface_density` | evolved tree |
| orbits | `plot_orbits_3d` | evolved tree |
| profiles | `plot_density_profile`, `plot_circular_velocity` | potential |
| movies | `animate_accretion`, `animate_surface_density` | evolved tree |

The figures on this page show the docs' reference halo, a cluster with
$M_{\rm vir}=1.8\times10^{15}\,M_\odot/h$ at $z_0=0.439$ (Bolshoi-Planck,
default physics). Population figures come from its run at a leaf mass and
disruption floor of $10^{-6}M_{\rm vir}$ (156,039 subhalos). The tree
diagram and the orbits would be unreadable at that resolution, so they show
the same host at $10^{-3}M_{\rm vir}$ (223 subhalos).
`docs/_scripts/analysis_figures.py` makes them all.

## Plotting style

Every figure in these docs uses the Arborist style: the style of the SatGen
and StellarHalo papers (inward ticks on all four sides, 1.5 pt axes, 12 pt
labels, a Times serif font with matching STIX math). Importing Arborist does
not change your matplotlib settings; turn the style on yourself:

```python
viz.use_style()                     # every figure from now on

with viz.style_context():           # one figure only
    viz.plot_host_mah(tree)

plt.style.use(viz.STYLE_PATH)       # or give matplotlib the file itself
```

`use_style`, `style_context` and `STYLE_PATH` are also importable from
`arborist` directly.

## The merger tree

```python
viz.plot_merger_tree(tree)          # every subhalo by accretion redshift, coloured by order
viz.plot_merger_tree(tree, z=2)     # only what had been accreted by z = 2
viz.plot_unevolved_shmf(tree)       # N(> accretion mass)
```

```{image} ../_static/analysis/draw.png
:alt: The merger tree drawn by accretion redshift and order.
:width: 49%
```
```{image} ../_static/analysis/unevolved_shmf.png
:alt: The unevolved subhalo mass function.
:width: 45%
```

## Histories

```python
viz.plot_host_mah(tree)             # host Vmax, mass and concentration over time
viz.plot_branch_growth(tree)        # the host and every branch before infall
viz.plot_host_growth(tree)          # all accreted, inside R_vir only, and the smooth host (evolved trees)
viz.plot_host_growth(tree, normalized=True)   # the same, as M_vir(z) / M_vir(z_final)

from arborist.io import rings       # the numbers behind them
z, m = rings.host_growth_track(tree)
z, m_inside = rings.host_growth_track(tree, splashback=False)
m_smooth = tree.host.mass - rings.direct_subhalo_mass(tree)   # host minus its direct subhalos
z_half = rings.formation_redshift(tree, fraction=0.5)
```

```{image} ../_static/analysis/host_properties.png
:alt: Host mass, concentration and Vmax histories.
:width: 45%
```
```{image} ../_static/analysis/growth.png
:alt: Mass histories of the host and its subhalos before infall.
:width: 49%
```

```{image} ../_static/analysis/host_growth.png
:alt: Host mass history: everything accreted, only inside the virial radius, and the smooth host.
:width: 49%
```
```{image} ../_static/analysis/host_growth_normalized.png
:alt: The same histories divided by the host's final mass.
:width: 49%
```

Masses in Arborist are inclusive: a subhalo's bound mass contains every
subhalo orbiting inside it. So the smooth host, the host without its
substructure, is the host's mass minus the bound masses of the subhalos
orbiting it directly at each snapshot; their own subhalos are already in
those masses. A subhalo released from its host counts as direct from then
on. The bottom panel shows the fractions of the host's mass outside
R_vir and in subhalos.

## One subhalo

```python
viz.plot_subhalo_history(tree, subhalo)   # mass, stripping, distance and order over its life
```

```{image} ../_static/analysis/subhalo_properties.png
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
alive.mass_function(np.logspace(9, 15, 30), mass="bound")   # N(>m), also "accretion", "peak"
inner = alive.select(alive["r"] < 100.0)     # any cut gives a smaller canopy
tree.canopy(z=1.0)                           # the population at z = 1

alive.save("tree_canopy.h5")                 # one flat, fast-loading file
alive = Canopy.load("tree_canopy.h5")        # later, without the tree

viz.plot_mass_function(alive, mass="bound")
viz.plot_radial_distribution(alive, mass_cuts=(1e-6, 1e-5, 1e-4))
```

```{image} ../_static/analysis/mass_functions.png
:alt: Accretion-, peak- and bound-mass functions of the subhalos alive at z0.
:width: 48%
```
```{image} ../_static/analysis/radial_distribution.png
:alt: Cumulative radial distribution of surviving subhalos above three mass cuts.
:width: 48%
```

## Orbits

Positions in `position_history` are relative to each subhalo's current
host; `plot_orbits_3d` puts every trajectory in the host's frame, from the
moment its group falls in. `splashback=False` leaves out the parts outside
the virial radius (also in `animate_accretion`):

```{image} ../_static/analysis/plot3d.png
:alt: Every subhalo trajectory in the host frame.
:width: 60%
```

## Surface density maps

```python
viz.plot_surface_density(tree)                       # host and subhalos at the final snapshot
smap = viz.surface_density(tree, z=0.5, line_of_sight="x", npix=800)
smap.total, smap.host, smap.subhalos                 # maps [h Msun / kpc^2]
smap.physical                                        # total [Msun / kpc^2]
smap.plot(component="subhalos")
```

```{image} ../_static/analysis/surface_density.png
:alt: Surface density of the host and its subhalos.
:width: 60%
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
