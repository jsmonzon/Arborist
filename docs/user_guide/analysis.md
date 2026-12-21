# Analysis and plotting

The figures on this page show the docs' reference halo, a cluster with
$M_{\rm vir}=1.8\times10^{15}\,M_\odot/h$ at $z_0=0.439$ (Bolshoi-Planck,
default physics). Population figures come from its run at a leaf mass and
disruption floor of $10^{-6}M_{\rm vir}$ (156,039 subhalos, made with
`projects/cluster_single_tree`). The tree diagram and the orbits would be
unreadable at that resolution, so they show the same host at
$10^{-3}M_{\rm vir}$ (223 subhalos). `docs/_scripts/analysis_figures.py`
makes them all. The plotting packages are installed with Arborist.

## Plotting style

Every figure in these docs uses the Arborist style: the style of the SatGen
and StellarHalo papers (inward ticks on all four sides, 1.5 pt axes, 12 pt
labels, a Times serif font with matching STIX math). Importing Arborist does
not change your matplotlib settings; turn the style on yourself:

```python
import arborist
arborist.use_style()                # every figure from now on

with arborist.style_context():      # one figure only
    tree.plot_host_properties()

plt.style.use(arborist.STYLE_PATH)  # or give matplotlib the file itself
```

## The merger tree

```python
tree.draw()                  # every subhalo by accretion redshift, coloured by order
tree.plot_unevolved_shmf()   # N(> accretion mass)
```

```{image} ../_static/analysis/draw.png
:alt: The merger tree drawn by accretion redshift and order.
:width: 49%
```
```{image} ../_static/analysis/unevolved_shmf.png
:alt: The unevolved subhalo mass function.
:width: 45%
```

## Growth histories

```python
tree.plot_host_properties()     # host mass, concentration and Vmax over time
from arborist import rings
rings.plot_growth(tree)         # the host's and every subhalo's mass before infall
z, m = rings.host_growth_track(tree)
z_half = rings.formation_redshift(tree, fraction=0.5)

# everything accreted vs. only what is inside the virial radius (evolved trees)
rings.plot_host_growth(tree)
z, m_inside = rings.host_growth_track(tree, splashback=False)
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
:alt: Host mass history with and without subhalos outside the virial radius.
:width: 49%
```

## One subhalo

```python
tree.plot_subhalo_properties(subhalo)   # mass, stripping, position and order over its life
```

```{image} ../_static/analysis/subhalo_properties.png
:alt: Mass, stripping, position and order of one subhalo.
:width: 90%
```

## The population at one snapshot: the canopy

`tree.canopy()` returns a {class}`~arborist.canopy.Canopy`: every subhalo at
one snapshot (by default the final one, z0), one array per quantity. On an
evolved tree it includes each subhalo's status at that snapshot, bound mass,
host-frame position, $r_{\max}$, $V_{\max}$ and more (every column is listed
in {doc}`output`):

```python
import numpy as np
from arborist import Canopy, Status

canopy = tree.canopy()                       # every subhalo, final snapshot
alive = tree.canopy(status=Status.SURVIVING) # only those alive at z0
alive["bound_mass"], alive["position"], alive["r"]
alive.mass_function(np.logspace(8, 12, 30), mass="bound")   # N(>m), also "accretion", "peak"
inner = alive.select(alive["r"] < 100.0)     # any cut gives a smaller canopy

tree.canopy(z=1.0)                           # the population at z = 1
alive.save("tree_canopy.h5")                 # one flat, fast-loading file
alive = Canopy.load("tree_canopy.h5")        # later, without the tree
```

```{image} ../_static/analysis/mass_functions.png
:alt: Accretion-, peak- and bound-mass functions of the subhalos alive at z0.
:width: 50%
```

Positions in `position_history` are relative to each subhalo's current
host; `tree.plot3d()` puts every trajectory in the host's frame, from the
moment its group falls in. `splashback=False` leaves out the parts outside
the virial radius (also in `tree.animate_accretion`):

```{image} ../_static/analysis/plot3d.png
:alt: Every subhalo trajectory in the host frame.
:width: 60%
```

## Surface density maps

```python
tree.plot_surface_density()                 # host and subhalos at the snapshot nearest z = 0
smap = tree.surface_density(z=0.5, line_of_sight="x", npix=800)
smap.total, smap.host, smap.subhalos        # maps [h Msun / kpc^2]
smap.physical                               # total [Msun / kpc^2]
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
inside the virial radius. See {func}`~arborist.projection.surface_density`
for the other options.

```python
tree.animate_surface_density("halo.mp4")    # one frame per snapshot
```

## Other plots

| Method | Shows |
|---|---|
| `tree.animate_accretion("movie.mp4")` | a movie of the subhalos orbiting the host |
| `Potential.plot_density()`, `plot_circular_velocity()` | any density profile |
