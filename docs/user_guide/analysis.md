# Analysis and plotting

The figures on this page are made from one $10^{12}\,M_\odot/h$ tree
(leaf mass $10^9$) by `docs/_scripts/analysis_figures.py`. The plots need
matplotlib (`pip install "arborist[viz]"`).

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
```

```{image} ../_static/analysis/host_properties.png
:alt: Host mass, concentration and Vmax histories.
:width: 45%
```
```{image} ../_static/analysis/growth.png
:alt: Mass histories of the host and its subhalos before infall.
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

## The z = 0 population

{class}`~arborist.canopy.Canopy` selects subhalos by status and gives their
accretion properties. For bound masses and positions at $z=0$, read the last
entry of each subhalo's histories:

```python
import numpy as np
from arborist import Canopy, Status

snapshot = Canopy(tree, status=Status.SURVIVING)
snapshot.masses                             # accretion masses [Msun/h]
snapshot.mass_function(np.logspace(8, 12, 30))

survivors = [s for s in tree.subhalos if s.status is Status.SURVIVING]
m_z0 = np.array([s.bound_mass_history[-1] for s in survivors])
```

```{image} ../_static/analysis/mass_functions.png
:alt: Accretion-mass and z=0 bound-mass functions of surviving subhalos.
:width: 50%
```

Positions in `position_history` are relative to each subhalo's current
host; `tree.plot3d()` puts every trajectory in the host's frame:

```{image} ../_static/analysis/plot3d.png
:alt: Every subhalo trajectory in the host frame.
:width: 60%
```

## Other plots

| Method | Shows |
|---|---|
| `tree.animate_accretion("movie.mp4")` | a movie of the subhalos orbiting the host |
| `Potential.plot_density()`, `plot_circular_velocity()` | any density profile |
