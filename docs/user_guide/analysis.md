# Analysis and plotting

## A snapshot: `Canopy`

```python
import numpy as np
from arborist import Canopy, Status

snapshot = Canopy(tree, status=Status.SURVIVING)
snapshot.masses                         # accretion masses [Msun/h]
snapshot.orders                         # order of each subhalo
snapshot.mass_function(np.logspace(8, 12, 30))   # cumulative N(>m_acc)
rows = snapshot.table()                 # one CanopyRow per subhalo
```

{class}`~arborist.canopy.Canopy` selects subhalos by status and gives their
accretion properties. For bound masses and positions at $z=0$, read the
last row of each subhalo's histories:

```python
survivors = [s for s in tree.subhalos if s.status is Status.SURVIVING]
m_z0 = np.array([s.bound_mass_history[-1] for s in survivors])
r_z0 = np.array([np.linalg.norm(s.position_history[-1]) for s in survivors])
```

## Growth histories: `rings`

{mod}`arborist.rings` works on mass-accretion histories:

```python
from arborist import rings
z, m = rings.host_growth_track(tree)
z_half = rings.formation_redshift(tree, fraction=0.5)
rings.plot_growth(tree)
```

## Plots and movies

All need matplotlib (`pip install "arborist[viz]"`).

| Method | Shows |
|---|---|
| `tree.draw()` | the merger tree, by accretion redshift and order |
| `tree.plot_unevolved_shmf()` | unevolved subhalo mass function |
| `tree.plot_host_properties()` | host mass and concentration history |
| `tree.plot_subhalo_properties(sub)` | one subhalo's mass, radius, $r_{\max}$, $V_{\max}$ |
| `tree.plot3d()` | every trajectory in the host's frame |
| `tree.animate_accretion("movie.mp4")` | a movie of the subhalos orbiting the host |
| `Potential.plot_density()`, `plot_circular_velocity()` | any profile |
