# Output files

```python
tree.save("tree.h5")                  # the rings file: the full tree
tree = Tree.load("tree.h5")

tree.canopy().save("tree_canopy.h5")  # the subhalo population at z0, as flat arrays
canopy = Canopy.load("tree_canopy.h5")
```

There are two kinds of file:

| File | Holds | Read it when |
|---|---|---|
| **Rings file** (`Tree.save`) | the tree's structure, every subhalo's full history, every setting | you need histories, orbits over time, or to rebuild potentials |
| **Canopy file** (`Canopy.save`) | one row per subhalo at one snapshot (default z0): status, host-frame position, bound mass, $r_{\max}$, $V_{\max}$, accretion properties; the same settings as attributes | you want the population at one time: mass functions, radial profiles, lensing maps |

There is one full-tree format, the rings file, written and read by
{mod}`arborist.io.rings` (`save_tree`, `load_tree`, and functions that read
histories from a loaded tree). `Tree.save` and `Tree.load` are shortcuts for
`rings.save_tree` and `rings.load_tree`; there is no separate "tree file".

Both files store one compressed array per quantity and carry the run
settings. For large trees, start with the canopy file: it is much smaller,
since it holds one snapshot instead of every history. A canopy at any other
redshift can be made later from the rings file
(`Tree.load(path).canopy(z=...)`).

## Trees and forests share one format

There is no forest file. A {class}`~arborist.forest.Forest` on disk is a
folder of ordinary rings files, one per tree, each exactly what `Tree.save`
writes for that tree (with its own seeds and settings):

| | Write | Read |
|---|---|---|
| one tree | `tree.save("t.h5")` | `Tree.load("t.h5")` |
| a forest | `forest.save("dir/")` → `dir/tree_00000.h5`, `dir/tree_00001.h5`, … | `Forest.load("dir/")` (every `*.h5`, in sorted order, or a list of paths) |

So any one tree of a forest opens on its own with
`Tree.load("dir/tree_00003.h5")`, and rings files from separate runs can be
gathered into one forest with `Forest.load([path, ...])`. `Forest.load` does
not check that the files belong together (same host mass, cosmology or
settings); each tree's own settings are in its file.

Canopies are per tree too: there is no forest canopy. Make one for each tree
with `forest[i].canopy()` (or `tree.canopy()` after `Tree.load`).

## The rings file

Each tree is one HDF5 file ({mod}`arborist.io.rings`). It holds the tree's
structure, every subhalo's history and every setting used to make it, so a
file always says how it was produced.

### Structure

```text
tree.h5
├── (attributes)            run settings: seeds, version, cosmology, resolution,
│                           Parkinson, concentration, constraint, physics
├── host/                   the host halo, one entry per step of the time grid
└── subhalos/               one dataset per quantity, for all subhalos together
    ├── order               one row per subhalo: order, status, accretion
    ├── status              properties, ...
    ├── ...
    ├── mass_history        histories: every subhalo's own, joined end to end
    ├── position_history
    ├── ...
    └── offsets/            where each subhalo's part of a history starts
        ├── mass_history
        └── ...
```

A subhalo's index is its row, with parents before children; other subhalos
refer to it by that index, and `-1` means the host. Each subhalo contributes
only its own lifetime to a history, so there are no padded arrays or sentinel
values. `Tree.load` puts everything back together; to read a history without
it, use the offsets:

```python
with h5py.File("tree.h5") as f:
    g = f["subhalos"]
    start, stop = g["offsets/position_history"][i:i + 2]
    positions = g["position_history"][start:stop]     # of subhalo i, (N, 3)
```

(precision)=
### Precision

```python
tree.save("tree.h5")                        # single precision, the default
tree.save("tree.h5", precision="double")    # full precision
forest.save("output/", precision="double")
canopy.save("canopy.h5", precision="double")
```

Every array is compressed. In a rings file, `precision` applies to the
histories; the host's own history, the one-per-subhalo numbers and the run
settings are always in double precision. In a canopy file it applies to every
column. Single precision keeps about 7 digits (a relative rounding of
$6\times10^{-8}$), far finer than the $10^{-5}$ tolerance of the orbit
integration, so it is enough for analysis. Use double to compare runs number
by number.

| One Milky-Way tree (4,209 subhalos) | Rings file | Canopy |
|---|---|---|
| `"single"` | 6.5 MB | 0.17 MB |
| `"double"` | 13.7 MB | 0.26 MB |

The file records its precision (`precision` attribute). Loading always gives
double-precision arrays, so nothing downstream has to know. The tree itself is
always computed in double precision.

### Every stored quantity

**Set by** says which part of the run writes it: *grow* ({func}`~arborist.grow.grow_tree`)
or *evolve* ({meth}`Tree.evolve <arborist.core.tree.Tree.evolve>`). Quantities
set by *evolve* are missing from a tree that was only grown.

### File attributes

| Name | Units | Set by | Meaning |
|---|---|---|---|
| `seed` | — | grow | merger-tree seed (always recorded) |
| `evolve_seed`, `ad_seed` | — | evolve | seeds of the release and artificial-disruption draws |
| `arborist_version` | — | save | package version that wrote the file |
| `precision` | — | save | `single` or `double` (see [Precision](#precision)) |
| `target_mass` | $M_\odot/h$ | grow | host mass at `z0` |
| `z0`, `zmax` | — | grow | redshift range of the tree |
| `cosmology_h`, `_Om0`, `_Ob0`, `_sigma8`, `_ns` | — | grow | cosmology |
| `resolution.*` | $M_\odot/h$, kpc/$h$ | grow | {class}`~arborist.config.ResolutionConfig` |
| `parkinson_params.*` | — | grow | {class}`~arborist.grow.ParkinsonParams` |
| `concentration.*` | — | grow | {class}`~arborist.concentration.ConcentrationConfig` |
| `constraint.*` | $M_\odot/h$, — | grow | {class}`~arborist.constraints.MergerConstraint`, if one was used |
| `physics.*` | — | evolve | {class}`~arborist.config.PhysicsConfig` |

### `host/`

| Name | Units | Set by | Meaning |
|---|---|---|---|
| `redshift` | — | grow | the tree's time grid, from `z0` (index 0) back in time |
| `cosmic_time` | Gyr | grow | age of the universe at each step |
| `mass` | $M_\odot/h$ | grow | host virial mass history |
| `concentration` | — | grow | host NFW concentration history |
| `z0_mass` (attribute) | $M_\odot/h$ | grow | host mass at `z0` |

### `subhalos/`: one row per subhalo

A value that does not exist (never evolved, no root found) is NaN.

| Name | Units | Set by | Meaning |
|---|---|---|---|
| `order` | — | grow | order at accretion (1 = fell straight into the host) |
| `parent_index` | — | grow | the halo it fell into (`-1`: host) |
| `accretion_redshift` | — | grow | when it fell into its parent |
| `accretion_redshift_proper` | — | grow | when its lineage fell into the host |
| `accretion_mass` | $M_\odot/h$ | grow | virial mass at accretion, also its peak mass |
| `accretion_concentration` | — | grow | NFW concentration at accretion |
| `status` | — | evolve | `SURVIVING`, `DISRUPTED`, `MERGED` or `UNBORN` |
| `termination_reason` | — | evolve | the rule that ended its evolution, if any |
| `current_host_index` | — | evolve | the halo it orbits at the end (`-1`: host) |
| `n_jump` | — | evolve | number of releases to a grandparent |
| `final_bound_mass` | $M_\odot/h$ | evolve | bound mass at the end of its evolution |
| `final_bound_fraction` | — | evolve | `final_bound_mass / accretion_mass` |
| `final_rmax_kpc_h` | kpc/$h$ | evolve | radius of peak circular velocity at the end |
| `final_vmax_kpc_per_gyr` | kpc/Gyr | evolve | peak circular velocity at the end |
| `final_r_peri_kpc_h`, `final_r_apo_kpc_h` | kpc/$h$ | evolve | pericentre and apocentre at the end |
| `artificially_disrupted` | — | evolve | whether an N-body simulation would likely have lost it (Green et al. 2021) |
| `artificial_disruption_mass`, `_redshift` | $M_\odot/h$, — | evolve | where that would have happened |
| `phase_space_coords` | kpc/$h$, rad, kpc/Gyr | grow | orbit at infall, 6 numbers: $R, \phi, z, V_R, V_\phi, V_z$ |

### `subhalos/`: histories

Before infall the histories run backwards in time from accretion; after infall
they run forwards from accretion, one entry per time step. The shapes are
those of one subhalo, as on a loaded tree: there,
lowercase $n$ is the number of steps *before* infall (the pre-infall
history) and uppercase $N$ the number of steps *after* infall (the
post-infall history); they differ from subhalo to subhalo.

| Name | Shape | Units | Set by | Meaning |
|---|---|---|---|---|
| `mass_history` | (n,) | $M_\odot/h$ | grow | mass before infall, from accretion back to formation |
| `redshift_history` | (n,) | — | grow | redshifts of `mass_history` |
| `concentration_history` | (n,) | — | grow | concentration before infall |
| `bound_mass_history` | (N,) | $M_\odot/h$ | evolve | bound mass after infall |
| `bound_redshift_history` | (N,) | — | evolve | redshifts of `bound_mass_history` |
| `position_history` | (N, 3) | kpc/$h$ | evolve | position relative to the current host at each step |
| `velocity_history` | (N, 3) | kpc/Gyr | evolve | velocity relative to the current host |
| `current_host_history` | (N,) | — | evolve | index of the halo it orbits at each step (`-1`: host) |
| `dynamical_order_history` | (N,) | — | evolve | its order $k$ at each step (1 = orbits the host) |
| `rmax_history`, `vmax_history` | (N,) | kpc/$h$, kpc/Gyr | evolve | stripped-profile $r_{\max}$ and $V_{\max}$ |
| `tidal_radius_history` | (N,) | kpc/$h$ | evolve | tidal radius |

### What loading gives you

A loaded tree has every recorded quantity, but no live orbits or potentials,
so an evolution cannot be continued from where it stopped. To get a subhalo's
stripped density profile at a recorded step, use
{meth}`Tree.reconstruct_potential <arborist.core.tree.Tree.reconstruct_potential>`.
To evolve the same merger history again, with the same or other physics, call
`tree.evolve(...)` on it: that starts from accretion (see {doc}`evolving`).

### Positions

`position_history` and `velocity_history` are relative to the halo the
subhalo orbits at that step (`current_host_history`).
`plot_orbits`, `animate_accretion` (in {mod}`arborist.visualization`)
and the canopy's `position` column put them in the host's frame.

The last row of a disrupted or merged subhalo, the step it ends on, has
NaN position and velocity: the subhalo is gone by then. Its mass on that
row is kept (for a disrupted subhalo, the disruption floor).

## The canopy file

{class}`~arborist.io.canopy.Canopy` is the subhalo population at one snapshot
(see {doc}`analysis`). `Canopy.save` writes it as:

```text
tree_canopy.h5
├── (attributes)    the rings file's run settings, plus redshift, snapshot_index,
│                   host_mass, host_rvir, host_concentration, evolved, n_subhalos
└── subhalos/       one dataset per column, all index-aligned over subhalos
    ├── index           the subhalo's row in the rings file
    ├── status          SURVIVING, DISRUPTED or MERGED at this snapshot
    ├── bound_mass
    ├── position        (n_subhalos, 3), host frame
    └── ...
```

Every subhalo accreted by the snapshot has a row. For one that is not alive
then (`status` is not `SURVIVING`), the state columns are NaN (or `-1`, or
`False`). The columns:

| Column | Units | Meaning |
|---|---|---|
| `index`, `parent_index` | — | its index in the rings file; its tree parent's (`-1`: host) |
| `order` | — | order at accretion (1 = fell straight into the host) |
| `status` | — | `SURVIVING`, `DISRUPTED` or `MERGED` at this snapshot |
| `accretion_mass`, `accretion_redshift`, `accretion_concentration` | $M_\odot/h$, —, — | at accretion onto its own parent |
| `accretion_redshift_proper` | — | when its order-1 ancestor fell into the host |
| `in_host` | — | its group has fallen into the host by this snapshot |
| `current_host_index`, `dynamical_order` | — | what it orbits now (`-1`: host), and its order $k$ now (1 = orbits the host) |
| `position`, `r`, `outside_rvir` | kpc/$h$ | host-frame position (one row of 3 per subhalo), distance from the centre, whether that is beyond $R_{\rm vir}$ (see {doc}`concepts`) |
| `position_rel`, `velocity_rel` | kpc/$h$, kpc/Gyr | relative to its current host |
| `bound_mass` | $M_\odot/h$ | bound mass at this snapshot |
| `rmax`, `vmax`, `tidal_radius` | kpc/$h$, kpc/Gyr, kpc/$h$ | stripped-profile state |
| `artificial_disruption_mass`, `artificially_disrupted` | $M_\odot/h$, — | Green et al. (2021) threshold, and whether `bound_mass` is below it |

A canopy of a tree that was only grown has just the first four rows of this
table (indices, order, status, accretion properties). Velocities are
physical kpc/Gyr, as in the rings file.
