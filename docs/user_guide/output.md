# Output files

```python
tree.save("tree.h5")
tree = Tree.load("tree.h5")
```

Each tree is one HDF5 file ({mod}`arborist.io.hdf5`). It holds the tree's
structure, every subhalo's history and every setting used to make it, so a
file always says how it was produced.

## Structure

```text
tree.h5
├── (attributes)            run settings: seeds, version, cosmology, resolution,
│                           Parkinson, concentration, constraint, physics
├── host/                   the host halo, one entry per step of the time grid
└── subhalos/
    ├── 0/                  one group per subhalo, parents before children
    │   ├── (attributes)    scalars: order, status, accretion properties, ...
    │   └── datasets        histories, each only as long as this subhalo's life
    ├── 1/
    └── ...
```

Each subhalo stores only its own lifetime, so there are no padded arrays or
sentinel values. A subhalo's group name is its index in the file; other
subhalos refer to it by that index, and `-1` means the host.

## Every stored quantity

**Set by** says which part of the run writes it: *grow* ({func}`~arborist.grow.grow_tree`)
or *evolve* ({meth}`Tree.evolve <arborist.core.tree.Tree.evolve>`). Quantities
set by *evolve* are missing from a tree that was only grown.

### File attributes

| Name | Units | Set by | Meaning |
|---|---|---|---|
| `seed` | — | grow | merger-tree seed (`-1`: unseeded) |
| `evolve_seed`, `ad_seed` | — | evolve | seeds of the release and artificial-disruption draws |
| `arborist_version` | — | save | package version that wrote the file |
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

### `subhalos/<index>/` attributes

| Name | Units | Set by | Meaning |
|---|---|---|---|
| `order` | — | grow | depth in the tree at accretion |
| `parent_index` | — | grow | the halo it fell into (`-1`: host) |
| `accretion_redshift` | — | grow | when it fell into its parent |
| `accretion_redshift_proper` | — | grow | when its lineage fell into the host |
| `accretion_mass` | $M_\odot/h$ | grow | virial mass at accretion |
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

### `subhalos/<index>/` datasets

Before infall the histories run backwards in time from accretion; after infall
they run forwards from accretion, one entry per time step.

| Name | Shape | Units | Set by | Meaning |
|---|---|---|---|---|
| `mass_history` | (n,) | $M_\odot/h$ | grow | mass before infall, from accretion back to formation |
| `redshift_history` | (n,) | — | grow | redshifts of `mass_history` |
| `concentration_history` | (n,) | — | grow | concentration before infall |
| `phase_space_coords` | (6,) | kpc/$h$, rad, kpc/Gyr | grow | orbit at infall: $R, \phi, z, V_R, V_\phi, V_z$ |
| `bound_mass_history` | (N,) | $M_\odot/h$ | evolve | bound mass after infall |
| `bound_redshift_history` | (N,) | — | evolve | redshifts of `bound_mass_history` |
| `position_history` | (N, 3) | kpc/$h$ | evolve | position relative to the current host at each step |
| `velocity_history` | (N, 3) | kpc/Gyr | evolve | velocity relative to the current host |
| `current_host_history` | (N,) | — | evolve | index of the halo it orbits at each step (`-1`: host) |
| `dynamical_order_history` | (N,) | — | evolve | its order at each step, after releases |
| `rmax_history`, `vmax_history` | (N,) | kpc/$h$, kpc/Gyr | evolve | stripped-profile $r_{\max}$ and $V_{\max}$ |
| `tidal_radius_history` | (N,) | kpc/$h$ | evolve | tidal radius |

## What loading gives you

A loaded tree has every recorded quantity, but no live orbits or potentials:
it is for analysis, not for continuing an evolution. To get a subhalo's
stripped density profile at a recorded step, use
{meth}`Tree.reconstruct_potential <arborist.core.tree.Tree.reconstruct_potential>`.
To evolve the same tree again, use `tree.regrow()` and `evolve`.

## Positions

`position_history` and `velocity_history` are relative to the halo the
subhalo orbits at that step (`current_host_history`). `Tree.plot3d` and
`Tree.animate_accretion` put them all in the host's frame.
