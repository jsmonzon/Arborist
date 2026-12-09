# Output files

```python
tree.save("tree.h5")
tree = Tree.load("tree.h5")
```

Each tree is one HDF5 file ({mod}`arborist.io.hdf5`). It holds the tree's
structure, every subhalo's histories, and every configuration value used
to make it, so a file always says how it was produced.

## Layout

```text
/                        file attributes:
                           seed, evolve_seed, ad_seed, arborist_version,
                           target_mass, z0, zmax, cosmology_*,
                           resolution.*, parkinson_params.*, physics.*
/host                    redshift, cosmic_time, mass, concentration
/subhalos/<index>        attributes: order, status, termination_reason,
                           parent_index, current_host_index,
                           accretion_redshift, accretion_mass,
                           accretion_concentration, …
                         datasets: mass_history (before infall),
                           bound_mass_history, bound_redshift_history,
                           position_history, velocity_history,
                           current_host_history, dynamical_order_history,
                           rmax_history, vmax_history, tidal_radius_history
```

Each subhalo stores only its own lifetime, so there are no padded arrays
or sentinel values. The `index` of a subhalo is its position in
`tree.subhalos`; `parent_index` and `current_host_index` refer to it, with
`-1` for the host.

## What loading gives you

A loaded tree has every recorded quantity, but no live `Orbit` or `Green`
objects: it is for analysis, not for continuing an evolution. To get a
subhalo's stripped density profile at any recorded step, use
{meth}`Tree.reconstruct_potential <arborist.core.tree.Tree.reconstruct_potential>`.
To evolve the same tree again, use `tree.regrow()` and `evolve`.

## Positions

`position_history` and `velocity_history` are relative to the subhalo's
*current host* at that step (`current_host_history`). `Tree.plot3d` and
`Tree.animate_accretion` stitch them into the main host's frame.
