# Configuration

Every number that controls a run lives in one of four objects. All of
them are saved with the tree.

## Cosmology

```python
from arborist import build_cosmology
cosmology = build_cosmology(h=0.7, Om0=0.286, Ob0=0.048, sigma8=0.82, ns=0.96)
```

{func}`~arborist.cosmology.build_cosmology` returns a flat ΛCDM
[Colossus](https://bdiemer.bitbucket.io/colossus/) `Cosmology` and makes
it Colossus's current cosmology. Arborist calls Colossus directly for the
growth factor, the variance $\sigma(M)$, virial overdensities and cosmic
times.

## Resolution: `ResolutionConfig`

```python
from arborist import ResolutionConfig
resolution = ResolutionConfig(
    leaf_mass_resolution=1e8,         # Msun/h
    disruption_mass_resolution=1e7,   # Msun/h
    spatial_resolution_kpc_h=1e-3,    # kpc/h (default)
)
```

| Field | Meaning |
|---|---|
| `leaf_mass_resolution` | Branches are not grown below this mass. Sets how many subhalos the tree has. |
| `disruption_mass_resolution` | A subhalo stripped to this bound mass is disrupted. |
| `spatial_resolution_kpc_h` | Smallest radius the tree resolves. |
| `relative_disruption_fraction` | If set (e.g. `1e-4`), disrupt at this fraction of each subhalo's *own* accretion mass instead (SatGen's `phi_res`). |
| `max_branches` | Safety cap on the size of one tree. |

Both masses are required and **absolute**, so a completeness limit such as
"resolved by at least N particles" can be stated directly. The production
scripts in `projects/` set them as fractions of the host mass in
`params.yaml`.

## Merger-tree calibration: `ParkinsonParams`

The four constants $(G_0, \gamma_1, \gamma_2, \gamma_3)$ of the Parkinson,
Cole & Helly (2008) algorithm. The defaults are the Benson, Ludlow &
Cole (2021) recalibration; you rarely need to change them.

## Evolution physics: `PhysicsConfig`

```python
from arborist import PhysicsConfig
physics = PhysicsConfig()                 # Arborist defaults
physics = PhysicsConfig(beta_DF=1.0)      # stronger dynamical friction
physics = PhysicsConfig.satgen()          # SatGen's choices
```

| Field | Default | Meaning |
|---|---|---|
| `beta_DF` | 0.75 | Prefactor of the Coulomb logarithm in dynamical friction; 0.75 is the value SatGen (Jiang et al. 2021) uses in production. |
| `A_tidal` | 0.55 | Normalization of the stripping rate $\alpha$ when `alpha_mode="conc"`. |
| `alpha_mode` | `"conc"` | `"conc"`: $\alpha$ from the host and subhalo concentrations; `"fixed"`: use `alpha_fixed`. |
| `alpha_fixed` | 0.55 | Stripping rate when `alpha_mode="fixed"`. |
| `merger_crit` | −2 | A subhalo merges when its distance and relative speed are both below $10^{\rm merger\_crit}$ of its host's $r_{\max}$ and $V_{\max}$. `-inf` switches merging off. |
| `coulomb_log_floor` | 0 | Lower bound on $\ln(M_{\rm host}/m)$, so a subhalo heavier than its host is not *accelerated* by friction. `None` leaves it unclamped (SatGen). |
| `release_on_host_termination` | `True` | When a subhalo is disrupted or merges, release the subhalos orbiting it to its own host. `False`: they keep orbiting the remnant (SatGen). |
| `min_tidal_radius_kpc_h` | 1e-3 | Recorded, but the evolution loop uses SatGen's $r_{\rm res}$ instead (see {doc}`evolving`). |
| `tidal_radius_choice` | `"King62"` | Only King (1962) is implemented. |

### Reproducing SatGen

```python
resolution = ResolutionConfig(leaf_mass_resolution=..., disruption_mass_resolution=...,
                              relative_disruption_fraction=1e-4)
tree.evolve(physics=PhysicsConfig.satgen())
```

This is the configuration validated against SatGen's own code in
{doc}`../validation`.

## Execution options

These change how fast a run is, not its result:

| Argument of `Tree.evolve` | Default | Meaning |
|---|---|---|
| `integrator` | `"batched"` | `"batched"` integrates all independent orbits of a step together; `"scalar"` uses one scipy call per orbit (the reference). |
| `backend` | `"auto"` | `"numba"` (compiled; used by `"auto"` when installed) or `"numpy"`. |
| `seed` | `None` | Seed for the stochastic release draws. |
| `ad_seed` | `None` | Seed for the artificial-disruption draws. |
