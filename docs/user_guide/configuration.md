# Configuration

Every number that controls a run lives in one of four objects. All of
them are saved with the tree. {doc}`../parameters` lists every setting and
its default in one table.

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

## Concentrations: `ConcentrationConfig`

```python
tree = grow_tree(cosmology, 1e12, resolution=resolution, seed=42,
                 concentration="ludlow16")      # or "zhao09" (default), "correa15"
```

| Model | Concentration from | Assembly bias |
|---|---|---|
| `"zhao09"` | the time at which the halo's own main branch had 4 % of its mass (Zhao et al. 2009) | yes, from the main branch |
| `"correa15"` | mass and redshift only, through the analytic mean accretion history (Correa et al. 2015) | none: every halo of a given mass and redshift gets the same $c$ |
| `"ludlow16"` | the redshift at which the halo's collapsed mass history (all progenitors above $f M$) reached $M(<r_{-2})$ (Ludlow et al. 2016) | yes, from the full progenitor tree |

Pass a {class}`~arborist.concentration.ConcentrationConfig` to change a
model's constants:

| Field | Default | Meaning |
|---|---|---|
| `correa15_A` | 880 | $\langle\rho\rangle(<r_{-2}) = A\,\rho_{\rm crit}(z_{-2})$; 880 for Planck, 887 for WMAP5/7, 950 for WMAP9 |
| `ludlow16_f` | 0.02 | progenitor threshold, in units of the halo's mass |
| `ludlow16_C_tree` | 400 | normalization for a collapsed mass history read off a Parkinson+08 tree |
| `ludlow16_C_analytic` | 650 | normalization for the analytic collapsed mass history |
| `ludlow16_cmh` | `"auto"` | `"auto"`: from the tree where it is complete (mass ≥ leaf mass / $f$), analytic otherwise; or `"tree"` / `"analytic"` everywhere |

For a given seed, every model gives **the same merger history and the
same set of subhalos**; only the concentrations (and the infall orbits,
which depend on the parent's concentration) differ. That isolates the
effect of the concentration model, e.g. for assembly-bias studies.

Arborist uses Bryan & Norman virial masses throughout. Correa+15 is solved
in $M_{200c}$ and converted with the NFW profile of the solution; Ludlow+16
is solved directly with $\Delta_{\rm vir}$, as SatGen did. Against
Correa's own code (COMMAH) Arborist agrees to about 1 %, and against
Colossus's implementation of Ludlow+16 to about 1–2 % when both use
$M_{200c}$ (see `tests/test_concentration.py`).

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
| `backend` | `"numba"` | `"numba"` (compiled) or `"numpy"` (plain-NumPy reference, slower; for cross-checks). |
| `seed` | `None` | Seed for the stochastic release draws. |
| `ad_seed` | `None` | Seed for the artificial-disruption draws. |
