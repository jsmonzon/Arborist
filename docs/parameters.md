# All parameters

Every setting a user can choose, with its default (fiducial) value. Every
value used is also saved in the output file (see {doc}`user_guide/output`).
{doc}`user_guide/configuration` explains how to choose them.

## Cosmology: `build_cosmology(...)`

| Parameter | Default | Units | Meaning |
|---|---|---|---|
| `h` | 0.7 | — | Hubble parameter, $H_0/(100\,{\rm km\,s^{-1}\,Mpc^{-1}})$ |
| `Om0` | 0.3 | — | matter density today |
| `Ob0` | 0.0465 | — | baryon density today |
| `sigma8` | 0.8 | — | amplitude of the power spectrum |
| `ns` | 1.0 | — | spectral index |

## The tree: `grow_tree(...)`

| Parameter | Default | Units | Meaning |
|---|---|---|---|
| `target_mass` | required | $M_\odot/h$ | host virial mass at `z0` |
| `resolution` | required | — | a `ResolutionConfig` (below) |
| `seed` | `None` | — | merger-tree seed; `None` draws one at random and records it |
| `z0` | 0.0 | — | redshift of the host's `target_mass` |
| `zmax` | 20.0 | — | earliest redshift grown |
| `params` | `ParkinsonParams()` | — | merger-tree calibration (below) |
| `concentration` | `"zhao09"` | — | concentration model, or a `ConcentrationConfig` (below) |
| `constraint` | `None` | — | a `MergerConstraint` (below) |

## Resolution: `ResolutionConfig(...)`

| Parameter | Default | Units | Meaning |
|---|---|---|---|
| `leaf_mass_resolution` | required | $M_\odot/h$ | branches are not grown below this mass |
| `disruption_mass_resolution` | required | $M_\odot/h$ | a subhalo stripped to this bound mass is disrupted |
| `spatial_resolution_kpc_h` | 1e-3 | kpc/$h$ | smallest radius resolved |
| `relative_disruption_fraction` | `None` | — | if set, disrupt at this fraction of each subhalo's own accretion mass instead (SatGen) |
| `max_branches` | 2000000 | — | safety cap on the size of one tree |

## Merger-tree calibration: `ParkinsonParams(...)`

| Parameter | Default | Meaning |
|---|---|---|
| `G0` | 0.943 | normalization of the Parkinson et al. (2008) correction $G$ to the EPS merger rate |
| `gamma1` | −0.158 | power of $\sigma_{\rm progenitor}/\sigma_{\rm parent}$ in $G$ |
| `gamma2` | 0.0488 | power of the parent's peak height $\delta/\sigma$ in $G$ |
| `gamma3` | 0.202 | power of $1-\sigma_{\rm parent}^2/\sigma_{\rm progenitor}^2$ in $G$ (Nadler et al. 2023); 0 gives the original algorithm |

$G$ multiplies both the resolved mergers and the smooth accretion. The defaults are
the values in SatGen's code, which have no published reference;
{doc}`user_guide/configuration` lists the published sets.

## Concentrations: `ConcentrationConfig(...)`

| Parameter | Default | Meaning |
|---|---|---|
| `model` | `"zhao09"` | `"zhao09"` (Zhao et al. 2009), `"correa15"` (Correa et al. 2015) or `"ludlow16"` (Ludlow et al. 2016) |
| `correa15_A` | 880 | Correa+15 normalization (880 Planck, 887 WMAP5/7, 950 WMAP9) |
| `ludlow16_f` | 0.02 | Ludlow+16 progenitor threshold, in units of the halo mass |
| `ludlow16_C_tree` | 400 | Ludlow+16 normalization for the collapsed mass history read off the tree |
| `ludlow16_C_analytic` | 650 | Ludlow+16 normalization for the analytic collapsed mass history |
| `ludlow16_cmh` | `"auto"` | `"auto"`, `"tree"` or `"analytic"` collapsed mass history |

## A forced merger: `MergerConstraint(...)`

| Parameter | Default | Units | Meaning |
|---|---|---|---|
| `satellite_mass` | required | $M_\odot/h$ | mass of the satellite at infall |
| `redshift` | required | — | redshift of the infall |
| `host_mass` | `None` | $M_\odot/h$ | host mass just before infall; drawn if `None` |
| `n_pilot` | 400 | — | main branches grown to draw the host mass |

## Evolution physics: `PhysicsConfig(...)`

| Parameter | Default | `PhysicsConfig.satgen()` | Meaning |
|---|---|---|---|
| `beta_DF` | 0.75 | 0.75 | prefactor of the Coulomb logarithm in dynamical friction |
| `A_tidal` | 0.55 | 0.55 | normalization of the stripping efficiency $\alpha$ when `alpha_mode="conc"` |
| `alpha_mode` | `"conc"` | `"conc"` | stripping efficiency $\alpha$ from the concentrations (`"conc"`) or fixed (`"fixed"`) |
| `alpha_fixed` | 0.55 | 0.55 | stripping efficiency when `alpha_mode="fixed"` |
| `merger_crit` | −2.0 | $-\infty$ (off) | merge when distance and speed are below $10^{\rm merger\_crit}$ of the host's $r_{\max}$, $V_{\max}$ |
| `coulomb_log_floor` | 0.0 | `None` | lower bound on $\ln(M_{\rm host}/m)$ |
| `release_rate` | 1.0 | 1.0 | multiplies the probability that a subhalo outside its host's tidal radius is released; 0: never, `inf`: at once |
| `release_on_host_termination` | `True` | `False` | release a dead subhalo's own subhalos to its host |
| `tidal_radius_choice` | `"King62"` | `"King62"` | tidal-radius definition (only King 1962) |

## The evolution run: `Tree.evolve(...)`

| Parameter | Default | Meaning |
|---|---|---|
| `physics` | `PhysicsConfig()` | evolution physics (above) |
| `seed` | `None` | seed of the release draws; `None` draws one and records it |
| `ad_seed` | `None` | seed of the artificial-disruption draws, likewise |

## Saving: `Tree.save(...)`, `Canopy.save(...)`

| Parameter | Default | Meaning |
|---|---|---|
| `precision` | `"single"` | precision of the saved histories (all columns of a canopy): `"single"` or `"double"` (see {doc}`user_guide/output`) |

## Many trees: `Forest`

| Method | Parameter | Default | Meaning |
|---|---|---|---|
| `Forest.grow` | `n_trees` | required | number of trees |
| | `base_seed` | `None` | tree `i` is grown with `base_seed + i` |
| `Forest.evolve` | `base_seed`, `base_ad_seed` | `None` | tree `i` uses `base_seed + i`, `base_ad_seed + i` |
| `Forest.save` | `prefix` | `"tree"` | files are `{prefix}_{i:05d}.h5` |
| | `precision` | `"single"` | as in `Tree.save` |
| `Forest.load` | `pattern` | `"*.h5"` | files read from a directory |
| all | `ncpus` | 1 | worker processes, one tree per core |
