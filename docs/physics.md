# Physics and where it comes from

Every model in Arborist, the module that implements it, and the paper it
is taken from. Full citations are on the {doc}`references` page.

| Model | Implemented in | Reference |
|---|---|---|
| Cosmology, growth factor, $\sigma(M)$, virial overdensity | Colossus, via {mod}`arborist.cosmology` | [Diemer (2018)](https://ui.adsabs.harvard.edu/abs/2018ApJS..239...35D); [Bryan & Norman (1998)](https://ui.adsabs.harvard.edu/abs/1998ApJ...495...80B) for the virial overdensity |
| Merger trees (extended Press–Schechter) | {mod}`arborist.grow` | [Parkinson, Cole & Helly (2008)](https://ui.adsabs.harvard.edu/abs/2008MNRAS.383..557P) |
| Merger-tree calibration $(G_0,\gamma_1,\gamma_2,\gamma_3)$ | {class}`~arborist.grow.ParkinsonParams` | the $\gamma_3$ form: [Nadler et al. (2023)](https://ui.adsabs.harvard.edu/abs/2023MNRAS.521.3201N); values: see {doc}`user_guide/configuration` |
| Concentration (choice of three) | {mod}`arborist.concentration` | [Zhao et al. (2009)](https://ui.adsabs.harvard.edu/abs/2009ApJ...707..354Z); [Correa et al. (2015a, c)](https://ui.adsabs.harvard.edu/abs/2015MNRAS.452.1217C); [Ludlow et al. (2016)](https://ui.adsabs.harvard.edu/abs/2016MNRAS.460.1214L) |
| Constrained merger trees | {mod}`arborist.constraints` | [Nadler et al. (2023)](https://ui.adsabs.harvard.edu/abs/2023MNRAS.521.3201N); [Lacey & Cole (1993)](https://ui.adsabs.harvard.edu/abs/1993MNRAS.262..627L) |
| Infall velocity and angle | {mod}`arborist.grow` | [Li et al. (2020)](https://ui.adsabs.harvard.edu/abs/2020ApJ...905..177L) |
| Host and pre-infall density profile | {class}`~arborist.potentials.nfw.NFW` | [Navarro, Frenk & White (1997)](https://ui.adsabs.harvard.edu/abs/1997ApJ...490..493N) |
| NFW velocity dispersion | {class}`~arborist.potentials.nfw.NFW` | [Zentner & Bullock (2003)](https://ui.adsabs.harvard.edu/abs/2003ApJ...598...49Z) |
| Tidally stripped profile and its DASH tables | {class}`~arborist.potentials.green.Green` | [Green & van den Bosch (2019)](https://ui.adsabs.harvard.edu/abs/2019MNRAS.490.2091G); [Ogiya et al. (2019)](https://ui.adsabs.harvard.edu/abs/2019MNRAS.485..189O) for DASH |
| Tidal radius | {mod}`arborist.tidal.gvdb`, {mod}`arborist.tidal.base` | [King (1962)](https://ui.adsabs.harvard.edu/abs/1962AJ.....67..471K) |
| Mass-loss rate | {mod}`arborist.tidal.gvdb` | [Jiang et al. (2021)](https://ui.adsabs.harvard.edu/abs/2021MNRAS.502..621J) (SatGen) |
| Stripping efficiency $\alpha(c_{\rm sub}/c_{\rm host})$ | {mod}`arborist.tidal.gvdb` | [Green, van den Bosch & Jiang (2021)](https://ui.adsabs.harvard.edu/abs/2021MNRAS.503.4075G) |
| Dynamical friction | {mod}`arborist.core.orbit` | [Chandrasekhar (1943)](https://ui.adsabs.harvard.edu/abs/1943ApJ....97..255C); $\beta_{\rm DF}$ from [Green, van den Bosch & Jiang (2021)](https://ui.adsabs.harvard.edu/abs/2021MNRAS.503.4075G) |
| Evolution loop | {mod}`arborist.evolve` | [Jiang et al. (2021)](https://ui.adsabs.harvard.edu/abs/2021MNRAS.502..621J) (SatGen) |
| Release to the grandparent | {mod}`arborist.evolve` | [Green, van den Bosch & Jiang (2021)](https://ui.adsabs.harvard.edu/abs/2021MNRAS.503.4075G) |
| Artificial-disruption flag | {mod}`arborist.tidal.artificial_disruption` | [Green, van den Bosch & Jiang (2021)](https://ui.adsabs.harvard.edu/abs/2021MNRAS.503.4075G) |
| Merging criterion | {class}`~arborist.config.PhysicsConfig` (`merger_crit`) | Arborist (criterion from the accreted-stellar-halo pipeline) |
| Orbit integrator (Dormand–Prince 5(4)) | {mod}`arborist.core.orbit` | [Dormand & Prince (1980)](https://doi.org/10.1016/0771-050X(80)90013-3); Hairer, Nørsett & Wanner (1993) |
| Root finding (Brent's method) | {mod}`arborist.tidal.base` | Brent (1973) |

## What is not modeled

- **Baryons.** There is no galaxy model yet; {class}`~arborist.baryons.base.BaryonModel`
  is the interface a stellar-mass, disc or feedback model will implement.
  Plan: these models, and the inference pipelines built on evolved trees
  (stellar-to-halo mass relation, luminosity functions, likelihoods), may be
  written in JAX. Evolved trees are fixed inputs to them, so the whole chain
  from model parameters to likelihood is smooth array math, and JAX gives
  its gradients for HMC sampling and runs on GPUs. Tree growth and evolution
  stay in NumPy and numba: their discrete events (disruption, mergers,
  releases) make them a poor fit for automatic differentiation.
- **Non-spherical hosts.** Every host is spherical, which lets each orbit
  be integrated in its own plane (see {doc}`user_guide/evolving`). A disc
  (e.g. SatGen's Miyamoto–Nagai profile) would need full 3D orbit
  integration; it is planned with the baryonic physics.
- **Ram pressure.** SatGen's ram-pressure option is not ported.

## Using Arborist in a paper

The Arborist paper is in preparation. Until it is out, please link the repository
and cite the papers behind the models you use, at least Parkinson, Cole & Helly
(2008), Green & van den Bosch (2019) and Jiang et al. (2021).

State the merger-tree calibration by its values, $(G_0,\gamma_1,\gamma_2,\gamma_3)$:
the default has no published reference (see {doc}`user_guide/configuration`).
