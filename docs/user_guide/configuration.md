# Configuration

Every number that controls a run lives in the objects below. All of them are saved with the tree. {doc}`../parameters` lists every setting and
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
"resolved by at least N particles" can be stated directly. Production runs
usually set them as fractions $\psi$ of the host mass (see {doc}`resolution`).

## Merger-tree calibration: `ParkinsonParams`

The four constants $(G_0, \gamma_1, \gamma_2, \gamma_3)$ of the Parkinson,
Cole & Helly (2008) algorithm. They multiply the extended Press–Schechter merger
rate by

$$G = G_0 \left(\frac{\sigma_1}{\sigma_2}\right)^{\gamma_1}
\left(\frac{\delta_2}{\sigma_2}\right)^{\gamma_2}
\left(1-\frac{\sigma_2^2}{\sigma_1^2}\right)^{\gamma_3},$$

where $\sigma$ is the rms density fluctuation at a halo's mass, 1 is the
progenitor and 2 the parent, and $\delta_2$ is the collapse threshold at the
parent's redshift. The $\gamma_3$ factor is the extension of Nadler et al. (2023);
$\gamma_3=0$ is the original algorithm.
$G$ applies to the resolved mergers and to the smooth accretion below the
leaf mass alike, so a halo's average growth does not depend on the leaf
mass.

| Reference | $G_0$ | $\gamma_1$ | $\gamma_2$ | $\gamma_3$ |
|---|---|---|---|---|
| Parkinson, Cole & Helly (2008) | 0.57 | 0.38 | −0.01 | 0 |
| Benson (2017) | 0.6353 | 0.1761 | 0.0411 | 0 |
| Delos, Ahvazi & Benson (2026) | 1.14 | −0.33 | 0.059 | 0.65 |
| Arborist's default | 0.943 | −0.158 | 0.0488 | 0.202 |

```python
from arborist import ParkinsonParams
benson17 = ParkinsonParams(G0=0.6353, gamma1=0.1761, gamma2=0.0411, gamma3=0.0)
tree = grow_tree(cosmology, 1e12, resolution=resolution, params=benson17)
```

The defaults are the values in SatGen's code, where they are labelled
"Benson+21". No publication with them has been found (the SatGen papers use the
Benson 2017 values), so name a published set in a paper. {doc}`resolution` says
what each was fitted to.

## Concentrations: `ConcentrationConfig`

```python
tree = grow_tree(cosmology, 1e12, resolution=resolution,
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

Arborist uses Bryan & Norman (1998) virial masses throughout. Correa+15 is solved
in $M_{200c}$ and converted with the NFW profile of the solution; Ludlow+16
is solved directly with $\Delta_{\rm vir}$, as SatGen did. Against
Correa's own code (COMMAH) Arborist agrees to about 1 %, and against
Colossus's implementation of Ludlow+16 to about 1–2 % when both use
$M_{200c}$.

## Evolution physics: `PhysicsConfig`

```python
from arborist import PhysicsConfig
physics = PhysicsConfig()                 # Arborist defaults
physics = PhysicsConfig(beta_DF=1.0)      # stronger dynamical friction
physics = PhysicsConfig.satgen()          # SatGen's choices
```

| Field | Default | Meaning |
|---|---|---|
| `beta_DF` | 0.75 | Prefactor $\beta_{\rm DF}$ of the Coulomb logarithm in dynamical friction. 0.75 is the calibration of Green, van den Bosch & Jiang (2021); 1 is the standard Chandrasekhar value. |
| `A_tidal` | 0.55 | Normalization of the stripping efficiency $\alpha$ when `alpha_mode="conc"`: its value for $c_{\rm sub}=2\,c_{\rm host}$. 0.55 is the calibration of Green, van den Bosch & Jiang (2021). |
| `alpha_mode` | `"conc"` | `"conc"`: $\alpha$ from the host and subhalo concentrations; `"fixed"`: use `alpha_fixed`. |
| `alpha_fixed` | 0.55 | Stripping efficiency when `alpha_mode="fixed"`. |
| `merger_crit` | −2 | A subhalo merges when its distance and relative speed are both below $10^{\rm merger\_crit}$ of its host's $r_{\max}$ and $V_{\max}$. `-inf` switches merging off. |
| `coulomb_log_floor` | 0 | Lower bound on $\ln(M_{\rm host}/m)$, so a subhalo heavier than its host is not *accelerated* by friction. `None` leaves it unclamped (SatGen). |
| `release_rate` | 1 | Multiplies the probability per step that a subhalo outside its host's tidal radius is released to the next host up ({doc}`evolving`). 1 is the model of Green, van den Bosch & Jiang (2021); 0 switches random releases off, `inf` releases a subhalo as soon as it is outside. |
| `release_on_host_termination` | `True` | When a subhalo is disrupted or merges, release the subhalos orbiting it to its own host. `False`: they keep orbiting the remnant (SatGen). Random releases (`release_rate`) happen either way. |
| `tidal_radius_choice` | `"King62"` | Only King (1962) is implemented. |

## Seeds

Seeds are optional everywhere; see
{ref}`Reproducibility <reproducibility>` in {doc}`growing`.
