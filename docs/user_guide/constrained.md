# Constrained merger trees

A constrained tree is guaranteed to contain a chosen event. Arborist
supports one: **a satellite of a given mass falls into the host's main
branch at a given redshift**, for example an LMC-like accretion.

```python
from arborist import grow_tree, MergerConstraint

tree = grow_tree(cosmology, 1e12, resolution=resolution, seed=1,
                 constraint=MergerConstraint(satellite_mass=1e11, redshift=0.5))

tree.constrained_subhalo                 # the forced satellite (an order-1 subhalo)
tree.merger_constraint.host_mass         # host mass just after the infall, as drawn
tree.constraint_diagnostics              # numerical guards (see below)
```

Everything else about the tree is ordinary: every other branch, the
concentrations, the infall orbits and the evolution. The constraint is saved
with the tree and replayed by `tree.regrow()`.

## How it works

The idea follows Nadler et al. (2023), who pin an extended Press–Schechter
branch at a chosen mass and redshift with a Brownian bridge. Arborist
conditions its own Parkinson et al. (2008) process instead of replacing its
rates, so the constrained branch obeys the same calibrated statistics as
every other branch. Three steps:

1. **Host mass at the infall.** The main branch's mass $M_{\rm pin}$ just
   after the infall (satellite included) is drawn from
   $p(M_{\rm pin}\,|\,{\rm event}) \propto p(M_{\rm pin})\,R(m_{\rm sat}\,|\,M_{\rm pin}, z_m)$:
   the distribution of main-branch masses at $z_m$ in unconstrained trees
   (sampled once per constraint), weighted by the Parkinson+08 rate per unit
   satellite mass of accreting $m_{\rm sat}$.
2. **Main branch from $z_0$ to $z_m$.** The Parkinson+08 rates are
   conditioned on the main branch reaching exactly $M_{\rm pin}$ at $z_m$
   (a Doob $h$-transform). Every split that would leave the main branch at
   mass $M'$ has its rate multiplied by $h(S', W)/h(S, W)$, with
   $S=\sigma^2(M)$, $W=\delta_c/D(z)$ and
   $h(S,W) \propto (W_{\rm pin}-W)\,(S_{\rm pin}-S)^{-3/2}
   \exp[-(W_{\rm pin}-W)^2/2(S_{\rm pin}-S)]$
   the EPS probability density of reaching $M_{\rm pin}$ at $W_{\rm pin}$.
   Splits below $M_{\rm pin}$ are forbidden; unresolved accretion is
   reweighted the same way.
3. **The infall and after.** At $z_m$ the main branch splits into
   $M_{\rm pin}-m_{\rm sat}$ and the satellite, and both grow on with the
   ordinary algorithm.

`tree.constraint_diagnostics` records the number of conditioned steps, how
often accretion had to be stopped at the pin (`guard`), and any mass left
above the pin at the last step, which is removed as one more merger
(`final_merger`) or as accretion. In the validation run below the floor
acted in 8% of trees and a final merger was needed in 6%.

## Validation

The test is brute force: grow many unconstrained trees, keep those in which
a satellite of 0.8–1.25 × $10^{11}\,M_\odot/h$ fell in at $0.4<z<0.6$, and
compare with trees constrained to a $10^{11}$ satellite at $z=0.5$
($M_0=10^{12}\,M_\odot/h$). Reproduce with
`benchmarks/constrained_vs_bruteforce.py`.

```{image} ../_static/validation/constrained_vs_bruteforce.png
:alt: Constrained trees against brute-force selection.
:width: 100%
```

| Quantity | Brute force (151 of 2140 trees) | Constrained (220) | KS p |
|---|---|---|---|
| host $z_{50}$ | 1.00 | 1.02 | 0.45 |
| $M_{\rm host}(z=1)/M_0$ | 0.499 | 0.502 | 0.99 |
| $M_{\rm host}(z=2)/M_0$ | 0.232 | 0.226 | 0.90 |
| other order-1 accretions above $10^{10}$ | 11 | 10 | 0.75 |
| … of which after the satellite | 2 | 2 | 0.75 |
| largest other accretion | 1.79e11 | 1.77e11 | 0.94 |
| satellite's own subhalos | 7 | 6 | 0.78 |
| satellite concentration | 8.98 | 9.15 | 0.53 |
| host mass before the infall, main branch only (435 events in 6000 branches) | 8.23e11 | 8.34e11 | 0.76 |

The host mass just after infall measured on the whole-tree grid (first panel,
black) has a tail to low masses that the event cannot produce: a satellite is
at most half its host. That tail is a measurement artifact of the output grid
when another merger falls between grid points, so step 1 is tested on the
main branch alone, at full time resolution (dashed), where it agrees.

## Limits

- One event, on the main branch, per tree.
- The satellite is at most half the host's mass at infall, the Parkinson+08
  convention for which branch is "main".
- The satellite must be above the leaf mass, and the redshift between `z0`
  and `zmax`.
- Building the sample for step 1 grows `n_pilot` (default 400) unconstrained
  main branches, about a minute, once per constraint per process.

## References

- Nadler, E. O., Benson, A., Driskell, T., Du, X., & Gluscevic, V. 2023,
  MNRAS, 521, 3201 (arXiv:2212.08584).
- Parkinson, H., Cole, S., & Helly, J. 2008, MNRAS, 383, 557.
- Lacey, C., & Cole, S. 1993, MNRAS, 262, 627.
