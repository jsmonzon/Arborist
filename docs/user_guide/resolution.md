# Resolution and cost

How fine a tree can be, what it costs, and where the method itself stops
being calibrated. The numbers below come from single trees on one core of a
small cloud machine (2026-12-19/20); the scalings transfer to other
machines, the seconds do not.

## Two masses set the resolution

{class}`~arborist.config.ResolutionConfig` takes two absolute masses:

- `leaf_mass_resolution`: the smallest progenitor that becomes a branch.
- `disruption_mass_resolution`: a subhalo stops being evolved (is
  disrupted) once its bound mass falls below this.

Keep the disruption floor tied to the leaf mass (equal, or a fixed fraction
of it) when you change resolution. A floor that does not move with the leaf
mass makes the surviving population incomplete at the low-mass end, or
evolves subhalos far below the mass at which branches were still being
grown. Both are written as a fraction $\psi$ of the host mass below.

## Cost

The number of branches grows almost as $\psi^{-1}$ (for a host of any
mass): about $1.5\times10^{3}$ at $\psi = 10^{-4}$ and $\sim10^{5}$ at
$\psi=10^{-6}$. The work per branch is flat (about 90 Parkinson+08 steps
and 30 evolution steps per branch), so time follows the branch count:
growth costs about 1.3 ms per branch on the reference machine, the same
from $10^{-4}$ to $3\times10^{-6}$ (measured on a cluster host).

| $\psi$ | branches | grow | evolve | save | total |
|---|---|---|---|---|---|
| $10^{-3}$ | ~180 | 0.25 s | 0.5 s | 0.25 s | ~1 s |
| $10^{-4}$ | ~1 500 | 1.9 s | 3.1 s | 2.1 s | ~7 s |
| $10^{-5}$ (extrapolated) | ~$1.3\times10^{4}$ | ~17 s | ~20 s | ~17 s | ~1 min |
| $10^{-6}$ (extrapolated) | ~$1.1\times10^{5}$ | ~2.5 min | ~2 min | ~2.5 min | ~7 min |

for a $10^{12}\,M_\odot$ host; a $1.8\times10^{15}\,M_\odot/h$ cluster at
the same $\psi$ has about the same number of branches and cost (156 039
branches at $10^{-6}$; growth of that tree extrapolates to ~3.5 min).
Slower machines scale all of this up: a cluster tree at $10^{-6}$ on an
older compute node took about 3× longer per branch than the table. Memory is
about 65 kB per branch at peak (≈ 12 GB at $\psi = 10^{-6}$), and the tree
file about 13 kB per branch. Run many trees as one tree per core
({doc}`many_trees`); a single tree never uses more than one core.

`ResolutionConfig.max_branches` (default $2\times10^{6}$) is a safety cap;
raise it for hosts or resolutions beyond this table.

The remaining costs, in order: writing the tree file (one HDF5 group per
subhalo), the pericentre/apocentre integrals at termination, and the
per-subhalo bookkeeping inside each evolution step. For analysis of large
trees, read the canopy file rather than the tree file ({doc}`output`).

## Where the method is calibrated

Arborist grows trees with the Parkinson, Cole & Helly (2008) algorithm, an
extended Press–Schechter scheme whose progenitor mass function carries an
empirical correction tuned to simulations. The original parameters were
fitted to Millennium Simulation merger trees, whose smallest halos are
around $10^{10}\,M_\odot$: for a Milky-Way-mass host that tests mass ratios
only down to about $10^{-2}$. Arborist's default
{class}`~arborist.config.ParkinsonParams` use the recalibration of Benson,
Ludlow & Cole (2021), $(G_0,\gamma_1,\gamma_2,\gamma_3) = (0.943, -0.158,
0.0488, 0.202)$, which adds the $\gamma_3$ term; check what mass ratios it
was fitted to before relying on $\psi \ll 10^{-4}$.

At finer resolution:

- **The tree.** Below the calibrated range the progenitor mass function is
  an extrapolation. Studies that pushed the original parameters to low
  masses found too few low-mass progenitors compared with simulations, and
  refitted the parameters to higher-resolution simulations; the fitted
  values differ substantially from the original ones.
- **Concentrations.** Zhao+09, Correa+15 and Ludlow+16 diverge when
  extrapolated many decades below the host mass; at $\psi = 10^{-6}$ the
  choice of model sets the low-mass subhalos' stripping.
- **Comparison with simulations.** A simulation resolves subhalos only
  down to a few hundred particles. Compare above a common mass cut, in
  peak or bound mass, never at the leaf mass.

A resolution ladder (the same host at $\psi = 10^{-3}, 10^{-4}, 10^{-5},
10^{-6}$) shows which statistics are converged for a given question.
