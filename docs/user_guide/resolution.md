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
grown. Both are written as a fraction $\psi$ of the host mass below ($\psi_{\rm res}$ in the SatGen papers).

## Cost

The number of branches grows almost as $\psi^{-1}$ (for a host of any
mass): about $1.5\times10^{3}$ at $\psi = 10^{-4}$ and $\sim10^{5}$ at
$\psi=10^{-6}$. The work per branch is flat (about 90 Parkinson+08 steps
and 30 evolution steps per branch), so time follows the branch count:
growth costs about 1.3 ms per branch on the reference machine, the same
from $10^{-4}$ to $3\times10^{-6}$ (measured on a cluster host).

| $\psi$ | branches | grow | evolve |
|---|---|---|---|
| $10^{-3}$ | ~180 | 0.25 s | 0.5 s |
| $10^{-4}$ | ~1 500 | 1.9 s | 3.1 s |

for a $10^{12}\,M_\odot$ host (measured); saving adds well under a second. A
$1.8\times10^{15}\,M_\odot/h$ cluster at the same $\psi$ has about the same
number of branches. On an older compute node, a Milky-Way host at a leaf mass of
$2.8\times10^{7}\,M_\odot/h$ (about 4,200 branches) takes 54 s to grow, evolve and
save, with one tree on each of its 16 cores. The reference cluster at $\psi=10^{-6}$
(156,039 branches) took 1,528 s to grow and 1,191 s to evolve.

Memory is about 65 kB per branch at peak (≈ 12 GB at $\psi = 10^{-6}$), and the
tree file about 1.5 kB per branch (3 kB in double precision). Run many trees as
one tree per core ({doc}`many_trees`); a single tree never uses more than one
core.

`ResolutionConfig.max_branches` (default $2\times10^{6}$) is a safety cap;
raise it for hosts or resolutions beyond this table.

The remaining costs, in order: the pericentre and apocentre integrals at the end
of each subhalo's life, and the per-subhalo bookkeeping inside each evolution
step. For analysis of large trees, read the canopy file rather than the rings file
({doc}`output`).

## Where the method is calibrated

Arborist grows trees with the Parkinson, Cole & Helly (2008) algorithm, an
extended Press–Schechter scheme with an empirical correction to the merger rate,
fitted to simulations. How far down in mass that fit is tested depends on
which published calibration you use (values in {doc}`configuration`):

- **Parkinson, Cole & Helly (2008)** fitted trees from the Millennium
  Simulation, whose smallest halos are around $10^{10}\,M_\odot$. For a
  Milky-Way-mass host that tests mass ratios only down to about $10^{-2}$.
  Compared with higher-resolution simulations these values give too few low-mass
  progenitors (Newton et al. 2025).
- **Benson (2017)** refitted them to the MultiDark Planck simulation, using halos
  above 300 particles and leaving out splashback halos.
- **Delos, Ahvazi & Benson (2026)** fitted the form with $\gamma_3$ to MultiDark
  Planck and the Caterpillar Milky-Way zoom-ins.
- **Arborist's defaults**, $(0.943, -0.158, 0.0488, 0.202)$, are the values in
  SatGen's code. We have not found a publication that gives them, so we cannot
  say what they were fitted to. A comparison of the published sets with the
  Symphony simulations (`projects/symphony_calibration`) will decide the default.

At finer resolution:

- **The tree.** Below the calibrated range the progenitor mass function is
  an extrapolation.
- **Concentrations.** Zhao+09, Correa+15 and Ludlow+16 diverge when
  extrapolated many decades below the host mass; at $\psi = 10^{-6}$ the
  choice of model sets the low-mass subhalos' stripping.

## Comparing with a simulation

- **Compare above a common mass**, never at the leaf mass. Simulated subhalos
  need more particles than it takes to find them: the mass functions of the
  Symphony simulations are converged above about 300 particles in present-day
  mass, and about 1,000 in peak mass (Nadler et al. 2023).
- **Use the same absolute leaf mass for every tree**, whatever its host mass, for
  example a fixed number of the simulation's particles. A leaf mass set as a
  fraction of the host mass makes the completeness limit differ from host to host.
- **Apply the same cuts to both**, in bound mass and in accretion (peak) mass,
  and count the same splashback subhalos (see {doc}`concepts`).

A resolution ladder (the same host at $\psi = 10^{-3}, 10^{-4}, 10^{-5},
10^{-6}$) shows which statistics are converged for a given question.
