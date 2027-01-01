# Symphony-MW calibration

Compare Arborist with the 45 Milky-Way hosts of the Symphony suite
(Nadler et al. 2023), dark matter only.

**Now:** which published calibration of the merger-tree (EPS) algorithm
matches Symphony best? 100 trees per host for each parameter set, with the
evolution parameters fixed, compared on

1. the z=0 subhalo mass function,
2. the z=0 radial distribution,
3. the host mass-accretion histories,

for all subhalos within $R_{\rm vir}$ of the host at z=0, whatever their order.
Splashback subhalos and the split by order $k$ are measured and saved too
(`measurements.h5`), but not plotted.

**Next:** the evolution parameters (`A_tidal`, `beta_DF`, `release_rate`), with the trees of the best set. The scripts are
ready; see [Evolution parameters](#evolution-parameters).

| Set | Reference | $G_0$ | $\gamma_1$ | $\gamma_2$ | $\gamma_3$ |
|---|---|---|---|---|---|
| `parkinson08` | Parkinson, Cole & Helly 2008; also Jiang & van den Bosch 2014 | 0.57 | 0.38 | −0.01 | 0 |
| `benson17` | Benson 2017 | 0.6353 | 0.1761 | 0.0411 | 0 |
| `delos26` | Delos, Ahvazi & Benson 2026; same fit as Nadler, Benson et al. 2023 | 1.14 | −0.33 | 0.059 | 0.65 |

## Files

| File | Does |
|---|---|
| `params.yaml` | every setting: paths, parameter sets, resolution, seeds, cuts |
| `download_symphony_mw.py` | downloads and checks the Symphony halo catalogues |
| `extract_targets.py` | measures the hosts and subhalos of Symphony → `targets.h5` |
| `run_trees.py` | grows, evolves and saves the trees |
| `run_evolution.py` | evolves the trees of one set again with other evolution parameters |
| `measure_trees.py` | measures the curves of the figures from the trees → `measurements.h5` |
| `measure_satgen.py` | measures older SatGen trees of the same hosts in the same way → `measurements_satgen.h5` |
| `figures.ipynb` | the figures: one per set against Symphony, one per `beta_DF` of the SatGen trees, one per evolution parameter, and a ranking of the evolution runs |
| `figures.py` | the functions the notebook calls; they return figures and write no files |
| `common.py` | settings, and where the trees are |

## Running on `min`

In the `arborist` environment, inside `screen`:

```bash
python extract_targets.py          # once
python run_trees.py --dry-run      # number of trees and disk space; runs nothing
python run_trees.py 2>&1 | tee -a /netb/vdbosch/jsm99/data/symphony_calibration/run_trees.log
python measure_trees.py            # only trees not measured yet
```

`run_trees.py` continues a run that was stopped and retries failed trees.
One tree takes about 54 s on one core and 14 MB on disk, in
double precision (`precision` in `params.yaml`, where the paths are too).

## The figures

Open `figures.ipynb`. It reads `measurements.h5` and `targets.h5` from the output
directory in `params.yaml`, or from `data/` here if that directory does not exist, so on
another machine copy the two files there (`measurements.h5` is about 70 MB for
13,500 trees). Figures are shown in the notebook, not saved.

There is one figure per set with three panels: dN/dlog m,
$N(<r/R_{\rm vir})$ and $M(z)/M_0$ against $\log(1+z)$. Symphony is black, the mean of
its hosts. Arborist is the mean over all trees, with a band of ±1 standard
deviation: its host-to-host scatter. Below is $\log$(Arborist/Symphony).
$M(z)$ counts only the mass inside $R_{\rm vir}$ at each time, as in Symphony, and
is averaged in $\log M$.

## Evolution parameters

Once a set is chosen, write its name in `evolution_runs: trees_from` in
`params.yaml`, and:

```bash
python run_evolution.py --dry-run  # the runs, disk space and time; runs nothing
python run_evolution.py 2>&1 | tee -a /netb/vdbosch/jsm99/data/symphony_calibration/run_evolution.log
python measure_trees.py
```

The figures and the ranking are in `figures.ipynb`.

Nothing is grown: each saved tree is loaded and evolved again from accretion with the same
seeds, so only the physics differs between runs. From double-precision files
this reproduces the original tree exactly. `grid` runs every combination of its values;
`vary` changes one parameter at a time around the values in `evolution`. As written: a
3 × 3 grid of `A_tidal` and `beta_DF` (one of its points is the set itself, already there) and two values
of `release_rate`. That is 10 runs of 4,500 trees: about 25 h on 16 cores and 300 GB
in single precision.

| Parameter | What it is |
|---|---|
| `A_tidal` | normalization of the stripping efficiency $\alpha$ |
| `beta_DF` | strength of dynamical friction |
| `release_rate` | multiplies the probability $\alpha\,\Delta t/t_{\rm dyn}$ that a subhalo outside its host's tidal radius is released to the next host up; $\alpha$ is in it, so `A_tidal` changes it too |

What two Parkinson 08 trees showed (2026-12-31, subhalos per tree):

| Setting | > 300 particles, within $R_{\rm vir}$ | within 0.32 $R_{\rm vir}$ | $k\geq2$ | beyond 1.9 $R_{\rm vir}$ |
|---|---|---|---|---|
| reference | 90.5 | 26.5 | 14 | 25.5 |
| `A_tidal` 0.65 | 83.5 | 22 | 11 | 27 |
| `beta_DF` 1.0 | 87.5 | 26 | 11 | 22.5 |
| `beta_DF` 1.5 | 84.5 | 27.5 | 9.5 | 20 |
| `release_rate` 0 | 91 | 30 | 57.5 | 21.5 |

`merger_crit` (off to −1) and `release_on_host_termination` (off) changed the counts by
under 1%, so they are not varied.

**Trees or evolution?** An excess of subhalos at z=0 can come from too many infalls
instead of too little stripping. `figures.survival` separates the two for direct infalls: how
many fall in, which fraction is alive at z=0, and how much mass the survivors
have left. The last two do not depend on the number that falls in. The evolution runs
are ranked on them too, next to the SHMF and the radial distribution.

## The older SatGen trees

`sym_MW` on `min` holds 100 SatGen trees for each of the same 45 hosts, evolved with
`beta_DF` = 1, 2 and 3 (August 2026). `beta_DF` and `A_tidal` (0.55) mean the same in
both codes, so these runs show what stronger friction does without a new run. Inside
`screen`:

```bash
python measure_satgen.py           # 5-10 minutes on 16 cores (`ncpus`); reads the npz files, runs no trees
```

`figures.satgen` draws them like the parameter sets above. Compare the three values of
`beta_DF` with each other: they share their trees. The level itself also depends on
those trees, which are not Parkinson 08 but SatGen's (0.943, −0.158, 0.0488, 0.202).
They stop at a leaf mass of 1e8 Msun, below the cut on peak mass.

What they showed (2026-12-31; N is within $R_{\rm vir}$, and "alive" is the fraction of direct
infalls left at z=0, by peak mass in particles):

| | Symphony | `beta_DF` 1 | 2 | 3 | Parkinson 08, 0.75 |
|---|---|---|---|---|---|
| N, > 300 particles | 79.2 ± 2.6 | 92.5 | 82.5 | 76.9 | 87.4 |
| alive, > 300 | 0.611 ± 0.013 | 0.565 | 0.546 | 0.532 | 0.598 |
| alive, 300–900 | 0.554 ± 0.015 | 0.537 | 0.533 | 0.529 | 0.575 |
| alive, > 4,700 | 0.648 ± 0.014 | 0.554 | 0.472 | 0.416 | 0.583 |
| mean $\log m/m_{\rm acc}$ of survivors | −0.556 ± 0.015 | −0.455 | −0.428 | −0.411 | −0.433 |

- Friction acts on massive subhalos. Too few of them survive already at 0.75, and every
  step up makes it worse, so the grid goes down from 0.75.
- The SHMF alone would prefer 2 to 3, for the wrong reason: these trees have 32% too many
  infalls, and strong friction removes the surplus. Choose `beta_DF` from the survival, not
  from the SHMF.
- Friction does not change the host's mass history, nor the excess within 0.1 $R_{\rm vir}$ (about
  25% in these trees). Survivors keep too much mass at every value, which is a question for `A_tidal`.

## Output

Arborist's own files, as in the docs. Each set is one forest: a folder of
rings files (the full trees), with the z=0 canopy of every tree in `canopy/`.

```text
parkinson08/host_07_tree_00012.h5
parkinson08/canopy/host_07_tree_00012.h5
```

```python
Forest.load("parkinson08", pattern="host_07_*.h5")
```

The order $k$ of a subhalo in the hierarchy is in both files, at infall and
now:

| | Rings file | Canopy |
|---|---|---|
| order at infall | `order` | `order` |
| order at every step | `dynamical_order_history` | |
| order at z=0 | its last value | `dynamical_order` |

## Choices

- **One mass limit:** leaf mass and disruption mass are both 2.8e7 Msun/h,
  100 Symphony particles, in every tree whatever its host mass
  (`measure_trees.py` checks it). The Symphony SHMF at z=0 is converged above
  300 particles (Nadler et al. 2023), the edge of the grey area in the figures.
- **Same cuts for both codes** (`analysis` in `params.yaml`): peak mass above
  300 particles, bound mass above 100.
- **Symfind at z=0:** z=0 masses and positions come from Symfind; the host,
  infall and peak masses from Rockstar.
- **Same seeds in every set:** tree j of host i has the same seed.

## To watch

- **Splashback:** symlib only lists halos that crossed the host's
  $R_{\rm vir}$. Arborist counts a subhalo of a group as fallen in when the
  group does, even if it never crossed itself. `measure_trees.py` therefore
  only counts subhalos that were inside $R_{\rm vir}$ at least once.
- **Host mass:** Arborist's host mass includes splashback subhalos,
  Symphony's does not. The figures use the history without them
  (`rings.host_growth_track(tree, splashback=False)`). The tree's mass at z=0 is
  still set to Symphony's $M_{\rm vir}$ with them included, so the mass inside
  $R_{\rm vir}$ is slightly lower than Symphony's.
- **Direct infall:** compare order 1 in Arborist with subhalos that were not
  `preprocessed` in Symphony.
- **Peak mass and mass at infall:** the same in Arborist. Symphony's halos lose mass
  before they cross $R_{\rm vir}$, so mass loss inside the host is measured from the
  mass at infall (`m_infall` in `targets.h5`).
- **Resolution of Symphony:** mass loss is resolved only above about 4,000 particles at
  peak (Mansfield et al. 2024), and more subhalos survive in runs at higher resolution.
- **Symphony main branches:** Halo570 (z = 1.4) and Halo628 (z = 2.0) drop by a
  factor of 8 in mass within one step going back; probably a switch to
  another progenitor in the halo catalogue.
