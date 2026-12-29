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

**Next:** the evolution parameters (`A_tidal`, `beta_DF`, `merger_crit`,
`release_on_host_termination`), with the trees of the best set. The scripts are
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
| `measure_trees.py` | measures the curves of the figures from the full trees → `measurements.h5` |
| `figures.ipynb` | the figures: one per set against Symphony, one per evolution parameter, and a ranking of the evolution runs |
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
deviation: its host-to-host scatter. Below is $\log$(Arborist/Symphony). Mass
histories are averaged in $\log M$.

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
this reproduces the original tree exactly. `vary` changes one parameter at a time around
the values in `evolution`; `grid` runs combinations. As written, that is 11 runs of
4,500 trees: about 28 h on 16 cores and 330 GB in single precision.

Two trees evolved with all 11 settings (2026-12-29) suggest where to spend the time. The number
of subhalos within $R_{\rm vir}$ changed by

| Parameter | Range | Change |
|---|---|---|
| `A_tidal` | 0.35 to 0.75 | +14% to −13% |
| `beta_DF` | 0.5 to 1.5 | +3% to −11% |
| `merger_crit` | off to −1 | under 1% |
| `release_on_host_termination` | off | none |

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
  Symphony's does not. `rings.host_growth_track(tree, splashback=False)`
  leaves them out.
- **Direct infall:** compare order 1 in Arborist with subhalos that were not
  `preprocessed` in Symphony.
- **Symphony main branches:** Halo570 (z = 1.4) and Halo628 (z = 2.0) drop by a
  factor of 8 in mass within one step going back; probably a switch to
  another progenitor in the halo catalogue.
