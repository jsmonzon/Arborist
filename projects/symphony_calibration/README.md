# Symphony-MW calibration

Calibrate Arborist against the 45 Milky-Way hosts of the Symphony suite
(Nadler et al. 2023), so that one set of physics reproduces, host by host:

1. the host mass-accretion histories,
2. the z=0 subhalo mass functions (by peak mass and by bound mass),
3. the z=0 radial distribution of subhalos,
4. the total subhalo mass lost to tides.

## Strategy

The parameters are fixed in layers, each by the observables it controls,
so no stage has to search everything at once.

| Stage | Runs | Parameters | Fit to |
|---|---|---|---|
| 0 | once | — | measures the targets from Symphony → `targets.h5` |
| 1 | trees only | Parkinson+08 `G0`, `gamma1` (concentration model fixed) | host MAHs, peak-mass SHMF of everything that fell in |
| 2 | trees + evolution | `A_tidal`, `beta_DF`, disruption floor (in particles) | bound SHMF, peak SHMF of survivors, radial distribution, stripped mass |
| 3 | — | refine around the best stage-2 point; fit on ~30 hosts, check on the other 15; repeat at a second resolution | everything |

Choices that keep it self-consistent and cheap:

- **One set of cuts for both codes.** Every mass cut is a number of
  Symphony particles (`analysis` in `params.yaml`): the sample is subhalos
  with $m_{\rm peak} > 300\,m_p$, the bound SHMF is shown above $50\,m_p$.
  Arborist grows branches down to a quarter of the peak-mass cut, so every
  subhalo that can enter the sample is in the tree.
- **Same units, same definitions.** Stage 0 converts symlib's Msun and
  physical kpc to Arborist's Msun/h and kpc/h, takes the cosmology and
  particle mass from the simulation itself (except n_s = 0.96, set in
  `params.yaml` because symlib lists 0.95), and uses Bryan & Norman
  virial masses like Arborist.
- **Common random numbers.** Tree j of host i has the same seed at every
  grid point, so differences between grid points are due to the
  parameters, not to noise. Far fewer trees are needed per point.
- **Small outputs.** Each task writes a summary (host MAH, and per subhalo
  peak/accretion/z=0 mass, status, z=0 radius), not full trees: a few MB
  per grid point instead of GB.
- **Artificial disruption is part of the comparison.** Symphony loses
  subhalos numerically, Arborist does not. Stage 2 is scored both raw and
  with subhalos flagged by the Green, van den Bosch & Jiang (2021) model
  counted as disrupted. Which one matches Symphony is itself a result.
- **Restartable.** A task whose output exists is skipped, so a
  resubmitted array only runs what is missing.

Known subtleties to check as results come in:

- Arborist counts every branch of the tree as "fell in", including
  higher-order subhalos that disrupted inside their parent before the
  group reached the host. Symphony only sees objects that crossed the
  host's virial radius. This mostly affects the low-mass end of
  `shmf_infall`. Use `z_infall_host` and the status to tighten if needed.
- Stage 2 fixes the stage-1 tree parameters (`stage2.fixed`); copy the
  best stage-1 values there before submitting stage 2.
- `finder: symfind` needs the symlib Symfind reader. Check its interface
  against the installed symlib before switching from Rockstar.

## Files

| File | Does |
|---|---|
| `params.yaml` | every setting: paths, cuts, resolution, seeds, the two grids |
| `common.py` | settings, grid points, host list, per-tree summaries |
| `download_symphony_mw.py` | downloads and checks the Symphony-MW halo catalogues; resumes if interrupted |
| `download_symphony.py` | the same catalogues with symlib alone (used by the SLURM stage 0 job) |
| `extract_targets.py` | stage 0: measures the targets → `targets.h5` |
| `run_grid.py` | stages 1 and 2: one (grid point, host) task per call |
| `compare.py` | scores every finished grid point against the targets; plots one |
| `legacy_hosts.yaml` | the 45 host masses from SatGen, used until stage 0 has run |
| `slurm/` | job scripts for Yale McCleary |

## Running on McCleary

One-time setup:

```bash
module load miniconda
conda create -n arborist python=3.12 -y && conda activate arborist
pip install -e ~/Arborist symlib pyyaml
```

Edit `slurm/common.sh` (the environment name and the scratch paths). Then,
from `projects/symphony_calibration/`:

```bash
mkdir -p logs

# Stage 0: get a username/password from the Symphony data-access form first
export SYMPHONY_USER=... SYMPHONY_PASSWORD=...
sbatch --export=ALL slurm/stage0_targets.sbatch

# Stage 1 can start right away (it falls back to legacy_hosts.yaml until
# targets.h5 exists); stage 2 after stage 0 and after choosing stage2.fixed
./slurm/submit.sh 1
./slurm/submit.sh 2

# Scores, and a figure of one grid point against Symphony
python compare.py --stage 1 --plot 0
```

Each array task runs `n_realizations` trees of one host on 8 cores, using
`Forest` (one tree per core). Task counts: stage 1 is 15 points × 45 hosts
= 675 tasks; stage 2 is 45 points × 45 hosts = 2025 tasks.

If stage 1 starts before stage 0 has run, its host masses come from
`legacy_hosts.yaml` (recorded in each summary's metadata as
`setup_source`). Rerun it once `targets.h5` exists if the masses differ.
