# symphony_mw

Resamples the 45 hosts of the Symphony Milky-Way suite, 100 independent
Arborist realizations each (4500 trees total), so Arborist's subhalo
populations can be compared against the SatGen version of this same
project. Every run parameter is in `params.yaml`, explicit and
commented -- `run.py` just turns that file into 4500
`grow_tree()` + `Tree.evolve()` + `Tree.save()` calls.

## Before running this

`params.yaml` has every Symphony-specific value (cosmology, the 45
host masses) left as `null` on purpose -- this script does not fetch
or guess that data itself. Fill in:

- `cosmology.h/Om0/Ob0/sigma8/ns` -- the exact Symphony-suite
  cosmology (`arborist.cosmology.build_cosmology`'s flat-LCDM
  parameters).
- `host_masses_msun_h` -- all 45 Symphony-MW host z=0 masses
  [Msun/h], in the order you want them labeled `host_000..host_044`
  (that order becomes both the output filenames and the
  `--host-index` used for array jobs -- see "Running on a server"
  below).

`run.py` checks both at startup and refuses to run, naming exactly
what's still `null`, until every value is filled in.

## A note on resolution units

You asked for "1e-5 resolution in both leaf mass and disruption
mass." Arborist's `ResolutionConfig` doesn't take a fraction directly
-- both knobs are absolute masses in Msun/h (see
`arborist/config.py`'s module docstring for why: it's a deliberate
departure from SatGen's fractional convention). `params.yaml` resolves
this by expressing both as a **fraction of each host's own target
mass**, computed per host at run time:

    leaf_mass_resolution       = leaf_mass_resolution_fraction * host_mass
    disruption_mass_resolution = disruption_mass_resolution_fraction * host_mass

This matches `leaf_mass_resolution`'s own natural meaning exactly (in
SatGen terms, this fraction of host mass **is** `psi_res`). It does
**not**, however, reproduce SatGen's `phi_res`: in SatGen, a subhalo
disrupts at `1e-5` of **its own accretion mass** -- a per-subhalo,
relative floor. Arborist's `disrupt_if_below` instead compares a
subhalo's current bound mass against ONE fixed absolute number, shared
by the whole tree (see `Subhalo.disrupt_if_below` /
`Tree.evolve()`'s docstring). Since most accreted subhalos are far
less massive than their host, `1e-5 * host_mass` is a much coarser
(larger, more aggressive) absolute disruption floor than SatGen's
`1e-5 * that subhalo's own accretion mass` would be for the same
subhalo -- so don't expect subhalo-by-subhalo survival to match a
SatGen run 1:1 under this setting. Porting SatGen's actual per-subhalo
`phi_res` convention into Arborist would need a real code change (a
new disruption check on `Subhalo`, not just a parameter), which we
deliberately deferred -- see the 2026-09-14 conversation. Flag this if
it turns out to matter for the comparison you have in mind.

## Running

Full ensemble, serially (slow -- 4500 trees):

    python projects/symphony_mw/run.py

One host's 100 realizations only:

    python projects/symphony_mw/run.py --host-index 3

Re-launching a run (after a crash, a killed job, or to pick up where a
partial run left off) is safe by default -- existing output files are
skipped:

    python projects/symphony_mw/run.py --host-index 3

Force-regenerate anyway:

    python projects/symphony_mw/run.py --host-index 3 --overwrite

Parallelize one host's 100 realizations across worker processes with
`--ncpus` (backed by `arborist.parallel.run_in_parallel` -- see there
for exactly what it does and requires; a bad realization is caught and
skipped rather than taking the rest of the batch down with it):

    python projects/symphony_mw/run.py --host-index 3 --ncpus 8

## Running on a server (array job)

Each host's 100 realizations are fully independent of every other
host's, so the natural way to parallelize this on a cluster combines
TWO levels: one SLURM array task per host (45 tasks), and within each
task, `--ncpus` worker processes across that host's 100 realizations.
A SLURM example:

    #!/bin/bash
    #SBATCH --array=0-44
    #SBATCH --time=... 
    #SBATCH --mem=...
    #SBATCH --cpus-per-task=8

    cd /path/to/Arborist
    source activate arborist   # or your environment's activation
    python projects/symphony_mw/run.py --host-index $SLURM_ARRAY_TASK_ID --ncpus $SLURM_CPUS_PER_TASK

Set `--cpus-per-task`/`--ncpus` to whatever's actually worth it for
your allocation -- each tree here is small and fast enough (see
"Status" above / `validation/scripts/test_leaf_resolution.py`) that
the benefit plateaus quickly; there's no need to request a whole node
per array task just because 100 realizations are available to split.

## Output

    local_data/projects/symphony_mw/trees/
        params.yaml             # copy of the exact params.yaml this run
                                 # used, written once by the first task
                                 # to reach main() (run-level provenance --
                                 # each tree's OWN generating params are
                                 # also baked into its own .h5 attrs)
        host000_real000.h5 ... host000_real099.h5
        host001_real000.h5 ... host001_real099.h5
        ...
        host044_real000.h5 ... host044_real099.h5
        manifest_host000.csv   # one row per realization: seeds, subhalo
        ...                     # counts, survived/disrupted, timings --
        manifest_host044.csv   # written incrementally, so a running job
                                # can be monitored without waiting for it
                                # to finish

`local_data/` is gitignored -- this ensemble is regenerated from
`params.yaml` + `run.py`, not committed.

## Reproducibility

Every tree's `grow_seed`/`evolve_seed` is a deterministic function of
`(host_index, realization)` -- see `params.yaml`'s "Reproducibility"
comment and `run.py`'s `_seeds_for`. Any single tree can be
regenerated on its own by re-running with the same `--host-index`
(realizations aren't individually selectable via the CLI yet, but the
seed formula means you could grow just one with a short interactive
script if needed -- `arborist.grow.grow_tree` + the seed formula is
all that's required).
