# cluster_lensing

3 cluster-mass (1e15 Msun/h) systems for a subhalo-lensing project,
each at its OWN target redshift (z=0.2, 0.4, 0.6) -- grown and evolved
ONCE each (3 trees total). Every run parameter is in `params.yaml`.

## Before running this

- `cosmology` in `params.yaml` is filled with placeholder Planck 2018
  values (Planck Collaboration 2020, Table 2, TT,TE,EE+lowE+lensing) --
  there are several Planck releases with slightly different numbers,
  so **confirm these are the ones you want** before running for real.
- `cluster_masses_msun_h` / `cluster_target_redshifts` are filled with
  `1.0e15` at `z=0.2/0.4/0.6` respectively, per your prompt.
- Resolution units use the same fraction-of-target-mass convention as
  `projects/symphony_mw` -- see that project's README, "A note on
  resolution units", for why this isn't a literal port of SatGen's
  `phi_res`.

Each cluster's tree is grown with `target_mass = cluster_masses_msun_h[i]`
AT `z0 = cluster_target_redshifts[i]` (`arborist.grow.grow_tree`'s own
`z0` parameter) -- i.e. the mass is defined at that redshift directly,
not grown to z=0 and read off partway through.

## Artificial disruption

Implemented as of 2026-09-14 as a NEW flag alongside `Subhalo.status`
-- not a second run; made fully AUTOMATIC as of 2026-09-18, so
`run.py` no longer calls it explicitly. `Tree.evolve()` itself now
always ends by calling
`arborist.tidal.artificial_disruption.apply_artificial_disruption` on
the tree it just finished evolving, seeded from `evolve()`'s own
`ad_seed` argument (which `run.py` still threads through from
`params.yaml`'s `artificial_disruption_seed_base`, same as before).
That function is a pure post-processing pass over each subhalo's
`bound_mass_history` (already computed earlier in the same `evolve()`
call) -- no second grow/evolve pass needed, and it never touches
`status`/`termination_reason`. Every saved tree therefore carries BOTH:

- `Subhalo.status` / `.termination_reason` -- Arborist's own
  disruption bookkeeping (a fixed absolute bound-mass floor,
  `ResolutionConfig.disruption_mass_resolution`).
- `Subhalo.artificially_disrupted` / `.artificial_disruption_mass` /
  `.artificial_disruption_redshift` -- a SEPARATE prediction of
  whether (and when) an N-body simulation would have spuriously lost
  this same subhalo to finite force/mass resolution, independent of
  whether Arborist itself disrupted it.

**The model**: Green, van den Bosch & Jiang (2021), MNRAS 503, 4075
("The tidal evolution of dark matter substructure -- II. The impact of
artificial disruption on subhalo mass functions and radial profiles"),
arXiv:2103.01227, Eqs. 12-13 -- a per-subhalo stochastic disruption
bound-mass, log-normally distributed as a function of the subhalo's
own concentration and mass at accretion, calibrated against where
subhalos were spuriously disrupted in the Bolshoi simulation.
Implemented in `src/arborist/tidal/artificial_disruption.py`.

**Ported from `SatGen/mcmc/src/jsm_ancillary.artificial_disruption()`**:
checked that function's functional form and constants against the
published paper -- both match exactly (Eq. 13's `(A,B,C,D,E,F) =
(3.08, -3.26, -8.89, 0.38, -0.51, 0.40)`).

**Below `log10(m_acc)=10`: SKIP, don't apply.** The fit doesn't probe
much below this mass (Bolshoi subhalos), and Eq. 13's raw formula is
symmetric about `log10(m)=8.89` and rises again below it -- an
extrapolation artifact, not a calibrated prediction. SatGen's own
`jsm_ancillary.artificial_disruption()` hard-clips both `mu` and
`sigma` at their value AT that boundary to guard against this (a
`sigma[mask] = 0.21760472...` line, with a matching `mu[mask] = ...`
line present but commented out -- so SatGen's actual behavior is
inconsistent: sigma clipped, mu not). Arborist's port does neither: a
subhalo with `log10(accretion_mass) < LOG_M_CALIBRATION_FLOOR` is
skipped entirely -- no draw is made, and it's left exactly as if the
pass had never reached it (`artificially_disrupted=False`,
`artificial_disruption_mass=None`; indistinguishable from a subhalo
that never got evolved at all). `apply_artificial_disruption` still
logs an aggregate line naming how many subhalos were skipped this way
per call, so it's visible without being persisted per-subhalo. Not an
issue for this project -- these are cluster-mass hosts, and
essentially every subhalo here clears the floor -- but it does mean a
typical Milky-Way-mass host's subhalo population
(`projects/symphony_mw`) mostly won't get flagged at all, since most
MW subhalos accrete below `1e10` Msun/h; that's an emergent
consequence of the mass floor, not special-cased per project. See
`artificial_disruption.py`'s module docstring for the full design
discussion.

## Running

All 3 clusters:

    python projects/cluster_lensing/run.py

One cluster only:

    python projects/cluster_lensing/run.py --cluster-index 0

Re-running is safe by default -- existing output files are skipped.
Force-regenerate:

    python projects/cluster_lensing/run.py --overwrite

Small run (3 trees) -- single-process is fine on a server; `--ncpus`
mostly matters here for growing all 3 at once instead of one after
another:

    python projects/cluster_lensing/run.py --ncpus 3

## Output

    local_data/projects/cluster_lensing/trees/
        params.yaml       # copy of the exact params.yaml this run used
                           # (run-level provenance -- each tree's OWN
                           # generating params are also baked into its
                           # own .h5 attrs)
        cluster_z0.20.h5  # z0=0.2
        cluster_z0.40.h5  # z0=0.4
        cluster_z0.60.h5  # z0=0.6
        manifest.csv       # one row per cluster: seeds, subhalo counts,
                            # survived/disrupted/artificially-disrupted, timings

Files are named by target redshift (2026-09-18), not `cluster_index`
-- `cluster_index`/`--cluster-index` still exist for CLI selection and
as a manifest/log column, they just no longer control the filename.

`local_data/` is gitignored -- this output is regenerated from
`params.yaml` + `run.py`, not committed.

## Reading the artificial-disruption flag back

After `arborist.io.hdf5.load_tree`, each `Subhalo` has
`.artificially_disrupted` (bool), `.artificial_disruption_mass` [Msun/h],
and `.artificial_disruption_redshift` -- e.g. to get the subset of
subhalos an N-body simulation would likely have lost that Arborist's
own model kept alive to z=0:

    from arborist.io.hdf5 import load_tree
    from arborist.core.subhalo import Status

    tree = load_tree("local_data/projects/cluster_lensing/trees/cluster000.h5")
    spurious_survivors = [
        s for s in tree.subhalos
        if s.status is Status.SURVIVING and s.artificially_disrupted
    ]
