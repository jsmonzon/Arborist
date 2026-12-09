# Questions and follow-ups from the 2026-12-09 session

Everything below is open. Nothing here blocks the work that was done;
these are decisions that are yours to make, or things I noticed and did
not change.

## Decisions I made while you were away (please confirm)

1. **[Confirmed 2026-12-09]** **Release draws are now pre-drawn**, one uniform per subhalo per step,
   instead of drawn only when a subhalo is outside its parent's release
   radius. This makes results independent of processing order (needed for
   batching). With releases *off*, results are bit-identical to the old
   loop. With releases *on*, the same seed gives a different but
   statistically equivalent realization from v0.1 trees. The release
   condition itself is still evaluated from the evolved state each step.
2. **Default `integrator="batched"`, `backend="auto"`** (numba if
   installed). `"scalar"` stays as the reference path and is what the
   tests compare against.
3. **Version bumped to 0.2.0**; `ResolutionConfig`, `PhysicsConfig`,
   `ParkinsonParams` and `Status` are now importable from `arborist`.
4. **`PhysicsConfig.satgen()`** added to the package (it existed only in
   the gitignored `validation/scripts/satgen_parity/bridge.py`).
5. **`.gitignore`**: `validation/` → `/validation/` (the old pattern also
   ignored `docs/_static/validation/`). `tests/` is now tracked, as you
   agreed.
6. **numpydoc → Sphinx Napoleon** for the docs, so your `Syntax`
   docstring section keeps its name (a small hook in `docs/conf.py`
   renders it as a code block).

## Questions

1. **Read the Docs project name.** I wrote `https://arborist.readthedocs.io`
   in the README and package docstring. That slug may be taken; if so,
   pick another (e.g. `arborist-subhalos`) and I'll update the links. To
   publish: sign in at readthedocs.org with GitHub, *Import a Project*,
   choose `jsmonzon/Arborist`; `.readthedocs.yaml` is already in the repo.
   It builds with `fail_on_warning: true` (the local build has zero
   warnings).
2. **License.** There is no LICENSE file. SatGen is MIT-licensed; MIT
   would be the natural choice. Also want a `CITATION.cff`?
3. **[Deferred by Sebastian]** **Citations to verify** (I fixed one, could not verify two):
   - Fixed: the merger-tree paper is Parkinson, Cole & **Helly** (2008);
     the code said "Hatton" in several places.
   - `ParkinsonParams` defaults are attributed to "Benson, Ludlow & Cole
     (2021)". Please confirm the authors/year and journal details.
   - `config.py` used to call β_DF = 0.75 "Green+20's calibrated
     fiducial". I changed it to "the value SatGen uses in production"
     because I could not confirm the paper. Which reference do you want?
4. **`PhysicsConfig.min_tidal_radius_kpc_h` is not used** by
   `evolve_tree`, which uses SatGen's r_res = min(0.1 kpc, 1e-4 r_vir)
   instead. Remove the field, or make `evolve_tree` use it (with r_res as
   the default)?
5. **Two artificial-disruption code paths.** `evolve_tree` sets the flag
   live; `tidal.artificial_disruption.apply_artificial_disruption` does it
   again as a post-process. Keep both (post-process for re-flagging with
   a new seed), or drop the post-process?
6. **`grow_tree` reseeds NumPy's global RNG** (`np.random.seed(seed)`),
   which changes the random state of any code that calls it. Switch to a
   private `np.random.Generator` (this would change every tree for a
   given seed)?
7. **`Canopy` only reports accretion properties.** Should it also expose
   z=0 bound mass, position, r_max and V_max for evolved trees? That would
   make the "z=0 snapshot" story complete.
8. **[Done 2026-12-09]** Concentration models: `grow_tree(..., concentration=
   "zhao09" | "correa15" | "ludlow16")`. Infall orbits now use their own
   random stream, so a given seed gives a different tree than v0.1 (same
   merger history, different orbits).

## Follow-ups I did not get to

- **Peri/apocentre at termination** (`find_pericenter_apocenter`) is now
  the single largest cost after batching (about 30 % of a profiled run):
  `Green.potential` does a `quad` integral per call. A tabulated potential
  per mass state, like the DASH rows, would remove most of it.
- **Remaining per-subhalo Python bookkeeping** (`apply_pending_mass` →
  `Green.update_mass_jsm`, recording) is the rest. Vectorizing the r_max
  table lookup would help.
- **Code comments with dates** (mostly the HDF5 backward-compatibility
  notes in `io/hdf5.py` and a few in `grow.py`) are still there; all
  user-visible docstrings are cleaned. They could say "files written by
  v0.1" instead of a date.
- **SatGen parity scripts** (`validation/scripts/satgen_parity/*`) were
  not re-run: they need the SatGen-format trees in `MassSpec/`, which
  were not in the folders you connected. The restructured loop is
  bit-identical to the old one with the scalar integrator, so the parity
  results carry over, but re-running level 3 with `integrator="batched"`
  would close the loop.
- `tmp_diag/` (300 MB, untracked) can probably be deleted.
- The old cluster-lensing and symphony_mw scripts were deleted (Dec 9);
  `projects/symphony_calibration` replaces symphony_mw.
- The Benson et al. reference for the default `ParkinsonParams`
  (G0=0.943, gamma1=-0.158, gamma2=0.0488, gamma3=0.202): which paper and
  year? The docs list it without a year until this is confirmed.
- `tutorials/notebooks/start_up.ipynb` (also shown in the docs) calls
  `tree.evolve(..., record_trajectory=True)`, which no longer exists; re-run
  it before the next docs push.
