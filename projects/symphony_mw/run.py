"""
projects/symphony_mw/run.py
============================

Grows, evolves, and saves 100 independent Arborist realizations of
each of the 45 Symphony Milky-Way-suite hosts (4500 trees total),
using the exact host masses and cosmology recorded in this directory's
`params.yaml`. See README.md for the full design discussion --
especially "A note on resolution units", which explains why the
`*_resolution_fraction` knobs in params.yaml do NOT reproduce SatGen's
phi_res convention.

Every run parameter lives in params.yaml, not here -- this script only
turns that file into 4500 `grow_tree()` + `Tree.evolve()` + `Tree.save()`
calls, deterministically seeded so any single tree can be regenerated
on its own (see `_seeds_for`).

Usage
-----
Run the full ensemble (all 45 hosts x 100 realizations), serially:

    python projects/symphony_mw/run.py

Run just one host's 100 realizations -- e.g. as one task of a 45-way
SLURM array job (`sbatch --array=0-44`), one array task per host:

    python projects/symphony_mw/run.py --host-index $SLURM_ARRAY_TASK_ID

Re-run, skipping trees whose output file already exists (the default --
safe to re-launch after a crash or a killed job):

    python projects/symphony_mw/run.py --host-index 3

Force-regenerate even where output already exists:

    python projects/symphony_mw/run.py --host-index 3 --overwrite

Parallelize one host's 100 realizations across worker processes (pairs
naturally with --host-index -- see --ncpus's own help text for the
SLURM-array pattern):

    python projects/symphony_mw/run.py --host-index 3 --ncpus 8

Pilot run -- one tree per host (45 total), to check real disk usage/
timing before committing to the full 4500-tree ensemble. Seeds match
what a full run would use for these same (host, realization=0) trees,
so this is a valid subset, not a throwaway:

    python projects/symphony_mw/run.py --realizations-per-host 1 --ncpus 8

Output
------
One HDF5 file per tree, at
`<output_dir>/host<III>_real<JJJ>.h5` (III = 000..044, JJJ = 000..099),
plus one `manifest_host<III>.csv` per host summarizing its 100 trees
(subhalo counts, survived/disrupted, timings) -- written incrementally
as each host finishes, so a running server job can be monitored without
waiting for the whole ensemble.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import time

import yaml

_YAML_SIGN_HINT = (
    " (if this looks like a number in params.yaml but isn't parsing as one: "
    "PyYAML requires an explicit +/- sign after 'e' in scientific notation, "
    "e.g. 1.2e+12 -- WITHOUT the sign, '1.2e12' silently parses as a STRING)"
)


def _require_number(value, field_name):
    """Raise a clear error if `value` isn't int/float -- most commonly
    hit via the PyYAML scientific-notation sign gotcha (see
    _YAML_SIGN_HINT) when someone fills in params.yaml by hand."""
    if not isinstance(value, (int, float)):
        raise ValueError(
            f"params.yaml: {field_name} = {value!r} is not a number "
            f"(got {type(value).__name__}){_YAML_SIGN_HINT}"
        )


# Make `arborist` importable when this script is run directly (not
# installed as an editable package on the machine running it) --
# harmless no-op if it's already on sys.path via `pip install -e .`.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if os.path.join(_REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from dataclasses import dataclass  # noqa: E402
from typing import Optional  # noqa: E402

from arborist import build_cosmology  # noqa: E402
from arborist.config import ResolutionConfig, get_logger  # noqa: E402
from arborist.core.subhalo import Status  # noqa: E402
from arborist.config import PhysicsConfig  # noqa: E402
from arborist.concentration import ConcentrationConfig  # noqa: E402
from arborist.grow import ParkinsonParams, grow_tree  # noqa: E402
from arborist.parallel import TaskError, run_in_parallel  # noqa: E402

log = get_logger(__name__)

_PARAMS_PATH_DEFAULT = os.path.join(os.path.dirname(__file__), "params.yaml")


def load_params(path: str) -> dict:
    """Load and validate params.yaml, raising a clear error for any
    field a user still needs to fill in (anything left as `null`)."""
    with open(path) as f:
        params = yaml.safe_load(f)

    missing = []
    cosmology_params = params.get("cosmology") or {}
    for key in ("h", "Om0", "Ob0", "sigma8", "ns"):
        if cosmology_params.get(key) is None:
            missing.append(f"cosmology.{key}")

    host_masses = params.get("host_masses_msun_h") or []
    if len(host_masses) != 45:
        raise ValueError(
            f"params.yaml: host_masses_msun_h has {len(host_masses)} entries, "
            "expected exactly 45 (one per Symphony-MW host)."
        )
    for i, m in enumerate(host_masses):
        if m is None:
            missing.append(f"host_masses_msun_h[{i}] (host_{i:03d})")

    if missing:
        raise ValueError(
            "params.yaml is missing required values -- fill these in before "
            "running:\n  " + "\n  ".join(missing)
        )

    for key in ("h", "Om0", "Ob0", "sigma8", "ns"):
        _require_number(cosmology_params[key], f"cosmology.{key}")
    for i, m in enumerate(host_masses):
        _require_number(m, f"host_masses_msun_h[{i}]")

    parkinson_params = params.get("parkinson_params") or {}
    for key in ("G0", "gamma1", "gamma2", "gamma3"):
        _require_number(parkinson_params.get(key), f"parkinson_params.{key}")
    physics = params.get("physics") or {}
    for key in ("beta_DF", "A_tidal", "alpha_fixed", "min_tidal_radius_kpc_h"):
        _require_number(physics.get(key), f"physics.{key}")
    if physics.get("alpha_mode") not in ("conc", "fixed"):
        raise ValueError(
            f"params.yaml: physics.alpha_mode = {physics.get('alpha_mode')!r} "
            "-- must be 'conc' or 'fixed'"
        )

    return params


def _seeds_for(params: dict, host_index: int, realization: int):
    """Deterministic (grow_seed, evolve_seed, ad_seed) for one
    (host, realization) pair -- see params.yaml's "Reproducibility"
    comment."""
    n = params["n_realizations_per_host"]
    offset = host_index * n + realization
    grow_seed = params["grow_seed_base"] + offset
    evolve_seed = params["evolve_seed_base"] + offset
    ad_seed = params["ad_seed_base"] + offset
    return grow_seed, evolve_seed, ad_seed


@dataclass
class _RealizationTask:
    """Picklable bundle of everything one (host, realization)'s
    grow+evolve+save needs -- see arborist.parallel's module
    docstring for why this has to be a plain module-level object
    rather than closing over run_one_host's locals."""

    cosmology: object
    host_mass: float
    resolution: ResolutionConfig
    grow_seed: Optional[int]
    evolve_seed: Optional[int]
    ad_seed: Optional[int]
    z0: float
    zmax: float
    parkinson_params: ParkinsonParams
    concentration: ConcentrationConfig
    physics: PhysicsConfig
    path: str
    host_index: int
    realization: int


def _run_one_realization(task: "_RealizationTask") -> dict:
    """Worker: grow, evolve, and save ONE tree; return a small,
    picklable summary dict (not the Tree itself -- no reason to send
    a several-thousand-subhalo object back across a process boundary
    when the manifest/log only need these few numbers)."""
    t0 = time.time()
    tree = grow_tree(
        task.cosmology, task.host_mass, resolution=task.resolution,
        seed=task.grow_seed, z0=task.z0, zmax=task.zmax,
        params=task.parkinson_params,
        concentration=task.concentration,
    )
    grow_time = time.time() - t0

    t0 = time.time()
    tree.evolve(seed=task.evolve_seed, physics=task.physics, ad_seed=task.ad_seed)
    evolve_time = time.time() - t0

    tree.save(task.path)

    n_total = len(tree)
    n_surviving = sum(1 for s in tree.subhalos if s.status is Status.SURVIVING)
    n_disrupted = sum(1 for s in tree.subhalos if s.status is Status.DISRUPTED)
    # Almost always 0 here -- most MW subhalos accrete below
    # arborist.tidal.artificial_disruption.LOG_M_CALIBRATION_FLOOR, so
    # evolve()'s now-automatic artificial-disruption pass mostly has
    # nothing to flag for this project. Still recorded, for the rare
    # high-mass (e.g. LMC-analog) subhalo that does clear the floor.
    n_artificially_disrupted = sum(1 for s in tree.subhalos if s.artificially_disrupted)

    return {
        "host_index": task.host_index, "realization": task.realization,
        "grow_seed": task.grow_seed, "evolve_seed": task.evolve_seed,
        "ad_seed": task.ad_seed, "host_mass": task.host_mass, "n_total": n_total,
        "n_surviving": n_surviving, "n_disrupted": n_disrupted,
        "n_artificially_disrupted": n_artificially_disrupted,
        "grow_time": grow_time, "evolve_time": evolve_time, "path": task.path,
    }


def run_one_host(
    params: dict, host_index: int, overwrite: bool, ncpus: int = 1,
    realizations_per_host: Optional[int] = None,
) -> None:
    """`realizations_per_host`, if given, caps how many of this
    host's realizations actually run (0..min(that, n_realizations_
    per_host)-1) -- e.g. 1 for a quick 45-hosts-x-1-tree pilot to
    check real disk usage/timing before committing to the full
    ensemble. Seeds are still computed against params.yaml's FULL
    n_realizations_per_host (see _seeds_for), NOT this cap -- so a
    pilot tree is bit-for-bit identical to the same (host_index,
    realization) tree a later full run would produce, and re-
    running the full ensemble afterward just skips these as
    already-done files (default --overwrite=False)."""
    host_mass = params["host_masses_msun_h"][host_index]
    n_realizations = params["n_realizations_per_host"]
    n_to_run = (
        n_realizations if realizations_per_host is None
        else min(realizations_per_host, n_realizations)
    )
    output_dir = os.path.join(_REPO_ROOT, params["output_dir"])
    os.makedirs(output_dir, exist_ok=True)

    cosmology = build_cosmology(**params["cosmology"])
    resolution = ResolutionConfig(
        leaf_mass_resolution=params["leaf_mass_resolution_fraction"] * host_mass,
        disruption_mass_resolution=params["disruption_mass_resolution_fraction"] * host_mass,
        spatial_resolution_kpc_h=params["spatial_resolution_kpc_h"],
    )
    parkinson_params = ParkinsonParams(**params["parkinson_params"])
    concentration = ConcentrationConfig(**(params.get("concentration") or {}))
    physics = PhysicsConfig(**params["physics"])

    log.info(
        "host_%03d: target_mass=%.4e Msun/h, %s",
        host_index, host_mass, resolution.describe(),
    )

    manifest_path = os.path.join(output_dir, f"manifest_host{host_index:03d}.csv")
    manifest_is_new = not os.path.exists(manifest_path)
    manifest_file = open(manifest_path, "a", newline="")
    manifest_writer = csv.writer(manifest_file)
    if manifest_is_new:
        manifest_writer.writerow([
            "host_index", "realization", "grow_seed", "evolve_seed", "ad_seed",
            "host_mass_msun_h", "n_subhalos", "n_surviving", "n_disrupted",
            "n_artificially_disrupted", "grow_time_s", "evolve_time_s", "path",
        ])

    tasks = []
    for realization in range(n_to_run):
        path = os.path.join(output_dir, f"host{host_index:03d}_real{realization:03d}.h5")
        if os.path.exists(path) and not overwrite:
            log.info("host_%03d real_%03d: already exists, skipping (%s)", host_index, realization, path)
            continue
        grow_seed, evolve_seed, ad_seed = _seeds_for(params, host_index, realization)
        tasks.append(_RealizationTask(
            cosmology=cosmology, host_mass=host_mass, resolution=resolution,
            grow_seed=grow_seed, evolve_seed=evolve_seed, ad_seed=ad_seed,
            z0=params["z0"], zmax=params["zmax"],
            parkinson_params=parkinson_params,
            concentration=concentration, physics=physics,
            path=path, host_index=host_index, realization=realization,
        ))

    # catch_exceptions=True: one bad realization (out of up to 4500
    # across the whole ensemble) is logged and skipped, not allowed to
    # take the rest of this host -- or, with ncpus>1, every other
    # realization already running in a sibling worker -- down with it.
    results = run_in_parallel(_run_one_realization, tasks, ncpus=ncpus, catch_exceptions=True)

    for task, result in zip(tasks, results):
        if isinstance(result, TaskError):
            log.error(
                "host_%03d real_%03d: FAILED, skipping (see traceback above) -- %s",
                task.host_index, task.realization, result.exc,
            )
            continue

        manifest_writer.writerow([
            result["host_index"], result["realization"], result["grow_seed"],
            result["evolve_seed"], result["ad_seed"], result["host_mass"], result["n_total"],
            result["n_surviving"], result["n_disrupted"], result["n_artificially_disrupted"],
            f"{result['grow_time']:.3f}", f"{result['evolve_time']:.3f}", result["path"],
        ])
        manifest_file.flush()

        log.info(
            "host_%03d real_%03d: %d subhalos (%d surviving, %d disrupted, %d "
            "artificially-disrupted) -- grow %.2fs, evolve %.2fs -- saved to %s",
            result["host_index"], result["realization"], result["n_total"],
            result["n_surviving"], result["n_disrupted"], result["n_artificially_disrupted"],
            result["grow_time"], result["evolve_time"], result["path"],
        )

    manifest_file.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--params", default=_PARAMS_PATH_DEFAULT,
        help="path to params.yaml (default: params.yaml next to this script)",
    )
    parser.add_argument(
        "--host-index", type=int, default=None,
        help="process only this host (0-44), e.g. for one task of a SLURM "
             "array job; default: loop over all 45 hosts serially",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="regenerate trees even if their output file already exists "
             "(default: skip existing files, so a crashed/killed run can "
             "just be re-launched)",
    )
    parser.add_argument(
        "--ncpus", type=int, default=1,
        help="worker processes for the realization loop WITHIN each host "
             "(default: 1, sequential). Pairs naturally with --host-index: "
             "e.g. a 45-way SLURM array (one host per array task) with "
             "--ncpus=$SLURM_CPUS_PER_TASK parallelizes each host's 100 "
             "realizations across that task's own allocated cores. See "
             "arborist.parallel for what this requires of params.yaml's "
             "cosmology/physics inputs (all confirmed picklable already).",
    )
    parser.add_argument(
        "--realizations-per-host", type=int, default=None,
        help="only run this many realizations per host (default: all of "
             "params.yaml's n_realizations_per_host). Seeds are still keyed "
             "to the FULL n_realizations_per_host, so e.g. "
             "--realizations-per-host 1 gives you the exact same 45 trees "
             "(one per host) a full run would produce at realization 0 -- "
             "useful for a quick pilot (real per-tree disk usage/timing) "
             "before committing to the full ensemble.",
    )
    args = parser.parse_args()
    if args.ncpus < 1:
        parser.error(f"--ncpus must be >= 1, got {args.ncpus}")
    if args.realizations_per_host is not None and args.realizations_per_host < 1:
        parser.error(f"--realizations-per-host must be >= 1, got {args.realizations_per_host}")

    params = load_params(args.params)

    # Save a copy of the exact params.yaml this run used, right next to
    # its outputs -- per-tree HDF5 attrs and manifest_host*.csv already
    # record seeds/cosmology/physics for each INDIVIDUAL tree (see
    # arborist.io.hdf5), but neither captures "this is the config the
    # WHOLE run was launched with" as one standalone artifact. Added
    # 2026-09-18 for run-level provenance. Only copied once (first task
    # to get here wins) so a 45-way SLURM array doesn't repeatedly
    # overwrite it -- harmless either way since every task launches from
    # the same params.yaml, but pointless churn otherwise.
    output_dir = os.path.join(_REPO_ROOT, params["output_dir"])
    os.makedirs(output_dir, exist_ok=True)
    saved_params_path = os.path.join(output_dir, "params.yaml")
    if not os.path.exists(saved_params_path):
        shutil.copy(args.params, saved_params_path)

    n_realizations_used = (
        params["n_realizations_per_host"] if args.realizations_per_host is None
        else min(args.realizations_per_host, params["n_realizations_per_host"])
    )
    if args.host_index is not None:
        if not (0 <= args.host_index < 45):
            parser.error(f"--host-index must be in [0, 44], got {args.host_index}")
        run_one_host(
            params, args.host_index, overwrite=args.overwrite, ncpus=args.ncpus,
            realizations_per_host=args.realizations_per_host,
        )
    else:
        t0 = time.time()
        for host_index in range(45):
            run_one_host(
                params, host_index, overwrite=args.overwrite, ncpus=args.ncpus,
                realizations_per_host=args.realizations_per_host,
            )
        log.info("done -- all 45 hosts x %d realizations in %.1f min",
                  n_realizations_used, (time.time() - t0) / 60.0)


if __name__ == "__main__":
    main()
