"""
projects/cluster_lensing/run.py
==================================

Grows and evolves 3 cluster-mass (1e15 Msun/h) systems, each at its own
target redshift (z=0.2, 0.4, 0.6), ONE tree each -- 3 trees total. Every
run parameter lives in `params.yaml`.

Artificial disruption (`arborist.tidal.artificial_disruption.
apply_artificial_disruption`, Green, van den Bosch & Jiang 2021) now
runs AUTOMATICALLY as the last step of every `Tree.evolve()` call
(2026-09-18) -- no separate call needed here anymore. It flags every
subhalo whose bound-mass trajectory crossed below its own stochastic
artificial-disruption mass, setting `Subhalo.artificially_disrupted`
(and `.artificial_disruption_mass` / `.artificial_disruption_redshift`)
WITHOUT touching `status`, and simply skips subhalos below the model's
calibration floor rather than applying it as an extrapolation (see
that module's docstring) -- so a single saved tree carries both
Arborist's own disruption bookkeeping and the artificial-disruption
prediction side by side, with nothing project-specific to opt into or
out of (see README.md, "Artificial disruption").

Usage
-----
Run all 3 clusters:

    python projects/cluster_lensing/run.py

Run just one:

    python projects/cluster_lensing/run.py --cluster-index 0

Re-running is safe by default -- existing output files are skipped:

    python projects/cluster_lensing/run.py --overwrite   # to force regeneration

Grow all 3 in parallel instead of one after another:

    python projects/cluster_lensing/run.py --ncpus 3

Output
------
One HDF5 file per cluster, named by its target redshift at
`<output_dir>/cluster_z<Z>.h5` (Z = 0.20/0.40/0.60, formatted to 2
decimal places -- see `cluster_target_redshifts` in params.yaml),
plus `manifest.csv` summarizing all 3 trees (subhalo counts,
survived/disrupted, artificially-disrupted count, timings).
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
    "e.g. 1.0e+15 -- WITHOUT the sign, '1.0e15' silently parses as a STRING)"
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
    field a user still needs to confirm/fill in."""
    with open(path) as f:
        params = yaml.safe_load(f)

    missing = []
    cosmology_params = params.get("cosmology") or {}
    for key in ("h", "Om0", "Ob0", "sigma8", "ns"):
        if cosmology_params.get(key) is None:
            missing.append(f"cosmology.{key}")

    cluster_masses = params.get("cluster_masses_msun_h") or []
    cluster_redshifts = params.get("cluster_target_redshifts") or []
    if len(cluster_masses) != 3:
        raise ValueError(
            f"params.yaml: cluster_masses_msun_h has {len(cluster_masses)} entries, "
            "expected exactly 3."
        )
    if len(cluster_redshifts) != len(cluster_masses):
        raise ValueError(
            f"params.yaml: cluster_target_redshifts has {len(cluster_redshifts)} entries, "
            f"expected {len(cluster_masses)} (one per cluster_masses_msun_h entry)."
        )
    for i, m in enumerate(cluster_masses):
        if m is None:
            missing.append(f"cluster_masses_msun_h[{i}] (cluster_{i:03d})")
    for i, z in enumerate(cluster_redshifts):
        if z is None:
            missing.append(f"cluster_target_redshifts[{i}] (cluster_{i:03d})")

    if missing:
        raise ValueError(
            "params.yaml is missing required values -- fill these in before "
            "running:\n  " + "\n  ".join(missing)
        )

    for key in ("h", "Om0", "Ob0", "sigma8", "ns"):
        _require_number(cosmology_params[key], f"cosmology.{key}")
    for i, m in enumerate(cluster_masses):
        _require_number(m, f"cluster_masses_msun_h[{i}]")
    for i, z in enumerate(cluster_redshifts):
        _require_number(z, f"cluster_target_redshifts[{i}]")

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


def _seeds_for(params: dict, cluster_index: int):
    """Deterministic (grow_seed, evolve_seed, artificial_disruption_seed)
    for one cluster. See params.yaml's "Reproducibility" comment."""
    grow_seed = params["grow_seed_base"] + cluster_index
    evolve_seed = params["evolve_seed_base"] + cluster_index
    ad_seed = params["artificial_disruption_seed_base"] + cluster_index
    return grow_seed, evolve_seed, ad_seed


@dataclass
class _ClusterTask:
    """Picklable bundle of everything one cluster's grow+evolve+
    artificial-disruption+save needs -- see arborist.parallel's
    module docstring for why this has to be a plain module-level
    object rather than a closure."""

    cosmology: object
    cluster_mass: float
    target_z: float
    resolution: ResolutionConfig
    grow_seed: Optional[int]
    evolve_seed: Optional[int]
    ad_seed: Optional[int]
    zmax: float
    parkinson_params: ParkinsonParams
    concentration: ConcentrationConfig
    physics: PhysicsConfig
    path: str
    cluster_index: int


def _prepare_cluster_task(params: dict, cluster_index: int, overwrite: bool) -> "Optional[_ClusterTask]":
    """Build cluster_index's task, or return None (after logging why)
    if its output already exists and overwrite wasn't requested."""
    cluster_mass = params["cluster_masses_msun_h"][cluster_index]
    target_z = params["cluster_target_redshifts"][cluster_index]
    output_dir = os.path.join(_REPO_ROOT, params["output_dir"])
    os.makedirs(output_dir, exist_ok=True)

    # Named by target redshift, not cluster_index -- these are
    # heading to a cluster (SLURM) run, and the redshift is the
    # scientifically meaningful label for each of the 3 systems
    # (2026-09-18; cluster_index is still used for --cluster-index
    # selection and log/manifest bookkeeping, just not the filename).
    path = os.path.join(output_dir, f"cluster_z{target_z:.2f}.h5")
    if os.path.exists(path) and not overwrite:
        log.info(
            "cluster_%03d (z0=%.2f): already exists, skipping (%s)",
            cluster_index, target_z, path,
        )
        return None

    cosmology = build_cosmology(**params["cosmology"])
    resolution = ResolutionConfig(
        leaf_mass_resolution=params["leaf_mass_resolution_fraction"] * cluster_mass,
        disruption_mass_resolution=params["disruption_mass_resolution_fraction"] * cluster_mass,
        spatial_resolution_kpc_h=params["spatial_resolution_kpc_h"],
    )
    parkinson_params = ParkinsonParams(**params["parkinson_params"])
    concentration = ConcentrationConfig(**(params.get("concentration") or {}))
    physics = PhysicsConfig(**params["physics"])
    grow_seed, evolve_seed, ad_seed = _seeds_for(params, cluster_index)

    log.info(
        "cluster_%03d: target_mass=%.4e Msun/h at z0=%.2f, %s, "
        "grow_seed=%d, evolve_seed=%d, ad_seed=%d",
        cluster_index, cluster_mass, target_z, resolution.describe(),
        grow_seed, evolve_seed, ad_seed,
    )

    return _ClusterTask(
        cosmology=cosmology, cluster_mass=cluster_mass, target_z=target_z,
        resolution=resolution, grow_seed=grow_seed, evolve_seed=evolve_seed,
        ad_seed=ad_seed, zmax=params["zmax"], parkinson_params=parkinson_params,
        concentration=concentration,
        physics=physics, path=path, cluster_index=cluster_index,
    )


def _run_one_cluster_job(task: "_ClusterTask") -> dict:
    """Worker: grow, evolve, artificially-disrupt-flag, and save ONE
    cluster tree; return a small, picklable summary dict."""
    t0 = time.time()
    tree = grow_tree(
        task.cosmology, task.cluster_mass, resolution=task.resolution,
        seed=task.grow_seed, z0=task.target_z, zmax=task.zmax,
        params=task.parkinson_params,
        concentration=task.concentration,
    )
    grow_time = time.time() - t0

    t0 = time.time()
    tree.evolve(seed=task.evolve_seed, physics=task.physics, ad_seed=task.ad_seed)
    evolve_time = time.time() - t0

    n_artificially_disrupted = sum(1 for s in tree.subhalos if s.artificially_disrupted)

    tree.save(task.path)

    n_total = len(tree)
    n_surviving = sum(1 for s in tree.subhalos if s.status is Status.SURVIVING)
    n_disrupted = sum(1 for s in tree.subhalos if s.status is Status.DISRUPTED)

    return {
        "cluster_index": task.cluster_index, "target_z": task.target_z,
        "grow_seed": task.grow_seed, "evolve_seed": task.evolve_seed,
        "ad_seed": task.ad_seed, "cluster_mass": task.cluster_mass,
        "n_total": n_total, "n_surviving": n_surviving, "n_disrupted": n_disrupted,
        "n_artificially_disrupted": n_artificially_disrupted,
        "grow_time": grow_time, "evolve_time": evolve_time,
        "path": task.path,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--params", default=_PARAMS_PATH_DEFAULT,
        help="path to params.yaml (default: params.yaml next to this script)",
    )
    parser.add_argument(
        "--cluster-index", type=int, default=None,
        help="process only this cluster (0-2); default: run all 3",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="regenerate trees even if their output file already exists",
    )
    parser.add_argument(
        "--ncpus", type=int, default=1,
        help="worker processes across the (up to 3) clusters this invocation "
             "runs (default: 1, sequential). Only matters when more than one "
             "cluster is actually being (re)grown this run -- e.g. with no "
             "--cluster-index and no cached outputs, --ncpus=3 grows all "
             "three at once.",
    )
    args = parser.parse_args()
    if args.ncpus < 1:
        parser.error(f"--ncpus must be >= 1, got {args.ncpus}")

    params = load_params(args.params)
    output_dir = os.path.join(_REPO_ROOT, params["output_dir"])
    os.makedirs(output_dir, exist_ok=True)

    # Save a copy of the exact params.yaml this run used -- see the
    # identical note in projects/symphony_mw/run.py's main() (added
    # 2026-09-18 for run-level provenance).
    saved_params_path = os.path.join(output_dir, "params.yaml")
    if not os.path.exists(saved_params_path):
        shutil.copy(args.params, saved_params_path)

    if args.cluster_index is not None:
        if not (0 <= args.cluster_index < 3):
            parser.error(f"--cluster-index must be in [0, 2], got {args.cluster_index}")
        cluster_indices = [args.cluster_index]
    else:
        cluster_indices = list(range(3))

    t0 = time.time()
    tasks = [
        task for task in (
            _prepare_cluster_task(params, i, args.overwrite) for i in cluster_indices
        )
        if task is not None
    ]

    # catch_exceptions=True so one cluster failing doesn't take the
    # others (already running, if ncpus>1) down with it -- same
    # reasoning as projects/symphony_mw/run.py.
    results = run_in_parallel(_run_one_cluster_job, tasks, ncpus=args.ncpus, catch_exceptions=True)

    manifest_path = os.path.join(output_dir, "manifest.csv")
    manifest_is_new = not os.path.exists(manifest_path)
    with open(manifest_path, "a", newline="") as manifest_file:
        manifest_writer = csv.writer(manifest_file)
        if manifest_is_new:
            manifest_writer.writerow([
                "cluster_index", "target_redshift", "grow_seed", "evolve_seed",
                "artificial_disruption_seed", "cluster_mass_msun_h",
                "n_subhalos", "n_surviving", "n_disrupted", "n_artificially_disrupted",
                "grow_time_s", "evolve_time_s", "path",
            ])

        for task, result in zip(tasks, results):
            if isinstance(result, TaskError):
                log.error(
                    "cluster_%03d: FAILED, skipping (see traceback above) -- %s",
                    task.cluster_index, result.exc,
                )
                continue

            manifest_writer.writerow([
                result["cluster_index"], result["target_z"], result["grow_seed"],
                result["evolve_seed"], result["ad_seed"], result["cluster_mass"],
                result["n_total"], result["n_surviving"], result["n_disrupted"],
                result["n_artificially_disrupted"], f"{result['grow_time']:.3f}",
                f"{result['evolve_time']:.3f}", result["path"],
            ])
            manifest_file.flush()

            log.info(
                "cluster_%03d: %d subhalos (%d surviving, %d disrupted, %d ALSO "
                "artificially-disrupted) -- grow %.2fs, evolve %.2fs (artificial "
                "disruption now runs automatically inside evolve()) -- saved to %s",
                result["cluster_index"], result["n_total"], result["n_surviving"],
                result["n_disrupted"], result["n_artificially_disrupted"],
                result["grow_time"], result["evolve_time"], result["path"],
            )

    if len(cluster_indices) > 1:
        log.info("done -- %d cluster(s) in %.1f min", len(cluster_indices), (time.time() - t0) / 60.0)


if __name__ == "__main__":
    main()
