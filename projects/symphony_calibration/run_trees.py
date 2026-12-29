"""
Grow, evolve and save the merger trees: `n_trees` for each Symphony host
and each parameter set in params.yaml.

    python run_trees.py --dry-run     # what would run and the disk space; runs nothing
    python run_trees.py               # every tree that is not there yet

One tree per core. Every tree is saved in full, with its z=0 canopy (see
common.py). A tree gets its final name only once it is complete, so the
same command continues a run that was stopped, and retries failed trees.

The first trees run are tree 0 of every host in every set, then tree 1,
and so on. A problem with any host or set shows up early, and a run that is
stopped has the same number of trees everywhere.
"""

from __future__ import annotations

import argparse
import functools
import gc
import logging
import os
import shutil
import signal
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common import canopy_path, load_params, read_hosts, tree_path

GB_PER_TREE = {"single": 0.0067, "double": 0.014}      # rings file and canopy, at 100 particles


@dataclass
class Job:
    params: dict        # params.yaml
    name: str           # parameter set
    host: int
    j: int              # tree number
    mass: float
    cosmology: dict

    @property
    def path(self) -> Path:
        return tree_path(self.params, self.name, self.host, self.j)


@functools.lru_cache(maxsize=1)
def cosmology_of(items: tuple):
    from arborist import build_cosmology

    return build_cosmology(**dict(items))


def _give_up(signum, frame):
    raise TimeoutError("this tree took too long")


def run_tree(job: Job) -> tuple:
    """Grow, evolve and save one tree. Returns (number of subhalos, distance
    of the farthest surviving one in host R_vir)."""
    from arborist import ConcentrationConfig, ParkinsonParams, PhysicsConfig, ResolutionConfig, grow_tree

    logging.disable(logging.INFO)
    p, seeds, offset = job.params, job.params["seeds"], 1000 * job.host + job.j
    signal.signal(signal.SIGALRM, _give_up)
    signal.alarm(int(60 * p["timeout_minutes"]))
    try:
        tree = grow_tree(
            cosmology_of(tuple(job.cosmology.items())), job.mass,
            resolution=ResolutionConfig(leaf_mass_resolution=p["mass_limit"],
                                        disruption_mass_resolution=p["mass_limit"]),
            seed=seeds["grow"] + offset, params=ParkinsonParams(**p["sets"][job.name]),
            concentration=ConcentrationConfig(model=p["concentration"]))
        tree.evolve(PhysicsConfig(**p["evolution"]), seed=seeds["evolve"] + offset,
                    ad_seed=seeds["artificial_disruption"] + offset)
        canopy = tree.canopy()
        for item, path in ((canopy, canopy_path(job.path)), (tree, job.path)):   # the tree last
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            item.save(str(part), precision=p["precision"])
            os.replace(part, path)
    finally:
        signal.alarm(0)
    result = len(tree), float(np.nanmax(canopy["r"], initial=0.0) / canopy.host_rvir)
    del tree, canopy
    gc.collect()
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default=None, help="settings file (default: params.yaml)")
    ap.add_argument("--dry-run", action="store_true", help="print what would run and stop")
    args = ap.parse_args()

    params = load_params(args.params)
    masses, cosmology, _ = read_hosts(params)
    jobs = [Job(params, name, host, j, float(masses[host]), cosmology)
            for j in range(params["n_trees"]) for host in range(params["n_hosts"]) for name in params["sets"]]
    total, jobs = len(jobs), [job for job in jobs if not job.path.exists()]
    need, free = len(jobs) * GB_PER_TREE[params["precision"]], shutil.disk_usage(params["output_dir"]).free / 1e9
    print(f"{len(params['sets'])} sets x {params['n_hosts']} hosts x {params['n_trees']} trees = {total} trees, "
          f"{total - len(jobs)} already done\n"
          f"about {need:.0f} GB to write to {params['output_dir']}, {free:.0f} GB free", flush=True)
    if args.dry_run or not jobs:
        return
    if need > free:
        raise SystemExit("not enough disk space")

    from arborist.forest import TaskError, run_in_parallel

    t0, failed = time.time(), []

    def report(i, n, result):
        job = jobs[i]
        if isinstance(result, TaskError):
            failed.append(job.path.name)
            print(f"FAILED {job.name} host {job.host} tree {job.j}: {result.exc!r}", flush=True)
        elif result[1] > 50:
            print(f"CHECK {job.name} host {job.host} tree {job.j}: a subhalo is at {result[1]:.1e} R_vir", flush=True)
        if (i + 1) % 45 == 0 or i + 1 == n:
            hours = (time.time() - t0) / 3600
            print(f"[{time.strftime('%m-%d %H:%M')}] {i + 1}/{n} trees, {len(failed)} failed, "
                  f"{hours:.1f} h, about {hours * (n - i - 1) / (i + 1):.1f} h left", flush=True)

    run_in_parallel(run_tree, jobs, ncpus=params["ncpus"], on_result=report, catch_exceptions=True)


if __name__ == "__main__":
    main()
