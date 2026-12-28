"""
Stages 1 and 2 of the Symphony-MW calibration: one (grid point, host)
task per call.

    python run_grid.py --stage 1 --all                  # every task, one after another (no SLURM)
    python run_grid.py --stage 1 --task 17              # one task; SLURM: --task $SLURM_ARRAY_TASK_ID
    python run_grid.py --stage 2 --count                # number of tasks (points x hosts)
    python run_grid.py --stage 1 --list                 # print the grid points

A task grows and evolves `n_realizations` trees of one host with the
point's settings, as one `Forest` with one tree per core (`ncpus`, by
default from params.yaml). Stage 1 varies the merger-tree parameters,
stage 2 the evolution parameters. It writes one summary file per task,
`stage<k>/point_<p>/host_<h>.npz`, and skips tasks already done, so
rerunning only runs what is missing.

`--all` goes host by host, running every grid point for one host before
the next host. A run stopped early therefore covers the same hosts at
every point, and compare.py can already rank the points.

Every grid point uses the same seeds (common random numbers): host i,
tree j is grown with seed `grow_base + 1000 i + j` at every point, so the
differences between points are due to the parameters, not to noise.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
import traceback

import numpy as np

from common import (grid_points, linspace, load_params, run_setup, stage_dir, summarize_tree,
                    task_of, write_summaries)


def run_task(params: dict, stage: int, task: int, ncpus: int) -> None:
    from arborist import (ConcentrationConfig, Forest, ParkinsonParams, PhysicsConfig,
                          ResolutionConfig, build_cosmology)

    points = grid_points(params, stage)
    n_hosts = params["n_hosts"]
    point_index, host = task_of(task, n_hosts)
    if point_index >= len(points):
        sys.exit(f"task {task} is beyond the grid ({len(points)} points x {n_hosts} hosts)")
    point = points[point_index]
    out = stage_dir(params, stage, point_index) / f"host_{host:02d}.npz"
    if out.exists():
        print(f"{out} exists; nothing to do")
        return

    setup = run_setup(params)
    m_host = float(setup["host_masses"][host])
    m_p = setup["particle_mass"]
    m_min = params["resolution"]["min_particles"] * m_p     # one limit for leaves and disruption
    resolution = ResolutionConfig(
        leaf_mass_resolution=m_min,
        disruption_mass_resolution=m_min,
        spatial_resolution_kpc_h=params["resolution"]["spatial_resolution_kpc_h"],
    )
    cosmology = build_cosmology(**setup["cosmology"])
    seeds = params["seeds"]
    n = params["n_realizations"]
    t0 = time.time()

    forest = Forest.grow(
        cosmology, target_mass=m_host, n_trees=n, resolution=resolution,
        base_seed=seeds["grow_base"] + 1000 * host, ncpus=ncpus,
        params=ParkinsonParams(G0=point["G0"], gamma1=point["gamma1"],
                               gamma2=point["gamma2"], gamma3=point["gamma3"]),
        concentration=ConcentrationConfig(model=point["concentration"]),
    )
    physics = PhysicsConfig(A_tidal=point["A_tidal"], beta_DF=point["beta_DF"],
                            alpha_mode=point["alpha_mode"], merger_crit=point["merger_crit"])
    forest.evolve(physics, base_seed=seeds["evolve_base"] + 1000 * host,
                  base_ad_seed=seeds["ad_base"] + 1000 * host, ncpus=ncpus)

    z_grid = linspace(params["analysis"]["z_grid"])
    summaries = [summarize_tree(tree, z_grid) for tree in forest]
    meta = dict(stage=stage, point_index=point_index, point=point, host=host, host_mass=m_host,
                particle_mass=m_p, leaf_mass=resolution.leaf_mass_resolution,
                disruption_mass=resolution.disruption_mass_resolution, n_trees=n,
                setup_source=setup["source"], z_grid=z_grid.tolist(),
                seconds=round(time.time() - t0, 1))
    write_summaries(out, summaries, meta)
    (out.parent / "point.json").write_text(json.dumps(point, indent=1))
    print(f"stage {stage} point {point_index} host {host}: {n} trees, "
          f"{np.mean([len(s['subhalos']['order']) for s in summaries]):.0f} subhalos/tree, "
          f"{time.time() - t0:.0f} s -> {out}", flush=True)


def run_all(params: dict, stage: int, ncpus: int) -> None:
    """Every task of a stage, host by host. A task that fails, or takes
    longer than `task_timeout_minutes`, is reported and skipped, so one bad
    tree cannot end or stall an overnight run."""
    limit = int(60 * params["task_timeout_minutes"])

    def give_up(signum, frame):
        raise TimeoutError(f"no result after {limit} s")

    signal.signal(signal.SIGALRM, give_up)
    n_points, n_hosts = len(grid_points(params, stage)), params["n_hosts"]
    tasks = [p * n_hosts + h for h in range(n_hosts) for p in range(n_points)]
    failed = []
    for i, task in enumerate(tasks):
        print(f"[{time.strftime('%m-%d %H:%M:%S')}] {i + 1}/{len(tasks)}: ", end="", flush=True)
        try:
            signal.alarm(limit)
            run_task(params, stage, task, ncpus)
        except Exception:
            failed.append(task)
            print(f"task {task} FAILED", flush=True)
            traceback.print_exc()
        finally:
            signal.alarm(0)
    print(f"done: {len(tasks) - len(failed)} tasks finished, {len(failed)} failed {failed or ''}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, choices=(1, 2), required=True)
    ap.add_argument("--task", type=int, help="array index = point * n_hosts + host")
    ap.add_argument("--all", action="store_true", help="run every task, one after another")
    ap.add_argument("--ncpus", type=int, default=None, help="cores, one tree each (default: params.yaml)")
    ap.add_argument("--params", default=None)
    ap.add_argument("--count", action="store_true", help="print the number of tasks and exit")
    ap.add_argument("--list", action="store_true", help="print the grid points and exit")
    args = ap.parse_args(argv)

    params = load_params(args.params)
    points = grid_points(params, args.stage)
    if args.count:
        print(len(points) * params["n_hosts"])
    elif args.list:
        for i, p in enumerate(points):
            print(i, p)
    elif args.all:
        run_all(params, args.stage, args.ncpus or params["ncpus"])
    elif args.task is not None:
        run_task(params, args.stage, args.task, args.ncpus or params["ncpus"])
    else:
        ap.error("give --task N or --all")


if __name__ == "__main__":
    main()
