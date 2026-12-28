"""
Stages 1 and 2 of the Symphony-MW calibration: one (grid point, host)
task per call.

    python run_grid.py --stage 1 --task 17 --ncpus 8   # SLURM: --task $SLURM_ARRAY_TASK_ID
    python run_grid.py --stage 2 --count                # number of tasks (points x hosts)
    python run_grid.py --stage 1 --list                 # print the grid points

A task grows `n_realizations` trees of one host with the point's
settings (stage 1), and also evolves them (stage 2), using a `Forest`
across `ncpus` cores. It writes one summary file per task,
`stage<k>/point_<p>/host_<h>.npz`, and skips tasks already done, so a
resubmitted array only runs what is missing.

Every grid point uses the same seeds (common random numbers): host i,
tree j is grown with seed `grow_base + 1000 i + j` at every point, so the
differences between points are due to the parameters, not to noise.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from common import (grid_points, linspace, load_params, mpeak_cut, run_setup, stage_dir,
                    summarize_tree, task_of, write_summaries)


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
    disruption = point.get("disruption_particles", params["stage2"]["grid"]["disruption_particles"][0]) * m_p
    resolution = ResolutionConfig(
        leaf_mass_resolution=params["resolution"]["leaf_factor"] * mpeak_cut(params, m_p),
        disruption_mass_resolution=disruption,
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
    if stage == 2:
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
          f"{time.time() - t0:.0f} s -> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, choices=(1, 2), required=True)
    ap.add_argument("--task", type=int, help="array index = point * n_hosts + host")
    ap.add_argument("--ncpus", type=int, default=1)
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
    else:
        run_task(params, args.stage, args.task, args.ncpus)


if __name__ == "__main__":
    main()
