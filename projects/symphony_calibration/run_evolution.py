"""
Evolve the trees of one parameter set again with other evolution physics.

    python run_evolution.py --dry-run     # the runs, disk space and time; runs nothing
    python run_evolution.py               # every tree that is not there yet

First choose the merger-tree calibration: `evolution_runs: trees_from` in
params.yaml. The runs are listed there too, one parameter at a time (`vary`)
or in combination (`grid`).

Nothing is grown. Each saved tree is loaded and evolved from accretion with the
new settings and with its own seeds, so for a given tree the evolution physics is the
only difference between runs. Every evolved tree is saved in full, with its
canopy, like those of run_trees.py; measure_trees.py measures them and
plot_evolution.py plots them. The same command continues a stopped run.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import signal
import time

from common import evolution_runs, load_params, save_tree, tree_path
from run_trees import GB_PER_TREE, _give_up

SECONDS_PER_TREE = 42               # to load, evolve and save one tree, on one core of `min`


def evolve_again(task) -> int:
    """Evolve one saved tree with every run it is missing. `task` is (rings
    file, {output file: evolution settings}, precision, timeout in s)."""
    from arborist import PhysicsConfig, Tree

    logging.disable(logging.INFO)
    source, runs, precision, timeout = task
    signal.signal(signal.SIGALRM, _give_up)
    tree = Tree.load(str(source))
    seeds = dict(seed=tree.evolve_seed, ad_seed=tree.ad_seed)
    for path, settings in runs.items():
        signal.alarm(int(timeout))
        try:
            tree.evolve(PhysicsConfig(**settings), **seeds)          # always starts from accretion
            save_tree(tree, path, precision)
        finally:
            signal.alarm(0)
    return len(runs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default=None, help="settings file (default: params.yaml)")
    ap.add_argument("--dry-run", action="store_true", help="print what would run and stop")
    args = ap.parse_args()

    params = load_params(args.params)
    spec, runs = params["evolution_runs"], evolution_runs(params)
    if not runs:
        raise SystemExit("choose the trees first: `evolution_runs: trees_from` in params.yaml")
    tasks, missing = [], 0
    for j in range(spec["n_trees"]):
        for host in range(params["n_hosts"]):
            source = tree_path(params, spec["trees_from"], host, j)
            if not source.exists():
                missing += 1
                continue
            todo = {tree_path(params, name, host, j): settings for name, settings in runs.items()}
            todo = {path: settings for path, settings in todo.items() if not path.exists()}
            if todo:
                tasks.append((source, todo, spec["precision"], 60 * params["timeout_minutes"]))
    n = sum(len(task[1]) for task in tasks)
    need, free = n * GB_PER_TREE[spec["precision"]], shutil.disk_usage(params["output_dir"]).free / 1e9
    print("\n".join(runs))
    print(f"{len(runs)} runs of the {spec['trees_from']} trees: {n} trees to evolve and save, "
          f"{missing} trees not grown\nabout {need:.0f} GB to write to {params['output_dir']}, {free:.0f} GB free; "
          f"about {n * SECONDS_PER_TREE / 3600 / params['ncpus']:.1f} h on {params['ncpus']} cores", flush=True)
    if args.dry_run or not tasks:
        return
    if need > free:
        raise SystemExit("not enough disk space")

    from arborist.forest import TaskError, run_in_parallel

    t0, failed = time.time(), []

    def report(i, n_tasks, result):
        if isinstance(result, TaskError):
            failed.append(i)
            print(f"FAILED {tasks[i][0].name}: {result.exc!r}", flush=True)
        if (i + 1) % 45 == 0 or i + 1 == n_tasks:
            hours = (time.time() - t0) / 3600
            print(f"[{time.strftime('%m-%d %H:%M')}] {i + 1}/{n_tasks} trees in all runs, {len(failed)} failed, "
                  f"{hours:.1f} h, about {hours * (n_tasks - i - 1) / (i + 1):.1f} h left", flush=True)

    run_in_parallel(evolve_again, tasks, ncpus=params["ncpus"], on_result=report, catch_exceptions=True)


if __name__ == "__main__":
    main()
