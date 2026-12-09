# Many trees

## How Arborist uses your cores

- **One tree** always runs in one process. Growing it is fast, and its
  evolution already uses all cores through numba's threaded kernels.
- **Many trees** go through `Forest`. With `ncpus > 1` each tree runs in its
  own worker process, and each worker uses one numba thread, so `ncpus`
  workers use `ncpus` cores.

Trees are independent, so the results never depend on `ncpus`.

## In a script: `Forest`

```python
from arborist import Forest, PhysicsConfig

forest = Forest.grow(cosmology, target_mass=1e12, n_trees=100,
                     resolution=resolution, base_seed=1000, ncpus=8)
forest.evolve(PhysicsConfig(), base_seed=2000, base_ad_seed=3000, ncpus=8)
paths = forest.save("output/", ncpus=8)        # output/tree_00000.h5, ...

forest = Forest.load("output/", ncpus=8)       # later, for analysis
```

Tree `i` uses seeds `base_seed + i` (and likewise for evolution), so any one
tree can be regrown or re-evolved on its own later.

## Any per-tree job in parallel: `run_in_parallel`

{func}`~arborist.parallel.run_in_parallel` maps a worker function over a
list of tasks with `multiprocessing`, keeping the results in task order.
`ncpus=1` runs everything in the current process, which is the easiest way
to debug.

```python
from dataclasses import dataclass
from arborist.parallel import run_in_parallel

@dataclass
class Job:            # tasks must be picklable: module-level classes, no closures
    seed: int
    path: str

def grow_evolve_save(job):
    tree = grow_tree(cosmology, 1e12, resolution=resolution, seed=job.seed)
    tree.evolve(seed=job.seed)
    tree.save(job.path)
    return len(tree)

sizes = run_in_parallel(grow_evolve_save, [Job(s, f"tree_{s}.h5") for s in range(100)],
                        ncpus=8, catch_exceptions=True)
```

Worker processes are limited to one numba thread each (`numba_threads=1`),
so no extra setup is needed.

## Production runs: `projects/`

`projects/symphony_mw/` and `projects/cluster_lensing/` are complete
production scripts: a `params.yaml` holding every setting, and a `run.py`
that grows, evolves and saves each tree in parallel:

```bash
python projects/symphony_mw/run.py --params projects/symphony_mw/params.yaml --ncpus 8
```

Copy one of them as the starting point for a new project. The
`params.yaml` is copied next to the output, so the output directory records
how it was made.
