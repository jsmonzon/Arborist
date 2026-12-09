# Many trees

## In a script: `Forest`

```python
from arborist import Forest

forest = Forest.grow(cosmology, target_mass=1e12, n_trees=100,
                     resolution=resolution, base_seed=1000, ncpus=8)
for tree in forest.trees:
    tree.evolve(physics=PhysicsConfig(), seed=tree.seed)
```

Each tree gets its own seed (`base_seed + i`), so any one of them can be
regrown on its own later.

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

The numba kernels already use several threads for one tree, so with many
trees set `NUMBA_NUM_THREADS=1` and let `run_in_parallel` use the cores.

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
