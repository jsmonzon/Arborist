# Many trees

## How Arborist uses your cores

Arborist natively runs **one tree per core**:

- **One tree** always runs in a single process. Growing and evolving one
  tree is cheap, and its time steps must be done in order, so a tree is never
  split across processes. (Its orbit and tidal kernels do use numba threads.)
- **Multiprocessing only helps with several trees.** `Forest` (and
  `run_in_parallel`) with `ncpus > 1` hands each tree to its own worker
  process, one tree per core, and pins each worker to one numba thread so the
  cores are not oversubscribed.

Trees are independent, so the results never depend on `ncpus`. If you have
one tree, `ncpus` does nothing for you; if you have many trees and spare
cores, set `ncpus` to the number of cores.

## In a script: `Forest`

```python
from arborist import Forest, PhysicsConfig

forest = Forest.grow(cosmology, target_mass=1e12, n_trees=100,
                     resolution=resolution, base_seed=1000, ncpus=8)
forest.evolve(PhysicsConfig(), base_seed=2000, base_ad_seed=3000, ncpus=8)
paths = forest.save("output/", ncpus=8)        # output/tree_00000.h5, ...

forest = Forest.load("output/", ncpus=8)       # later, for analysis
```

`forest.save` writes one ordinary rings file per tree, the same file
`Tree.save` writes; there is no separate forest format (see
{doc}`output`). Any one tree opens on its own with `Tree.load`, and
`Forest.load` also takes a list of rings files from separate runs.

Tree `i` uses seeds `base_seed + i` (and likewise for evolution), so any one
tree can be regrown or re-evolved on its own later. The base seeds are
optional: left out, they are drawn at random, and every tree still records
its own seeds.

## Any per-tree job in parallel: `run_in_parallel`

{func}`~arborist.forest.run_in_parallel` maps a worker function over a
list of tasks with `multiprocessing`, keeping the results in task order.
`ncpus=1` runs everything in the current process, which is the easiest way
to debug.

```python
from dataclasses import dataclass
from arborist.forest import run_in_parallel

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

## Production runs

For a long run, write a short script around `grow_tree`, `Tree.evolve`,
`Tree.save` and `Tree.canopy().save`. `projects/symphony_calibration` is a complete
example: 100 trees for each of 45 hosts and several merger-tree calibrations, with
every setting in one `params.yaml`. What it does that is worth copying:

- **One job per tree**, handed to `run_in_parallel` with `catch_exceptions=True`,
  so a tree that fails is reported and the rest go on. Do not grow a whole
  `Forest` and then save it: nothing is on disk until the end, and every tree
  stays in memory.
- **Safe to stop.** Each file is written under a temporary name and renamed when it is
  complete, and a rerun makes only the files that are missing.
- **Fixed seeds** made from the host and tree number, so tree 12 of host 7 has the
  same seed in every parameter set.
- **The same absolute leaf mass and disruption mass** for every host.
- **A dry run** that prints the number of trees and the disk space before
  anything is grown: about 1.5 kB per subhalo in single precision, 3 kB in double.
- **Every full tree is saved**, with its canopy. Whatever is measured from them goes in
  a separate file that can always be made again.

Leave movies off unless you want them: at fine resolution they cost more than the
run itself.

To try other evolution physics afterwards, load the saved trees and evolve them
again; they do not have to be grown again (see {doc}`evolving`).
