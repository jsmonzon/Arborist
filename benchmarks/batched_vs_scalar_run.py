"""
Batched-vs-scalar evolution benchmark (see docs/validation.md).

usage:
    python benchmarks/batched_vs_scalar_run.py grow M0 LEAF_FRAC SEED
    python benchmarks/batched_vs_scalar_run.py run M0 SEED LABEL RELEASE

LABEL is scalar, numpy or numba (or old, for a copy of a previous
evolve.py saved as old_evolve.py); RELEASE is 0 or 1. Results go to
local_data/benchmarks/.
"""
import os, sys, time, importlib.util, pickle, logging
import numpy as np
logging.disable(logging.INFO)
from arborist import build_cosmology
from arborist.config import PhysicsConfig, ResolutionConfig
from arborist.grow import grow_tree
os.makedirs("local_data/benchmarks", exist_ok=True)
mode, M0 = sys.argv[1], float(sys.argv[2])
if mode == "grow":
    frac, seed = float(sys.argv[3]), int(sys.argv[4])
    cos = build_cosmology(h=0.7, Om0=0.286, Ob0=0.048, sigma8=0.82, ns=0.96)
    res = ResolutionConfig(leaf_mass_resolution=frac*M0, disruption_mass_resolution=frac*M0/10,
                           spatial_resolution_kpc_h=1e-3)
    t0 = time.time(); tree = grow_tree(cos, M0, resolution=res, seed=seed, z0=0.0, zmax=20.0)
    pickle.dump(tree, open(f"local_data/benchmarks/tree_{M0:.0e}_{seed}.pkl", "wb"))
    print("grown", len(tree), f"{time.time()-t0:.1f}s")
    sys.exit()
seed, label, rel = int(sys.argv[3]), sys.argv[4], sys.argv[5] == "1"
tree = pickle.load(open(f"local_data/benchmarks/tree_{M0:.0e}_{seed}.pkl", "rb"))
if label == "old":
    spec = importlib.util.spec_from_file_location("old_evolve", "old_evolve.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    fn, kw = mod.evolve_tree, {}
else:
    from arborist.evolve import evolve_tree as fn
    kw = dict(integrator="scalar") if label == "scalar" else dict(integrator="batched", backend=label)
if label == "numba":  # compile outside the timer
    from arborist.core.orbit_batch import integrate_orbits
t0 = time.time()
fn(tree, physics=PhysicsConfig(), seed=7, ad_seed=3, release=rel, **kw)
wall = time.time() - t0
snap = {i: dict(m=np.array(s.bound_mass_history), x=np.array(s.position_history),
                z=np.array(s.bound_redshift_history), status=s.status.name, macc=s.accretion_mass,
                order=s.order)
        for i, s in enumerate(tree) if s.bound_mass_history is not None}
pickle.dump(dict(snap=snap, wall=wall, counts=dict(tree.evolve_counts), n=len(tree)),
            open(f"local_data/benchmarks/res_{M0:.0e}_{seed}_{label}_{int(rel)}.pkl", "wb"))
print(label, rel, f"{wall:.2f}s", tree.evolve_counts)
