"""
Measure the curves of the comparison figures from the trees.

    python measure_trees.py       # every tree that is not measured yet

Writes one file, <output_dir>/measurements.h5: for each parameter set, and each
run of run_evolution.py, one row per tree. It does for Arborist what
targets.h5 does for Symphony, and can always be remade from the trees.

From the z=0 canopies, in `canopy/<set>/`. This is what the figures show:

- `shmf` (k, mass bin) and `n_within` (cut, k, radius): the subhalos inside R_vir
  today. The mass bins start at 100 particles and `n_within` is saved for more than 100
  and more than 300 particles today (`CUTS`), always both, so that the figures can
  switch between them to look for effects of numerical resolution. Symphony's catalogue
  only has halos that once had 300 particles, so the same is asked of all codes. That
  matters for the 100-particle cut and does nothing at 300.
- `n_infall` (infall redshift, mass at infall) and `n_alive` (cut, ...), for direct infalls
  only (order 1): number of subhalos that fell in with more than 300
  particles, and of those the ones above the cut today, wherever they are;
- `mass_left` (cut, bin): number of those survivors in bins of log10 m/m_acc, for m_acc
  above 4,000 particles. Below that, simulations do not resolve the mass loss
  (Mansfield et al. 2024).

A subhalo can fall in twice: into its own host, and with that host into the main
one. For direct infalls the two are the same, so there is one mass at infall.

From the full trees, in `<set>/`:

- `shmf` (region, k, mass bin): number of subhalos at z=0, inside R_vir
  (region 0) and outside it (region 1, splashback), from 100 particles up;
- `n_within` (k, radius): the same subhalos within each r/R_vir at z=0;
- `mah`, `mah_inside` (redshift): log10 M(z)/M(0) of the host, with
  everything it accreted and with only what is inside R_vir at that time;
- `f_sub` (k, redshift): fraction of the host's mass bound to subhalos of
  order k. Masses are inclusive: k = 1 holds everything nested in it;
- `never_inside`: subhalos left out by the crossing rule below.

k is the order at that moment (what a subhalo orbits then), not at infall;
the bins are k = 1, 2 and 3 or more.

**Crossing rule.** symlib only lists halos that crossed the host's R_vir.
Arborist also counts a subhalo of an infalling group as fallen in when the
group does. So a subhalo is only counted here if it was inside the host's
R_vir at least once. Those inside it today pass by definition, so the canopies
do not need the rule.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import h5py
import numpy as np

from common import canopy_path, evolution_runs, finished_trees, linspace, load_params, read_hosts

N_K = 3                                                     # k = 1, 2, 3+


def mass_edges(particle_mass: float, n: int = 15) -> np.ndarray:
    """log10 mass bins [Msun/h], `n` of them, two per factor of 3, from 100 particles
    up, so that 300 particles falls on an edge."""
    return np.log10(100 * particle_mass) + 0.5 * np.log10(3.0) * np.arange(n + 1)


#: Cuts on the bound mass today, in particles. Everything is saved for both, always, so that
#: the figures can switch between them to look for effects of numerical resolution.
CUTS = (100, 300)
CATALOGUE = 300                                             # particles at the peak: symlib has no halos below
N_BINS = 17                                                 # mass bins of the canopy part: up to 3e11 Msun/h


#: r/R_vir at which subhalos are counted: 25 inside R_vir, 15 beyond it.
RADII = np.concatenate([np.logspace(-1.5, 0, 25), np.logspace(0, np.log10(5), 16)[1:]])
N_INSIDE = 25


#: Bins of the infall measurement: infall redshift, and log10 m/m_acc of survivors.
INFALL_Z = np.array([0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 30.0])
MASS_LEFT = np.linspace(-1.6, 0, 9)                         # 100 of 4,000 particles is -1.6


def present_counts(m, x, k, m_peak, m_p) -> dict:
    """`shmf` (k, mass bin) and `n_within` (cut, k, radius) of a list of subhalos from their
    bound masses, distances r/R_vir and orders k at z=0, and their peak masses. The same
    function for Arborist, SatGen and Symphony.

    `m_peak` is only used for what symlib's catalogue leaves out, halos that never had
    300 particles. It makes no difference above 300 particles today."""
    here = (np.nan_to_num(x, nan=np.inf) < 1) & (m_peak > CATALOGUE * m_p)
    m, x, k = np.nan_to_num(m)[here], x[here], np.clip(k[here], 1, N_K)
    orders = range(1, N_K + 1)
    with np.errstate(divide="ignore"):
        shmf = np.array([np.histogram(np.log10(m[k == i]), mass_edges(m_p, N_BINS))[0] for i in orders])
    within = [[np.searchsorted(np.sort(x[(k == i) & (m > cut * m_p)]), RADII[:N_INSIDE], side="right") for i in orders]
              for cut in CUTS]
    return dict(shmf=shmf, n_within=np.array(within))


def infall_counts(m_acc, z_infall, m_now, m_p) -> dict:
    """`n_infall`, and for each cut `n_alive` and `mass_left`, of a list of direct infalls from their
    mass and redshift at infall and their mass now. The same function for all three, too."""
    bins, log_m, m_now = (INFALL_Z, mass_edges(m_p, N_BINS)[2:]), np.log10(m_acc), np.nan_to_num(m_now)
    alive = [m_now > cut * m_p for cut in CUTS]
    with np.errstate(divide="ignore"):
        left = np.minimum(np.log10(m_now / m_acc), -1e-9)
    big = m_acc > 4000 * m_p
    return dict(n_infall=np.histogram2d(z_infall, log_m, bins)[0].astype(np.int16),
                n_alive=np.array([np.histogram2d(z_infall[a], log_m[a], bins)[0] for a in alive], np.int16),
                mass_left=np.array([np.histogram(left[a & big], MASS_LEFT)[0] for a in alive], np.int16))


def measure_canopy(task) -> dict:
    """The rows of one tree from its canopy; `task` as in `measure`."""
    from arborist import Canopy

    logging.disable(logging.INFO)
    path, m_p, _ = task
    canopy = Canopy.load(str(canopy_path(path)))
    m, m_acc, direct = canopy["bound_mass"], canopy["accretion_mass"], canopy["order"] == 1
    return {**present_counts(m, canopy["r"] / canopy.host_rvir, canopy["dynamical_order"], m_acc, m_p),
            **infall_counts(m_acc[direct], canopy["accretion_redshift"][direct], m[direct], m_p)}


def _on_grid(z_grid, z, y):
    ok = np.isfinite(y)
    order = np.argsort(z[ok])
    return np.interp(z_grid, z[ok][order], y[ok][order], right=np.nan)


def measure(task) -> dict:
    """The rows of one tree; `task` is (rings file, particle mass, params)."""
    from arborist import Tree
    from arborist.io.rings import host_entry_indices, splashback_mass

    logging.disable(logging.INFO)
    path, m_p, params = task
    a, tree = params["analysis"], Tree.load(str(path))
    r = tree.resolution                              # one mass limit for every tree, whatever its host mass
    if not np.allclose([r.leaf_mass_resolution, r.disruption_mass_resolution], params["mass_limit"], rtol=1e-6):
        raise ValueError(f"leaf mass {r.leaf_mass_resolution:.4e} and disruption mass "
                         f"{r.disruption_mass_resolution:.4e} are not mass_limit = {params['mass_limit']:.4e}")
    host, z, z_grid = tree.host, np.asarray(tree.host.redshift), linspace(a["z_grid"])
    canopy, nodes = tree.canopy(), list(tree)

    # One pass over the host-frame positions at every step: who was ever
    # inside R_vir, and how much mass each order holds.
    entry = {id(s): iz for s, iz in host_entry_indices(tree).items()}
    ever_inside, in_order = set(), np.zeros((N_K, len(z)))
    for iz, frame in tree._stitched_trajectory().items():
        ever_inside |= {f[5] for f in frame} - tree._outside_rvir(iz, frame)
        for *_, k, mass, sid in frame:
            if iz <= entry[sid] and k <= N_K:
                in_order[k - 1, iz] += mass
    total = np.asarray(host.mass, float)
    inside = total - splashback_mass(tree)

    m, x, k = np.nan_to_num(canopy["bound_mass"]), canopy["r"] / canopy.host_rvir, canopy["dynamical_order"]
    keep = (canopy["accretion_mass"] > a["mpeak_min_particles"] * m_p) & (m > a["mz0_min_particles"] * m_p)
    crossed = np.array([id(nodes[i]) in ever_inside for i in canopy["index"]], bool)
    never = int(np.sum(keep & ~crossed))
    keep &= crossed
    k = np.minimum(k[keep], N_K) - 1
    x, log_m = x[keep], np.log10(m[keep])
    shmf = np.zeros((2, N_K, len(mass_edges(m_p)) - 1), int)
    within = np.zeros((N_K, len(RADII)), int)
    for i in range(N_K):
        for region, where in enumerate((x < 1, x >= 1)):
            shmf[region, i] = np.histogram(log_m[(k == i) & where], mass_edges(m_p))[0]
        within[i] = np.searchsorted(np.sort(x[k == i]), RADII, side="right")
    with np.errstate(divide="ignore", invalid="ignore"):
        return dict(shmf=shmf, n_within=within, never_inside=never,
                    mah=_on_grid(z_grid, z, np.log10(total / total[0])),
                    mah_inside=_on_grid(z_grid, z, np.log10(inside / inside[0])),
                    f_sub=np.array([_on_grid(z_grid, z, row / total) for row in in_order]))


def add_rows(f, group, function, paths, m_p, params, batch):
    """Measure `paths` with `function` and append the rows to a group of the file."""
    from arborist.forest import TaskError, run_in_parallel

    done = set(f[group]["tree"].asstr()[()]) if group in f else set()
    paths = [p for p in paths if p.name not in done]
    if not done and not paths:
        return
    print(f"{group}: {len(done)} trees measured, {len(paths)} to do", flush=True)
    for start in range(0, len(paths), batch):                # written after every batch, so a stop loses little
        some, t0 = paths[start:start + batch], time.time()
        rows = run_in_parallel(function, [(p, m_p, params) for p in some], ncpus=params["ncpus"], catch_exceptions=True)
        for p, row in zip(some, rows):
            if isinstance(row, TaskError):
                print(f"FAILED {group} {p.name}: {row.exc!r}", flush=True)
        good = [(p, row) for p, row in zip(some, rows) if not isinstance(row, TaskError)]
        if good:
            columns = {key: np.array([row[key] for _, row in good]) for key in good[0][1]}
            if "host" not in columns:                        # measure_satgen.py gives it
                columns["host"] = np.array([int(p.name.split("_")[1]) for p, _ in good])
            columns["tree"] = np.array([p.name for p, _ in good], dtype=h5py.string_dtype())
            g = f.require_group(group)
            for key, value in columns.items():
                if key not in g:
                    g.create_dataset(key, data=value, maxshape=(None,) + value.shape[1:], chunks=True)
                else:
                    g[key].resize(len(g[key]) + len(value), axis=0)
                    g[key][-len(value):] = value
            f.flush()
        print(f"  {start + len(some)}/{len(paths)}, {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default=None, help="settings file (default: params.yaml)")
    args = ap.parse_args()

    params = load_params(args.params)
    _, _, m_p = read_hosts(params)
    out = Path(params["output_dir"]) / "measurements.h5"
    with h5py.File(out, "a") as f:
        settings = repr(params["analysis"])
        if f.attrs.get("analysis", settings) != settings:
            raise SystemExit(f"{out} was measured with other cuts; delete it and run this again")
        f.attrs["analysis"] = settings
        for name, value in (("mass_edges", mass_edges(m_p)), ("canopy_edges", mass_edges(m_p, N_BINS)), ("radii", RADII),
                            ("z_grid", linspace(params["analysis"]["z_grid"]))):
            if name not in f:
                f[name] = value
        names = [*params["sets"], *evolution_runs(params)]
        trees = {name: [p for ps in finished_trees(params, name).values() for p in ps] for name in names}
        for name in names:                                   # the quick one first
            add_rows(f, f"canopy/{name}", measure_canopy, trees[name], m_p, params, batch=4500)
        for name in names:
            add_rows(f, name, measure, trees[name], m_p, params, batch=320)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
