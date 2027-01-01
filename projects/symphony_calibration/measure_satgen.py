"""
Measure older SatGen trees the way measure_trees.py measures Arborist's.

    python measure_satgen.py      # every tree that is not measured yet

Reads the evolved trees (`*_evo.npz`) in the folders under `satgen` in
params.yaml: the 45 Symphony hosts, 100 trees each, evolved with three values
of beta_DF. Writes <output_dir>/measurements_satgen.h5, with the same groups
and columns as measurements.h5 (`satgen/beta_DF_1.0/`, `canopy/satgen/...`),
except `f_sub`. The cuts, the crossing rule and the mass inside R_vir are
those of measure_trees.py. Nothing is grown or evolved.

What is in SatGen's files:

- tree number n belongs to host n % 45, in the order of targets.h5;
- masses in Msun and lengths in kpc, without h;
- `coordinates` are cylindrical and relative to the subhalo's current host
  (`ParentID`), so the position in the main host is the sum up the chain;
- snapshot 0 is z=0; a branch falls in at the snapshot of its largest mass, and
  before that its coordinates are zero;
- a subhalo is followed down to 1e-4 of its mass at infall. Here it counts as
  gone below 100 particles, Arborist's disruption mass.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

from common import linspace, load_params, read_hosts, satgen_runs
from measure_trees import N_K, RADII, _on_grid, add_rows, infall_counts, mass_edges, present_counts, present_edges


def read_tree(path, params, names) -> dict:
    """Arrays of one tree with a row per branch, masses in Msun/h; `root` is
    the snapshot of infall and `real` marks the subhalos."""
    with np.load(path) as f:
        t = {name: f[name] for name in ("mass", "order", "ParentID", "redshift", *names)}
    t["mass"] = np.maximum(t["mass"], 0) * params["h"]
    t["root"] = t["mass"].argmax(axis=1)
    ids = np.arange(len(t["root"]))
    t["m_acc"], t["infall_order"] = t["mass"][ids, t["root"]], t["order"][ids, t["root"]]
    t["real"] = (t["m_acc"] > 0) & (t["infall_order"] > 0)
    return t


def host_number(path, params) -> int:
    return int(Path(path).name.split("_")[2]) % params["n_hosts"]


def positions(t, n_snap) -> tuple:
    """(distance from the main host, whether the whole chain above has fallen in)
    for every branch at the first `n_snap` snapshots; snapshot 0 is z=0."""
    root, snap = t["root"], np.arange(n_snap)
    parent = np.maximum(t["ParentID"][:, :n_snap], 0).astype(int)
    R, phi, z = (t["coordinates"][:, :n_snap, i].astype(float) for i in range(3))
    xyz = np.stack([R * np.cos(phi), R * np.sin(phi), z], axis=-1)
    xyz[0] = 0
    fallen_in = t["real"][:, None] & (snap <= root[:, None])
    position, ids = xyz.copy(), parent
    while ids.any():
        position += xyz[ids, snap]
        fallen_in &= (ids == 0) | (snap <= root[ids])
        ids = np.where(ids > 0, parent[ids, snap], 0)
    return np.linalg.norm(position, axis=-1), fallen_in


def measure_present(task) -> dict:
    """The columns of measure_trees.measure_canopy."""
    path, m_p, params = task
    t = read_tree(path, params, ("coordinates", "VirialRadius"))
    (r, fallen_in), m = positions(t, 1), t["mass"][:, 0]
    now, direct = t["real"] & fallen_in[:, 0], t["real"] & (t["infall_order"] == 1)
    return {**present_counts(m[now], r[now, 0] / t["VirialRadius"][0, 0], t["order"][now, 0], m_p, params),
            **infall_counts(t["m_acc"][direct], t["redshift"][t["root"][direct]], m[direct], m_p, params),
            "host": host_number(path, params)}


def measure(task) -> dict:
    """The columns of measure_trees.measure, without `f_sub`."""
    path, m_p, params = task
    a = params["analysis"]
    t = read_tree(path, params, ("coordinates", "VirialRadius"))
    mass, root, real = t["mass"], t["root"], t["real"]
    snap, r_vir, total = np.arange(mass.shape[1]), t["VirialRadius"][0], mass[0]
    parent = np.maximum(t["ParentID"], 0).astype(int)           # 0 is the main host

    def up(ids):                                                # the next host up, at every snapshot
        return np.where(ids > 0, parent[ids, snap], 0)

    r, fallen_in = positions(t, len(snap))
    outside = r > (1 + 1e-5) * r_vir                            # positions are in single precision

    # When each subhalo became part of the host's mass (arborist.io.rings.host_entry_indices).
    before = np.maximum(root - 1, 0)
    grown = (root >= 1) & (total[before] - total[root] >= t["m_acc"])
    entry = np.where(grown, root - 1, root - 2)
    first_host = parent[np.arange(len(root)), root]
    for k in range(2, t["infall_order"].max() + 1):
        i = np.flatnonzero(real & (t["infall_order"] == k))
        entry[i] = np.minimum(root[i] - 1, entry[first_host[i]])

    # Mass outside R_vir (arborist.io.rings.splashback_mass). Masses are inclusive: a
    # subhalo is taken from the nearest subhalo above it that still exists.
    in_host = fallen_in & (snap <= entry[:, None]) & (mass > params["mass_limit"])
    holder = parent
    while ((holder > 0) & ~in_host[holder, snap]).any():
        holder = np.where(in_host[holder, snap], holder, up(holder))
    holder_outside = (holder > 0) & outside[holder, snap]
    inside = total - np.sum(np.where(in_host, mass, 0) * (outside.astype(float) - holder_outside), axis=0)

    # z=0, with the cuts and the crossing rule.
    m, x = mass[:, 0], r[:, 0] / r_vir[0]
    keep = real & (t["m_acc"] > a["mpeak_min_particles"] * m_p) & (m > a["mz0_min_particles"] * m_p)
    crossed = np.any(fallen_in & ~outside, axis=1)
    never = int(np.sum(keep & ~crossed))
    keep &= crossed
    k, x, log_m = np.minimum(t["order"][keep, 0], N_K) - 1, x[keep], np.log10(m[keep])
    shmf = np.zeros((2, N_K, len(mass_edges(m_p)) - 1), int)
    within = np.zeros((N_K, len(RADII)), int)
    for i in range(N_K):
        for region, where in enumerate((x < 1, x >= 1)):
            shmf[region, i] = np.histogram(log_m[(k == i) & where], mass_edges(m_p))[0]
        within[i] = np.searchsorted(np.sort(x[k == i]), RADII, side="right")
    z_grid = linspace(a["z_grid"])
    with np.errstate(divide="ignore", invalid="ignore"):
        return dict(shmf=shmf, n_within=within, never_inside=never,
                    mah=_on_grid(z_grid, t["redshift"], np.log10(total / total[0])),
                    mah_inside=_on_grid(z_grid, t["redshift"], np.log10(inside / inside[0])),
                    host=host_number(path, params))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", default=None, help="settings file (default: params.yaml)")
    args = ap.parse_args()

    params = load_params(args.params)
    _, cosmology, m_p = read_hosts(params)
    params["h"] = cosmology["h"]
    out = Path(params["output_dir"]) / "measurements_satgen.h5"
    with h5py.File(out, "a") as f:
        settings = repr(params["analysis"])
        if f.attrs.get("analysis", settings) != settings:
            raise SystemExit(f"{out} was measured with other cuts; delete it and run this again")
        f.attrs["analysis"] = settings
        for name, value in (("mass_edges", mass_edges(m_p)), ("present_edges", present_edges(params, m_p)), ("radii", RADII),
                            ("z_grid", linspace(params["analysis"]["z_grid"]))):
            if name not in f:
                f[name] = value
        for name, (_, folder) in satgen_runs(params).items():
            paths = sorted(folder.glob("tree_*_evo.npz"))
            if not paths:
                raise SystemExit(f"no trees in {folder}")
            add_rows(f, f"canopy/{name}", measure_present, paths, m_p, params, batch=4500)
            add_rows(f, name, measure, paths, m_p, params, batch=1500)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
