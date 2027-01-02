"""
f_bound of the dark matter: how much of a subhalo's mass at infall is left.

    python measure_fbound.py [ncpus]     # writes <output_dir>/fbound.h5

f_bound = bound mass at z=0 / mass at infall, the dark-matter version of the stellar
f_bound of the SatGen paper (Riley et al.), plotted the same way (`figures.fbound`).
Symphony's masses are Symfind's at both ends, never Rockstar's (Sebastian, 2027-01-01).
A version with the mass inside r_max today was tried and dropped: Symfind saves no r_max.

Which subhalos: exactly those of the SHMF, inside R_vir at z=0, whatever their order, with
peak mass above 300 particles; saved down to 100 particles today, and the figure cuts at
300 (or 100).

- **Arborist** (the z=0 canopies): `bound_mass` / `accretion_mass`, the mass when it first
  became a subhalo, of its own parent (equal to its peak mass).
- **Symphony:** Symfind's `m` at z=0 / Symfind's `m` at `first_infall_snap`, the snapshot at
  which it first became a subhalo (Symfind tracks every one of these subhalos from there).
  For k >= 2 both are the infall into the own parent, not into the host.

Output, one row per subhalo: `host`, `m_z0`, `m_infall` (Msun/h), and for Arborist `tree`
(row in `tree_name`).
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import h5py
import numpy as np

from common import load_params

PEAK_CATALOGUE = 300           # particles at the peak: symlib lists no halos below
LOWEST = 100                   # particles today: the lower of the two cuts


def arborist_one(task):
    """(bound mass today, mass at infall) of the subhalos of one canopy."""
    from arborist import Canopy

    logging.disable(logging.INFO)
    path, m_p = task
    c = Canopy.load(str(path))
    m = np.nan_to_num(c["bound_mass"])
    sel = ((np.nan_to_num(c["r"] / c.host_rvir, nan=np.inf) < 1) & (m > LOWEST * m_p)
           & (c["accretion_mass"] > PEAK_CATALOGUE * m_p))
    return m[sel].astype(np.float32), c["accretion_mass"][sel].astype(np.float32)


def symphony_host(task) -> list:
    """(host, m today, m at infall) of the subhalos of one Symphony host, all Symfind."""
    import symlib

    i, base, suite, m_p = task
    sim_dir = symlib.get_host_directory(base, suite, i)
    halos, hist = symlib.read_subhalos(sim_dir)       # only for R_vir, the peak-mass cut and first infall
    s, _ = symlib.read_symfind(sim_dir)
    h = float(symlib.simulation_parameters(sim_dir)["h100"])
    mp = m_p / h                                      # symlib's masses are in Msun
    last, sh = s[1:, -1], hist[1:]
    r = np.linalg.norm(last["x"], axis=1)
    sel = (last["ok"] & (last["m"] > LOWEST * mp) & (r < halos[0, -1]["rvir"])
           & (sh["mpeak_pre"] > PEAK_CATALOGUE * mp))
    rows = []
    for j in np.flatnonzero(sel):
        track, first = s[1 + j], sh["first_infall_snap"][j]
        k = first if first >= 0 and track["ok"][first] else np.flatnonzero(track["ok"])[0]
        rows.append((i, last["m"][j] * h, track["m"][k] * h))
    return rows


def main():
    from arborist.forest import run_in_parallel

    params = load_params()
    ncpus = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    out_dir = Path(params["output_dir"])
    with h5py.File(out_dir / "targets.h5", "r") as t:
        m_p = float(t.attrs["particle_mass_msun_h"])
    with h5py.File(out_dir / "fbound.h5", "w") as f:
        f.attrs["definition"] = __doc__
        f.attrs["particle_mass_msun_h"] = m_p
        import symlib

        tasks = [(i, params["symphony_data_dir"], params["suite"], m_p) for i in range(symlib.n_hosts(params["suite"]))]
        rows = np.array(sum(run_in_parallel(symphony_host, tasks, ncpus=ncpus), []))
        for key, value in zip(("host", "m_z0", "m_infall"), rows.T):
            f.create_dataset(f"symphony/{key}", data=value.astype(int) if key == "host" else value, compression="gzip")
        for name in params["sets"]:
            paths = sorted((out_dir / name / "canopy").glob("host_*_tree_*.h5"))
            if not paths:
                continue
            rows = run_in_parallel(arborist_one, [(p, m_p) for p in paths], ncpus=ncpus)
            tree = np.concatenate([np.full(len(r[0]), t) for t, r in enumerate(rows)])
            host = np.array([int(p.name[5:7]) for p in paths])[tree]
            for key, value in (("tree", tree), ("host", host), ("m_z0", np.concatenate([r[0] for r in rows])),
                               ("m_infall", np.concatenate([r[1] for r in rows]))):
                f.create_dataset(f"{name}/{key}", data=value, compression="gzip")
            f.create_dataset(f"{name}/tree_name", data=np.array([p.name for p in paths], "S"))
            print(f"{name}: {len(paths)} trees", flush=True)
    print(f"wrote {out_dir / 'fbound.h5'}")


if __name__ == "__main__":
    main()
