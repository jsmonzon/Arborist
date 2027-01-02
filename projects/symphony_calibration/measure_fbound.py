"""
f_bound of the dark matter: how much of a subhalo's inner mass is left.

    python measure_fbound.py [ncpus]     # writes <output_dir>/fbound.h5

f_bound = m(<r_max) today / m(<r_max) at peak, with m(<r_max) = v_max^2 r_max / G,
the mass inside the radius of peak circular velocity. It is the dark-matter version
of the stellar f_bound of the SatGen paper (Riley et al.), and is plotted the same
way (`figures.fbound`).

Which subhalos: exactly those of the SHMF, inside R_vir at z=0, whatever their order,
with peak mass above 300 particles; saved down to 100 particles today, and the
figure cuts at 300 (or 100).

- **Arborist** (the z=0 canopies of every parameter set): today, the canopy's
  `vmax` and `rmax`. At peak, which in Arborist is accretion onto its own parent, the
  NFW value m_acc mu(2.163) / mu(c_acc), with mu(x) = ln(1 + x) - x / (1 + x).
- **Symphony:** Rockstar's v_max and r_vmax at the snapshot of peak mass before the
  halo first became a subhalo (`mpeak_pre`), and at z=0. Symfind saves v_max but no
  r_max at z=0 (and the particles are not downloaded), so both ends come from Rockstar,
  one finder, while the sample is Symfind's, as in the SHMF. Rockstar still has about
  94% of these subhalos at z=0; `has_rockstar` marks them, and the others are left out
  of the figure.

Output, one row per subhalo: `host`, `m_z0` (bound mass today, Msun/h), `fbound`, and
for Arborist `tree` (row in `tree_name`) as well.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import h5py
import numpy as np

from common import load_params

G_ARBORIST = 4.4985e-06        # kpc^3 / (Msun Gyr^2): v_max in kpc/Gyr, r_max in kpc/h, masses in Msun/h
G_KMS = 4.30092e-6             # kpc (km/s)^2 / Msun: symlib's units
PEAK_CATALOGUE = 300           # particles at the peak: symlib lists no halos below
LOWEST = 100                   # particles today: the lower of the two cuts


def mu(x):
    return np.log1p(x) - x / (1 + x)


def arborist_one(task):
    """(bound mass today, f_bound) of the subhalos of one canopy."""
    from arborist import Canopy

    logging.disable(logging.INFO)
    path, m_p = task
    c = Canopy.load(str(path))
    m = np.nan_to_num(c["bound_mass"])
    sel = ((np.nan_to_num(c["r"] / c.host_rvir, nan=np.inf) < 1) & (m > LOWEST * m_p)
           & (c["accretion_mass"] > PEAK_CATALOGUE * m_p))
    peak = c["accretion_mass"][sel] * mu(2.163) / mu(c["accretion_concentration"][sel])
    now = c["vmax"][sel] ** 2 * c["rmax"][sel] / G_ARBORIST
    return m[sel].astype(np.float32), (now / peak).astype(np.float32)


def symphony(params, m_p) -> dict:
    import symlib

    base, suite = params["symphony_data_dir"], params["suite"]
    out = {k: [] for k in ("host", "m_z0", "fbound", "has_rockstar")}
    for i in range(symlib.n_hosts(suite)):
        sim_dir = symlib.get_host_directory(base, suite, i)
        halos, hist = symlib.read_subhalos(sim_dir)
        s, _ = symlib.read_symfind(sim_dir)
        h = float(symlib.simulation_parameters(sim_dir)["h100"])
        mp = m_p / h                                              # symlib's masses are in Msun
        last, rs, sh, sub = s[1:, -1], halos[1:, -1], hist[1:], halos[1:]
        r = np.linalg.norm(last["x"], axis=1)
        sel = (last["ok"] & (last["m"] > LOWEST * mp) & (r < halos[0, -1]["rvir"])
               & (sh["mpeak_pre"] > PEAK_CATALOGUE * mp))
        for j in np.flatnonzero(sel):
            first = sh["first_infall_snap"][j] if sh["first_infall_snap"][j] >= 0 else sh["merger_snap"][j]
            before = sub[j, : first + 1]                          # up to when it first became a subhalo
            k = int(np.argmax(np.where(before["ok"], before["mvir"], -1)))
            peak = before["vmax"][k] ** 2 * before["rvmax"][k] / G_KMS
            ok = bool(rs["ok"][j] and rs["rvmax"][j] > 0)
            now = rs["vmax"][j] ** 2 * rs["rvmax"][j] / G_KMS if ok else np.nan
            for key, value in (("host", i), ("m_z0", last["m"][j] * h), ("fbound", now / peak), ("has_rockstar", ok)):
                out[key].append(value)
        print(f"symphony host {i:02d}: {int(sel.sum())} subhalos", flush=True)
    return {k: np.array(v) for k, v in out.items()}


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
        for key, value in symphony(params, m_p).items():
            f.create_dataset(f"symphony/{key}", data=value, compression="gzip")
        for name in params["sets"]:
            paths = sorted((out_dir / name / "canopy").glob("host_*_tree_*.h5"))
            if not paths:
                continue
            rows = run_in_parallel(arborist_one, [(p, m_p) for p in paths], ncpus=ncpus)
            tree = np.concatenate([np.full(len(r[0]), t) for t, r in enumerate(rows)])
            host = np.array([int(p.name[5:7]) for p in paths])[tree]
            for key, value in (("tree", tree), ("host", host), ("m_z0", np.concatenate([r[0] for r in rows])),
                               ("fbound", np.concatenate([r[1] for r in rows]))):
                f.create_dataset(f"{name}/{key}", data=value, compression="gzip")
            f.create_dataset(f"{name}/tree_name", data=np.array([p.name for p in paths], "S"))
            print(f"{name}: {len(paths)} trees", flush=True)
    print(f"wrote {out_dir / 'fbound.h5'}")


if __name__ == "__main__":
    main()
