"""
Measure the calibration targets from the Symphony-MW suite, once.

    python extract_targets.py           # writes <output_dir>/targets.h5

For each of the 45 hosts it records, in Arborist units (Msun/h, physical
kpc/h):

- the host mass-accretion history, log10 M_vir(z)/M_vir(0), on the
  analysis redshift grid, plus M_vir and R_vir at z=0;
- every subhalo that ever fell into the host: peak mass before it first
  became a subhalo, redshift of first infall into the host
  (`merger_snap`) and its mass then, whether it fell in inside a larger subhalo
  (`preprocessed`), z=0 bound mass (0 if it no longer exists) and z=0
  distance from the host centre.

From these the comparison computes the same statistics for Symphony and
Arborist with the same cuts: the peak-mass and bound-mass SHMFs, the
radial distribution and the stripped mass fraction. Nothing downstream
reads the simulation again.

symlib's default units are Msun and physical kpc, with positions centred
on the host; they are converted here by multiplying by h.

The host, the infall history and the peak masses always come from Rockstar
and consistent-trees. `finder` in params.yaml sets where the z=0 subhalos
come from: "symfind" (particle tracking, follows subhalos to much lower
bound mass) or "rockstar". symlib returns both catalogues in the same
subhalo order. Field names checked against symlib 1.7.0.
"""

from __future__ import annotations

import h5py
import numpy as np
import symlib

from common import linspace, load_params, targets_path


def read_z0(sim_dir: str, finder: str, rockstar):
    """(exists, bound mass [Msun], distance from the host [kpc]) at z=0 for
    every subhalo, in the order of `rockstar` without its first row (the host)."""
    if finder == "symfind":
        s, _ = symlib.read_symfind(sim_dir)
        if len(s) != len(rockstar):
            raise ValueError(f"{sim_dir}: {len(s)} Symfind rows, {len(rockstar)} Rockstar rows")
        last, mass = s[1:, -1], "m"
    elif finder == "rockstar":
        last, mass = rockstar[1:, -1], "mvir"
    else:
        raise ValueError(f"finder must be 'symfind' or 'rockstar', got {finder!r}")
    return last["ok"], last[mass], np.linalg.norm(last["x"], axis=1)


def main():
    params = load_params()
    base, suite = params["symphony_data_dir"], params["suite"]
    z_grid = linspace(params["analysis"]["z_grid"])
    n_hosts = symlib.n_hosts(suite)
    if n_hosts != params["n_hosts"]:
        raise ValueError(f"symlib reports {n_hosts} hosts in {suite}, params.yaml says {params['n_hosts']}")

    path = targets_path(params)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        first = symlib.get_host_directory(base, suite, 0)
        sim = symlib.simulation_parameters(first)
        h = float(sim["h100"])
        f.attrs["suite"] = suite
        f.attrs["finder"] = params["finder"]
        f.attrs["cosmology.h"] = h
        f.attrs["cosmology.Om0"] = float(sim["Om0"])
        f.attrs["cosmology.Ob0"] = float(sim.get("Ob0", params["cosmology_overrides"]["Ob0"]))
        f.attrs["cosmology.sigma8"] = float(sim["sigma8"])
        # symlib 1.7.0 lists n_s = 0.95 for this suite, but it was run with 0.96
        # (Nadler et al. 2023, Sec. 2.1), so n_s comes from params.yaml.
        f.attrs["cosmology.ns"] = float(params["cosmology_overrides"]["ns"])
        f.attrs["particle_mass_msun_h"] = float(sim["mp"])  # symlib "mp" is in Msun/h
        f.create_dataset("z_grid", data=z_grid)

        mah, mvir0, rvir0, names = [], [], [], []
        for i in range(n_hosts):
            sim_dir = symlib.get_host_directory(base, suite, i)
            halos, hist = symlib.read_subhalos(sim_dir)
            a = symlib.scale_factors(sim_dir)
            z = 1.0 / a - 1.0

            host = halos[0]
            ok = host["ok"] & (host["mvir"] > 0)
            m = host["mvir"][ok] * h
            order = np.argsort(z[ok])
            mah.append(np.interp(z_grid, z[ok][order], np.log10(m[order] / m[order][0]), right=np.nan))
            mvir0.append(float(host["mvir"][-1] * h))
            rvir0.append(float(host["rvir"][-1] * h))
            names.append(sim_dir.rstrip("/").split("/")[-1])

            sh = hist[1:]
            alive, m_z0, r_z0 = read_z0(sim_dir, params["finder"], halos)
            infall = sh["merger_snap"]  # first infall into the host's R_vir
            g = f.create_group(f"subhalos/{i:02d}")
            g.create_dataset("m_peak", data=sh["mpeak_pre"] * h)
            g.create_dataset("z_infall_host", data=np.where(infall >= 0, z[np.clip(infall, 0, len(z) - 1)], np.nan))
            at_infall = halos[1:][np.arange(len(sh)), np.clip(infall, 0, len(z) - 1)]
            found = (infall >= 0) & at_infall["ok"] & (at_infall["mvir"] > 0)
            g.create_dataset("m_infall", data=np.where(found, at_infall["mvir"] * h, np.nan))
            g.create_dataset("m_z0", data=np.where(alive, m_z0 * h, 0.0))
            g.create_dataset("r_z0", data=np.where(alive, r_z0 * h, np.nan))
            g.create_dataset("preprocessed", data=sh["preprocess"] >= 0)
            print(f"host {i:02d} {names[-1]}: M_vir = {mvir0[-1]:.3e} Msun/h, {len(sh)} subhalos, "
                  f"{int(alive.sum())} at z=0 ({params['finder']})")

        f.create_dataset("hosts/mah", data=np.array(mah))
        f.create_dataset("hosts/mvir_z0", data=np.array(mvir0))
        f.create_dataset("hosts/rvir_z0", data=np.array(rvir0))
        f.create_dataset("hosts/name", data=np.array(names, dtype="S"))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
