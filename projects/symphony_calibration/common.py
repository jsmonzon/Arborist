"""
Shared pieces of the Symphony-MW calibration: settings, grid points,
hosts, and the per-tree summary that every stage writes.

Every quantity written by these scripts is in Arborist units: masses in
Msun/h, distances in physical kpc/h.
"""

from __future__ import annotations

import itertools
import json
import os
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

# Subhalo status codes in the summaries
STATUS_CODES = {"UNBORN": 0, "SURVIVING": 1, "DISRUPTED": 2, "MERGED": 3}


# --- settings ---------------------------------------------------------------

def load_params(path=None) -> dict:
    """Read params.yaml, applying the SYMPHONY_DATA_DIR / SYMCAL_OUTPUT_DIR overrides."""
    p = yaml.safe_load(open(path or HERE / "params.yaml"))
    p["symphony_data_dir"] = os.environ.get("SYMPHONY_DATA_DIR", p["symphony_data_dir"])
    out = os.environ.get("SYMCAL_OUTPUT_DIR", p["output_dir"])
    p["output_dir"] = str(out if os.path.isabs(out) else REPO / out)
    return p


def linspace(spec: dict) -> np.ndarray:
    return np.linspace(spec["start"], spec["stop"], spec["num"])


def grid_points(params: dict, stage: int) -> list:
    """Every grid point of a stage, as a dict of all its settings (grid + fixed)."""
    block = params[f"stage{stage}"]
    keys = sorted(block["grid"])
    return [dict(block["fixed"], **dict(zip(keys, values)))
            for values in itertools.product(*(block["grid"][k] for k in keys))]


def task_of(index: int, n_hosts: int):
    """SLURM array index -> (grid point, host)."""
    return divmod(index, n_hosts)


def targets_path(params: dict) -> Path:
    return Path(params["output_dir"]) / "targets.h5"


def stage_dir(params: dict, stage: int, point: int) -> Path:
    return Path(params["output_dir"]) / f"stage{stage}" / f"point_{point:04d}"


# --- hosts, cosmology and resolution -----------------------------------------

def run_setup(params: dict) -> dict:
    """Host masses, cosmology and particle mass for the runs: from targets.h5
    if stage 0 has run, otherwise the legacy host list and fallback values."""
    path = targets_path(params)
    if path.exists():
        import h5py

        with h5py.File(path, "r") as f:
            return dict(
                host_masses=np.asarray(f["hosts/mvir_z0"]),
                cosmology={k: float(f.attrs[f"cosmology.{k}"]) for k in ("h", "Om0", "Ob0", "sigma8", "ns")},
                particle_mass=float(f.attrs["particle_mass_msun_h"]),
                source="targets.h5",
            )
    legacy = yaml.safe_load(open(HERE / "legacy_hosts.yaml"))
    return dict(
        host_masses=np.asarray(legacy["host_masses_msun_h"], float),
        cosmology=params["fallback_cosmology"],
        particle_mass=float(params["fallback_particle_mass_msun_h"]),
        source="legacy_hosts.yaml (stage 0 not run yet)",
    )


def mpeak_cut(params: dict, particle_mass: float) -> float:
    return params["analysis"]["mpeak_min_particles"] * particle_mass


# --- per-tree summary -----------------------------------------------------------

def summarize_tree(tree, z_grid: np.ndarray) -> dict:
    """
    The numbers the calibration compares, for one tree.

    Host: log10 M(z)/M(0) on `z_grid`, and M_vir, R_vir at z=0.
    Subhalos (one row each, every order): order, accretion mass and
    redshift, redshift the lineage fell into the host, peak mass, status,
    bound mass at z=0 (0 if disrupted or merged; NaN if never evolved),
    distance from the host centre at z=0 (NaN unless surviving), and the
    artificial-disruption flag.
    """
    host = tree.host
    z, m = np.asarray(host.redshift, float), np.asarray(host.mass, float)
    ok = np.isfinite(m) & (m > 0)
    order = np.argsort(z[ok])
    mah = np.interp(z_grid, z[ok][order], np.log10(m[ok][order] / m[ok][order][0]), right=np.nan)
    pot0 = host.potential_at(z[ok].min())

    evolved = any(s.bound_mass_history is not None for s in tree.subhalos)
    r_z0 = {}
    if evolved:
        frames = tree._stitched_trajectory()
        iz0 = int(np.argmin(z))
        for x, y, zz, _order, _mass, sid in frames.get(iz0, []):
            r_z0[sid] = float(np.sqrt(x * x + y * y + zz * zz))

    rows = []
    for s in tree.subhalos:
        mpeak = float(np.nanmax(s.mass_history)) if s.mass_history is not None else s.accretion_mass
        status = STATUS_CODES[s.status.name]
        if s.bound_mass_history is None:
            mz0 = np.nan
        elif status == STATUS_CODES["SURVIVING"]:
            mz0 = float(s.bound_mass_history[-1])
        else:
            mz0 = 0.0
        rows.append((
            s.order, s.accretion_mass, s.accretion_redshift, s.z_acc_proper, mpeak,
            status, mz0, r_z0.get(id(s), np.nan), bool(s.artificially_disrupted),
        ))
    names = ("order", "m_acc", "z_acc", "z_infall_host", "m_peak", "status", "m_z0", "r_z0",
             "artificially_disrupted")
    cols = list(zip(*rows)) if rows else [[]] * len(names)
    subs = {n: np.asarray(c) for n, c in zip(names, cols)}
    return dict(mah=mah, host_mvir_z0=float(pot0.mass), host_rvir_z0=float(pot0.halo_radius), subhalos=subs)


def write_summaries(path: Path, summaries: list, meta: dict) -> None:
    """Write the summaries of one (grid point, host) task to one .npz file.
    Subhalo columns are concatenated, with `sub_tree` giving each row's tree."""
    path.parent.mkdir(parents=True, exist_ok=True)
    out = dict(
        mah=np.array([s["mah"] for s in summaries]),
        host_mvir_z0=np.array([s["host_mvir_z0"] for s in summaries]),
        host_rvir_z0=np.array([s["host_rvir_z0"] for s in summaries]),
        sub_tree=np.concatenate([np.full(len(s["subhalos"]["order"]), i) for i, s in enumerate(summaries)]),
    )
    for name in summaries[0]["subhalos"]:
        out[f"sub_{name}"] = np.concatenate([s["subhalos"][name] for s in summaries])
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, meta=json.dumps(meta), **out)
    os.replace(tmp, path)
