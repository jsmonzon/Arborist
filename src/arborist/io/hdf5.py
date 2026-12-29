"""
arborist.io.hdf5
=================

Shared HDF5 helpers for Arborist's two files: the full tree
(`arborist.io.rings`, written by `Tree.save`) and the canopy, one
snapshot as flat columns (`arborist.io.canopy`, written by
`Canopy.save`). Both carry the same run attributes -- seeds, cosmology,
resolution, physics and the Arborist version -- written by
`_write_run_attrs` and readable as a dict with `run_attrs`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from arborist import __version__
from arborist.config import ResolutionConfig, get_logger

if TYPE_CHECKING:
    from arborist.core.tree import Tree

log = get_logger(__name__)


def _nan_to_none(value):
    value = float(value)
    return None if np.isnan(value) else value


def _write_run_attrs(f, tree: "Tree") -> None:
    """
    Write everything needed to reproduce `tree` (seeds, version, target
    mass, z0/zmax, cosmology, resolution, Parkinson+08 and concentration
    settings, constraint, physics) as file-level attrs of the open h5py
    file `f`. Shared by `save_tree` and `save_canopy` (via `run_attrs`), so
    both files carry the same provenance.
    """
    f.attrs["seed"] = -1 if tree.seed is None else int(tree.seed)
    f.attrs["evolve_seed"] = -1 if tree.evolve_seed is None else int(tree.evolve_seed)
    f.attrs["ad_seed"] = -1 if getattr(tree, "ad_seed", None) is None else int(tree.ad_seed)
    f.attrs["arborist_version"] = __version__
    f.attrs["target_mass"] = float("nan") if tree.target_mass is None else float(tree.target_mass)
    f.attrs["z0"] = float("nan") if tree.z0 is None else float(tree.z0)
    f.attrs["zmax"] = float("nan") if tree.zmax is None else float(tree.zmax)

    cosmology = tree.cosmology
    for attr_name, colossus_name in (
        ("cosmology_h", "h"), ("cosmology_Om0", "Om0"), ("cosmology_Ob0", "Ob0"),
        ("cosmology_sigma8", "sigma8"), ("cosmology_ns", "ns"),
    ):
        value = getattr(cosmology, colossus_name, None) if cosmology is not None else None
        f.attrs[attr_name] = float("nan") if value is None else float(value)

    r = tree.resolution
    f.attrs["resolution.leaf_mass_resolution"] = float(r.leaf_mass_resolution)
    f.attrs["resolution.disruption_mass_resolution"] = float(r.disruption_mass_resolution)
    f.attrs["resolution.spatial_resolution_kpc_h"] = float(r.spatial_resolution_kpc_h)
    f.attrs["resolution.max_branches"] = int(r.max_branches)
    f.attrs["resolution.relative_disruption_fraction"] = (
        float("nan") if r.relative_disruption_fraction is None
        else float(r.relative_disruption_fraction))

    # Parkinson+08 calibration this tree was GROWN with (see
    # arborist.grow.ParkinsonParams) -- None (tree.parkinson_params
    # unset) for a tree grown before 2026-09-14 or built by hand.
    pp = getattr(tree, "parkinson_params", None)
    if pp is not None:
        f.attrs["parkinson_params.G0"] = float(pp.G0)
        f.attrs["parkinson_params.gamma1"] = float(pp.gamma1)
        f.attrs["parkinson_params.gamma2"] = float(pp.gamma2)
        f.attrs["parkinson_params.gamma3"] = float(pp.gamma3)

    # merger constraint the tree was grown with
    mc = getattr(tree, "merger_constraint", None)
    if mc is not None:
        f.attrs["constraint.satellite_mass"] = float(mc.satellite_mass)
        f.attrs["constraint.redshift"] = float(mc.redshift)
        f.attrs["constraint.n_pilot"] = int(mc.n_pilot)
        if mc.host_mass is not None:
            f.attrs["constraint.host_mass"] = float(mc.host_mass)
        sat = getattr(tree, "constrained_subhalo", None)
        if sat is not None:
            f.attrs["constraint.subhalo_index"] = tree.subhalos.index(sat)

    # concentration model the tree was grown with
    cc = getattr(tree, "concentration_config", None)
    if cc is not None:
        for name, value in vars(cc).items():
            f.attrs[f"concentration.{name}"] = value

    # Every evolution-physics free parameter this tree was EVOLVED
    # with -- arborist.config.PhysicsConfig, 2026-09-14 consolidation
    # (dynamical friction's beta_DF + every GvdBTidalTrack parameter,
    # in ONE object/block, replacing the earlier tidal_track.*/
    # dynamical_friction.* attrs written before that consolidation).
    # None if tree.evolve() was never called.
    phys = getattr(tree, "physics_config", None)
    if phys is not None:
        f.attrs["physics.beta_DF"] = float(phys.beta_DF)
        f.attrs["physics.A_tidal"] = float(phys.A_tidal)
        f.attrs["physics.alpha_mode"] = phys.alpha_mode
        f.attrs["physics.alpha_fixed"] = float(phys.alpha_fixed)
        f.attrs["physics.tidal_radius_choice"] = phys.tidal_radius_choice
        f.attrs["physics.merger_crit"] = float(phys.merger_crit)
        f.attrs["physics.coulomb_log_floor"] = (
            float("nan") if phys.coulomb_log_floor is None else float(phys.coulomb_log_floor))
        f.attrs["physics.release_rate"] = float(phys.release_rate)
        f.attrs["physics.release_on_host_termination"] = bool(phys.release_on_host_termination)
    # Tidal-radius floor evolve_tree used (SatGen's Rres).
    r_floor = getattr(tree, "tidal_radius_floor_kpc_h", None)
    if r_floor is not None:
        f.attrs["evolve.tidal_radius_floor_kpc_h"] = float(r_floor)


def run_attrs(tree: "Tree") -> dict:
    """The provenance attrs `save_tree` writes for `tree`, as a dict."""

    class _Sink:
        attrs: dict = {}

    sink = _Sink()
    sink.attrs = {}
    _write_run_attrs(sink, tree)
    return dict(sink.attrs)
