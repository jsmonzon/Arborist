"""
arborist.io.rings
==================

The full tree: its HDF5 file (`save_tree`, `load_tree`, behind
`Tree.save` and `Tree.load`) and readers for the histories it holds
(`host_growth_track`, `subhalo_growth_track`, `formation_redshift`,
`splashback_mass`, `direct_subhalo_mass`, `snapshot_indices`, `host_entry_indices`). Rings are
the whole history; `arborist.io.canopy` is one snapshot of it, lighter
and faster to load.

Native HDF5 read/write for `Tree`. Design goals, from the Arborist
planning discussion:

    - ONE file per tree, always -- no separate "unevolved" and "_evo"
      copies the way SatGen's `jsm_SubEvo.py` writes ``tree_N.npz``
      and ``tree_N_evo.npz`` side by side. Calling `Tree.evolve()`
      mutates the in-memory tree; saving after that overwrites the
      same file.
    - Self-documenting: resolution parameters, the random seeds used to
      grow the tree (`seed`), evolve it (`evolve_seed`), and artificially
      disrupt it (`ad_seed`), and the cosmology/target_mass/z0/zmax
      needed by `Tree.regrow()` are all written as file-level attrs, so
      a saved tree always records what was truncated and how to
      reproduce its unevolved skeleton deterministically, instead of
      needing that skeleton persisted separately.
    - Native structure, not padded arrays: each subhalo is its own HDF5
      group, holding only its own lifetime-length time series (no
      ``-99``-padded ``(Nmax, Nz)`` arrays, no dead rows).

Scope (one file per tree; a columnar format for saving thousands of
trees in one file is not implemented): this round-trips every bookkeeping field on `Tree`/
`Host`/`Subhalo` -- structure, status, mass histories (both pre-infall
`mass_history` and post-infall `bound_mass_history`), the full post-
infall PHASE-SPACE trajectory (`position_history`/`velocity_history`/
`current_host_history`/`dynamical_order_history` --
see `Subhalo`'s class docstring), and the final bound-fraction/rmax/
Vmax of each subhalo's tidal track -- but does NOT reconstruct LIVE
`Orbit`/`Green` objects on `load_tree`. A loaded `Subhalo.orbit`/
`.potential` are `None` even for a tree that was evolved before saving
(use `Tree.reconstruct_potential` to rebuild a `Green` profile at any
recorded step from persisted data instead); `load_tree` is for
analysis/plotting a tree's recorded trajectory, not for resuming
`Tree.evolve()` mid-run on a loaded tree. (Re-growing via `Tree.
regrow()` + a fresh `Tree.evolve()` call remains the way to get a
live tree back.)

Schema
------
::

    /                       (attrs: seed, evolve_seed, ad_seed, arborist_version,
                             target_mass, z0, zmax,
                             cosmology_h, cosmology_Om0, cosmology_Ob0,
                             cosmology_sigma8, cosmology_ns,
                             resolution.leaf_mass_resolution,
                             resolution.disruption_mass_resolution,
                             resolution.spatial_resolution_kpc_h,
                             resolution.max_branches,
                             parkinson_params.* (grow-time, omitted if
                             tree.parkinson_params is unset),
                             concentration.* (grow-time concentration
                             model, arborist.concentration.
                             ConcentrationConfig),
                             physics.* (evolve-time -- EVERY free
                             parameter of the dynamical-friction/tidal-
                             stripping physics, arborist.config.
                             PhysicsConfig, omitted if
                             tree.physics_config is unset))
    /host                   (attrs: z0_mass)
        redshift, cosmic_time, mass, concentration    (datasets;
                                                        concentration
                                                        omitted if None)
    /subhalos/<index>       (attrs: order, status, termination_reason,
                             parent_index, current_host_index,
                             accretion_redshift, accretion_mass,
                             accretion_concentration,
                             accretion_redshift_proper (the order-1
                             ancestor's OWN accretion_redshift, i.e.
                             when this subhalo's lineage actually fell
                             into the Host, as opposed to when it first
                             became a subhalo of its own immediate
                             parent -- equal to accretion_redshift
                             itself for an order-1 subhalo; see
                             Subhalo.z_acc_proper's docstring), n_jump,
                             final_bound_mass, final_bound_fraction,
                             final_rmax_kpc_h, final_vmax_kpc_per_gyr,
                             final_r_peri_kpc_h, final_r_apo_kpc_h --
                             see Subhalo.final_r_peri/final_r_apo's
                             docstring for exactly which moment these
                             are measured at; NaN if never evolved or
                             if the pericenter/apocenter root-find
                             didn't converge)
        mass_history, redshift_history, concentration_history   (pre-
                             infall, from arborist.grow -- concentration_
                             history omitted if None/empty)
        phase_space_coords  (initial, at-accretion cylindrical state)
        bound_mass_history, bound_redshift_history               (post-
                             infall, from Tree.evolve() -- omitted if
                             evolve() was never run on this subhalo)
        rmax_history, vmax_history, tidal_radius_history         (stripped-
                             profile state per step, index-aligned with
                             bound_mass_history -- written by
                             arborist.evolve.evolve_tree only)
        position_history, velocity_history, current_host_history,
        dynamical_order_history                                  (post-
                             infall PHASE-SPACE trajectory, index-
                             aligned 1:1 with bound_mass_history/
                             bound_redshift_history, from Tree.evolve()
                             -- omitted under the
                             same condition as bound_mass_history.
                             current_host_history uses the SAME
                             topological indexing as current_host_index
                             above, just one value per recorded step)

`<index>` is an integer assigned in `Tree.__iter__`'s topological
(parent-before-child) order at save time -- `parent_index`/
`current_host_index` are `-1` when the parent/current host is the
`Host` itself (order-1 subhalos, or anything released all the way back
to the host), otherwise another subhalo's `<index>`. Because indices
are assigned topologically, `parent_index` (and `current_host_index`,
since a subhalo can only currently orbit something that was itself
accreted no later) always refers to an index written earlier in the
file, which is what lets `load_tree` reconstruct the graph with a
single forward pass over increasing index.
"""


from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np

from arborist.config import ResolutionConfig, get_logger
from arborist.core.subhalo import Status
from arborist.io.hdf5 import _nan_to_none, _write_run_attrs, run_attrs  # noqa: F401

if TYPE_CHECKING:
    from arborist.core.tree import Tree

log = get_logger(__name__)


# ---------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------

def save_tree(tree: "Tree", path: str) -> None:
    """
    Write `tree` to a single HDF5 file at `path`, per the schema
    documented in this module's docstring. Overwrites `path` if it
    already exists (this is also what makes calling `Tree.save()`
    again after `Tree.evolve()` "just work" -- there is deliberately
    no separate evolved-tree file).
    """
    import h5py

    from arborist.core.host import Host
    from arborist.core.subhalo import Subhalo

    host = tree.host

    with h5py.File(path, "w") as f:
        _write_run_attrs(f, tree)

        g_host = f.create_group("host")
        g_host.attrs["z0_mass"] = host.z0_mass
        g_host.create_dataset("redshift", data=host.redshift)
        g_host.create_dataset("cosmic_time", data=host.cosmic_time)
        g_host.create_dataset("mass", data=host.mass)
        if host.concentration is not None:
            g_host.create_dataset("concentration", data=host.concentration)

        subhalos = list(tree)  # Tree.__iter__: topological, parent-before-child
        index_of = {sub: i for i, sub in enumerate(subhalos)}

        g_subhalos = f.create_group("subhalos")
        for sub, idx in index_of.items():
            g = g_subhalos.create_group(str(idx))
            g.attrs["order"] = int(sub.order)
            g.attrs["status"] = sub.status.name
            g.attrs["termination_reason"] = sub.termination_reason or ""
            g.attrs["parent_index"] = (
                -1 if sub.parent is host else index_of[sub.parent]
            )
            g.attrs["current_host_index"] = (
                -1 if sub.current_host is host else index_of[sub.current_host]
            )
            g.attrs["accretion_redshift"] = sub.accretion_redshift
            g.attrs["accretion_mass"] = sub.accretion_mass
            g.attrs["accretion_concentration"] = sub.accretion_concentration
            g.attrs["accretion_redshift_proper"] = sub.z_acc_proper
            g.attrs["n_jump"] = int(sub.n_jump)
            g.attrs["artificially_disrupted"] = bool(sub.artificially_disrupted)
            g.attrs["artificial_disruption_mass"] = (
                float("nan") if sub.artificial_disruption_mass is None
                else float(sub.artificial_disruption_mass)
            )
            g.attrs["artificial_disruption_redshift"] = (
                float("nan") if sub.artificial_disruption_redshift is None
                else float(sub.artificial_disruption_redshift)
            )

            if sub.potential is not None:
                g.attrs["final_bound_mass"] = float(sub.potential.Mh)
                g.attrs["final_bound_fraction"] = float(sub.potential.fb)
                g.attrs["final_rmax_kpc_h"] = float(sub.potential.rmax)
                g.attrs["final_vmax_kpc_per_gyr"] = float(sub.potential.Vmax)

            # Persisted (r_peri, r_apo) -- see Subhalo.final_r_peri's
            # docstring for exactly which moment these were frozen at
            # (Tree.evolve() sets them; NOT recomputed here from
            # sub.orbit, which would reintroduce the exact live-
            # reference aliasing problem final_r_peri/final_r_apo were
            # added to avoid -- see that docstring).
            g.attrs["final_r_peri_kpc_h"] = (
                float("nan") if sub.final_r_peri is None else float(sub.final_r_peri)
            )
            g.attrs["final_r_apo_kpc_h"] = (
                float("nan") if sub.final_r_apo is None else float(sub.final_r_apo)
            )

            if sub.mass_history is not None:
                g.create_dataset("mass_history", data=sub.mass_history)
            if sub.redshift_history is not None:
                g.create_dataset("redshift_history", data=sub.redshift_history)
            if sub.concentration_history is not None and len(sub.concentration_history) > 0:
                g.create_dataset("concentration_history", data=sub.concentration_history)
            if sub.phase_space_coords is not None:
                g.create_dataset("phase_space_coords", data=sub.phase_space_coords)
            if sub.bound_mass_history is not None:
                g.create_dataset("bound_mass_history", data=sub.bound_mass_history)
            if sub.bound_redshift_history is not None:
                g.create_dataset("bound_redshift_history", data=sub.bound_redshift_history)
            if sub.position_history is not None:
                g.create_dataset("position_history", data=sub.position_history)
            if sub.velocity_history is not None:
                g.create_dataset("velocity_history", data=sub.velocity_history)
            if sub.current_host_history is not None:
                g.create_dataset("current_host_history", data=sub.current_host_history)
            if sub.dynamical_order_history is not None:
                g.create_dataset("dynamical_order_history", data=sub.dynamical_order_history)
            for name in ("rmax_history", "vmax_history", "tidal_radius_history"):
                if getattr(sub, name, None) is not None:
                    g.create_dataset(name, data=getattr(sub, name))

    log.info("saved tree to %s (%d subhalos)", path, len(subhalos))


def load_tree(path: str) -> "Tree":
    """
    Read a `Tree` back from an HDF5 file written by `save_tree`. See
    this module's docstring for what is and isn't reconstructed
    (notably: `Subhalo.orbit`/`.potential` are left `None` -- this is
    for analysis, not resuming `Tree.evolve()` mid-run).
    """
    import h5py

    from arborist.core.host import Host
    from arborist.core.subhalo import Status, Subhalo
    from arborist.core.tree import Tree
    from arborist.cosmology import build_cosmology

    with h5py.File(path, "r") as f:
        seed = int(f.attrs["seed"])
        seed = None if seed == -1 else seed
        evolve_seed = int(f.attrs["evolve_seed"])
        evolve_seed = None if evolve_seed == -1 else evolve_seed
        # .get(..., -1): backward-compatible for files saved before
        # ad_seed existed (2026-09-18) -- such files load with it unset.
        ad_seed = int(f.attrs.get("ad_seed", -1))
        ad_seed = None if ad_seed == -1 else ad_seed
        target_mass = float(f.attrs["target_mass"])
        target_mass = None if np.isnan(target_mass) else target_mass
        z0 = float(f.attrs["z0"])
        z0 = None if np.isnan(z0) else z0
        zmax = float(f.attrs["zmax"])
        zmax = None if np.isnan(zmax) else zmax

        cosmology_h = float(f.attrs["cosmology_h"])
        cosmology = None
        if not np.isnan(cosmology_h):
            cosmology = build_cosmology(
                h=cosmology_h,
                Om0=float(f.attrs["cosmology_Om0"]),
                Ob0=float(f.attrs["cosmology_Ob0"]),
                sigma8=float(f.attrs["cosmology_sigma8"]),
                ns=float(f.attrs["cosmology_ns"]),
            )

        resolution = ResolutionConfig(
            leaf_mass_resolution=float(f.attrs["resolution.leaf_mass_resolution"]),
            disruption_mass_resolution=float(f.attrs["resolution.disruption_mass_resolution"]),
            relative_disruption_fraction=_nan_to_none(
                f.attrs.get("resolution.relative_disruption_fraction", float("nan"))),
            spatial_resolution_kpc_h=float(f.attrs["resolution.spatial_resolution_kpc_h"]),
            max_branches=int(f.attrs["resolution.max_branches"]),
        )

        # .get(...)-with-default throughout this block: backward-
        # compatible for files saved before these were recorded
        # (2026-09-14) -- such files simply load with these left unset
        # (None), same as a tree that was never grown/evolved this way.
        parkinson_params = None
        if "parkinson_params.G0" in f.attrs:
            from arborist.grow import ParkinsonParams

            parkinson_params = ParkinsonParams(
                G0=float(f.attrs["parkinson_params.G0"]),
                gamma1=float(f.attrs["parkinson_params.gamma1"]),
                gamma2=float(f.attrs["parkinson_params.gamma2"]),
                gamma3=float(f.attrs["parkinson_params.gamma3"]),
            )

        concentration_config = None
        if "concentration.model" in f.attrs:
            from arborist.concentration import ConcentrationConfig

            fields = {k.split(".", 1)[1]: f.attrs[k] for k in f.attrs
                      if k.startswith("concentration.")}
            fields = {k: (str(v) if isinstance(v, (str, bytes, np.str_)) else float(v))
                      for k, v in fields.items()}
            concentration_config = ConcentrationConfig(**fields)

        physics_config = None
        if "physics.beta_DF" in f.attrs:
            from arborist.config import PhysicsConfig

            physics_config = PhysicsConfig(
                beta_DF=float(f.attrs["physics.beta_DF"]),
                A_tidal=float(f.attrs["physics.A_tidal"]),
                alpha_mode=str(f.attrs["physics.alpha_mode"]),
                alpha_fixed=float(f.attrs["physics.alpha_fixed"]),
                tidal_radius_choice=str(f.attrs["physics.tidal_radius_choice"]),
                # .get(...)-with-default: backward-compatible for files
                # saved before the merge flag existed (2026-09-14).
                merger_crit=float(f.attrs.get("physics.merger_crit", -2.0)),
                # Files saved before these existed were evolved with
                # SatGen's behaviour (unclamped, no release on termination).
                coulomb_log_floor=_nan_to_none(f.attrs.get("physics.coulomb_log_floor", float("nan"))),
                release_on_host_termination=bool(
                    f.attrs.get("physics.release_on_host_termination", False)),
            )

        g_host = f["host"]
        host = Host(
            redshift=g_host["redshift"][()],
            cosmic_time=g_host["cosmic_time"][()],
            mass=g_host["mass"][()],
            concentration=g_host["concentration"][()] if "concentration" in g_host else None,
            cosmology=cosmology,
        )

        tree = Tree(host, resolution=resolution, seed=seed)
        tree.cosmology = cosmology
        tree.target_mass = target_mass
        tree.z0 = z0
        tree.zmax = zmax
        tree.evolve_seed = evolve_seed
        tree.ad_seed = ad_seed
        tree.parkinson_params = parkinson_params
        tree.concentration_config = concentration_config
        tree.merger_constraint = None
        tree.constrained_subhalo = None
        constrained_index = None
        if "constraint.satellite_mass" in f.attrs:
            from arborist.constraints import MergerConstraint

            tree.merger_constraint = MergerConstraint(
                satellite_mass=float(f.attrs["constraint.satellite_mass"]),
                redshift=float(f.attrs["constraint.redshift"]),
                host_mass=(float(f.attrs["constraint.host_mass"])
                           if "constraint.host_mass" in f.attrs else None),
                n_pilot=int(f.attrs.get("constraint.n_pilot", 400)),
            )
            constrained_index = (int(f.attrs["constraint.subhalo_index"])
                                 if "constraint.subhalo_index" in f.attrs else None)
        tree.physics_config = physics_config
        _floor = f.attrs.get("evolve.tidal_radius_floor_kpc_h")
        tree.tidal_radius_floor_kpc_h = None if _floor is None else float(_floor)

        g_subhalos = f["subhalos"]
        # Group keys are the string form of the topologically-assigned
        # save-time index -- sort numerically so every subhalo is
        # created (and added to the tree, wiring parent -> child) only
        # after its own parent already exists, in one forward pass.
        indices = sorted(int(k) for k in g_subhalos.keys())

        index_to_subhalo = {}
        for idx in indices:
            g = g_subhalos[str(idx)]
            sub = Subhalo(
                accretion_redshift=float(g.attrs["accretion_redshift"]),
                accretion_mass=float(g.attrs["accretion_mass"]),
                accretion_concentration=float(g.attrs["accretion_concentration"]),
                phase_space_coords=(
                    g["phase_space_coords"][()] if "phase_space_coords" in g else None
                ),
            )
            parent_index = int(g.attrs["parent_index"])
            parent_node = host if parent_index == -1 else index_to_subhalo[parent_index]
            tree.add_subhalo(sub, parent=parent_node)

            current_host_index = int(g.attrs["current_host_index"])
            sub.current_host = (
                host if current_host_index == -1 else index_to_subhalo[current_host_index]
            )

            sub.status = Status[g.attrs["status"]]
            termination_reason = g.attrs["termination_reason"]
            sub.termination_reason = termination_reason or None
            # .get(..., 0): backward-compatible default for files saved
            # before n_jump existed (2026-09-11).
            sub.n_jump = int(g.attrs.get("n_jump", 0))
            # .get(...)-with-default throughout: backward-compatible for
            # files saved before the artificial-disruption flag existed
            # (2026-09-14) -- such files simply load as "pass not run yet".
            sub.artificially_disrupted = bool(g.attrs.get("artificially_disrupted", False))
            _adm = float(g.attrs.get("artificial_disruption_mass", float("nan")))
            sub.artificial_disruption_mass = None if np.isnan(_adm) else _adm
            _adz = float(g.attrs.get("artificial_disruption_redshift", float("nan")))
            sub.artificial_disruption_redshift = None if np.isnan(_adz) else _adz

            # .get(...)-with-default: backward-compatible for files saved
            # before final_r_peri/final_r_apo existed.
            _frp = float(g.attrs.get("final_r_peri_kpc_h", float("nan")))
            sub.final_r_peri = None if np.isnan(_frp) else _frp
            _fra = float(g.attrs.get("final_r_apo_kpc_h", float("nan")))
            sub.final_r_apo = None if np.isnan(_fra) else _fra

            if "mass_history" in g:
                sub.mass_history = g["mass_history"][()]
            if "redshift_history" in g:
                sub.redshift_history = g["redshift_history"][()]
            if "concentration_history" in g:
                sub.concentration_history = g["concentration_history"][()]
            if "bound_mass_history" in g:
                sub.bound_mass_history = g["bound_mass_history"][()]
            if "bound_redshift_history" in g:
                sub.bound_redshift_history = g["bound_redshift_history"][()]
            # `in g` throughout: backward-compatible for files saved
            # before the persisted trajectory existed (2026-09-14) --
            # such files simply load with these unset (None), same as
            # a subhalo evolve() was never run on.
            if "position_history" in g:
                sub.position_history = g["position_history"][()]
            if "velocity_history" in g:
                sub.velocity_history = g["velocity_history"][()]
            if "current_host_history" in g:
                sub.current_host_history = g["current_host_history"][()]
            if "dynamical_order_history" in g:
                sub.dynamical_order_history = g["dynamical_order_history"][()]
            for name in ("rmax_history", "vmax_history", "tidal_radius_history"):
                if name in g:
                    setattr(sub, name, g[name][()])
            # The step a subhalo is disrupted or merges on has NaN position
            # and velocity. Older files hold SatGen's disruption placeholder
            # (or the merger position) there; read them the same way.
            if (sub.status in (Status.DISRUPTED, Status.MERGED)
                    and sub.position_history is not None and len(sub.position_history)):
                sub.position_history = np.array(sub.position_history, dtype=float)
                sub.position_history[-1] = np.nan
                if sub.velocity_history is not None and len(sub.velocity_history):
                    sub.velocity_history = np.array(sub.velocity_history, dtype=float)
                    sub.velocity_history[-1] = np.nan

            index_to_subhalo[idx] = sub

    log.info("loaded tree from %s (%d subhalos)", path, len(index_to_subhalo))
    if constrained_index is not None:
        tree.constrained_subhalo = tree.subhalos[constrained_index]
    return tree


# ---------------------------------------------------------------------
# Histories
# ---------------------------------------------------------------------

def snapshot_indices(tree: Tree, redshifts) -> np.ndarray:
    """Index of the host snapshot nearest to each of `redshifts`."""
    grid = np.asarray(tree.host.redshift, dtype=float)
    return np.argmin(np.abs(grid[None, :] - np.atleast_1d(redshifts)[:, None]), axis=1)


def host_entry_indices(tree: Tree) -> dict:
    """
    When each evolved subhalo became part of the host's mass.

    Returns ``{subhalo: iz}``: the subhalo is inside the host's mass at
    snapshots ``<= iz`` (later times). A higher-order subhalo enters with
    its order-1 ancestor. The mass history at an accretion snapshot still
    excludes the halo being accreted, and can lag one snapshot further
    because it is sampled on a coarser grid than it was drawn on; a
    subhalo counts from the first later snapshot by which the host has
    grown by at least its mass (one or two steps).
    """
    mass = np.asarray(tree.host.mass, dtype=float)
    evolved = [s for s in tree if s.bound_redshift_history is not None]  # parents first
    if not evolved:
        raise RuntimeError("this needs an evolved tree -- call tree.evolve() first")
    accretion = snapshot_indices(tree, [s.bound_redshift_history[0] for s in evolved])
    entry = {}
    for s, iz in zip(evolved, accretion):
        iz = int(iz)
        if s.parent is tree.host:
            grown = iz >= 1 and mass[iz - 1] - mass[iz] >= s.accretion_mass
            entry[s] = iz - 1 if grown else iz - 2
        else:
            entry[s] = min(iz - 1, entry.get(s.parent, -1))
    return entry


def splashback_mass(tree: Tree) -> np.ndarray:
    """
    Bound mass [Msun/h] outside the host's virial radius in subhalos that
    have entered the host, at every host snapshot. Needs an evolved tree.

    Every subhalo counts by its own position, with its smooth mass (its
    bound mass minus that of the subhalos directly nested in it), so
    nothing is counted twice.
    """
    entry = host_entry_indices(tree)
    nodes = list(tree)  # topological order, as in current_host_history
    by_id = {id(s): s for s in nodes}
    row_of = {s: {int(iz): k for k, iz in enumerate(snapshot_indices(tree, s.bound_redshift_history))}
              for s in entry}

    def in_host(s, iz):
        ended = s.status is not Status.SURVIVING and row_of[s].get(iz) == len(s.bound_mass_history) - 1
        return iz <= entry[s] and iz in row_of[s] and not ended

    outside = np.zeros(len(tree.host.redshift))
    for iz, frame in tree._stitched_trajectory().items():
        is_out = {by_id[sid] for sid in tree._outside_rvir(iz, frame)}
        if not is_out:
            continue
        for _, _, _, _, mass, sid in frame:
            s = by_id[sid]
            if not in_host(s, iz):
                continue
            holder = s  # the nearest subhalo whose mass includes this one's
            while True:
                rows = row_of[holder]
                k = rows.get(iz, len(holder.bound_mass_history) - 1)
                index = int(holder.current_host_history[k])
                if index == -1:
                    holder = None
                    break
                holder = nodes[index]
                if in_host(holder, iz):
                    break
            outside[iz] += mass * (float(s in is_out) - float(holder in is_out))
    return outside


def direct_subhalo_mass(tree: Tree) -> np.ndarray:
    """
    Bound mass [Msun/h] in subhalos orbiting the host directly, at every
    host snapshot. Needs an evolved tree.

    A subhalo counts at a snapshot if it has entered the host's mass
    (`host_entry_indices`), still exists there (not the step it was
    disrupted or merged on) and its host at that snapshot is the main
    host, so a subhalo released from its own host counts from then on.
    Masses are inclusive, so each direct subhalo's bound mass already
    holds the subhalos inside it and nothing is counted twice; subhalos
    outside the virial radius (splashback) count too, as the host's mass
    includes them. ``tree.host.mass - direct_subhalo_mass(tree)`` is the
    mass of the smooth host.
    """
    entry = host_entry_indices(tree)
    direct = np.zeros(len(tree.host.redshift))
    for s in entry:
        rows = {int(iz): k for k, iz in enumerate(snapshot_indices(tree, s.bound_redshift_history))}
        last = len(s.bound_mass_history) - 1
        for iz, k in rows.items():
            if iz > entry[s] or int(s.current_host_history[k]) != -1:
                continue
            if k == last and s.status is not Status.SURVIVING:
                continue  # the step it ends on: gone
            direct[iz] += float(s.bound_mass_history[k])
    return direct


def host_growth_track(tree: Tree, splashback: bool = True):
    """
    The host's own mass-accretion history.

    Parameters
    ----------
    tree : Tree
    splashback : bool
        True (default): the merger tree's own history, which includes
        everything the host ever accreted. False: leave out subhalos that
        are outside the virial radius at each snapshot (`splashback_mass`;
        needs an evolved tree).

    Returns
    -------
    redshift, mass : ndarray
        The host's redshift grid and its mass [Msun/h] at each point
        (``NaN`` past the host's own leaf redshift).
    """
    if splashback:
        return tree.host.redshift, tree.host.mass
    return tree.host.redshift, tree.host.mass - splashback_mass(tree)


def subhalo_growth_track(subhalo):
    """
    One subhalo's own pre-infall mass-accretion history (its
    `mass_history`/`redshift_history`, as grown by `arborist.grow` --
    see that module's docstring for what this does and doesn't include
    once `Tree.evolve()` exists).

    Returns
    -------
    redshift, mass : ndarray
    """
    return subhalo.redshift_history, subhalo.mass_history


def formation_redshift(tree: Tree, fraction: float = 0.5, splashback: bool = True) -> float:
    """
    The redshift at which the host's main-branch mass first reached
    `fraction` of its z=0 mass (default: the half-mass / "formation"
    redshift, z_50). `splashback` is passed to `host_growth_track`.
    """
    redshift, mass = host_growth_track(tree, splashback=splashback)
    valid = ~np.isnan(mass)
    redshift, mass = redshift[valid], mass[valid]
    target = fraction * mass[0]
    # The history without splashback subhalos is not monotonic: take the
    # earliest crossing, then whichever snapshot around it is closer.
    first = int(np.flatnonzero(mass >= target)[-1])
    around = np.arange(first, min(first + 2, len(mass)))
    return float(redshift[around[np.argmin(np.abs(mass[around] - target))]])
