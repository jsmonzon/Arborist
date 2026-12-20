"""
arborist.io.hdf5
=================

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
    file `f`. Shared by `save_tree` and `save_snapshot`, so both files
    carry the same provenance.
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
        f.attrs["physics.min_tidal_radius_kpc_h"] = float(phys.min_tidal_radius_kpc_h)
        f.attrs["physics.tidal_radius_choice"] = phys.tidal_radius_choice
        f.attrs["physics.merger_crit"] = float(phys.merger_crit)
        f.attrs["physics.coulomb_log_floor"] = (
            float("nan") if phys.coulomb_log_floor is None else float(phys.coulomb_log_floor))
        f.attrs["physics.release_on_host_termination"] = bool(phys.release_on_host_termination)
    # Tidal-radius floor evolve_tree actually used (SatGen's Rres) --
    # physics.min_tidal_radius_kpc_h above is NOT what it uses.
    r_floor = getattr(tree, "tidal_radius_floor_kpc_h", None)
    if r_floor is not None:
        f.attrs["evolve.tidal_radius_floor_kpc_h"] = float(r_floor)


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


def save_snapshot(tree: "Tree", path: str, z: Optional[float] = None) -> int:
    """
    Write one flat, columnar HDF5 file holding every subhalo that is in
    the host at a single snapshot (default: the tree's final one, z0).
    Meant for analysis: one array per quantity, so a tree with ~1e5
    subhalos loads in well under a second, unlike the full tree file
    (one HDF5 group per subhalo).

    A subhalo is in the snapshot if its group has fallen into the host
    by then (`arborist.rings.host_entry_indices`) and it has not
    disrupted or merged by then -- the same rule as
    `arborist.projection.surface_density`. Positions are stitched into
    the host's frame with `Tree._stitched_trajectory` (the same
    positions the plotting functions use). Subhalos that are bound to
    the host but currently outside its virial radius (splashback) are
    kept and flagged.

    Syntax
    ------
        tree.evolve(...)
        n = save_snapshot(tree, "tree_z0.h5")          # final snapshot
        n = save_snapshot(tree, "tree_z1.h5", z=1.0)   # nearest snapshot to z=1

    Schema
    ------
    ::

        /   attrs: everything `save_tree` writes (seeds, cosmology,
                   resolution, physics, ...), plus
                   snapshot_redshift, snapshot_index (into host.redshift),
                   host_mass, host_rvir_kpc_h, host_concentration,
                   n_subhalos
        /subhalos   one entry per subhalo, all index-aligned:
            index                   int   subhalo's <index> in the full tree file
            parent_index            int   tree parent (-1 = host)
            current_host_index      int   what it orbits at this snapshot (-1 = host)
            order                   int   tree order (1 = fell straight into the host)
            dynamical_order         int   order of what it is bound to now
            position                (N,3) host-frame position [kpc/h]
            r                       float distance from the host centre [kpc/h]
            outside_rvir            bool  r > host virial radius (splashback)
            position_rel            (N,3) position relative to current host [kpc/h]
            velocity_rel            (N,3) velocity relative to current host [kpc/Gyr, physical]
            bound_mass              float bound mass at this snapshot [Msun/h]
            rmax, vmax, tidal_radius      stripped-profile state [kpc/h, kpc/Gyr, kpc/h]
            peak_mass               float max mass before or after infall [Msun/h]
            accretion_mass, accretion_redshift, accretion_concentration,
            accretion_redshift_proper     at accretion onto its own parent
                                          (_proper: when its order-1 ancestor
                                          fell into the host)
            artificial_disruption_mass    Green+21 stochastic threshold [Msun/h]
            artificially_disrupted  bool  bound_mass < artificial_disruption_mass here

    Returns
    -------
    int
        Number of subhalos written.
    """
    import h5py

    from arborist.core.subhalo import Status
    from arborist.rings import host_entry_indices, snapshot_indices

    host = tree.host
    z_grid = np.asarray(host.redshift, dtype=float)
    iz = int(snapshot_indices(tree, z_grid[0] if z is None else z)[0])
    z_snap = float(z_grid[iz])

    frames = tree._stitched_trajectory()  # raises if the tree was never evolved
    entry = host_entry_indices(tree)
    nodes = list(tree)  # topological: same <index> as save_tree
    index_of = {id(s): i for i, s in enumerate(nodes)}
    by_id = {id(s): s for s in nodes}

    cols = {k: [] for k in (
        "index", "parent_index", "current_host_index", "order", "dynamical_order",
        "position", "position_rel", "velocity_rel", "bound_mass", "rmax", "vmax",
        "tidal_radius", "peak_mass", "accretion_mass", "accretion_redshift",
        "accretion_concentration", "accretion_redshift_proper",
        "artificial_disruption_mass")}
    for x, y, zz, dyn_order, mass, sid in frames.get(iz, []):
        sub = by_id[sid]
        if iz > entry.get(sub, -1):
            continue  # its group has not joined the host yet
        bz = np.asarray(sub.bound_redshift_history, dtype=float)
        row = int(np.argmin(np.abs(bz - z_snap)))
        if row == len(bz) - 1 and sub.status is not Status.SURVIVING:
            continue  # disrupted or merged at this snapshot
        chi = int(sub.current_host_history[row])
        cols["index"].append(index_of[sid])
        cols["parent_index"].append(-1 if sub.parent is host else index_of[id(sub.parent)])
        cols["current_host_index"].append(chi)
        cols["order"].append(int(sub.order))
        cols["dynamical_order"].append(int(dyn_order))
        cols["position"].append((x, y, zz))
        cols["position_rel"].append(np.asarray(sub.position_history[row], dtype=float))
        cols["velocity_rel"].append(np.asarray(sub.velocity_history[row], dtype=float))
        cols["bound_mass"].append(float(sub.bound_mass_history[row]))
        for name in ("rmax", "vmax", "tidal_radius"):
            hist = getattr(sub, f"{name}_history", None)
            cols[name].append(float(hist[row]) if hist is not None and len(hist) > row else np.nan)
        pre = np.asarray(sub.mass_history if sub.mass_history is not None else [], dtype=float)
        cols["peak_mass"].append(float(max(pre.max() if pre.size else 0.0,
                                           np.nanmax(sub.bound_mass_history[: row + 1]))))
        cols["accretion_mass"].append(float(sub.accretion_mass))
        cols["accretion_redshift"].append(float(sub.accretion_redshift))
        acc_c = sub.accretion_concentration
        cols["accretion_concentration"].append(np.nan if acc_c is None else float(acc_c))
        cols["accretion_redshift_proper"].append(float(sub.z_acc_proper))
        m_ad = sub.artificial_disruption_mass
        cols["artificial_disruption_mass"].append(np.nan if m_ad is None else float(m_ad))

    n = len(cols["index"])
    int_cols = {"index", "parent_index", "current_host_index", "order", "dynamical_order"}
    arrays = {}
    for k, v in cols.items():
        if k in int_cols:
            arrays[k] = np.asarray(v, dtype=np.int64)
        elif k in ("position", "position_rel", "velocity_rel"):
            arrays[k] = np.asarray(v, dtype=float).reshape(n, 3)
        else:
            arrays[k] = np.asarray(v, dtype=float)

    host_pot = host.potential_at(z_snap)
    r_vir = float(host_pot.halo_radius)
    arrays["r"] = np.sqrt(np.sum(arrays["position"] ** 2, axis=1))
    arrays["outside_rvir"] = arrays["r"] > (1.0 + 1e-6) * r_vir
    with np.errstate(invalid="ignore"):
        arrays["artificially_disrupted"] = arrays["bound_mass"] < arrays["artificial_disruption_mass"]

    with h5py.File(path, "w") as f:
        _write_run_attrs(f, tree)
        f.attrs["snapshot_redshift"] = z_snap
        f.attrs["snapshot_index"] = iz
        f.attrs["host_mass"] = float(np.asarray(host.mass)[iz])
        f.attrs["host_rvir_kpc_h"] = r_vir
        hc = None if host.concentration is None else float(np.asarray(host.concentration)[iz])
        f.attrs["host_concentration"] = float("nan") if hc is None else hc
        f.attrs["n_subhalos"] = n
        g = f.create_group("subhalos")
        for k, v in arrays.items():
            g.create_dataset(k, data=v)
    log.info(f"saved z={z_snap:.3f} snapshot to {path} ({n} subhalos)")
    return n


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
                min_tidal_radius_kpc_h=float(f.attrs["physics.min_tidal_radius_kpc_h"]),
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

            index_to_subhalo[idx] = sub

    log.info("loaded tree from %s (%d subhalos)", path, len(index_to_subhalo))
    if constrained_index is not None:
        tree.constrained_subhalo = tree.subhalos[constrained_index]
    return tree
