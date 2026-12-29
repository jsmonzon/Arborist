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
    - One compressed array per quantity, for the whole tree. Histories
      are joined end to end, each subhalo contributing only its own
      lifetime (no ``-99``-padded ``(Nmax, Nz)`` arrays, no dead rows), and
      `offsets` says where each one starts.
    - Histories in single precision by default (relative rounding 6e-8,
      far below the 1e-5 tolerance of the orbits), or in double with
      ``precision="double"``. The host's history and the one-per-subhalo
      numbers are always double. Everything is double again once loaded.

Scope (one file per tree): this round-trips every bookkeeping field on `Tree`/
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

    /                       (attrs: precision, seed, evolve_seed, ad_seed,
                             arborist_version,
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
    /subhalos               (every dataset has one row per subhalo, in
                             index order, except the histories)
        order, status, termination_reason, parent_index,
        current_host_index, accretion_redshift, accretion_mass,
        accretion_concentration, accretion_redshift_proper (the order-1
        ancestor's OWN accretion_redshift, i.e. when this subhalo's
        lineage actually fell into the Host; equal to accretion_redshift
        for an order-1 subhalo, see Subhalo.z_acc_proper), n_jump,
        artificially_disrupted, artificial_disruption_mass,
        artificial_disruption_redshift, final_bound_mass,
        final_bound_fraction, final_rmax_kpc_h, final_vmax_kpc_per_gyr,
        final_r_peri_kpc_h, final_r_apo_kpc_h (see Subhalo.final_r_peri
        for which moment these are measured at). NaN where a value does
        not exist (never evolved, no root found, ...).
        phase_space_coords  (n, 6): the state at accretion, cylindrical
    /subhalos               histories: the subhalos' own arrays joined end
                             to end; a history no subhalo has is left out
        mass_history, redshift_history, concentration_history   (pre-
                             infall, from arborist.grow)
        bound_mass_history, bound_redshift_history,
        position_history, velocity_history, current_host_history,
        dynamical_order_history, rmax_history, vmax_history,
        tidal_radius_history (post-infall, from Tree.evolve(), index-
                             aligned with each other within a subhalo)
    /subhalos/offsets/<history>   (n + 1,): subhalo i's part of <history>
                             is rows offsets[i] to offsets[i + 1]. Empty if
                             the subhalo has none.

The index of a subhalo is its place in `Tree.__iter__`'s topological
(parent-before-child) order at save time. `parent_index`,
`current_host_index` and `current_host_history` are `-1` for the `Host`
itself, otherwise another subhalo's index. A parent always comes before
its children, which lets `load_tree` rebuild the graph in one pass.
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

#: Per-subhalo numbers in the file -> attribute of `Subhalo` (NaN if None).
_SCALARS = {
    "accretion_redshift": "accretion_redshift",
    "accretion_mass": "accretion_mass",
    "accretion_concentration": "accretion_concentration",
    "accretion_redshift_proper": "z_acc_proper",
    "artificial_disruption_mass": "artificial_disruption_mass",
    "artificial_disruption_redshift": "artificial_disruption_redshift",
    "final_r_peri_kpc_h": "final_r_peri",
    "final_r_apo_kpc_h": "final_r_apo",
}
#: Per-subhalo numbers in the file -> attribute of its `Green` potential.
_FINAL = {"final_bound_mass": "Mh", "final_bound_fraction": "fb",
          "final_rmax_kpc_h": "rmax", "final_vmax_kpc_per_gyr": "Vmax"}
#: Histories: one array per subhalo, joined end to end in the file.
_HISTORIES = (
    "mass_history", "redshift_history", "concentration_history",
    "bound_mass_history", "bound_redshift_history", "position_history", "velocity_history",
    "current_host_history", "dynamical_order_history",
    "rmax_history", "vmax_history", "tidal_radius_history",
)


#: `precision` argument of the save functions -> float type in the file.
PRECISION = {"single": np.float32, "double": np.float64}


def _float_type(precision: str):
    if precision not in PRECISION:
        raise ValueError(f"precision must be 'single' or 'double', got {precision!r}")
    return PRECISION[precision]


def _write(group, name: str, data: np.ndarray, float_type=np.float64) -> None:
    """One compressed dataset; floats are stored as `float_type`."""
    if data.dtype.kind == "f":
        data = data.astype(float_type)
    # HDF5 cannot compress an empty dataset
    options = dict(compression="gzip", compression_opts=4, shuffle=True) if data.size else {}
    group.create_dataset(name, data=data, **options)


def _read_subhalos(g):
    """Yield one dict per subhalo, in index order: its numbers, and the
    histories it has."""
    offsets = {name: g["offsets"][name][()] for name in g["offsets"]} if "offsets" in g else {}
    data = {name: g[name][()] for name in g if name != "offsets"}
    text = {name: data.pop(name).astype(str) for name in ("status", "termination_reason")}
    for name in offsets:                     # back to NumPy's default types
        data[name] = data[name].astype(float if data[name].dtype.kind == "f" else int)
    for i in range(len(data["order"])):
        row = {name: str(values[i]) for name, values in text.items()}
        for name, values in data.items():
            if name not in offsets:
                row[name] = values[i]
            elif offsets[name][i + 1] > offsets[name][i]:
                row[name] = values[offsets[name][i]:offsets[name][i + 1]].copy()
        if np.all(np.isnan(row["phase_space_coords"])):
            del row["phase_space_coords"]
        yield row


def save_tree(tree: "Tree", path: str, precision: str = "single") -> None:
    """
    Write `tree` to a single HDF5 file at `path`, per the schema
    documented in this module's docstring. `precision` is that of the
    histories, "single" (default) or "double". Overwrites `path` if it
    already exists (this is also what makes calling `Tree.save()`
    again after `Tree.evolve()` "just work" -- there is deliberately
    no separate evolved-tree file).
    """
    import h5py

    from arborist.core.host import Host
    from arborist.core.subhalo import Subhalo

    host = tree.host
    float_type = _float_type(precision)

    with h5py.File(path, "w") as f:
        _write_run_attrs(f, tree)
        f.attrs["precision"] = precision

        g_host = f.create_group("host")
        g_host.attrs["z0_mass"] = host.z0_mass
        g_host.create_dataset("redshift", data=host.redshift)
        g_host.create_dataset("cosmic_time", data=host.cosmic_time)
        g_host.create_dataset("mass", data=host.mass)
        if host.concentration is not None:
            g_host.create_dataset("concentration", data=host.concentration)

        subhalos = list(tree)  # Tree.__iter__: topological, parent-before-child
        index_of = {sub: i for i, sub in enumerate(subhalos)}
        index_of[host] = -1
        g = f.create_group("subhalos")

        def column(name, values, dtype=float):
            _write(g, name, np.array(values, dtype=dtype))

        def number(value):
            return np.nan if value is None else float(value)

        column("order", [s.order for s in subhalos], np.int32)
        column("status", [s.status.name for s in subhalos], "S10")
        column("termination_reason", [s.termination_reason or "" for s in subhalos], "S")
        column("parent_index", [index_of[s.parent] for s in subhalos], np.int32)
        column("current_host_index", [index_of[s.current_host] for s in subhalos], np.int32)
        column("n_jump", [s.n_jump for s in subhalos], np.int32)
        column("artificially_disrupted", [s.artificially_disrupted for s in subhalos], bool)
        for name, attribute in _SCALARS.items():
            column(name, [number(getattr(s, attribute)) for s in subhalos])
        # the potential's state at the end of the evolution (or as last loaded)
        for name, attribute in _FINAL.items():
            column(name, [number(getattr(s.potential, attribute)) if s.potential is not None else np.nan
                          for s in subhalos])
        no_state = np.full(6, np.nan)
        column("phase_space_coords", [no_state if s.phase_space_coords is None else s.phase_space_coords
                                      for s in subhalos] or np.empty((0, 6)))
        for name in _HISTORIES:
            parts = [getattr(s, name, None) for s in subhalos]
            lengths = [0 if x is None else len(x) for x in parts]
            if not any(lengths):
                continue
            joined = np.concatenate([np.asarray(x) for x, n in zip(parts, lengths) if n])
            if joined.dtype.kind in "iu":
                joined = joined.astype(np.int32)
            _write(g, name, joined, float_type)
            _write(g, f"offsets/{name}", np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64))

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
        ad_seed = int(f.attrs["ad_seed"])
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
            relative_disruption_fraction=_nan_to_none(f.attrs["resolution.relative_disruption_fraction"]),
            spatial_resolution_kpc_h=float(f.attrs["resolution.spatial_resolution_kpc_h"]),
            max_branches=int(f.attrs["resolution.max_branches"]),
        )

        # Missing for a tree that was not grown by `grow_tree` or not evolved.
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
                merger_crit=float(f.attrs["physics.merger_crit"]),
                coulomb_log_floor=_nan_to_none(f.attrs["physics.coulomb_log_floor"]),
                release_rate=float(f.attrs.get("physics.release_rate", 1.0)),  # not in the EPS runs of 2026-12-29
                release_on_host_termination=bool(f.attrs["physics.release_on_host_termination"]),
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
                n_pilot=int(f.attrs["constraint.n_pilot"]),
            )
            constrained_index = (int(f.attrs["constraint.subhalo_index"])
                                 if "constraint.subhalo_index" in f.attrs else None)
        tree.physics_config = physics_config
        _floor = f.attrs.get("evolve.tidal_radius_floor_kpc_h")
        tree.tidal_radius_floor_kpc_h = None if _floor is None else float(_floor)

        nodes = []  # parents come before their children, so one pass is enough
        for row in _read_subhalos(f["subhalos"]):
            sub = Subhalo(
                accretion_redshift=float(row["accretion_redshift"]),
                accretion_mass=float(row["accretion_mass"]),
                accretion_concentration=float(row["accretion_concentration"]),
                phase_space_coords=row.get("phase_space_coords"),
            )
            parent, current_host = int(row["parent_index"]), int(row["current_host_index"])
            tree.add_subhalo(sub, parent=host if parent == -1 else nodes[parent])
            nodes.append(sub)
            sub.current_host = host if current_host == -1 else nodes[current_host]
            sub.status = Status[row["status"]]
            sub.termination_reason = row["termination_reason"] or None
            sub.n_jump = int(row["n_jump"])
            sub.artificially_disrupted = bool(row["artificially_disrupted"])
            sub.artificial_disruption_mass = _nan_to_none(row["artificial_disruption_mass"])
            sub.artificial_disruption_redshift = _nan_to_none(row["artificial_disruption_redshift"])
            sub.final_r_peri = _nan_to_none(row["final_r_peri_kpc_h"])
            sub.final_r_apo = _nan_to_none(row["final_r_apo_kpc_h"])
            for name in _HISTORIES:
                if name in row:
                    setattr(sub, name, row[name])

    log.info("loaded tree from %s (%d subhalos)", path, len(nodes))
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
