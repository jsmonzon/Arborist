"""
The subhalo population of a `Tree` at one snapshot, as flat arrays.

`Canopy` is a lighter version of `arborist.io.rings` (the whole history): it fixes one snapshot (by default the tree's final one, z0) and
gives one array per quantity, index-aligned across subhalos, so the
population can be cut, binned and plotted without walking the tree.

- On any tree it holds the accretion properties (mass, redshift,
  concentration, order, parent).
- On an evolved tree it also holds each subhalo's state at the snapshot:
  its status then, bound mass, host-frame position, r_max, V_max, tidal
  radius, what it orbits, and the artificial-disruption flag.

`Canopy.save` writes it as one flat HDF5 file (one dataset per column),
which loads in well under a second even for ~1e5 subhalos, unlike the
rings file (one group per subhalo). `Canopy.load` reads it back
without the tree.

Syntax
------
    canopy = tree.canopy()                          # final snapshot, every subhalo
    alive = tree.canopy(status=Status.SURVIVING)     # only those alive at z0
    early = tree.canopy(z=1.0)                       # nearest snapshot to z=1

    alive["bound_mass"], alive["position"], alive["r"]
    alive.mass_function(mass="bound")
    alive.save("tree_canopy.h5")
    later = Canopy.load("tree_canopy.h5")            # no tree needed
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Union

import numpy as np

from arborist.core.subhalo import Status
from arborist.config import get_logger
from arborist.core.tree import Tree

log = get_logger(__name__)

#: Columns every canopy has (unevolved trees too).
ACCRETION_COLUMNS = (
    "index", "parent_index", "order", "status", "accretion_mass", "accretion_redshift",
    "accretion_concentration",
)
#: Columns added for evolved trees: the state at the snapshot.
SNAPSHOT_COLUMNS = (
    "accretion_redshift_proper", "in_host", "current_host_index", "dynamical_order",
    "position", "r", "outside_rvir", "position_rel", "velocity_rel", "bound_mass",
    "rmax", "vmax", "tidal_radius", "artificial_disruption_mass", "artificially_disrupted",
)

#: What each column holds (units: Msun/h, kpc/h, physical kpc/Gyr).
COLUMN_DOCS = {
    "index": "subhalo's index (row) in the rings file",
    "parent_index": "tree parent's index (-1 = the host)",
    "order": "tree order (1 = fell straight into the host)",
    "status": "SURVIVING, DISRUPTED or MERGED at this snapshot (an unevolved tree's own status, SURVIVING)",
    "accretion_mass": "mass at accretion onto its own parent [Msun/h]",
    "accretion_redshift": "redshift of accretion onto its own parent",
    "accretion_concentration": "NFW concentration at accretion",
    "accretion_redshift_proper": "redshift its order-1 ancestor fell into the host",
    "in_host": "its group has fallen into the host by this snapshot",
    "current_host_index": "what it orbits at this snapshot (-1 = the host)",
    "dynamical_order": "order of what it is bound to at this snapshot",
    "position": "host-frame position (N, 3) [kpc/h]",
    "r": "distance from the host centre [kpc/h]",
    "outside_rvir": "r > host virial radius (splashback)",
    "position_rel": "position relative to its current host (N, 3) [kpc/h]",
    "velocity_rel": "velocity relative to its current host (N, 3) [physical kpc/Gyr]",
    "bound_mass": "bound mass at this snapshot [Msun/h]",
    "rmax": "radius of peak circular velocity [kpc/h]",
    "vmax": "peak circular velocity [physical kpc/Gyr]",
    "tidal_radius": "tidal radius [kpc/h]",
    "artificial_disruption_mass": "Green+21 stochastic artificial-disruption mass [Msun/h]",
    "artificially_disrupted": "bound_mass < artificial_disruption_mass at this snapshot",
}
# State columns are NaN (floats), -1 (integers) or False (flags) for a
# subhalo that is not alive at the snapshot.


@dataclass
class CanopyRow:
    """One subhalo's row of a `Canopy` (see `Canopy.table`)."""

    index: int
    order: int
    status: str
    accretion_redshift: float
    accretion_mass: float
    accretion_concentration: float
    bound_mass: float = float("nan")
    r: float = float("nan")


class Canopy:
    """
    The subhalo population of a `Tree` at one snapshot, one array per
    quantity (see the module docstring and `COLUMN_DOCS`).

    Syntax
    ------
        canopy = Canopy(tree)                              # = tree.canopy()
        canopy = Canopy(tree, z=0.5, status=Status.SURVIVING)
        canopy["bound_mass"]; canopy.columns; len(canopy)
        canopy.select(canopy["r"] < 300.0)                 # a sub-population
        canopy.save("canopy.h5"); Canopy.load("canopy.h5")

    Parameters
    ----------
    tree : Tree
        The tree. If it has been evolved, the state at the snapshot is
        included; otherwise only accretion properties.
    z : float, optional
        Snapshot redshift; the nearest step of the host's redshift grid
        is used (`redshift` holds the one used). Default: the final
        snapshot (the tree's z0). Needs an evolved tree when given.
    status : Status or iterable of Status, optional
        Keep only subhalos with this status at the snapshot, e.g.
        `Status.SURVIVING` for the population alive at z. Default: every
        subhalo accreted (onto its own parent) by the snapshot.

    Attributes
    ----------
    redshift, snapshot_index : float, int
        The snapshot used (index into `tree.host.redshift`).
    host_mass, host_rvir, host_concentration : float
        The host at that snapshot [Msun/h, kpc/h]; NaN if unknown.
    attrs : dict
        Provenance (seeds, cosmology, resolution, physics), as written
        by `Tree.save`.
    """

    def __init__(self, tree: Tree, z: Optional[float] = None,
                 status: Union[Status, Iterable[Status], None] = None):
        from arborist.io.hdf5 import run_attrs

        self.tree = tree
        self.attrs = run_attrs(tree)
        evolved = any(s.bound_redshift_history is not None for s in tree.subhalos)
        if z is not None and not evolved:
            raise RuntimeError("a canopy at z != z0 needs an evolved tree -- call tree.evolve() first")
        self.evolved = evolved
        self._data = _build_columns(tree, z, evolved, self)
        if status is not None:
            wanted = {status.name} if isinstance(status, Status) else {s.name for s in status}
            keep = np.isin(self._data["status"], list(wanted))
            self._data = {k: v[keep] for k, v in self._data.items()}

    # -- container -----------------------------------------------------------
    @property
    def columns(self) -> List[str]:
        """Names of the columns this canopy holds."""
        return list(self._data)

    def __getitem__(self, name: str) -> np.ndarray:
        return self._data[name]

    def __contains__(self, name: str) -> bool:
        return name in self._data

    def __len__(self) -> int:
        return len(self._data["index"])

    @property
    def n_subhalos(self) -> int:
        return len(self)

    def select(self, mask) -> "Canopy":
        """A new `Canopy` holding only the rows where `mask` is True (or
        the given row indices)."""
        out = object.__new__(Canopy)
        out.__dict__.update({k: v for k, v in self.__dict__.items() if k != "_data"})
        out._data = {k: v[mask] for k, v in self._data.items()}
        return out

    # -- convenience ---------------------------------------------------------
    @property
    def masses(self) -> np.ndarray:
        """Accretion mass [Msun/h] of every subhalo (= ``self["accretion_mass"]``)."""
        return self._data["accretion_mass"]

    @property
    def orders(self) -> np.ndarray:
        """Tree order (1 = direct host accretion) of every subhalo."""
        return self._data["order"]

    def mass_function(self, bins=None, mass: str = "accretion", cumulative: bool = False):
        """
        The subhalo mass function: dN/dlog m, the number of subhalos per
        dex in mass, or the cumulative N(>m).

        Parameters
        ----------
        bins : None, int, or array-like, optional
            Bin edges [Msun/h], or their number (log-spaced between the
            smallest and largest mass). None (default): bins of 0.25 dex;
            for the cumulative function, every subhalo's own mass.
        mass : {"accretion", "bound"}
            Which mass to count. "accretion" gives the unevolved mass
            function, "bound" the evolved one, which needs an evolved tree;
            subhalos not alive at the snapshot have no bound mass and are
            skipped.
        cumulative : bool
            Return N(>m) instead of dN/dlog m.

        Returns
        -------
        (m, dn) : ndarray, ndarray
            Bin centres [Msun/h] (the middle in log m) and dN/dlog10 m; or,
            if `cumulative`, masses and the number of subhalos above each.
        """
        key = {"accretion": "accretion_mass", "bound": "bound_mass"}[mass]
        if key not in self._data:
            raise RuntimeError(f"mass={mass!r} needs an evolved tree")
        masses = self._data[key]
        masses = np.sort(masses[np.isfinite(masses) & (masses > 0)])
        if bins is None and cumulative:
            edges = masses
        elif bins is None:
            low, high = np.log10(masses[0]), np.log10(masses[-1])
            edges = 10 ** (low + 0.25 * np.arange(int((high - low) / 0.25) + 2))
        elif np.ndim(bins) == 0:
            edges = np.logspace(np.log10(masses[0]), np.log10(masses[-1]), int(bins) + (not cumulative))
        else:
            edges = np.asarray(bins, dtype=float)
        if bins is None or np.ndim(bins) == 0:            # no subhalo lost to rounding of the end edges
            edges[0], edges[-1] = masses[0], max(edges[-1], masses[-1])
        above = len(masses) - np.searchsorted(masses, edges, side="right")
        if cumulative:
            return edges, above
        # searchsorted on the left, so that a mass on an edge is in the bin above it
        counts = np.diff(np.searchsorted(masses, edges, side="left"))
        counts[-1] += np.sum(masses == edges[-1])
        return np.sqrt(edges[1:] * edges[:-1]), counts / np.diff(np.log10(edges))

    def table(self) -> List[CanopyRow]:
        """One `CanopyRow` per subhalo (the main columns, as objects)."""
        nan = np.full(len(self), np.nan)
        bound = self._data.get("bound_mass", nan)
        r = self._data.get("r", nan)
        d = self._data
        return [
            CanopyRow(index=int(d["index"][i]), order=int(d["order"][i]), status=str(d["status"][i]),
                      accretion_redshift=float(d["accretion_redshift"][i]),
                      accretion_mass=float(d["accretion_mass"][i]),
                      accretion_concentration=float(d["accretion_concentration"][i]),
                      bound_mass=float(bound[i]), r=float(r[i]))
            for i in range(len(self))
        ]

    # -- files ---------------------------------------------------------------
    def save(self, path: str, precision: str = "single") -> str:
        """Write this canopy as one flat HDF5 file (schema: `save_canopy`),
        in "single" (default) or "double" precision."""
        save_canopy(self, path, precision=precision)
        return path

    @classmethod
    def load(cls, path: str) -> "Canopy":
        """Read a file written by `Canopy.save`. The result has no `tree`."""
        
        return load_canopy(path)

    def __repr__(self) -> str:
        return f"Canopy(n_subhalos={len(self)}, z={self.redshift:.3f}, evolved={self.evolved})"


# ---------------------------------------------------------------------------
def _build_columns(tree: Tree, z, evolved: bool, canopy: Canopy) -> dict:
    host = tree.host
    z_grid = np.asarray(host.redshift, dtype=float)
    nodes = list(tree)  # topological: the same <index> as the rings file
    index_of = {id(s): i for i, s in enumerate(nodes)}

    if evolved:
        from arborist.io.rings import host_entry_indices, snapshot_indices

        iz = int(snapshot_indices(tree, z_grid[0] if z is None else z)[0])
        z_snap = float(z_grid[iz])
        entry = host_entry_indices(tree)
        frames = {sid: (x, y, zz, dyn) for x, y, zz, dyn, _, sid in tree._stitched_trajectory().get(iz, [])}
        members = [s for s in nodes
                   if s.bound_redshift_history is not None and len(s.bound_redshift_history)
                   and s.bound_redshift_history[0] >= z_snap - 1e-12]
    else:
        iz, z_snap, entry, frames, members = 0, float(z_grid[0]), {}, {}, nodes

    canopy.redshift, canopy.snapshot_index = z_snap, iz
    canopy.host_mass = float(np.asarray(host.mass, dtype=float)[iz])
    hc = getattr(host, "concentration", None)
    canopy.host_concentration = float(np.asarray(hc, dtype=float)[iz]) if hc is not None else float("nan")
    try:
        canopy.host_rvir = float(host.potential_at(z_snap).halo_radius)
    except Exception:  # noqa: BLE001 -- e.g. a host without a potential
        canopy.host_rvir = float("nan")

    n = len(members)
    d = {
        "index": np.array([index_of[id(s)] for s in members], dtype=np.int64),
        "parent_index": np.array([-1 if s.parent is host else index_of[id(s.parent)] for s in members],
                                 dtype=np.int64),
        "order": np.array([s.order for s in members], dtype=np.int64),
        "accretion_mass": np.array([s.accretion_mass for s in members], dtype=float),
        "accretion_redshift": np.array([s.accretion_redshift for s in members], dtype=float),
        "accretion_concentration": np.array(
            [np.nan if s.accretion_concentration is None else s.accretion_concentration for s in members],
            dtype=float),
    }
    status = []
    if evolved:
        nan3 = (np.nan, np.nan, np.nan)
        cols = {k: [] for k in ("accretion_redshift_proper", "in_host", "current_host_index",
                                "dynamical_order", "position", "position_rel", "velocity_rel",
                                "bound_mass", "rmax", "vmax", "tidal_radius",
                                "artificial_disruption_mass")}
    for i, s in enumerate(members):
        if not evolved:
            status.append(s.status.name)
            continue
        bz = np.asarray(s.bound_redshift_history, dtype=float)
        row = int(np.argmin(np.abs(bz - z_snap)))
        on_grid = abs(bz[row] - z_snap) < 1e-9 or row < len(bz) - 1
        terminated_here = row == len(bz) - 1 and s.status is not Status.SURVIVING
        alive = on_grid and not terminated_here and bz[-1] <= z_snap + 1e-12
        status.append(Status.SURVIVING.name if alive else s.status.name)
        cols["accretion_redshift_proper"].append(float(s.z_acc_proper))
        cols["in_host"].append(bool(iz <= entry.get(s, -1)))
        m_ad = s.artificial_disruption_mass
        cols["artificial_disruption_mass"].append(np.nan if m_ad is None else float(m_ad))
        f = frames.get(id(s))
        if alive:
            cols["current_host_index"].append(int(s.current_host_history[row]))
            cols["dynamical_order"].append(int(f[3]) if f is not None else -1)
            cols["position"].append(f[:3] if f is not None else nan3)
            cols["position_rel"].append(np.asarray(s.position_history[row], dtype=float))
            cols["velocity_rel"].append(np.asarray(s.velocity_history[row], dtype=float))
            cols["bound_mass"].append(float(s.bound_mass_history[row]))
            for name in ("rmax", "vmax", "tidal_radius"):
                hist = getattr(s, f"{name}_history", None)
                cols[name].append(float(hist[row]) if hist is not None and len(hist) > row else np.nan)
        else:
            cols["current_host_index"].append(-1)
            cols["dynamical_order"].append(-1)
            for name in ("position", "position_rel", "velocity_rel"):
                cols[name].append(nan3)
            for name in ("bound_mass", "rmax", "vmax", "tidal_radius"):
                cols[name].append(np.nan)

    d["status"] = np.array(status, dtype=object).astype(str) if n else np.array([], dtype=str)
    if evolved:
        for k in ("current_host_index", "dynamical_order"):
            d[k] = np.asarray(cols[k], dtype=np.int64)
        d["in_host"] = np.asarray(cols["in_host"], dtype=bool)
        for k in ("position", "position_rel", "velocity_rel"):
            d[k] = np.asarray(cols[k], dtype=float).reshape(n, 3)
        for k in ("accretion_redshift_proper", "bound_mass", "rmax", "vmax", "tidal_radius",
                  "artificial_disruption_mass"):
            d[k] = np.asarray(cols[k], dtype=float)
        d["r"] = np.sqrt(np.sum(d["position"] ** 2, axis=1))
        with np.errstate(invalid="ignore"):
            d["outside_rvir"] = d["r"] > (1.0 + 1e-6) * canopy.host_rvir
            d["artificially_disrupted"] = d["bound_mass"] < d["artificial_disruption_mass"]
    order = list(ACCRETION_COLUMNS) + ([c for c in SNAPSHOT_COLUMNS] if evolved else [])
    return {k: d[k] for k in order}


# ---------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------

def save_canopy(canopy, path: str, precision: str = "single") -> None:
    """
    Write a `arborist.io.canopy.Canopy` as one flat, columnar HDF5 file:
    one compressed dataset per column, all index-aligned over subhalos.
    `precision` is that of the columns, "single" (default) or "double";
    they are double again once loaded. Use `Canopy.save` / `Canopy.load`
    rather than calling this directly.

    Syntax
    ------
        tree.canopy().save("tree_canopy.h5")
        canopy = Canopy.load("tree_canopy.h5")

    Schema
    ------
    ::

        /   attrs: the provenance `save_tree` writes (seeds, cosmology,
                   resolution, physics, ...), plus precision, redshift, snapshot_index (into host.redshift),
                   host_mass, host_rvir, host_concentration, evolved,
                   n_subhalos
        /subhalos   one dataset per column; see
                    `arborist.io.canopy.COLUMN_DOCS` for each column's
                    meaning and units ("status" is stored as strings)
    """
    import h5py

    from arborist.io.rings import _float_type, _write

    float_type = _float_type(precision)
    with h5py.File(path, "w") as f:
        for k, v in canopy.attrs.items():
            f.attrs[k] = v
        f.attrs["precision"] = precision
        f.attrs["redshift"] = canopy.redshift
        f.attrs["snapshot_index"] = canopy.snapshot_index
        f.attrs["host_mass"] = canopy.host_mass
        f.attrs["host_rvir"] = canopy.host_rvir
        f.attrs["host_concentration"] = canopy.host_concentration
        f.attrs["evolved"] = bool(canopy.evolved)
        f.attrs["n_subhalos"] = len(canopy)
        g = f.create_group("subhalos")
        for k in canopy.columns:
            v = np.asarray(canopy[k])
            _write(g, k, v.astype("S10") if k == "status" else v, float_type)
    log.info(f"saved canopy at z={canopy.redshift:.3f} to {path} ({len(canopy)} subhalos)")


def load_canopy(path: str):
    """
    Read a file written by `save_canopy` into a
    `arborist.io.canopy.Canopy` without a tree.
    """
    import h5py

    canopy = object.__new__(Canopy)
    canopy.tree = None
    with h5py.File(path, "r") as f:
        attrs = {k: f.attrs[k] for k in f.attrs}
        g = f["subhalos"]
        data = {k: g[k][()] for k in g}
    data["status"] = data["status"].astype(str)
    for k, v in data.items():
        if v.dtype.kind == "f":
            data[k] = v.astype(float)
    canopy.redshift = float(attrs.pop("redshift"))
    canopy.snapshot_index = int(attrs.pop("snapshot_index"))
    canopy.host_mass = float(attrs.pop("host_mass"))
    canopy.host_rvir = float(attrs.pop("host_rvir"))
    canopy.host_concentration = float(attrs.pop("host_concentration"))
    canopy.evolved = bool(attrs.pop("evolved"))
    for k in ("precision", "n_subhalos"):
        attrs.pop(k)
    canopy.attrs = attrs
    order = [c for c in (*ACCRETION_COLUMNS, *SNAPSHOT_COLUMNS) if c in data]
    canopy._data = {k: data[k] for k in order + [k for k in data if k not in order]}
    return canopy
