"""
arborist.core.tree
===================

`Tree` is the single container object for one merger tree: a `Host`
plus all of its `Subhalo` objects, related by parentage in a directed graph.

This replaces SatGen's convention of a dense ``(Nmax, Nz)`` numpy array
per quantity (``mass``, ``order``, ``ParentID``, ...), padded with -99
and indexed by an integer branch id that had to be assigned correctly
by the tree-growing algorithm. That convention is what produced the
"row 1" bug this project grew out of: a bookkeeping slip left one
array row permanently unwritten, silently, in every single tree.

A graph has no such reserved-but-empty slots -- a `Subhalo` exists in
the `Tree` if and only if it was actually drawn by the tree-growing
algorithm, and its edges to its parent are the tree structure itself
(no need to reconstruct one from a `ParentID` column after the fact,
the way SatGen's Tree_Reader does with networkx/treelib post-hoc).
"""

from __future__ import annotations

from typing import Iterator, Optional

import networkx as nx
import numpy as np

from arborist.config import ResolutionConfig, get_logger
from arborist.core.host import Host
from arborist.core.subhalo import Status, Subhalo


log = get_logger(__name__)


class Tree:
    """
    One merger tree: a `Host` at the root plus every `Subhalo` accreted
    onto it or onto one of its subhalos, related by a directed graph
    (parent -> child, i.e. host/subhalo -> the things that fell into
    it).

    Syntax
    ------
        t = Tree(host, resolution=ResolutionConfig(
            leaf_mass_resolution=1e8, disruption_mass_resolution=1e6,
        ), seed=1234)
        t.add_subhalo(sub)
        t.save("tree_0001.h5")
        t2 = Tree.load("tree_0001.h5")

    Parameters
    ----------
    host : Host
        The central halo this tree is rooted on.
    resolution : ResolutionConfig
        The truncation parameters used to grow/evolve this tree.
        Required -- see `arborist.config.ResolutionConfig`. Stored on
        the tree (and written to its HDF5 attrs) so every saved tree
        is self-documenting about what was cut and why.
    seed : int, optional
        The random seed used to grow this tree's mass-accretion
        histories (`grow_tree` always sets it, drawing one if none is
        given). Storing this (rather than the realized tree) is
        what lets `regrow()` deterministically reproduce the *same*
        unevolved skeleton on demand, instead of persisting both an
        unevolved and an evolved copy of every tree on disk.

    Attributes
    ----------
    host : Host
    resolution : ResolutionConfig
    seed : int or None
        The tree-growth seed (`arborist.grow.grow_tree`) -- reproduces
        the unevolved skeleton via `regrow()`.
    evolve_seed : int or None
        The release seed of the most recent `evolve()` call (given, or
        drawn at random). Together with `seed` and `ad_seed` it
        reproduces this tree end to end. `None` until `evolve()` runs.
    ad_seed : int or None
        The artificial-disruption seed of the most recent `evolve()`.
    graph : networkx.DiGraph
        Nodes are `Subhalo` instances (plus the `Host` as the root
        node); edges point from parent to child.
    """

    def __init__(
        self,
        host: Host,
        resolution: ResolutionConfig,
        seed: Optional[int] = None,
    ):
        self.host = host
        self.resolution = resolution
        self.seed = seed
        self.graph = nx.DiGraph()
        self.graph.add_node(host)
        # Set by arborist.grow.grow_tree after construction; regrow() needs
        # these to reproduce the same call.
        self.cosmology = getattr(host, "cosmology", None)
        self.target_mass: Optional[float] = None
        self.z0: Optional[float] = None
        self.zmax: Optional[float] = None
        # Set by evolve() -- see its docstring and the `evolve_seed`/
        # `ad_seed` attrs above.
        self.evolve_seed: Optional[int] = None
        self.ad_seed: Optional[int] = None

    def add_subhalo(self, subhalo: Subhalo, parent: Optional[Subhalo] = None) -> None:
        """
        Add `subhalo` to the tree as a child of `parent` (or of the
        host, if `parent` is None -- i.e. this is a directly-accreted,
        order-1 subhalo).

        Raises
        ------
        ValueError
            If `parent` was given but is not already in this tree.
        """
        node_parent = parent if parent is not None else self.host
        if node_parent not in self.graph:
            raise ValueError(
                f"parent {node_parent!r} is not in this tree yet -- "
                "add it before adding its children."
            )
        subhalo.parent = node_parent
        subhalo.current_host = node_parent  # mutable; see Subhalo docstring
        subhalo.order = getattr(node_parent, "order", 0) + 1
        self.graph.add_node(subhalo)
        self.graph.add_edge(node_parent, subhalo)

    @property
    def subhalos(self) -> list:
        """All subhalos in the tree (host excluded), in insertion order."""
        return [n for n in self.graph.nodes if isinstance(n, Subhalo)]

    def branches_at_order(self, order: int) -> list:
        """All subhalos at a given hierarchy order (1 = direct host accretions)."""
        return [s for s in self.subhalos if s.order == order]

    def children_of(self, node) -> list:
        """The subhalos that fell directly into `node` (a Host or Subhalo)."""
        return list(self.graph.successors(node))

    def __iter__(self) -> Iterator[Subhalo]:
        """Iterate over subhalos in a parent-before-child (topological) order."""
        return (n for n in nx.topological_sort(self.graph) if isinstance(n, Subhalo))

    def __len__(self) -> int:
        # Number of subhalos. The graph holds the host plus one node per
        # subhalo, so this is O(1); building `self.subhalos` here made
        # grow_tree's per-branch max_branches check O(N^2) in total.
        return self.graph.number_of_nodes() - 1

    def regrow(self) -> "Tree":
        """
        Deterministically rebuild this tree's *unevolved* skeleton from
        `self.seed` (and `self.cosmology`/`self.target_mass`/`self.z0`/
        `self.zmax`, recorded by `arborist.grow.grow_tree` when this
        tree was first grown), without needing a separately-saved
        unevolved copy on disk -- e.g. to hold a mass-accretion history
        fixed while re-running evolution with different parameters.

        Raises
        ------
        ValueError
            If this tree wasn't produced by `arborist.grow.grow_tree`
            (so the parameters needed to reproduce it aren't known).
        """
        if self.cosmology is None or self.target_mass is None:
            raise ValueError(
                "regrow() needs cosmology/target_mass/z0/zmax, which are only "
                "set when a Tree is created via arborist.grow.grow_tree()."
            )
        from arborist.grow import grow_tree

        return grow_tree(
            self.cosmology,
            self.target_mass,
            resolution=self.resolution,
            seed=self.seed,
            z0=self.z0,
            zmax=self.zmax,
            params=getattr(self, "parkinson_params", None),
            concentration=getattr(self, "concentration_config", None),
            constraint=getattr(self, "merger_constraint", None),
        )

    def _potential_of(self, node, z: float):
        """
        Return `node`'s potential at redshift `z`, for orbit integration
        of whatever is currently orbiting it (`current_host` in
        `Subhalo` terms):

            * `node is self.host` -> `Host.potential_at(z)`: a FRESH
              NFW rebuilt from the host's own full mass-accretion
              history every call (see that method's docstring -- the
              host never itself gets tidally stripped, so there is
              nothing to persist between calls).
            * `node` is a `Subhalo` that has ALREADY reached its own
              accretion step (`node.potential is not None`) -> that
              live, tidally-mutated `Green` instance directly (the
              same object `structural_response` updates in place every
              step -- see `Subhalo.potential`'s docstring).
            * `node` is a `Subhalo` that has NOT yet reached its own
              accretion step -- i.e. we're evolving one of ITS
              children, at a redshift when `node` itself is still just
              a field halo growing hierarchically before its own
              infall -- a FRESH `NFW` built from `node`'s own pre-
              infall `mass_history`/`concentration_history` at the
              nearest sampled point to `z`. This exactly mirrors how
              `Host.potential_at` treats the top-level host (rebuilt
              fresh from a known MAH, nothing to mutate), and is
              exactly the same construction `arborist.grow.grow_tree`
              already uses to seed `_sample_infall_orbit` for any
              subhalo whose immediate parent is itself still pre-
              infall at the child's own accretion time.
        """
        if node is self.host:
            return self.host.potential_at(z)
        if node.potential is not None:
            return node.potential

        from colossus.halo import mass_so
        from arborist.potentials.nfw import NFW

        idx = int(np.argmin(np.abs(node.redshift_history - z)))
        z_snap = float(node.redshift_history[idx])
        n_conc = len(node.concentration_history) if node.concentration_history is not None else 0
        if n_conc > 0:
            concentration = float(node.concentration_history[min(idx, n_conc - 1)])
        else:
            # Extremely marginal branch: _finalize_branch never sampled a
            # concentration point for it. Fall back to its own accretion
            # concentration rather than crash -- a coarse but safe choice
            # for what is already a rare, poorly-resolved edge case.
            concentration = float(node.accretion_concentration)
        return NFW(
            mass=float(node.mass_history[idx]),
            concentration=concentration,
            delta=mass_so.deltaVir(z_snap),
            z=z_snap,
            cosmology=self.host.cosmology,
        )

    def evolve(
        self,
        physics=None,
        seed: Optional[int] = None,
        ad_seed: Optional[int] = None,
    ) -> None:
        """
        Integrate every subhalo's orbit and apply tidal stripping in
        place -- a thin wrapper around `arborist.evolve.evolve_tree`,
        which ports SatGen's `jsm_SubEvo.py` loop plus Arborist's
        absolute disruption mass, live merging, per-step stripped-profile
        histories and live artificial-disruption flag. See that module's
        docstring for the full step-by-step description.

        Parameters
        ----------
        physics : PhysicsConfig, optional
            Evolution physics parameters (defaults to `PhysicsConfig()`).
        seed : int, optional
            Seed for the stochastic release draws. If omitted, a random
            seed is drawn and stored as `evolve_seed`.
        ad_seed : int, optional
            Seed for the artificial-disruption mass draws. If omitted, a
            random seed is drawn and stored as `ad_seed`.
        """
        from arborist.evolve import evolve_tree

        evolve_tree(self, physics=physics, seed=seed, ad_seed=ad_seed)

    def _stitched_trajectory(self) -> dict:
        """
        Build, then stitch into the HOST's own frame, every recorded
        subhalo's `current_host`-relative cartesian trajectory --
        shared by `animate_accretion`, `plot_subhalo_history` and
        `plot_orbits` (arborist.visualization), so the stitching logic (and
        its frozen-ancestor fallback for a since-disrupted
        `current_host`) lives in exactly one place. See `Tree.
        animate_accretion`'s docstring for the full explanation of why
        stitching is needed at all and how the frozen-ancestor case is
        handled.

        Reads directly from each `Subhalo`'s own persisted
        `position_history`/`velocity_history`/`current_host_history`/
        `dynamical_order_history`, which every `evolve()` call records
        and every save keeps. Works identically whether
        `self` was just evolved in this process or freshly loaded via
        `Tree.load` -- the only requirement is that `evolve()` has run
        at some point (raises `RuntimeError` otherwise, e.g. for a
        tree that was only ever grown).

        Row `k` (0-indexed) of a subhalo's `position_history` is at
        host-redshift-grid index ``accretion_iz - k``, where
        ``accretion_iz = argmin(|host.redshift - sub.accretion_redshift|)``
        -- exactly the same nearest-grid-point rule `evolve()` itself
        uses to decide a subhalo's accretion step, and reproducible
        from `sub.accretion_redshift` alone (no separate per-row `iz`
        needs to be stored). `current_host_history[k]` is the
        topological index (`Tree.__iter__` order, matching `arborist.
        io.hdf5`'s `current_host_index` scheme; `-1` = `Host`) of
        whatever `sub` was orbiting at that row -- resolved back to an
        actual node via `list(self)`, which reproduces the same order
        a loaded tree's indices were assigned in.

        Rows from before a subhalo's group fell into the host are left
        out: until its order-1 ancestor is accreted, that ancestor is a
        field halo with no recorded position, so neither has one in the
        host's frame. So is the row of the step a subhalo is disrupted
        or merges on, whose saved position is NaN: it is gone by then. A
        subhalo still orbiting a host that has ended (possible only with
        ``release_on_host_termination=False``) is placed relative to
        that host's last position.

        Returns
        -------
        dict
            `{iz: [(x, y, z, dynamical_order, mass, subhalo_id), ...]}`,
            one entry per subhalo in the host at that `iz`, positions in
            the host's own frame.
        """
        z_grid = np.asarray(self.host.redshift, dtype=float)
        nodes_topo = list(self)  # Tree.__iter__: topological order, matches arborist.io.hdf5
        index_to_node = {i: s for i, s in enumerate(nodes_topo)}

        if not any(sub.position_history is not None for sub in nodes_topo):
            raise RuntimeError(
                "this needs a recorded trajectory -- call tree.evolve() first "
                "(position_history is recorded automatically by every evolve() "
                "call; re-running evolve() with the same seed reproduces the "
                "same evolution)."
            )

        raw_by_iz: dict = {}
        infall_iz: dict = {}  # when each subhalo's group fell into the host
        for sub in nodes_topo:
            if sub.position_history is None:
                continue
            sid = id(sub)
            # Map each row to its grid index through the redshift it was
            # recorded at, rather than assuming a row<->iz offset --
            # Tree.evolve() and arborist.evolve.evolve_tree space their
            # rows differently (the latter also evolves on the accretion
            # step, as SatGen does).
            row_iz = np.argmin(
                np.abs(z_grid[None, :] - np.asarray(sub.bound_redshift_history)[:, None]), axis=1
            )
            infall_iz[sub] = int(row_iz[0])
            if sub.parent is not self.host:  # parents come first in nodes_topo
                infall_iz[sub] = min(infall_iz[sub], infall_iz.get(sub.parent, -1))
            for k in range(len(sub.position_history)):
                iz = int(row_iz[k])
                if iz > infall_iz[sub]:
                    continue
                if not np.all(np.isfinite(sub.position_history[k])):
                    continue  # the step it was disrupted or merged on: gone
                host_idx = int(sub.current_host_history[k])
                parent_node = self.host if host_idx == -1 else index_to_node[host_idx]
                x, y, z = sub.position_history[k]
                raw_by_iz.setdefault(iz, []).append((
                    float(x), float(y), float(z),
                    int(sub.dynamical_order_history[k]),
                    float(sub.bound_mass_history[k]),
                    sid, id(parent_node),
                ))

        host_id = id(self.host)

        # Processed high-z -> z=0 (chronological), so `last_known` always
        # reflects what's actually been seen so far.
        last_known = {host_id: (0.0, 0.0, 0.0)}
        stitched_frames: dict = {}
        for iz in sorted(raw_by_iz.keys(), reverse=True):
            raw = {
                sid: (x, y, z, parent_id)
                for (x, y, z, order, mass, sid, parent_id) in raw_by_iz[iz]
            }
            order_of = {sid: order for (x, y, z, order, mass, sid, parent_id) in raw_by_iz[iz]}
            mass_of = {sid: mass for (x, y, z, order, mass, sid, parent_id) in raw_by_iz[iz]}

            def _stitched(sid, _cache={}):
                if sid == host_id:
                    return (0.0, 0.0, 0.0)
                if sid in _cache:
                    return _cache[sid]
                x, y, z, parent_id = raw[sid]
                if parent_id == host_id:
                    result = (x, y, z)
                elif parent_id in raw:
                    px, py, pz = _stitched(parent_id)
                    result = (x + px, y + py, z + pz)
                else:
                    px, py, pz = last_known.get(parent_id, (0.0, 0.0, 0.0))
                    result = (x + px, y + py, z + pz)
                _cache[sid] = result
                return result

            frame = []
            for sid in raw:
                sx, sy, sz = _stitched(sid)
                last_known[sid] = (sx, sy, sz)
                frame.append((sx, sy, sz, order_of[sid], mass_of[sid], sid))
            stitched_frames[iz] = frame

        return stitched_frames

    def _outside_rvir(self, iz: int, frame: list) -> set:
        """
        Ids of the subhalos in `frame` (``_stitched_trajectory()[iz]``)
        that are outside the host's virial radius at snapshot `iz`, i.e.
        splashback subhalos. Each one is judged by its own position,
        whatever it is bound to.
        """
        # 1e-6: subhalos are accreted at exactly the virial radius
        r_vir = float(self.host.potential_at(float(self.host.redshift[iz])).halo_radius)
        limit = (1.0 + 1e-6) * r_vir
        return {sid for x, y, z, _, _, sid in frame if np.sqrt(x * x + y * y + z * z) > limit}

    def reconstruct_potential(self, subhalo: Subhalo, step: int):
        """
        Rebuild `subhalo`'s `arborist.potentials.green.Green` density
        profile exactly as it was at `bound_mass_history[step]`/
        `bound_redshift_history[step]` (`step=0` = accretion), using
        ONLY quantities already persisted to disk -- no live `Orbit`/
        `Green` object needs to have survived a save/load round-trip.

        This works because a `Green` profile's shape at any moment is
        a PURE function of four frozen numbers plus the CURRENT bound
        fraction (Green & van den Bosch 2020, MNRAS 491, 2091 -- see
        `arborist.potentials.green.Green.transfer`): `Minit`
        (`subhalo.accretion_mass`), `ch` (`subhalo.
        accretion_concentration`, frozen for life -- see that module's
        docstring), and `delta`/`z` (both determined by `subhalo.
        accretion_redshift` and the tree's own cosmology via
        `colossus.halo.mass_so.deltaVir`, exactly reproducing how
        `Tree._initialize_subhalo` builds it originally). The bound
        fraction at `step` is just
        ``bound_mass_history[step] / accretion_mass`` -- so nothing
        beyond what `Tree.evolve()` already records is needed; there's
        no separate density history to persist.

        Parameters
        ----------
        subhalo : Subhalo
            Must have `bound_mass_history` set (i.e. `evolve()` has
            run on this subhalo).
        step : int
            Row index into `bound_mass_history` -- 0 is the accretion-
            time state, -1 the last-recorded state (z=0, or the step
            it disrupted/merged at). To target a specific redshift `z`
            instead: ``step = accretion_iz - iz`` where
            ``accretion_iz = np.argmin(np.abs(host.redshift -
            subhalo.accretion_redshift))`` and ``iz = np.argmin(np.abs(
            host.redshift - z))`` (the same nearest-grid-point
            convention `evolve()` itself uses).

        Returns
        -------
        arborist.potentials.green.Green
            A fresh `Green` instance at the requested step's bound
            fraction -- `.density(R, z)`, `.enclosed_mass(R, z)`,
            `.rmax`, `.Vmax`, `.sigma(R, z)`, etc. are all immediately
            available, exactly as if this were `subhalo.potential`
            live during `evolve()` at that same step.
        """
        from colossus.halo import mass_so
        from arborist.potentials.green import Green

        if subhalo.bound_mass_history is None:
            raise RuntimeError(
                f"{subhalo!r} has no bound_mass_history -- evolve() must be "
                "run before its density profile can be reconstructed at any step."
            )

        green = Green(
            accretion_mass=subhalo.accretion_mass,
            accretion_concentration=subhalo.accretion_concentration,
            delta=mass_so.deltaVir(subhalo.accretion_redshift),
            z=subhalo.accretion_redshift,
            cosmology=self.host.cosmology,
        )
        fb = float(subhalo.bound_mass_history[step] / subhalo.accretion_mass)
        green.update_mass_jsm(fb)
        return green

    def save(self, path: str, precision: str = "single") -> None:
        """Write this tree to a compressed HDF5 file, with its histories in
        "single" (default) or "double" precision. See
        `arborist.io.rings.save_tree`."""
        from arborist.io.rings import save_tree

        save_tree(self, path, precision=precision)

    def canopy(self, z: Optional[float] = None, status=None):
        """
        The subhalo population at one snapshot, as flat arrays: a
        `arborist.io.canopy.Canopy`. Default: the final snapshot (z0), every
        subhalo; `status=Status.SURVIVING` keeps those alive then.
        ``tree.canopy().save(path)`` writes it as one fast-loading file.
        """
        from arborist.io.canopy import Canopy

        return Canopy(self, z=z, status=status)

    @classmethod
    def load(cls, path: str) -> "Tree":
        """Read a tree back from an HDF5 file. See `arborist.io.rings.load_tree`."""
        from arborist.io.rings import load_tree

        return load_tree(path)

    def __repr__(self) -> str:
        return f"Tree(host={self.host!r}, n_subhalos={len(self)}, seed={self.seed})"
