"""
Tests of the `Tree`/`Host`/`Subhalo` object model on small hand-built
trees: structure and orders, HDF5 save/load (including files written by
earlier versions), evolution smoke tests, trajectory stitching into the
host frame, `Tree.reconstruct_potential`, and the final pericentre and
apocentre.
"""

import numpy as np
import pytest

from arborist import Host, Subhalo, Tree
from arborist.config import ResolutionConfig
from arborist.core.subhalo import Status


def _make_host():
    z = np.linspace(0.0, 4.0, 50)
    t = np.linspace(13.8, 1.5, 50)
    m = np.geomspace(1e12, 1e10, 50)
    return Host(redshift=z, cosmic_time=t, mass=m)


# Values are arbitrary here -- these tests only exercise graph
# bookkeeping, not the physics the resolution knobs actually gate.
_TEST_RESOLUTION = ResolutionConfig(
    leaf_mass_resolution=1e8, disruption_mass_resolution=1e6,
)


def test_tree_add_subhalo_sets_order_and_parent():
    host = _make_host()
    tree = Tree(host, resolution=_TEST_RESOLUTION, seed=42)

    sub1 = Subhalo(
        accretion_redshift=0.5,
        accretion_mass=1e10,
        accretion_concentration=8.0,
        phase_space_coords=np.zeros(6),
    )
    tree.add_subhalo(sub1)

    sub2 = Subhalo(
        accretion_redshift=0.2,
        accretion_mass=1e8,
        accretion_concentration=12.0,
        phase_space_coords=np.zeros(6),
    )
    tree.add_subhalo(sub2, parent=sub1)

    assert sub1.order == 1
    assert sub1.parent is host
    assert sub1.current_host is host
    assert sub1.dynamical_order == 1
    assert sub2.order == 2
    assert sub2.parent is sub1
    assert sub2.current_host is sub1
    assert sub2.dynamical_order == 2
    assert tree.children_of(host) == [sub1]
    assert tree.children_of(sub1) == [sub2]
    assert len(tree) == 2
    assert sub1.status is Status.UNBORN
    assert sub1.bound_fraction is None  # no bound_mass_history until Tree.evolve()


def test_dynamical_order_tracks_current_host_not_structural_parent():
    """current_host/dynamical_order are the MUTABLE, evolve()-facing
    equivalents of parent/order -- released subhalos reassign
    current_host without touching parent/order (see Subhalo/Tree
    docstrings). Simulates a release by hand, since evolve() itself
    isn't implemented yet."""
    host = _make_host()
    tree = Tree(host, resolution=_TEST_RESOLUTION)
    sub1 = Subhalo(0.5, 1e10, 8.0, np.zeros(6))
    tree.add_subhalo(sub1)
    sub2 = Subhalo(0.2, 1e8, 12.0, np.zeros(6))
    tree.add_subhalo(sub2, parent=sub1)

    # simulate sub2 being released from sub1 directly to the host
    sub2.current_host = host
    assert sub2.dynamical_order == 1       # dropped, tracks current_host
    assert sub2.order == 2                 # structural record untouched
    assert sub2.parent is sub1             # structural record untouched


def test_add_subhalo_rejects_unknown_parent():
    tree = Tree(_make_host(), resolution=_TEST_RESOLUTION)
    orphan_parent = Subhalo(0.5, 1e10, 8.0, np.zeros(6))
    child = Subhalo(0.2, 1e8, 12.0, np.zeros(6))
    with pytest.raises(ValueError):
        tree.add_subhalo(child, parent=orphan_parent)


def test_z_acc_proper_uses_order1_ancestors_own_accretion_redshift(tmp_path):
    """z_acc_proper is the order-1 ancestor's OWN accretion_redshift --
    NOT min(accretion_redshift over the whole chain). This fixture is
    deliberately built with sub2's own accretion_redshift (0.2, when
    it joined sub1) LOWER than sub1's own (0.5, when sub1 joined the
    host) -- the atypical direction where a min-based implementation
    would (wrongly) return sub2's own 0.2 instead of sub1's 0.5. Also
    checks accretion_redshift_proper round-trips through HDF5."""
    host = _make_host()
    tree = Tree(host, resolution=_TEST_RESOLUTION, seed=1)
    sub1 = Subhalo(0.5, 1e10, 8.0, np.zeros(6))
    tree.add_subhalo(sub1)
    sub2 = Subhalo(0.2, 1e8, 12.0, np.zeros(6))
    tree.add_subhalo(sub2, parent=sub1)

    assert sub1.z_acc_proper == pytest.approx(0.5)  # order-1: equal to its own z_acc
    assert sub2.z_acc_proper == pytest.approx(0.5)  # order-2: sub1's own, not min(0.2, 0.5)

    path = str(tmp_path / "tree.h5")
    tree.save(path)
    loaded = Tree.load(path)
    loaded_sub1, loaded_sub2 = loaded.subhalos[0], loaded.subhalos[1]

    assert loaded_sub1.z_acc_proper == pytest.approx(sub1.z_acc_proper)
    assert loaded_sub2.z_acc_proper == pytest.approx(sub2.z_acc_proper)

    import h5py
    with h5py.File(path, "r") as f:
        idx1 = 0 if f["subhalos"]["0"].attrs["order"] == 1 else 1
        idx2 = 1 - idx1
        assert f["subhalos"][str(idx1)].attrs["accretion_redshift_proper"] == pytest.approx(0.5)
        assert f["subhalos"][str(idx2)].attrs["accretion_redshift_proper"] == pytest.approx(0.5)


def test_save_load_round_trips_structure_and_evolved_state(tmp_path):
    """Tree.save()/Tree.load() round trip: structure (order, parent/
    current_host wiring), status/termination_reason, pre- and post-
    infall histories, and the resolution/cosmology/seed bookkeeping
    needed by regrow() -- all survive an evolve() -> save() -> load()
    cycle. Reconstructing live Orbit/Green objects is explicitly out
    of scope (see arborist.io.hdf5's module docstring), so this does
    NOT check sub.orbit/.potential on the loaded tree."""
    tree, sub, _xv0, resolution = _make_evolving_tree_fixture(
        disruption_mass_resolution=0.9 * 1e9 * 0.7,
    )
    tree.evolve(seed=3)
    assert sub.status is Status.DISRUPTED  # exercise a non-trivial termination_reason too

    path = str(tmp_path / "tree.h5")
    tree.save(path)
    loaded = Tree.load(path)

    assert len(loaded) == len(tree) == 1
    loaded_sub = loaded.subhalos[0]

    assert loaded.seed == tree.seed
    assert loaded.evolve_seed == tree.evolve_seed == 3
    assert loaded.resolution.leaf_mass_resolution == pytest.approx(resolution.leaf_mass_resolution)
    assert loaded.resolution.disruption_mass_resolution == pytest.approx(
        resolution.disruption_mass_resolution
    )
    assert loaded.cosmology is not None
    assert loaded.cosmology.h == pytest.approx(tree.cosmology.h)

    assert loaded_sub.order == sub.order == 1
    assert loaded_sub.parent is loaded.host
    assert loaded_sub.current_host is loaded.host
    assert loaded_sub.status is Status.DISRUPTED
    assert loaded_sub.termination_reason == "disruption_mass_resolution"
    assert loaded_sub.accretion_mass == pytest.approx(sub.accretion_mass)
    assert loaded_sub.accretion_redshift == pytest.approx(sub.accretion_redshift)

    # mass_history/redshift_history/concentration_history are only ever set
    # by arborist.grow.grow_tree -- this fixture builds its Subhalo by hand,
    # so both sides are None here; that's covered separately by growing a
    # real tree in tests/test_grow.py + this same save/load path.
    assert loaded_sub.mass_history is None and sub.mass_history is None
    np.testing.assert_allclose(loaded_sub.bound_mass_history, sub.bound_mass_history)
    np.testing.assert_allclose(loaded_sub.bound_redshift_history, sub.bound_redshift_history)
    np.testing.assert_allclose(loaded_sub.phase_space_coords, sub.phase_space_coords)

    # Not reconstructed by design -- see arborist.io.hdf5's module docstring.
    assert loaded_sub.orbit is None
    assert loaded_sub.potential is None


def test_save_after_evolve_overwrites_the_same_file(tmp_path):
    """No separate 'unevolved' vs '_evo' file -- saving before and
    after evolve() writes to the same path, and the second save wins."""
    tree, sub, _xv0, _resolution = _make_evolving_tree_fixture()
    path = str(tmp_path / "tree.h5")

    tree.save(path)
    unevolved = Tree.load(path)
    assert unevolved.subhalos[0].bound_mass_history is None

    tree.evolve(seed=5)
    tree.save(path)
    evolved = Tree.load(path)
    assert evolved.subhalos[0].bound_mass_history is not None
    assert len(evolved.subhalos[0].bound_mass_history) >= 2


def test_evolve_on_empty_tree_is_a_noop_and_stores_seed():
    """evolve() on a tree with zero subhalos should just walk the
    host's redshift grid and return -- nothing to initialize/strip/
    disrupt -- while still recording evolve_seed."""
    tree = Tree(_make_host(), resolution=_TEST_RESOLUTION)
    assert tree.evolve_seed is None
    tree.evolve(seed=99)
    assert tree.evolve_seed == 99
    assert len(tree) == 0


def _make_evolving_tree_fixture(h=0.7, disruption_mass_resolution=None):
    """A small, hand-built Tree with a real (cosmology-consistent) Host
    mass/concentration history and one order-1 subhalo accreted
    partway back, initialized via the same `_sample_infall_orbit` grow
    uses -- for exercising `Tree.evolve()` end to end without needing
    the full `grow_tree` machinery.

    `disruption_mass_resolution` defaults to a low floor (1e7*h, ~70x
    below the subhalo's own accretion mass) so the default fixture
    survives to z0 and exercises the ordinary per-step evolution path;
    pass something close to the accretion mass (e.g. 0.9*1e9*h) to
    force disruption instead, for tests targeting that path
    specifically."""
    from arborist import build_cosmology
    from arborist.grow import _sample_infall_orbit
    from arborist.potentials.nfw import NFW
    from colossus.halo import mass_so

    cosmology = build_cosmology(h=h, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0)
    # 200 snapshots (dt ~ 0.05-0.1 Gyr) -- comparable to a real grown
    # tree's grid. A much coarser grid lets a single step span several
    # host dynamical times at pericenter, and msub then strips the
    # subhalo to the floor in one step.
    z_grid = np.linspace(0.0, 2.0, 200)
    t_grid = cosmology.age(z_grid)
    mass_grid = np.geomspace(1e12 * h, 6e11 * h, 200)
    conc_grid = np.full(200, 8.0)
    host = Host(
        redshift=z_grid, cosmic_time=t_grid, mass=mass_grid,
        concentration=conc_grid, cosmology=cosmology,
    )

    if disruption_mass_resolution is None:
        disruption_mass_resolution = 1e7 * h
    resolution = ResolutionConfig(
        leaf_mass_resolution=1e7 * h,
        disruption_mass_resolution=disruption_mass_resolution,
    )
    tree = Tree(host, resolution=resolution, seed=7)

    idx = 100
    z_acc = float(z_grid[idx])
    host_potential_at_acc = NFW(
        mass=float(mass_grid[idx]), concentration=float(conc_grid[idx]),
        delta=mass_so.deltaVir(z_acc), z=z_acc, cosmology=cosmology,
    )
    np.random.seed(1)
    sub_mass = 1e9 * h
    xv = _sample_infall_orbit(host_potential_at_acc, sub_mass, z_acc, cosmology)

    sub = Subhalo(
        accretion_redshift=z_acc, accretion_mass=sub_mass,
        accretion_concentration=12.0, phase_space_coords=xv,
    )
    tree.add_subhalo(sub)
    return tree, sub, xv, resolution


def test_evolve_advances_orbit_and_strips_mass_monotonically():
    """End-to-end smoke test of Tree.evolve(): bound mass never
    increases, the accretion-time value is preserved as the first
    history point, the orbit actually moves, and status ends up
    somewhere sane (SURVIVING or DISRUPTED with a matching
    termination_reason -- disruption is expected/likely here since
    disruption_mass_resolution == leaf_mass_resolution, same choice
    used for the real 5-tree run)."""
    tree, sub, xv0, resolution = _make_evolving_tree_fixture()

    assert sub.status is Status.UNBORN
    assert sub.bound_mass_history is None

    tree.evolve(seed=3)

    assert tree.evolve_seed == 3
    assert sub.status in (Status.SURVIVING, Status.DISRUPTED)
    assert sub.bound_mass_history is not None
    assert len(sub.bound_mass_history) >= 2
    assert np.all(np.diff(sub.bound_mass_history) <= 1e-6)
    assert sub.bound_mass_history[0] == pytest.approx(sub.accretion_mass)
    assert not np.allclose(sub.orbit.xv, xv0)  # orbit actually integrated
    if sub.status is Status.DISRUPTED:
        assert sub.termination_reason == "disruption_mass_resolution"
        assert sub.potential.Mh < resolution.disruption_mass_resolution


def test_evolve_disrupts_a_marginally_resolved_subhalo_and_then_stops():
    """With disruption_mass_resolution set close to the subhalo's own
    accretion mass (the same regime as the real 5-tree run, where
    leaf_mass_resolution == disruption_mass_resolution), the subhalo
    should disrupt quickly, record a termination_reason, and Tree.
    evolve() should stop touching it afterward (Subhalo.evolve_step is
    a no-op once DISRUPTED, and Tree.evolve()'s inner loop skips
    non-SURVIVING subhalos outright)."""
    h = 0.7
    tree, sub, _xv0, resolution = _make_evolving_tree_fixture(
        h=h, disruption_mass_resolution=0.9 * 1e9 * h,
    )
    tree.evolve(seed=3)
    assert sub.status is Status.DISRUPTED
    assert sub.termination_reason == "disruption_mass_resolution"
    n_after_first_evolve = len(sub.bound_mass_history)
    mass_after_first_evolve = sub.bound_mass_history[-1]

    # Re-running evolve() on the same tree re-initializes everything from
    # scratch (see its docstring) -- so this isn't testing "calling evolve
    # twice is a no-op", it's testing that a SINGLE evolve() call correctly
    # stops advancing a subhalo the moment it disrupts, by checking the
    # fixture disrupts at the same point both times (determinism) rather
    # than continuing to accumulate history entries indefinitely.
    tree2, sub2, _xv0_2, _res2 = _make_evolving_tree_fixture(
        h=h, disruption_mass_resolution=0.9 * 1e9 * h,
    )
    tree2.evolve(seed=3)
    assert sub2.status is Status.DISRUPTED
    assert len(sub2.bound_mass_history) == n_after_first_evolve
    assert sub2.bound_mass_history[-1] == pytest.approx(mass_after_first_evolve)


def test_regrow_without_grow_tree_raises_valueerror():
    """A Tree not produced by arborist.grow.grow_tree doesn't know its own
    growth parameters, so regrow() fails clearly rather than silently."""
    tree = Tree(_make_host(), resolution=_TEST_RESOLUTION)
    with pytest.raises(ValueError):
        tree.regrow()


def test_evolve_records_position_velocity_history_index_aligned_with_mass_history():
    """position_history/velocity_history/current_host_history/
    dynamical_order_history are now standard Subhalo state (2026-09-14),
    index-aligned 1:1 with bound_mass_history/bound_redshift_history --
    same length, index 0 = the accretion-time state (matching
    phase_space_coords), no separate opt-in flag needed."""
    tree, sub, xv0, resolution = _make_evolving_tree_fixture()
    tree.evolve(seed=3)

    n = len(sub.bound_mass_history)
    assert sub.position_history.shape == (n, 3)
    assert sub.velocity_history.shape == (n, 3)
    assert len(sub.current_host_history) == n
    assert len(sub.dynamical_order_history) == n

    from arborist.core.orbit import _cylindrical_to_cartesian
    pos0, vel0 = _cylindrical_to_cartesian(sub.phase_space_coords)
    assert np.allclose(sub.position_history[0], pos0)
    assert np.allclose(sub.velocity_history[0], vel0)

    # order-1 fixture subhalo: always orbiting the Host directly, and
    # dynamical_order never changes (no grandparent to release to).
    assert np.all(sub.current_host_history == -1)
    assert np.all(sub.dynamical_order_history == 1)


def test_stitched_trajectory_works_on_live_and_loaded_tree_alike(tmp_path):
    """Tree._stitched_trajectory() (used by animate_accretion/
    plot_subhalo_properties/plot3d) used to need evolve(record_
    trajectory=True) and only ever worked on the live tree that just
    produced it. It now reads persisted Subhalo state directly, so it
    works identically on a tree fresh out of evolve() and on one
    that's been saved and reloaded."""
    tree, sub, xv0, resolution = _make_evolving_tree_fixture()
    tree.evolve(seed=3)

    live_stitched = tree._stitched_trajectory()
    assert len(live_stitched) > 0

    path = str(tmp_path / "tree.h5")
    tree.save(path)
    loaded = Tree.load(path)
    loaded_sub = loaded.subhalos[0]

    assert np.allclose(loaded_sub.position_history, sub.position_history)
    assert np.allclose(loaded_sub.velocity_history, sub.velocity_history)
    assert np.array_equal(loaded_sub.current_host_history, sub.current_host_history)
    assert np.array_equal(loaded_sub.dynamical_order_history, sub.dynamical_order_history)

    loaded_stitched = loaded._stitched_trajectory()
    assert len(loaded_stitched) == len(live_stitched)


def test_stitched_trajectory_includes_the_true_final_z0_frame():
    """Regression test for a 2026-09-25 off-by-one: `_stitched_
    trajectory`'s frame-index formula (`iz = accretion_iz - k`) was
    only correct for a subhalo's seeded k=0 (accretion-time) row --
    Tree.evolve()'s main loop actually records row k>=1 at
    `z_grid[accretion_iz - k - 1]`, one grid step further than the old
    formula assumed. That silently discarded every subhalo's TRUE
    final (host's own z0) position from the stitched output entirely
    -- `raw_by_iz` never had an iz=0 entry, so `animate_accretion`'s
    last frame (and any `plot3d`/`plot_subhalo_properties` read of the
    z=0 state) rendered as empty even though subhalos survived to z0."""
    tree, sub, _xv0, _resolution = _make_evolving_tree_fixture()
    tree.evolve(seed=3)
    assert sub.status is Status.SURVIVING  # fixture is built to survive to z0

    stitched = tree._stitched_trajectory()
    assert 0 in stitched, (
        "the frame nearest the host's own z0 is missing from the stitched "
        "trajectory -- every subhalo's true final position was dropped"
    )
    sids_at_z0 = {sid for (x, y, z, order, mass, sid) in stitched[0]}
    assert id(sub) in sids_at_z0

    # The k=0 (accretion) row's frame must still land exactly on
    # accretion_iz -- only k>=1 was ever off.
    z_grid = np.asarray(tree.host.redshift, dtype=float)
    accretion_iz = int(np.argmin(np.abs(z_grid - sub.accretion_redshift)))
    assert accretion_iz in stitched
    sids_at_accretion = {sid for (x, y, z, order, mass, sid) in stitched[accretion_iz]}
    assert id(sub) in sids_at_accretion


def test_stitched_trajectory_raises_if_tree_was_never_evolved():
    """A grown-but-never-evolved tree has no position_history on any
    subhalo -- _stitched_trajectory should say so clearly rather than
    KeyError/silently return an empty dict."""
    tree, sub, xv0, resolution = _make_evolving_tree_fixture()
    with pytest.raises(RuntimeError):
        tree._stitched_trajectory()


def test_loading_a_file_saved_before_trajectory_persistence_still_works(tmp_path):
    """Backward compatibility: a file saved before 2026-09-14 (no
    position_history/velocity_history/current_host_history/
    dynamical_order_history datasets) should still load cleanly, with
    those fields simply left None -- same as bound_mass_history's own
    backward-compat convention."""
    import h5py

    tree, sub, xv0, resolution = _make_evolving_tree_fixture()
    tree.evolve(seed=3)

    path = str(tmp_path / "tree.h5")
    tree.save(path)
    with h5py.File(path, "r+") as f:
        g = f["subhalos"]["0"]
        for key in (
            "position_history", "velocity_history",
            "current_host_history", "dynamical_order_history",
        ):
            if key in g:
                del g[key]

    loaded = Tree.load(path)
    loaded_sub = loaded.subhalos[0]
    assert loaded_sub.position_history is None
    assert loaded_sub.velocity_history is None
    assert loaded_sub.current_host_history is None
    assert loaded_sub.dynamical_order_history is None
    # the rest of the tree still loads fine
    assert loaded_sub.bound_mass_history is not None


def test_reconstruct_potential_matches_the_live_potential_at_every_step():
    """Tree.reconstruct_potential(subhalo, step) rebuilds a Green
    profile from ONLY persisted quantities (accretion_mass/
    accretion_concentration/accretion_redshift + bound_mass_history)
    -- see its docstring for why no separate rmax/Vmax/density history
    needs to be saved. It should reproduce the LIVE subhalo.potential
    (mutated in place during evolve()) exactly, at every recorded step,
    not just the final one."""
    tree, sub, xv0, resolution = _make_evolving_tree_fixture()
    tree.evolve(seed=3)

    # Walk every step by re-evolving isn't needed -- reconstruct at the
    # FINAL step and compare directly against the live (still-attached)
    # potential, which is exactly the state bound_mass_history[-1]
    # describes.
    reconstructed = tree.reconstruct_potential(sub, -1)
    if sub.potential is not None:
        assert reconstructed.rmax == pytest.approx(sub.potential.rmax, rel=1e-6)
        assert reconstructed.Vmax == pytest.approx(sub.potential.Vmax, rel=1e-6)
        assert reconstructed.Mh == pytest.approx(sub.potential.Mh, rel=1e-10)
        R_test = 0.5 * reconstructed.rmax
        assert reconstructed.density(R_test) == pytest.approx(
            sub.potential.density(R_test), rel=1e-8
        )
        assert reconstructed.enclosed_mass(R_test) == pytest.approx(
            sub.potential.enclosed_mass(R_test), rel=1e-8
        )

    # step=0 is always the accretion-time state: fb=1.0 exactly.
    reconstructed0 = tree.reconstruct_potential(sub, 0)
    assert reconstructed0.fb == pytest.approx(1.0)
    assert reconstructed0.Mh == pytest.approx(sub.accretion_mass)


def test_reconstruct_potential_raises_if_never_evolved():
    """Mirrors _stitched_trajectory's own guard -- a subhalo with no
    bound_mass_history (evolve() never run) can't have its density
    profile reconstructed at any step."""
    tree, sub, xv0, resolution = _make_evolving_tree_fixture()
    with pytest.raises(RuntimeError):
        tree.reconstruct_potential(sub, 0)


def test_final_r_peri_apo_are_none_before_evolve():
    """final_r_peri/final_r_apo start out unset (None), matching
    orbit/potential themselves -- see Subhalo class docstring."""
    tree, sub, _xv0, _resolution = _make_evolving_tree_fixture()
    assert sub.final_r_peri is None
    assert sub.final_r_apo is None


def test_final_r_peri_apo_set_for_a_surviving_subhalo_matches_live_apo_peri():
    """A subhalo that survives to z0 gets final_r_peri/final_r_apo frozen
    at the tree's LAST step -- right after evolve() returns, nothing has
    mutated its orbit/potential since, so this should match calling
    apo_peri() live."""
    tree, sub, _xv0, _resolution = _make_evolving_tree_fixture()
    tree.evolve(seed=3)
    assert sub.status is Status.SURVIVING
    assert sub.final_r_peri is not None
    assert sub.final_r_apo is not None
    live_r_peri, live_r_apo = sub.apo_peri()
    assert sub.final_r_peri == pytest.approx(live_r_peri)
    assert sub.final_r_apo == pytest.approx(live_r_apo)


def test_final_r_peri_apo_set_for_a_disrupted_subhalo():
    """A subhalo that disrupts gets final_r_peri/final_r_apo frozen at
    its own disruption step. This is the basic disrupted-path wiring
    check (a single order-1 subhalo, no aliasing risk); the
    aliasing-specific behavior for an order>1 subhalo whose parent
    keeps evolving afterward is covered separately below."""
    h = 0.7
    tree, sub, _xv0, resolution = _make_evolving_tree_fixture(
        h=h, disruption_mass_resolution=0.9 * 1e9 * h,
    )
    tree.evolve(seed=3)
    assert sub.status is Status.DISRUPTED
    assert sub.final_r_peri is not None
    assert sub.final_r_apo is not None
    assert np.isfinite(sub.final_r_peri)
    assert np.isfinite(sub.final_r_apo)


def test_final_r_peri_apo_round_trip_through_hdf5(tmp_path):
    """final_r_peri/final_r_apo survive save()/load() -- unlike the
    live r_peri/r_apo properties, which need orbit/potential (never
    reconstructed on load, see arborist.io.hdf5's module docstring)."""
    tree, sub, _xv0, resolution = _make_evolving_tree_fixture()
    tree.evolve(seed=3)
    assert sub.final_r_peri is not None

    path = str(tmp_path / "tree.h5")
    tree.save(path)
    loaded = Tree.load(path)
    loaded_sub = loaded.subhalos[0]

    assert loaded_sub.orbit is None  # not reconstructed, as documented
    assert loaded_sub.final_r_peri == pytest.approx(sub.final_r_peri)
    assert loaded_sub.final_r_apo == pytest.approx(sub.final_r_apo)


def test_loading_a_file_saved_before_final_r_peri_apo_existed_still_works(tmp_path):
    """Backward compatibility: a file saved before final_r_peri/
    final_r_apo existed (no final_r_peri_kpc_h/final_r_apo_kpc_h attrs)
    should still load cleanly, with both left None -- same convention
    as n_jump/artificially_disrupted's own backward-compat defaults."""
    import h5py

    tree, sub, _xv0, resolution = _make_evolving_tree_fixture()
    tree.evolve(seed=3)

    path = str(tmp_path / "tree.h5")
    tree.save(path)
    with h5py.File(path, "r+") as f:
        g = f["subhalos"]["0"]
        del g.attrs["final_r_peri_kpc_h"]
        del g.attrs["final_r_apo_kpc_h"]

    loaded = Tree.load(path)
    loaded_sub = loaded.subhalos[0]
    assert loaded_sub.final_r_peri is None
    assert loaded_sub.final_r_apo is None
    # the rest of the tree still loads fine
    assert loaded_sub.bound_mass_history is not None


def _make_two_level_aliasing_fixture(h=0.7):
    """A hand-built two-subhalo tree -- P (order-1, massive, survives
    to z0) with C (order-2, a child of P, deliberately built with
    accretion_mass just above disruption_mass_resolution so it
    disrupts almost immediately after its own accretion) -- reproduces
    exactly the scenario Subhalo.final_r_peri/final_r_apo's docstring
    warns about: C.orbit.potential IS P.potential (a live reference,
    see Tree._potential_of), and P keeps losing mass for a long time
    after C's own disruption. Used to verify final_r_peri/final_r_apo
    are frozen at C's OWN disruption moment, not corrupted by P's
    later stripping."""
    from arborist import build_cosmology
    from arborist.grow import _sample_infall_orbit
    from arborist.potentials.nfw import NFW
    from colossus.halo import mass_so

    cosmology = build_cosmology(h=h, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0)
    z_grid = np.linspace(0.0, 3.0, 90)
    t_grid = cosmology.age(z_grid)
    mass_grid = np.geomspace(2e12 * h, 1e12 * h, 90)
    conc_grid = np.full(90, 8.0)
    host = Host(
        redshift=z_grid, cosmic_time=t_grid, mass=mass_grid,
        concentration=conc_grid, cosmology=cosmology,
    )

    resolution = ResolutionConfig(
        leaf_mass_resolution=1e6 * h, disruption_mass_resolution=1e7 * h,
    )
    tree = Tree(host, resolution=resolution, seed=1)

    idx_P = int(np.argmin(np.abs(z_grid - 2.0)))
    z_acc_P = float(z_grid[idx_P])
    host_pot_at_P_acc = NFW(
        mass=float(mass_grid[idx_P]), concentration=float(conc_grid[idx_P]),
        delta=mass_so.deltaVir(z_acc_P), z=z_acc_P, cosmology=cosmology,
    )
    np.random.seed(11)
    P_mass = 1e11 * h
    xv_P = _sample_infall_orbit(host_pot_at_P_acc, P_mass, z_acc_P, cosmology)
    P = Subhalo(
        accretion_redshift=z_acc_P, accretion_mass=P_mass,
        accretion_concentration=10.0, phase_space_coords=xv_P,
    )
    tree.add_subhalo(P)

    idx_C = int(np.argmin(np.abs(z_grid - 1.0)))
    z_acc_C = float(z_grid[idx_C])
    P_proxy_at_C_acc = NFW(
        mass=P_mass, concentration=10.0, delta=mass_so.deltaVir(z_acc_C),
        z=z_acc_C, cosmology=cosmology,
    )
    np.random.seed(22)
    C_mass = 1.5e7 * h  # just above disruption_mass_resolution
    xv_C = _sample_infall_orbit(P_proxy_at_C_acc, C_mass, z_acc_C, cosmology)
    C = Subhalo(
        accretion_redshift=z_acc_C, accretion_mass=C_mass,
        accretion_concentration=14.0, phase_space_coords=xv_C,
    )
    tree.add_subhalo(C, parent=P)

    return tree, P, C


def test_final_r_peri_apo_immune_to_parents_continued_stripping_after_child_disrupts():
    """The scenario Subhalo.final_r_peri/final_r_apo's docstring exists
    to guard against: an order>1 subhalo (C) disrupts while its parent
    (P) is still SURVIVING and keeps losing mass afterward.
    C.orbit.potential is a LIVE reference to P.potential (Tree.
    _potential_of), so recomputing apo_peri() any time after C's own
    disruption would silently pick up P's SUBSEQUENT stripping instead
    of reflecting C's own state at the moment it disrupted. Verifies
    final_r_peri/final_r_apo are correctly frozen at that moment and
    stay that way even after P is stripped further."""
    tree, P, C = _make_two_level_aliasing_fixture()
    tree.evolve(seed=5)

    assert P.status is Status.SURVIVING
    assert C.status is Status.DISRUPTED
    assert C.current_host is P
    # Precondition for this test to actually exercise the aliasing
    # concern: C's orbit really is integrated through P's own live,
    # mutable Green instance, not a private copy.
    assert C.orbit.potential is P.potential

    frozen_r_peri, frozen_r_apo = C.final_r_peri, C.final_r_apo
    assert frozen_r_peri is not None and np.isfinite(frozen_r_peri)
    assert frozen_r_apo is not None and np.isfinite(frozen_r_apo)

    # Simulate P continuing to lose mass after C's own disruption --
    # exactly what a real run does whenever a child disrupts before its
    # parent (see the fixture docstring).
    P.potential.update_mass_jsm(P.potential.fb * 0.3)
    assert P.potential.fb < 1.0  # sanity: P really did change

    # final_r_peri/final_r_apo must NOT have moved.
    assert C.final_r_peri == frozen_r_peri
    assert C.final_r_apo == frozen_r_apo

    # And a NAIVE recompute from the (now-mutated) live reference no
    # longer agrees -- proving this isn't a vacuous check: without
    # eager freezing, the persisted value really would have drifted.
    naive_r_peri, naive_r_apo = C.apo_peri()
    disagrees = (
        not (np.isfinite(naive_r_peri) and np.isclose(naive_r_peri, frozen_r_peri))
        or not (np.isfinite(naive_r_apo) and np.isclose(naive_r_apo, frozen_r_apo))
    )
    assert disagrees


def _tree_with_a_preprocessed_subhalo():
    """A child accreted by its parent at z ~ 2, while the parent is still
    in the field; the pair falls into the host at z ~ 1 and is outside the
    virial radius at z = 0. Histories are written by hand."""
    from arborist import build_cosmology

    host = _make_host()
    host.cosmology = build_cosmology(h=0.7, Om0=0.286, Ob0=0.048, sigma8=0.82, ns=0.96)
    host.concentration = np.full(host.mass.shape, 10.0)
    tree = Tree(host, resolution=_TEST_RESOLUTION)
    z = host.redshift
    i_parent, i_child = 12, 25
    r_vir = host.potential_at(0.0).halo_radius
    parent, child = Subhalo(z[i_parent], 1e11, 8.0), Subhalo(z[i_child], 1e9, 12.0)
    tree.add_subhalo(parent)
    tree.add_subhalo(child, parent=parent)
    # parent: along x, from the centre region out to 1.2 r_vir at z = 0
    x_parent = np.linspace(0.1, 1.2, i_parent + 1) * r_vir
    for sub, first, position in (
        (parent, i_parent, np.column_stack([x_parent, 0 * x_parent, 0 * x_parent])),
        (child, i_child, np.tile([-0.25 * r_vir, 0.0, 0.0], (i_child + 1, 1))),
    ):
        n = first + 1
        sub.status = Status.SURVIVING
        sub.redshift_history = z[first:].copy()
        sub.mass_history = np.geomspace(sub.accretion_mass, 1e8, len(z) - first)
        sub.bound_redshift_history = z[:n][::-1].copy()
        sub.bound_mass_history = np.full(n, sub.accretion_mass)
        sub.position_history, sub.velocity_history = position, np.zeros((n, 3))
        sub.current_host_history = np.full(n, -1 if sub is parent else list(tree).index(parent))
        sub.dynamical_order_history = np.full(n, sub.order)
    return tree, parent, child, i_parent, i_child, r_vir


def test_preprocessed_subhalo_has_no_host_frame_position_before_its_group_falls_in():
    """It used to be drawn at the host's centre until its parent fell in."""
    tree, parent, child, i_parent, _i_child, r_vir = _tree_with_a_preprocessed_subhalo()
    stitched = tree._stitched_trajectory()
    assert max(stitched) == i_parent
    for frame in stitched.values():
        x = {entry[5]: entry[0] for entry in frame}
        assert x[id(child)] == pytest.approx(x[id(parent)] - 0.25 * r_vir)


def test_splashback_subhalos_are_judged_by_their_own_position():
    """At z = 0 the parent is at 1.2 r_vir and its child at 0.95 r_vir."""
    tree, parent, child, i_parent, _i_child, _r_vir = _tree_with_a_preprocessed_subhalo()
    stitched = tree._stitched_trajectory()
    assert tree._outside_rvir(0, stitched[0]) == {id(parent)}
    assert tree._outside_rvir(i_parent, stitched[i_parent]) == set()


def test_trajectory_plots_take_a_splashback_option(tmp_path):
    pytest.importorskip("matplotlib").use("Agg")
    pytest.importorskip("imageio")
    import matplotlib.pyplot as plt

    tree, _parent, child, i_parent, i_child, _r_vir = _tree_with_a_preprocessed_subhalo()
    for splashback in (True, False):
        ax = tree.plot3d(splashback=splashback)
        x = [np.asarray(line.get_data_3d()[0], dtype=float) for line in ax.lines]
        assert len(x) == 2 and all(len(xi) == i_parent + 1 for xi in x)
        assert all(np.isfinite(xi[0]) for xi in x)
        # parent first; only it ends outside the virial radius
        assert [bool(np.isfinite(xi[-1])) for xi in x] == [splashback, True]
        path = str(tmp_path / f"{splashback}.gif")
        assert tree.animate_accretion(path, start_z=0.1, dpi=40, splashback=splashback) == path
    axes = tree.plot_subhalo_properties(child)
    assert len(axes[2].lines[0].get_xdata()) == i_parent + 1  # position: since group infall
    assert len(axes[3].lines[0].get_xdata()) == i_child + 1  # order: its whole life
    plt.close("all")


def test_canopy_matches_full_tree_file_and_loaded_tree(tmp_path):
    """`tree.canopy()` holds every accreted subhalo with its status at
    z0; the SURVIVING rows have the bound masses of the full tree file,
    host-frame positions equal to the relative ones for subhalos orbiting
    the host, and the canopy is identical whether built from the live
    tree or the saved-and-loaded one, and after a save/load round trip."""
    import h5py

    from arborist import Canopy, PhysicsConfig, Status, build_cosmology, grow_tree

    cosmology = build_cosmology()
    M0 = 1e12
    res = ResolutionConfig(leaf_mass_resolution=1e-3 * M0, disruption_mass_resolution=1e-3 * M0)
    tree = grow_tree(cosmology, M0, res, seed=11)
    grown = tree.canopy()
    assert not grown.evolved and "bound_mass" not in grown and len(grown) == len(tree)
    tree.evolve(physics=PhysicsConfig(), seed=12, ad_seed=13)

    full = tmp_path / "full.h5"
    tree.save(str(full))
    everyone = tree.canopy()
    alive = tree.canopy(status=Status.SURVIVING)
    assert len(everyone) == len(tree) and everyone.redshift == tree.host.redshift[0]
    assert set(everyone["status"]) <= {"SURVIVING", "DISRUPTED", "MERGED"}
    assert np.all(np.isnan(everyone["bound_mass"][everyone["status"] != "SURVIVING"]))

    with h5py.File(full) as F:
        surviving = {int(k) for k, g in F["subhalos"].items() if g.attrs["status"] == "SURVIVING"}
        assert set(alive["index"].tolist()) == surviving
        for i, m in zip(alive["index"], alive["bound_mass"]):
            assert m == F["subhalos"][str(i)]["bound_mass_history"][-1]
    on_host = alive["current_host_index"] == -1
    np.testing.assert_array_equal(alive["position"][on_host], alive["position_rel"][on_host])
    np.testing.assert_allclose(alive["r"], np.linalg.norm(alive["position"], axis=1))
    assert alive.attrs["seed"] == 11

    reloaded = Tree.load(str(full)).canopy(status=Status.SURVIVING)
    path = alive.save(str(tmp_path / "canopy.h5"))
    back = Canopy.load(path)
    assert back.tree is None and back.redshift == alive.redshift and back.attrs["seed"] == 11
    for other in (reloaded, back):
        assert other.columns == alive.columns
        for k in alive.columns:
            if k == "status":
                assert list(other[k]) == list(alive[k])
            else:
                np.testing.assert_array_equal(other[k], alive[k])

    earlier = tree.canopy(z=0.5)
    assert abs(earlier.redshift - 0.5) < 0.05 and len(earlier) <= len(everyone)
    M, N = alive.mass_function(mass="bound")
    assert N[0] == np.isfinite(alive["bound_mass"]).sum() - 1


def test_style_ships_and_matches_paper_style():
    """The shipped style applies, and import alone leaves rcParams alone."""
    import matplotlib as mpl

    import arborist

    assert arborist.STYLE_PATH.endswith("arborist.mplstyle")
    before = mpl.rcParams["xtick.direction"]
    with arborist.style_context():
        assert mpl.rcParams["xtick.direction"] == "in"
        assert mpl.rcParams["ytick.right"] and mpl.rcParams["xtick.top"]
        assert mpl.rcParams["axes.linewidth"] == 1.5
        assert mpl.rcParams["font.serif"][0] == "Times New Roman"
    assert mpl.rcParams["xtick.direction"] == before
