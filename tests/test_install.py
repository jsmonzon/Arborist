"""
Installation check: does Arborist work on this machine?

    pytest tests/             # about a minute

One small tree -- the docs' reference cluster (1.8e15 Msun/h at z0 = 0.439,
Bolshoi-Planck) at a leaf mass of 1e-3 of the host, a couple of hundred
subhalos -- is grown, evolved, saved, loaded, cut into a canopy and plotted
with every function in `arborist.visualization`. These tests check that
the install works; they are not a test of the physics.
"""
import logging
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import arborist  # noqa: E402
import arborist.visualization as viz  # noqa: E402
from arborist import (  # noqa: E402
    Canopy, PhysicsConfig, ResolutionConfig, Status, Tree, build_cosmology, grow_tree,
)

MVIR, Z0, SEED = 1.8e15, 0.439, 20261220
BOLSHOIP = dict(h=0.678, Om0=0.307, Ob0=0.048, sigma8=0.823, ns=0.96)


@pytest.fixture(scope="module")
def tree():
    logging.disable(logging.INFO)
    warnings.filterwarnings("ignore")
    cosmology = build_cosmology(**BOLSHOIP)
    resolution = ResolutionConfig(leaf_mass_resolution=1e-3 * MVIR,
                                  disruption_mass_resolution=1e-3 * MVIR)
    t0 = time.perf_counter()
    t = grow_tree(cosmology, MVIR, resolution, seed=SEED, z0=Z0)
    t.timing = {"grow": time.perf_counter() - t0}
    t0 = time.perf_counter()
    t.evolve(physics=PhysicsConfig(), seed=SEED + 1, ad_seed=SEED + 2)
    t.timing["evolve"] = time.perf_counter() - t0
    return t


def test_version_and_style():
    assert arborist.__version__
    before = matplotlib.rcParams["xtick.direction"]
    with viz.style_context():
        assert matplotlib.rcParams["xtick.direction"] == "in"
    assert matplotlib.rcParams["xtick.direction"] == before


def test_grow_and_evolve(tree):
    assert len(tree) > 50
    assert abs(tree.host.z0_mass / MVIR - 1) < 1e-6
    statuses = {s.status for s in tree.subhalos}
    assert Status.SURVIVING in statuses and Status.DISRUPTED in statuses
    for s in tree.subhalos:
        assert np.all(np.isfinite(s.bound_mass_history))


def test_speed(tree):
    """Generous limits: a few seconds each on a laptop. Much slower means
    numba is not compiling (or the machine is very busy)."""
    print(f"grow {tree.timing['grow']:.1f} s, evolve {tree.timing['evolve']:.1f} s")
    assert tree.timing["grow"] < 60
    assert tree.timing["evolve"] < 180


def test_ended_subhalos_have_no_position(tree):
    """The step a subhalo is disrupted or merges on is saved with NaN
    position and velocity, and never appears in the host-frame frames
    the movies and orbit plots draw."""
    for s in tree.subhalos:
        if s.status in (Status.DISRUPTED, Status.MERGED):
            assert np.all(np.isnan(s.position_history[-1]))
            assert np.all(np.isnan(s.velocity_history[-1]))
        else:
            assert np.all(np.isfinite(s.position_history))
    for frame in tree._stitched_trajectory().values():
        assert all(np.isfinite(entry[:3]).all() for entry in frame)


def test_smooth_host_mass(tree):
    """The smooth host (host minus its direct subhalos) is positive and no
    heavier than the host."""
    from arborist.io import rings

    direct = rings.direct_subhalo_mass(tree)
    mass = np.asarray(tree.host.mass)
    ok = np.isfinite(mass)
    assert np.all(direct[ok] >= 0) and np.all(mass[ok] - direct[ok] > 0)
    assert direct[0] > 0


def test_save_load_and_canopy(tree, tmp_path):
    tree.save(tmp_path / "tree.h5")
    again = Tree.load(tmp_path / "tree.h5")
    assert len(again) == len(tree)

    alive = tree.canopy(status=Status.SURVIVING)
    assert 0 < len(alive) < len(tree)
    assert np.all(alive["bound_mass"] > 0)
    alive.save(tmp_path / "canopy.h5")
    loaded = Canopy.load(tmp_path / "canopy.h5")
    np.testing.assert_array_equal(loaded["bound_mass"], alive["bound_mass"])


def test_every_plot(tree, tmp_path):
    alive = tree.canopy(status=Status.SURVIVING)
    sub = max((s for s in tree.subhalos if s.status is Status.SURVIVING),
              key=lambda s: s.accretion_mass)
    host = tree.host.potential_at(Z0)
    with viz.style_context():
        viz.plot_merger_tree(tree)
        viz.plot_unevolved_shmf(tree)
        viz.plot_mass_function(alive, mass="bound")
        viz.plot_radial_distribution(alive)
        viz.plot_host_mah(tree)
        viz.plot_host_growth(tree)
        viz.plot_host_growth(tree, normalized=True)
        viz.plot_branch_growth(tree)
        viz.plot_subhalo_history(tree, sub)
        viz.plot_orbits(tree)
        viz.plot_subhalo_history(tree, viz.example_subhalo(tree))
        viz.plot_surface_density(tree, npix=100)
        viz.plot_density_profile(host)
        viz.plot_circular_velocity(host)
    plt.close("all")


def test_movie(tree, tmp_path):
    path = viz.animate_accretion(tree, out_path=str(tmp_path / "movie.gif"), start_z=0.6)
    assert (tmp_path / "movie.gif").stat().st_size > 0 and path


def test_seeds_are_drawn_and_recorded():
    """With no seeds given, the run is random but every seed is stored."""
    cosmology = build_cosmology(**BOLSHOIP)
    resolution = ResolutionConfig(leaf_mass_resolution=1e-2 * MVIR,
                                  disruption_mass_resolution=1e-2 * MVIR)
    t = grow_tree(cosmology, MVIR, resolution, z0=Z0)
    assert isinstance(t.seed, int)
    assert len(t.regrow()) == len(t)
    t.evolve(physics=PhysicsConfig())
    assert isinstance(t.evolve_seed, int) and isinstance(t.ad_seed, int)


def test_forest():
    """Two small trees grown and evolved through a Forest, seeds recorded."""
    from arborist import Forest

    cosmology = build_cosmology(**BOLSHOIP)
    resolution = ResolutionConfig(leaf_mass_resolution=1e-2 * MVIR,
                                  disruption_mass_resolution=1e-2 * MVIR)
    forest = Forest.grow(cosmology, MVIR, n_trees=2, resolution=resolution, z0=Z0)
    forest.evolve()
    a, b = forest.trees
    assert b.seed == a.seed + 1 and b.evolve_seed == a.evolve_seed + 1


def test_host_concentration_is_frozen_at_its_earliest_value(tree):
    """The host's concentration history stops before its mass history; an
    infall there used to get NaN and `grow_tree` never returned."""
    host = tree.host
    last = np.flatnonzero(np.isfinite(host.concentration)).max()
    saved = host.concentration[last]
    host.concentration[last] = np.nan
    try:
        assert host.concentration_at_index(last) == host.concentration[last - 1]
        assert np.isfinite(host.potential_at(float(host.redshift[last])).concentration)
    finally:
        host.concentration[last] = saved
