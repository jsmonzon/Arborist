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


@pytest.mark.parametrize("precision, rtol", [("double", 0), ("single", 1e-6)])
def test_save_load_and_canopy(tree, tmp_path, precision, rtol):
    tree.save(tmp_path / "tree.h5", precision=precision)
    again = Tree.load(tmp_path / "tree.h5")
    assert len(again) == len(tree)
    np.testing.assert_array_equal(again.host.mass, tree.host.mass)
    for a, b in zip(tree, again):
        assert (a.order, a.status, a.accretion_mass) == (b.order, b.status, b.accretion_mass)
        for name in ("mass_history", "bound_mass_history", "position_history", "velocity_history",
                     "current_host_history", "dynamical_order_history"):
            assert getattr(b, name).dtype == getattr(a, name).dtype
            np.testing.assert_allclose(getattr(b, name), getattr(a, name), rtol=rtol)

    alive = tree.canopy(status=Status.SURVIVING)
    assert 0 < len(alive) < len(tree)
    assert np.all(alive["bound_mass"] > 0)
    alive.save(tmp_path / "canopy.h5", precision=precision)
    loaded = Canopy.load(tmp_path / "canopy.h5")
    np.testing.assert_allclose(loaded["bound_mass"], alive["bound_mass"], rtol=rtol)
    np.testing.assert_array_equal(loaded["dynamical_order"], alive["dynamical_order"])


def test_evolving_a_loaded_tree_again(tree, tmp_path):
    """A tree read from a file can be evolved again, with other physics and
    then with the original settings; the second gives the original back."""
    h5py = pytest.importorskip("h5py")
    tree.save(tmp_path / "a.h5", precision="double")
    again = Tree.load(tmp_path / "a.h5")
    again.evolve(PhysicsConfig(A_tidal=0.8, merger_crit=-1.0), seed=1, ad_seed=2)
    again.evolve(tree.physics_config, seed=tree.evolve_seed, ad_seed=tree.ad_seed)
    again.save(tmp_path / "b.h5", precision="double")
    with h5py.File(tmp_path / "a.h5") as a, h5py.File(tmp_path / "b.h5") as b:
        names = []
        a.visititems(lambda name, item: names.append(name) if isinstance(item, h5py.Dataset) else None)
        assert len(names) > 30
        for name in names:
            np.testing.assert_array_equal(a[name][()], b[name][()], err_msg=name)


def test_release_rate(tree):
    """0 switches the random releases off; inf releases more than the default."""
    default = tree.evolve_counts["released"]
    seeds = dict(seed=tree.evolve_seed, ad_seed=tree.ad_seed)
    counts = {}
    for rate in (0.0, float("inf")):
        again = tree.regrow()
        again.evolve(PhysicsConfig(release_rate=rate), **seeds)
        counts[rate] = again.evolve_counts["released"]
    assert counts[0.0] == 0 < default <= counts[float("inf")]


def test_mass_function(tree):
    """dN/dlog m adds up to the number of subhalos, and agrees with N(>m)."""
    canopy = tree.canopy()
    m, dn = canopy.mass_function()
    np.testing.assert_allclose(np.sum(dn) * np.log10(m[1] / m[0]), len(tree))
    edges = np.logspace(12, 15, 13)
    m, dn = canopy.mass_function(edges)
    _, above = canopy.mass_function(edges, cumulative=True)
    np.testing.assert_allclose(dn * np.diff(np.log10(edges)), -np.diff(above))
    assert len(canopy.mass_function(8)[0]) == 8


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
        viz.plot_radial_distribution(alive, normalized=True)
        viz.plot_mass_function(alive, relative=False, cumulative=True)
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


def test_host_potential_is_finite_before_its_history_starts(tree):
    """An infall near zmax can be recorded a snapshot or two before the
    host's own history starts; it used to meet a NaN potential there."""
    host = tree.host
    known = np.flatnonzero(np.isfinite(host.mass) & np.isfinite(host.concentration))
    first, saved = known[-1], (host.mass[known[-1]], host.concentration[known[-1]])
    host.mass[first] = host.concentration[first] = np.nan
    try:
        p = host.potential_at(float(host.redshift[first]))
        assert p.mass == host.mass[known[-2]]
        assert p.concentration == host.concentration[known[-2]]
    finally:
        host.mass[first], host.concentration[first] = saved


@pytest.mark.parametrize("params", [(0.57, 0.38, -0.01, 0.0), (0.943, -0.158, 0.0488, 0.202),
                                    (1.14, -0.33, 0.059, 0.65)])
def test_average_growth_does_not_depend_on_the_leaf_mass(params):
    """The leaf mass only divides a halo's growth into resolved mergers and
    smooth accretion; their sum must stay the same. (gamma3 used to be
    missing from the smooth part.) No tree is grown."""
    from arborist.grow import (ParkinsonParams, _JuresTable, _R_factor,
                               _smooth_accretion_fraction, _update_branch_state)

    cosmology, params = build_cosmology(**BOLSHOIP), ParkinsonParams(*params)
    jures = _JuresTable.build(params)

    def growth_rate(mass, leaf):
        s = _update_branch_state(cosmology, params, mass, 0.0, leaf, 0.04 * leaf)
        smooth = _smooth_accretion_fraction(s, params, jures) / s.dW
        q = np.geomspace(s.qres, 0.5, 400)
        norm = s.NupperOverdW / ((0.5**s.eta - s.qres**s.eta) / s.eta)
        rate = [norm * x ** (s.eta - 1) * _R_factor(s, params, cosmology, x) for x in q]
        y = q**2 * rate
        return smooth + np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(np.log(q)))  # mass fraction per unit W

    for mass in (1e9, 1e12):
        rates = [growth_rate(mass, leaf) for leaf in (1e-4 * mass, 1e-2 * mass, 0.2 * mass)]
        assert np.ptp(rates) < 5e-3 * rates[0]


def test_radial_orbits_pass_through_the_centre():
    """A subhalo on a radial orbit through its host's centre must keep its
    energy. (It used to be thrown out at a huge speed.)"""
    from colossus.halo import mass_so

    from arborist.core.orbit import integrate_orbits
    from arborist.potentials.green import Green

    cosmology = build_cosmology(**BOLSHOIP)
    host = Green(accretion_mass=2e10, accretion_concentration=4.4, delta=mass_so.deltaVir(2.0),
                 z=2.0, cosmology=cosmology)
    rng = np.random.default_rng(5)
    n = 5000
    r = host.rh * 10 ** rng.uniform(-3, -0.5, n)
    v = np.array([host.circular_velocity(x) for x in r]) * rng.uniform(0.02, 1.4, n)
    v_t = v * 10 ** rng.uniform(-8, -1, n)                       # little angular momentum
    zero = np.zeros(n)
    before = np.stack([r, zero, zero, -v, v_t, zero], axis=1)      # R, phi, z, V_R, V_phi, V_z
    after = integrate_orbits(before, [host] * n, 0.06, h=BOLSHOIP["h"])

    def energy(xv):
        radius = np.hypot(xv[:, 0], xv[:, 2])
        return 0.5 * np.sum(xv[:, 3:] ** 2, axis=1) + np.array([host.potential(x) for x in radius])

    e0, e1 = energy(before), energy(after)
    assert np.max(np.abs(e1 / e0 - 1)) < 0.01
