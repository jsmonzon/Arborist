"""
Tests of the surface density maps: the projected profiles against direct
integration, mass conservation on the pixel grid, and the mass budget of
a whole map (masses are inclusive, so the smooth parts must add up to the
host's virial mass).
"""

import numpy as np
import pytest
from scipy.integrate import quad

from arborist import rings
from arborist import PhysicsConfig, ResolutionConfig, build_cosmology, grow_tree
from arborist.potentials.green import Green
from arborist.potentials.nfw import NFW
from arborist.projection import _deposit, mass_within, project_nfw, project_profile, surface_density


@pytest.fixture(scope="module")
def cosmology():
    return build_cosmology(h=0.7, Om0=0.286, Ob0=0.048, sigma8=0.82, ns=0.96)


@pytest.fixture(scope="module")
def tree(cosmology):
    resolution = ResolutionConfig(leaf_mass_resolution=10**8.5, disruption_mass_resolution=1e7)
    tree = grow_tree(cosmology, 1e12, resolution=resolution, seed=8)
    tree.evolve(physics=PhysicsConfig(), seed=1)
    return tree


def _direct(profile, R, r_cut):
    u_max = np.arccosh(r_cut / R)
    return 2 * quad(lambda u: profile.density(R * np.cosh(u)) * R * np.cosh(u), 0, u_max, limit=300)[0]


@pytest.mark.parametrize("r_cut_over_rs", [0.5, 10.0, 20.0])
def test_truncated_nfw_matches_direct_integration(cosmology, r_cut_over_rs):
    nfw = NFW(1e12, 10.0, delta=200.0, z=0.0, cosmology=cosmology)
    r_cut = r_cut_over_rs * nfw.scale_radius
    R = np.array([0.01, 0.3, 0.9, 1.0, 1.1, 3.0, 9.0, 15.0]) * nfw.scale_radius
    expected = [_direct(nfw, r, r_cut) if r < r_cut else 0.0 for r in R]
    np.testing.assert_allclose(project_nfw(R, nfw, r_cut), expected, rtol=1e-3)


def test_untruncated_nfw_is_the_limit_of_a_distant_cut(cosmology):
    nfw = NFW(1e12, 10.0, delta=200.0, z=0.0, cosmology=cosmology)
    R = np.array([0.01, 0.5, 2.0, 10.0]) * nfw.scale_radius
    np.testing.assert_allclose(project_nfw(R, nfw), project_nfw(R, nfw, 1e5 * nfw.scale_radius), rtol=1e-3)


@pytest.mark.parametrize("fb", [0.9, 0.1, 0.001])
def test_projected_green_profile_conserves_mass(cosmology, fb):
    green = Green(1e10, 15.0, delta=200.0, z=1.0, cosmology=cosmology)
    green.update_mass_jsm(fb)
    sigma = project_profile(green, green.rh)
    R = np.logspace(-5, 0, 20001) * green.rh
    integrand = 2 * np.pi * R**2 * sigma(R)
    mass = np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(np.log(R)))
    assert mass == pytest.approx(mass_within(green, green.rh), rel=2e-3)


def test_truncation_radius_starts_at_the_virial_radius_and_shrinks(cosmology):
    green = Green(1e10, 15.0, delta=200.0, z=1.0, cosmology=cosmology)
    radii = [green.truncation_radius]
    for fb in (0.5, 0.1, 0.01):
        green.update_mass_jsm(fb)
        radii.append(green.truncation_radius)
    assert radii[0] == pytest.approx(green.rh)
    assert np.all(np.diff(radii) < 0)


@pytest.mark.parametrize("r_cut_pixels", [0.3, 0.51, 1.0, 3.0, 6.0, 25.0, 40.0])
def test_small_halos_keep_their_mass_wherever_they_fall_in_a_pixel(cosmology, r_cut_pixels):
    green = Green(1e10, 15.0, delta=200.0, z=1.0, cosmology=cosmology)
    green.update_mass_jsm(0.1)
    sigma, mass = project_profile(green, green.rh), mass_within(green, green.rh)
    d, n = green.rh / r_cut_pixels, 90
    for x, y in np.random.default_rng(0).uniform(-d, d, size=(30, 2)):
        image = np.zeros((n, n))
        _deposit(image, n * d / 2, x, y, sigma, green.rh, mass, oversample=8)
        assert image.sum() * d**2 == pytest.approx(mass, rel=1e-6 if r_cut_pixels < 32 else 0.01)


@pytest.mark.parametrize("z", [0.0, 0.5, 1.5, 3.0])
def test_maps_add_up_to_the_mass_histories(tree, z):
    # The tolerance is the Green profile's own: inside the accretion virial
    # radius its density integrates to within several per cent of the bound
    # mass (up to 8% more at c ~ 4, hence the z = 3 map's 2.4%).
    iz = rings.snapshot_indices(tree, z)[0]
    wide = 4 * tree.host.potential_at(z).halo_radius
    for splashback in (True, False):
        smap = surface_density(tree, z=z, half_width=wide, splashback=splashback)
        _, mass = rings.host_growth_track(tree, splashback=splashback)
        assert smap.total.sum() * smap.pixel_size**2 == pytest.approx(mass[iz], rel=0.035)


def test_nested_subhalos_are_not_counted_twice(tree):
    r_vir = tree.host.potential_at(0.0).halo_radius
    smap = surface_density(tree, half_width=4 * r_vir)
    assert any(s.dynamical_order > 1 for s in smap.drawn)
    area = smap.pixel_size**2
    direct = sum(s.bound_mass_history[-1] for s in smap.drawn if s.current_host is tree.host)
    assert smap.host.sum() * area == pytest.approx(smap.host_mass - direct, rel=0.005)
    assert smap.subhalos.sum() * area == pytest.approx(direct, rel=0.06)

    inclusive = surface_density(tree, half_width=4 * r_vir, subtract_substructure=False)
    assert inclusive.host.sum() * area == pytest.approx(smap.host_mass, rel=0.005)
    assert inclusive.total.sum() > smap.total.sum()


def test_splashback_option_only_removes_subhalos_outside_the_virial_radius(tree):
    with_, without = (surface_density(tree, npix=50, splashback=flag) for flag in (True, False))
    np.testing.assert_allclose(with_.host, without.host)
    removed = set(with_.drawn) - set(without.drawn)
    assert removed and set(without.drawn) < set(with_.drawn)
    radius = {e[5]: np.linalg.norm(e[:3]) for e in tree._stitched_trajectory()[0]}
    assert all(radius[id(s)] > with_.r_vir for s in removed)
    assert all(radius[id(s)] <= with_.r_vir for s in without.drawn)


def test_subhalos_wait_for_their_group_to_join_the_host(tree):
    entry = rings.host_entry_indices(tree)
    for s in tree.subhalos:
        accreted = rings.snapshot_indices(tree, s.z_acc_proper)[0]
        assert entry[s] < accreted  # M_host still excludes it at the accretion snapshot
        if s.order > 1:
            assert entry[s] <= entry[s.parent]


def test_smooth_host_mass_does_not_dip_at_mergers(tree):
    mass = tree.host.mass
    direct = np.zeros(len(mass))
    for s, first in rings.host_entry_indices(tree).items():
        iz = rings.snapshot_indices(tree, s.bound_redshift_history)
        on = (iz <= first) & (s.current_host_history == -1)
        np.add.at(direct, iz[on], s.bound_mass_history[on])
    smooth = (mass - direct)[np.isfinite(mass)][::-1]  # early to late
    assert np.all(smooth > 0)
    assert np.all(np.diff(smooth) > -0.02 * smooth[:-1])


def test_formation_redshift_and_growth_plot(tree):
    z, mass = rings.host_growth_track(tree)
    expected = z[np.nanargmin(np.abs(mass - 0.5 * mass[0]))]
    assert rings.formation_redshift(tree) == pytest.approx(expected)
    _, inside = rings.host_growth_track(tree, splashback=False)
    ok = np.isfinite(mass)
    assert np.all(inside[ok] <= mass[ok]) and inside[0] < mass[0]
    pytest.importorskip("matplotlib").use("Agg")
    top, bottom = rings.plot_host_growth(tree)
    assert len(top.lines) == 2 and len(bottom.lines) == 1


def test_movie(tree, tmp_path):
    pytest.importorskip("matplotlib")
    imageio = pytest.importorskip("imageio.v2")
    path = tree.animate_surface_density(str(tmp_path / "m.gif"), start_z=0.02, npix=40, dpi=50)
    assert len(imageio.mimread(path)) == rings.snapshot_indices(tree, 0.02)[0] + 1


def test_projections_and_selections(tree):
    maps = {axis: surface_density(tree, npix=100, line_of_sight=axis) for axis in "xyz"}
    np.testing.assert_allclose(maps["x"].host, maps["z"].host)
    assert not np.allclose(maps["x"].subhalos, maps["z"].subhalos)

    everything = maps["z"].drawn
    heavy = surface_density(tree, npix=50, min_mass=1e9).drawn
    assert heavy and set(heavy) < set(everything)
    assert all(s.bound_mass_history[-1] > 1e9 for s in heavy)
    robust = surface_density(tree, npix=50, artificial_disruption=True).drawn
    assert set(robust) == {s for s in everything if not s.artificially_disrupted}

    early = surface_density(tree, z=1.0, npix=50)
    assert early.redshift == pytest.approx(1.0, abs=0.05)
    assert early.host_mass < maps["z"].host_mass


def test_map_survives_a_save_and_load(tree, tmp_path):
    tree.save(str(tmp_path / "tree.h5"))
    loaded = type(tree).load(str(tmp_path / "tree.h5"))
    np.testing.assert_allclose(loaded.surface_density(npix=60).total, tree.surface_density(npix=60).total)


def test_bad_options_and_unevolved_trees_are_rejected(tree, cosmology):
    with pytest.raises(ValueError):
        tree.surface_density(r_cut="rte")
    with pytest.raises(ValueError):
        tree.surface_density(line_of_sight="xy")
    with pytest.raises(RuntimeError):
        grow_tree(cosmology, 1e12, resolution=tree.resolution, seed=8).surface_density()


def test_plot(tree):
    pytest.importorskip("matplotlib").use("Agg")
    ax = tree.plot_surface_density(npix=50)
    assert ax.get_xlabel() == "$x$ [kpc/h]" and ax.get_ylabel() == "$y$ [kpc/h]"
