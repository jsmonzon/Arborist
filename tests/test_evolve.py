"""
Tests of `arborist.evolve`: the Arborist-specific evolution rules (clamped
Coulomb log, release on host termination, relative disruption floor) and the
batched evolution, which must reproduce the scalar reference subhalo by
subhalo.
"""

import numpy as np
import pytest
from arborist import Host, Subhalo, Tree, build_cosmology
from arborist.config import PhysicsConfig, ResolutionConfig
from arborist.core.orbit import _coulomb_log
from arborist.core.subhalo import Status
from arborist.potentials.nfw import NFW
from arborist import build_cosmology
from arborist.core.orbit_batch import HAVE_NUMBA
from arborist.evolve import evolve_tree
from arborist.grow import grow_tree


# ----------------------------------------------------------------------
# Arborist's evolution rules
# ----------------------------------------------------------------------

H = 0.7
FLOOR = 1e8 * H  # absolute disruption mass [Msun/h]


class _Mass:
    def __init__(self, mass):
        self.mass = mass


def test_coulomb_log_is_clamped_at_the_floor():
    assert _coulomb_log(_Mass(1e10), 1e8) == pytest.approx(np.log(100.0))
    assert _coulomb_log(_Mass(1e8), 1e10) == 0.0
    assert _coulomb_log(_Mass(1e8), 1e10, floor=None) == pytest.approx(np.log(0.01))


def _tree_with_doomed_parent(parent_iz, child_iz, parent_mass=0.5 * FLOOR, resolution=None):
    """Host + an order-1 parent whose accretion mass is below the
    disruption floor (so it is disrupted the step it is accreted) + an
    order-2 child, massive enough to survive, accreted onto the parent
    at `child_iz` (> parent_iz: while the parent is still in the field;
    <= parent_iz: after the parent is already gone)."""
    from arborist.grow import _sample_infall_orbit
    from colossus.halo import mass_so

    cosmology = build_cosmology(h=H, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0)
    n = 120
    z = np.linspace(0.0, 2.0, n)
    host = Host(redshift=z, cosmic_time=cosmology.age(z), mass=np.geomspace(1e12 * H, 6e11 * H, n),
                concentration=np.full(n, 8.0), cosmology=cosmology)
    tree = Tree(host, resolution=resolution or ResolutionConfig(
        leaf_mass_resolution=FLOOR, disruption_mass_resolution=FLOOR))
    np.random.seed(2)

    def xv_in(M, c, zz, m):
        return _sample_infall_orbit(NFW(mass=M, concentration=c, delta=mass_so.deltaVir(zz),
                                        z=zz, cosmology=cosmology), m, zz, cosmology)

    parent = Subhalo(accretion_redshift=z[parent_iz], accretion_mass=parent_mass,
                     accretion_concentration=10.0,
                     phase_space_coords=xv_in(host.mass[parent_iz], 8.0, z[parent_iz], parent_mass))
    parent.redshift_history = z[parent_iz:]
    parent.mass_history = np.geomspace(5e11 * H, 1e11 * H, n - parent_iz)  # a big field halo
    parent.concentration_history = np.full(n - parent_iz, 10.0)
    tree.add_subhalo(parent)

    child = Subhalo(accretion_redshift=z[child_iz], accretion_mass=1e10 * H,
                    accretion_concentration=12.0,
                    phase_space_coords=xv_in(5e11 * H, 10.0, z[child_iz], 1e10 * H))
    tree.add_subhalo(child, parent=parent)
    return tree, parent, child


def test_child_is_released_to_the_host_when_its_parent_disrupts():
    tree, parent, child = _tree_with_doomed_parent(parent_iz=60, child_iz=80)
    tree.evolve(seed=1)
    assert parent.status is Status.DISRUPTED
    assert child.current_host is tree.host
    assert child.n_jump == 1
    assert tree.evolve_counts["released_on_termination"] == 1
    # host index recorded as -1 (the Host) from the release onward
    assert child.current_host_history[0] != -1 and child.current_host_history[-1] == -1


def test_child_accreted_onto_an_already_disrupted_parent_is_passed_up():
    tree, parent, child = _tree_with_doomed_parent(parent_iz=60, child_iz=40)
    tree.evolve(seed=1)
    assert parent.status is Status.DISRUPTED
    assert child.current_host is tree.host
    assert tree.evolve_counts["passed_up_at_accretion"] == 1
    assert np.all(child.current_host_history == -1)


def test_satgen_behaviour_keeps_the_child_on_its_disrupted_parent():
    tree, parent, child = _tree_with_doomed_parent(parent_iz=60, child_iz=80)
    tree.evolve(physics=PhysicsConfig(release_on_host_termination=False), seed=1)
    assert parent.status is Status.DISRUPTED
    assert tree.evolve_counts["released_on_termination"] == 0
    assert child.current_host_history[0] != -1


def test_child_is_released_to_the_host_when_its_parent_merges(monkeypatch):
    # force the (well-resolved) parent -- and only the parent -- to merge
    # at its first check, on its accretion step
    tree, parent, child = _tree_with_doomed_parent(parent_iz=60, child_iz=80, parent_mass=1e11 * H)
    original = Subhalo.merge_if_close

    def merge_parent_only(self, parent_rmax, parent_Vmax, merger_crit):
        return original(self, parent_rmax, parent_Vmax, 10.0 if self is parent else merger_crit)

    monkeypatch.setattr(Subhalo, "merge_if_close", merge_parent_only)
    tree.evolve(seed=1)
    assert parent.status is Status.MERGED
    assert child.n_jump == 1
    assert tree.evolve_counts["released_on_termination"] == 1
    assert child.current_host is tree.host


def test_relative_disruption_floor_uses_each_subhalos_own_accretion_mass(tmp_path):
    fraction = 0.5
    res = ResolutionConfig(leaf_mass_resolution=FLOOR, disruption_mass_resolution=FLOOR,
                           relative_disruption_fraction=fraction)
    tree, parent, child = _tree_with_doomed_parent(parent_iz=60, child_iz=80,
                                                   parent_mass=1e11 * H, resolution=res)
    tree.evolve(seed=1)
    for sub in (parent, child):  # each is cut at its own fraction * m_acc
        assert sub.bound_mass_history.min() >= fraction * sub.accretion_mass * (1 - 1e-12)
        if sub.status is Status.DISRUPTED:
            assert sub.bound_mass_history[-1] == pytest.approx(fraction * sub.accretion_mass)
    assert any(s.status is Status.DISRUPTED for s in (parent, child))
    path = tmp_path / "t.h5"
    tree.save(str(path))
    assert Tree.load(str(path)).resolution.relative_disruption_fraction == fraction


def test_relative_disruption_fraction_below_the_dash_floor_is_rejected():
    with pytest.raises(ValueError):
        ResolutionConfig(leaf_mass_resolution=1.0, disruption_mass_resolution=1.0,
                         relative_disruption_fraction=1e-6)


# ----------------------------------------------------------------------
# Batched vs scalar evolution of a grown tree
# ----------------------------------------------------------------------

BACKENDS = ["numpy"] + (["numba"] if HAVE_NUMBA else [])
M0 = 2e11  # Msun/h: small enough to evolve in a few seconds


@pytest.fixture(scope="module")
def tree():
    cosmology = build_cosmology(h=0.7, Om0=0.286, Ob0=0.048, sigma8=0.82, ns=0.96)
    resolution = ResolutionConfig(leaf_mass_resolution=1e-3 * M0,
                                  disruption_mass_resolution=1e-4 * M0,
                                  spatial_resolution_kpc_h=1e-3)
    return grow_tree(cosmology, M0, resolution=resolution, seed=11, z0=0.0, zmax=20.0)


def _evolve(tree, release, **kwargs):
    """Evolve `tree` in place; return (status, mass history, position
    history) for every accreted subhalo."""
    evolve_tree(tree, physics=PhysicsConfig(), seed=5, ad_seed=6, release=release, **kwargs)
    return [(s.status, np.array(s.bound_mass_history), np.array(s.position_history))
            for s in tree.subhalos if s.bound_mass_history is not None]


@pytest.mark.slow
@pytest.mark.parametrize("release", [False, True])
@pytest.mark.parametrize("backend", BACKENDS)
def test_batched_matches_scalar(tree, backend, release):
    expect = _evolve(tree, release, integrator="scalar")
    counts_expect = dict(tree.evolve_counts)
    got = _evolve(tree, release, integrator="batched", backend=backend)
    assert dict(tree.evolve_counts) == counts_expect
    assert len(got) == len(expect) > 10
    for (s1, m1, x1), (s2, m2, x2) in zip(got, expect):
        assert s1 is s2
        assert m1.shape == m2.shape
        np.testing.assert_allclose(m1, m2, rtol=1e-8)
        np.testing.assert_allclose(x1, x2, rtol=1e-6, atol=1e-6)  # kpc/h


def test_unknown_integrator_is_rejected(tree):
    with pytest.raises(ValueError):
        tree.evolve(integrator="leapfrog")
