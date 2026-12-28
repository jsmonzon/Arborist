"""
arborist.visualization.histories
=================================

Histories against log10(1+z), present on the right:

- `plot_host_mah`: the host's V_max, mass and concentration;
- `plot_host_growth`: the host's mass with and without the subhalos
  outside its virial radius (splashback), and their mass fraction;
- `plot_branch_growth`: the host and every branch before infall;
- `plot_subhalo_history`: one subhalo's mass, stripping, distance and order.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from arborist.config import get_logger
from arborist.core.subhalo import Status, Subhalo  # noqa: F401
from arborist.visualization.style import latex_sci

log = get_logger(__name__)

from arborist.io.rings import (direct_subhalo_mass, host_growth_track, splashback_mass,
                               subhalo_growth_track)  # noqa: E402

def plot_host_mah(tree, ax=None):
    """
    Plot the host's own mass-accretion history: two panels sharing
    a log10(1+z) x-axis (this project's convention for any plot
    with redshift as an axis -- see `plot_merger_tree`). Top panel:
    Vmax(z), rebuilt fresh from `Host.potential_at(z)` at every
    sampled redshift (not cached -- matches that method's own
    "no persistent state" design). Bottom panel: host virial mass,
    with NFW concentration on a shared twin axis.

    Adapted from SatGen's `jsm_visualize.Tree_Vis.
    plot_host_properties` -- that version also shows stellar mass
    and intracluster light, which Arborist doesn't model (no
    baryons component wired up yet), so concentration takes their
    place as the other host quantity Arborist actually tracks over
    the same history.

    Parameters
    ----------
    ax : (matplotlib.axes.Axes, matplotlib.axes.Axes), optional
        A (top, bottom) pair of axes to draw onto; otherwise a new
        2-panel figure is created.

    Returns
    -------
    (matplotlib.axes.Axes, matplotlib.axes.Axes)

    Uses matplotlib (installed with Arborist).
    """
    import matplotlib.pyplot as plt

    z = tree.host.redshift
    mass = tree.host.mass
    conc = tree.host.concentration

    # Host.mass/.concentration can be NaN at the earliest (highest-z)
    # grid points the tree-growth algorithm never tracked the host's
    # own progenitor back to -- skip those rather than feed NaN into
    # potential_at()/plotting.
    finite = np.isfinite(mass)
    if conc is not None:
        finite = finite & np.isfinite(conc)
    z, mass = z[finite], mass[finite]
    conc = conc[finite] if conc is not None else None
    log1pz = np.log10(1.0 + z)

    v_max = np.array([tree.host.potential_at(float(zi)).v_max for zi in z])

    if ax is None:
        fig, axes = plt.subplots(2, 1, figsize=(6, 6.5), sharex=True,
                                  constrained_layout=True)
    else:
        axes = ax
        fig = axes[0].figure

    axes[0].plot(log1pz, v_max, color="k")
    axes[0].set_ylabel(r"$V_{\rm max}$ [kpc/Gyr]")
    axes[0].set_yscale("log")
    axes[0].set_title("host properties")

    axes[1].plot(log1pz, mass, color="k", label=r"$M_{\rm h}$")
    axes[1].axhline(tree.host.z0_mass, color="grey", ls="-.", lw=0.8, alpha=0.5)
    axes[1].set_ylabel(r"$M_{\rm h}$ [$M_\odot/h$]")
    axes[1].set_yscale("log")
    axes[1].set_xlabel(r"$\log_{10}(1+z)$")

    if conc is not None and len(conc):
        ax_c = axes[1].twinx()
        ax_c.plot(log1pz, conc, color="C0", ls="--", lw=1.0, label="concentration")
        ax_c.set_ylabel("concentration", color="C0")
        ax_c.tick_params(axis="y", colors="C0")
        # Only the two actually-labeled lines -- get_lines() also
        # picks up the unlabeled axhline above, whose auto-assigned
        # "_childN" label would otherwise leak into this MANUALLY
        # built legend (ax.legend() with no args filters "_"-prefixed
        # labels automatically; passing explicit handles bypasses
        # that, so it has to be done here instead).
        lines = [ln for ln in (axes[1].get_lines() + ax_c.get_lines())
                 if not ln.get_label().startswith("_")]
        axes[1].legend(lines, [ln.get_label() for ln in lines], loc="upper left", frameon=False)
    else:
        axes[1].legend(loc="upper left", frameon=False)

    # log10(1+z) increases going BACK in time, so a plain axis would
    # read right-to-left chronologically -- invert so time flows
    # left (early) -> right (z=0, present), matching the reading
    # direction `plot_merger_tree` already establishes for this same
    # axis convention (there: host/present at the bottom).
    for a in axes:  # set, not toggled: the axes may share x
        a.set_xlim(log1pz.max(), log1pz.min())

    return axes


def plot_subhalo_history(tree, subhalo: Subhalo, ax=None):
    """
    Plot one subhalo's own history across four panels sharing a
    log10(1+z) x-axis (this project's redshift-axis convention --
    see `plot_merger_tree`): mass (the combined `full_mass_history`, host
    mass shown for scale), bound fraction, ``|r|`` from the host
    center from its group's infall on (STITCHED into the host's own frame -- see
    `animate_accretion`'s docstring for why; needs
    `evolve()` to have been run, silently skipped otherwise),
    and structural order over time (stepping down at every
    `n_jump` release event). Adapted from SatGen's `jsm_visualize.
    Tree_Vis.plot_subhalo_properties` -- collapsed from 6 panels
    to 4 since Arborist doesn't (yet) model stellar mass, and
    combines pre-/post-infall mass into one panel via
    `full_mass_history` rather than SatGen's single post-infall-
    only mass track.

    Parameters
    ----------
    subhalo : Subhalo
        The subhalo to plot (e.g. from `tree.subhalos`).
    ax : array-like of 4 matplotlib.axes.Axes, optional
        A flat, length-4 sequence of axes (mass, bound fraction,
        radius, order); otherwise a new 2x2 figure is created.

    Returns
    -------
    ndarray of matplotlib.axes.Axes (length 4, flat)

    Uses matplotlib (installed with Arborist).
    """
    import matplotlib.pyplot as plt

    if ax is None:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        axes = axes.ravel()
    else:
        axes = np.asarray(ax).ravel()
        fig = axes[0].figure

    fig.suptitle(
        rf"$m_{{\rm acc}}={latex_sci(subhalo.accretion_mass)}\,M_\odot/h$, "
        rf"$z_{{\rm acc}}={subhalo.z_acc:.2f}$, order {subhalo.order}, "
        f"{subhalo.n_jump} release{'s' if subhalo.n_jump != 1 else ''}, "
        f"{subhalo.status.name.lower()}"
    )

    # -- mass: the combined pre+post-infall trajectory.
    full_z = subhalo.full_redshift_history
    full_m = subhalo.full_mass_history
    axes[0].plot(np.log10(1.0 + full_z), full_m, color="k", label="subhalo")
    host_finite = np.isfinite(tree.host.mass)
    axes[0].plot(np.log10(1.0 + tree.host.redshift[host_finite]),
                 tree.host.mass[host_finite], color="0.6", lw=0.8, ls=":", label="host")
    axes[0].axvline(np.log10(1.0 + subhalo.accretion_redshift), color="grey",
                     lw=0.6, ls="--")
    axes[0].set_yscale("log")
    axes[0].set_ylabel(r"mass [$M_\odot/h$]")
    axes[0].set_title("mass history")
    axes[0].legend(loc="best")

    # -- bound fraction: post-infall only (pre-infall has no bound-mass concept).
    if subhalo.bound_redshift_history is not None and len(subhalo.bound_redshift_history):
        bz = subhalo.bound_redshift_history
        fb = subhalo.bound_mass_history / subhalo.accretion_mass
        axes[1].plot(np.log10(1.0 + bz), fb, color="k")
        axes[1].axhline(1.0, color="grey", lw=0.6, ls=":")
    axes[1].set_yscale("log")
    axes[1].set_ylabel(r"bound fraction, $m/m_{\rm acc}$")
    axes[1].set_title("tidal stripping")

    # -- position and order timeline: needs a recorded trajectory
    # (standard Subhalo state as of 2026-09-14 -- only absent for a
    # subhalo whose tree was grown but never evolved).
    has_traj = subhalo.position_history is not None
    if has_traj:
        stitched = tree._stitched_trajectory()
        sid = id(subhalo)
        r_list, z_list = [], []
        for iz in sorted(stitched.keys()):
            for (x, y, zc, _order, _mass, this_sid) in stitched[iz]:
                if this_sid == sid:
                    r_list.append(float(np.sqrt(x * x + y * y + zc * zc)))
                    z_list.append(float(tree.host.redshift[iz]))
                    break
        if r_list:
            log1pz_traj = np.log10(1.0 + np.array(z_list))
            axes[2].plot(log1pz_traj, r_list, color="k")
            r_peri, r_apo = subhalo.r_peri, subhalo.r_apo
            if np.isfinite(r_peri):
                axes[2].axhline(r_peri, color="C0", ls="--", lw=0.8, label=r"$r_{\rm peri}$")
            if np.isfinite(r_apo):
                axes[2].axhline(r_apo, color="C1", ls="--", lw=0.8, label=r"$r_{\rm apo}$")
            if np.isfinite(r_peri) or np.isfinite(r_apo):
                axes[2].legend(loc="best")
        else:
            axes[2].text(0.5, 0.5, "never fell into the host", ha="center", va="center",
                         transform=axes[2].transAxes, color="0.5")
        axes[3].step(np.log10(1.0 + np.asarray(subhalo.bound_redshift_history)),
                     subhalo.dynamical_order_history, where="post", color="k")
        axes[3].set_ylabel("dynamical order")
    else:
        for a in (axes[2], axes[3]):
            a.text(0.5, 0.5, "requires evolve() to have been run",
                   ha="center", va="center", transform=a.transAxes, color="0.5")

    axes[2].set_ylabel(r"distance from the host [kpc/$h$]")
    axes[2].set_title("position")
    axes[2].set_ylim(bottom=0)

    axes[3].set_title("structural order")
    from matplotlib.ticker import MaxNLocator

    axes[3].yaxis.set_major_locator(MaxNLocator(integer=True))

    for a in axes:
        a.set_xlabel(r"$\log_{10}(1+z)$")
        # Same rationale as `plot_host_mah`: invert so
        # time reads early (left) -> present/z=0 (right).
        a.invert_xaxis()

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    return axes


def example_subhalo(tree) -> Subhalo:
    """
    The subhalo the docs use to show one history: one that fell in as a
    sub-subhalo (order 2 or higher), was later released, was stripped
    hard, and is still alive at the end. The most massive at accretion
    among those that lost at least 90% of their mass; failing that, the
    survivor with the most releases.

    Parameters
    ----------
    tree : Tree
        An evolved tree.

    Returns
    -------
    Subhalo
    """
    alive = [s for s in tree.subhalos if s.status is Status.SURVIVING
             and s.bound_mass_history is not None and len(s.bound_mass_history)]
    if not alive:
        raise ValueError("example_subhalo needs an evolved tree with survivors")

    def fb(s):
        return float(s.bound_mass_history[-1]) / float(s.accretion_mass)

    picks = [s for s in alive if s.order >= 2 and s.n_jump >= 1 and fb(s) < 0.1]
    if picks:
        return max(picks, key=lambda s: s.accretion_mass)
    return max(alive, key=lambda s: (s.n_jump, s.order, -fb(s), s.accretion_mass))


def plot_host_growth(tree, ax=None, normalized: bool = False):
    """
    Plot the host's mass-accretion history three ways, and the fraction of
    the host's mass outside its virial radius.

    - everything accreted: the merger tree's own history;
    - only inside R_vir: without the subhalos outside the virial radius
      (`arborist.io.rings.splashback_mass`);
    - smooth host: without any subhalo orbiting the host directly
      (`arborist.io.rings.direct_subhalo_mass`). Masses are inclusive, so
      removing the direct subhalos removes everything nested in them too.

    The bottom panel shows the fraction of the host's mass outside R_vir
    and the fraction in subhalos (1 - smooth/host). The x-axis ends at the
    tree's final redshift.

    Parameters
    ----------
    tree : Tree
        Must have been evolved.
    normalized : bool
        Plot every mass history divided by the host's final mass,
        M/M_vir(z_final), so the top panel ends at 1.
    ax : (matplotlib.axes.Axes, matplotlib.axes.Axes), optional
        A (top, bottom) pair to draw onto; otherwise a new figure.

    Returns
    -------
    (matplotlib.axes.Axes, matplotlib.axes.Axes)
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(2, 1, figsize=(6, 6), sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [2.2, 1]})
    z, total = host_growth_track(tree)
    outside = splashback_mass(tree)
    smooth = total - direct_subhalo_mass(tree)
    x = np.log10(1.0 + z)
    scale = total[0] if normalized else 1.0  # index 0 is the final snapshot
    ax[0].plot(x, total / scale, color="k", lw=2, label="everything accreted")
    ax[0].plot(x, (total - outside) / scale, color="C3", lw=1.5, label=r"only inside $R_{\rm vir}$")
    ax[0].plot(x, smooth / scale, color="C0", lw=1.5, ls="--", label="smooth host (no subhalos)")
    ax[0].set_yscale("log")
    if normalized:
        ax[0].set_ylim(top=1.0)
        ax[0].set_ylabel(r"$M_{\rm vir}(z)\,/\,M_{\rm vir}(z_{\rm final})$")
    else:
        ax[0].set_ylabel(r"host mass [$M_\odot/h$]")
    ax[0].legend(loc="lower right")
    ax[1].plot(x, outside / total, color="C3", lw=1.5, label=r"outside $R_{\rm vir}$")
    ax[1].plot(x, 1.0 - smooth / total, color="C0", lw=1.5, ls="--", label="in subhalos")
    ax[1].set_ylim(bottom=0)
    ax[1].set_ylabel("fraction of host mass")
    ax[1].legend(loc="upper left", fontsize=10, frameon=False)
    ax[1].set_xlabel(r"$\log_{10}(1+z)$")
    # time runs left to right, ending at the tree's final redshift
    ax[1].set_xlim(np.nanmax(x[np.isfinite(total)]), x[0])
    return ax


def plot_branch_growth(tree, ax=None, max_subhalos: Optional[int] = 5):
    """
    Plot the host's and every subhalo's mass-accretion track against
    redshift.

    Parameters
    ----------
    tree : Tree
    ax : matplotlib.axes.Axes, optional
        Draw onto this axes; otherwise create a new figure.
    max_subhalos : int, optional
        Only plot this many subhalos, the most massive at accretion
        (default 5, so each branch can be followed). None plots all.
    
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4.5))

    # log10(1+z), not raw z -- this project's standing convention for
    # any plot with redshift as an axis.
    z_host, m_host = host_growth_track(tree)
    ax.plot(np.log10(1.0 + z_host), m_host, color="black", lw=2, label="host")

    subs = sorted(tree.subhalos, key=lambda s: -(s.accretion_mass or 0))
    if max_subhalos is not None:
        subs = subs[:max_subhalos]
    for s in subs:
        z, m = subhalo_growth_track(s)
        if z is None:
            continue
        ax.plot(np.log10(1.0 + z), m, alpha=0.5, lw=0.8, color=f"C{s.order % 10}")

    ax.set_yscale("log")
    ax.set_xlabel(r"$\log_{10}(1+z)$")
    ax.set_ylabel(r"mass [$M_\odot/h$]")
    ax.legend(loc="upper left", frameon=False)
    # Time flows early (left) -> present/z=0 (right), matching the
    # reading direction used elsewhere for this same axis convention.
    ax.invert_xaxis()
    return ax
