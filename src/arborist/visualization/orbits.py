"""
arborist.visualization.orbits
==============================

Orbits in the host's frame (positions are stitched from each subhalo's
current host up to the main host; see `Tree._stitched_trajectory`):

- `plot_orbits`: a few orbits, each projected onto its plane and as r(t)
  with the pericentres marked (galpy style);
- `animate_accretion`: a movie of the subhalos orbiting the host.

Movies are slow at fine resolution (one marker per subhalo per frame) and
are never made unless asked for.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from arborist.config import get_logger
from arborist.core.subhalo import Status, Subhalo  # noqa: F401
from arborist.visualization.style import latex_sci

log = get_logger(__name__)


def _host_frame_tracks(tree, subhalos):
    """{id(subhalo): (snapshot indices, (N, 3) host-frame positions)}, in time
    order, for the given subhalos (from `Tree._stitched_trajectory`)."""
    stitched = tree._stitched_trajectory()
    want = {id(s) for s in subhalos}
    tracks: dict = {}
    for iz in sorted(stitched.keys(), reverse=True):  # early -> late
        for (x, y, z, _order, _mass, sid) in stitched[iz]:
            if sid in want:
                tracks.setdefault(sid, ([], []))
                tracks[sid][0].append(iz)
                tracks[sid][1].append((x, y, z))
    return {sid: (np.asarray(i), np.asarray(p, float)) for sid, (i, p) in tracks.items()}


def _default_orbit_subhalos(tree, n: int):
    """`n` survivors that fell straight into the host, spread in accretion
    time, each the longest-lived orbit within its slice."""
    pool = [s for s in tree.subhalos if s.status is Status.SURVIVING and s.order == 1
            and s.position_history is not None and len(s.position_history) > 3]
    if not pool:
        pool = [s for s in tree.subhalos if s.position_history is not None
                and len(s.position_history) > 3]
    # spread in accretion time; in each slice, the longest-lived orbit
    pool.sort(key=lambda s: -s.accretion_redshift)
    picks = []
    for chunk in np.array_split(np.arange(len(pool)), min(n, len(pool))):
        if len(chunk):
            picks.append(max((pool[k] for k in chunk), key=lambda s: len(s.position_history)))
    return picks


def plot_orbits(tree, subhalos=None, n: int = 4, axes=None):
    """
    A few orbits in the host's frame, galpy style: for each subhalo, its
    orbit projected onto its own orbital plane (left), and its distance
    from the host centre against cosmic time with the pericentres marked
    (right). The host's virial radius is drawn on both.

    Parameters
    ----------
    tree : Tree
        An evolved tree.
    subhalos : sequence of Subhalo, optional
        The orbits to draw. By default, `n` survivors that fell straight
        into the host, spread from early to late accretion (in each slice of
        accretion time, the one with the longest recorded orbit).
    n : int
        Number of orbits when `subhalos` is not given (default 4).
    axes : (k, 2) array of matplotlib.axes.Axes, optional
        One row per subhalo; otherwise a new figure.

    Returns
    -------
    (k, 2) ndarray of matplotlib.axes.Axes

    Notes
    -----
    Positions are sampled at the host's snapshots, so pericentres are the
    closest sampled approaches, not the exact minima within a step. The
    projection uses the plane of the sampled positions (their two
    principal axes); in a spherical host each orbit stays in its plane
    while it orbits the host directly.
    """
    import matplotlib.pyplot as plt

    if subhalos is None:
        subhalos = _default_orbit_subhalos(tree, n)
    subhalos = list(subhalos)
    if not subhalos:
        raise ValueError("plot_orbits needs an evolved tree with recorded orbits")
    tracks = _host_frame_tracks(tree, subhalos)
    if axes is None:
        _, axes = plt.subplots(len(subhalos), 2, figsize=(10, 3.6 * len(subhalos)),
                               gridspec_kw={"width_ratios": [1, 1.6]}, squeeze=False,
                               constrained_layout=True)
    axes = np.atleast_2d(axes)

    if tree.cosmology is not None:
        from arborist.concentration import _use

        _use(tree.cosmology)  # r_vir(z) reads Colossus's current cosmology
    t = np.asarray(tree.host.cosmic_time, float)
    rvir = np.array([float(tree.host.potential_at(float(z)).halo_radius)
                     for z in tree.host.redshift])
    for row, s in zip(axes, subhalos):
        iz, pos = tracks.get(id(s), (np.array([], int), np.empty((0, 3))))
        ok = np.all(np.isfinite(pos), axis=1)
        iz, pos = iz[ok], pos[ok]
        ax_xy, ax_r = row
        if len(pos) < 3:
            ax_xy.set_axis_off()
            ax_r.text(0.5, 0.5, "no recorded orbit", transform=ax_r.transAxes,
                      ha="center", va="center", color="0.5")
            continue
        centred = pos - pos.mean(axis=0)
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
        u, v = pos @ vt[0], pos @ vt[1]
        r = np.linalg.norm(pos, axis=1)
        ax_xy.plot(u, v, color="k", lw=1)
        ax_xy.plot(u[0], v[0], "o", color="C0", ms=5, label="accretion")
        ax_xy.plot(u[-1], v[-1], "s", color="C3", ms=5, label="end")
        ax_xy.plot(0, 0, "*", color="k", ms=10)
        circle = plt.Circle((0, 0), rvir[iz[-1]], fill=False, ls="--", color="0.5", lw=0.8)
        ax_xy.add_patch(circle)
        lim = 1.15 * np.abs(np.r_[u, v]).max()
        ax_xy.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal",
                  xlabel=r"in-plane $x$ [$h^{-1}{\rm kpc}$]", ylabel=r"in-plane $y$ [$h^{-1}{\rm kpc}$]")

        ax_r.plot(t[iz], r, color="k", lw=1)
        peri = np.flatnonzero((r[1:-1] < r[:-2]) & (r[1:-1] < r[2:])) + 1
        ax_r.plot(t[iz][peri], r[peri], "v", color="C0", ms=6,
                  label=f"pericentres ({len(peri)})")
        ax_r.plot(t, rvir, ls="--", color="0.5", lw=0.8, label=r"$R_{\rm vir}$ of the host")
        ax_r.set_xlim(t[iz[0]], t.max())
        ax_r.set_ylim(0, 1.1 * max(r.max(), rvir[iz].max()))
        ax_r.set(xlabel="cosmic time [Gyr]", ylabel=r"$r$ [$h^{-1}{\rm kpc}$]")
        ax_r.set_title(rf"$m_{{\rm acc}}={latex_sci(s.accretion_mass)}\,h^{{-1}}{{\rm M}}_\odot$, "
                       rf"$z_{{\rm acc}}={s.accretion_redshift:.2f}$, "
                       f"{s.status.name.lower()}", fontsize=11)
        ax_r.legend(loc="upper right", fontsize=10, frameon=False)
    axes[0, 0].legend(loc="lower left", fontsize=9, frameon=False)
    return axes


def animate_accretion(tree, out_path: str = "accretion.gif",
    fps: int = 8,
    start_z: Optional[float] = None,
    max_order_colored: Optional[int] = None,
    marker_size_range: tuple = (20.0, 220.0),
    marker_alpha: float = 0.7,
    dpi: int = 110,
    splashback: bool = True,
) -> str:
    """
    Render a movie of this tree's subhalos orbiting the host, one
    frame per evolve() timestep, from `start_z` down to z=0.

    Requires `tree.evolve()` to have already been run (raises
    `RuntimeError` otherwise, via `_stitched_trajectory`) -- this
    method only ever READS each `Subhalo`'s persisted `position_
    history`/etc., it never evolves the tree itself, so a saved-
    and-reloaded tree can be re-rendered just as well as one still
    live in memory (different `start_z`, colors, etc. -- no
    re-integration needed either way). Position/velocity history
    is saved with every evolved tree (see `Subhalo`).

    Coordinate frame -- stitched, not raw
    --------------------------------------
    Each subhalo's `position_history` stores its position RELATIVE TO
    `current_host` at that step (exactly what `sub.orbit.xv`
    itself is, since that's the frame the orbit is literally
    integrated in). For an order-1 subhalo `current_host` IS the
    host, so that's already a host-frame position. But for an
    order>=2 subhalo that hasn't (yet, or ever) been released to
    the host directly (a release in `arborist.evolve`), `current_host` is
    another, still-alive, `Subhalo` -- so its raw recorded position
    is relative to THAT subhalo, not the host. Plotting those raw
    coordinates directly would mis-place every such subhalo.

    This method fixes that by STITCHING every position into the
    host's own frame before plotting, mirroring SatGen's own
    `cartesian_stitched` pattern (`jsm_ASH.py`/`jsm_stellarhalo.py`):
    at each frame, walk a subhalo's `current_host` chain (as
    RECORDED at that same frame -- a subhalo's `current_host` can
    itself change partway through its life, so the chain to walk
    can differ frame to frame) and sum native cartesian positions
    up to the host. One wrinkle `cartesian_stitched` doesn't have
    to deal with: `current_host` here can be a subhalo that has
    ITSELF since disrupted (Arborist lets a child go on orbiting a
    disrupted parent's frozen, no-longer-updated `Green` potential
    -- see `Tree._potential_of` -- rather than reassigning it, and
    a disrupted node stops being recorded in its histories
    the instant it disrupts). When that ancestor is missing from
    the current frame, its LAST recorded stitched position is
    reused as a frozen anchor -- consistent with the potential it's
    still gravitationally being evolved against also being frozen.

    Visual conventions
    -------------------
    * Markers are drawn with `marker_alpha` transparency and sorted
      by ascending structural order before the single `scatter`
      call that draws them, so higher-order subhalos are drawn
      LAST -- i.e. on top of whatever (lower-order) subhalo they
      currently appear near/on top of, keeping them visible rather
      than hidden under their parent's marker.
    * The x/y axis limits are FIXED across every frame at
      `1.1 * host Rvir at z=0` -- not dynamically rescaled per
      frame -- so the host's z=0 virial-radius circle fills
      essentially the whole frame by the final frame. Early (high
      z) frames, where the host and its orbits are physically much
      smaller, will look small/centered rather than filling the
      frame -- expected, not a bug; the point is a movie that reads
      naturally ending at z=0, not one auto-zoomed at every step.

    Parameters
    ----------
    out_path : str
        Where to write the movie. The extension picked (`.gif` or
        `.mp4`) is honored if `imageio` has a working writer for
        it; an `.mp4` request silently falls back to `.gif` (same
        basename) if no ffmpeg-backed plugin is available -- the
        actual path written is always what's returned.
    fps : int
        Playback frames per second.
    start_z : float, optional
        Don't render frames earlier (higher-z) than this. Defaults
        to the highest z at which the histories actually have
        at least one recorded subhalo -- i.e. skips the leading
        stretch of frames that are empty simply because nothing
        has been accreted yet.
    max_order_colored : int, optional
        Structural orders above this share the same (highest)
        colorbar color -- keeps the discrete colormap legible for
        a tree with a long order tail. Default `None`: use the
        actual highest `dynamical_order` ever recorded in this
        tree's trajectory, so the colorbar never shows an order
        this particular tree/run never reaches. Matches
        `plot_merger_tree`'s own parameter of the same name/purpose.
    marker_size_range : (float, float)
        Matplotlib `scatter` "s" (points^2) at the [5th, 95th]
        percentile of log10 r_max over every marker of the movie
        (clipped outside that range). Each marker uses the subhalo's
        r_max at that frame (`rmax_history`), so subhalos visibly
        shrink as they are stripped.
    marker_alpha : float
        Per-marker transparency (0-1).
    dpi : int
        Resolution of each rendered frame.
    splashback : bool
        Also show subhalos that are outside the host's virial radius
        at each frame (default).

    Returns
    -------
    str
        The path actually written.

    Uses matplotlib and imageio (installed with Arborist).
    """
    import os
    import shutil
    import tempfile

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors

    z_grid = np.asarray(tree.host.redshift, dtype=float)
    t_grid = np.asarray(tree.host.cosmic_time, dtype=float)

    # Raises RuntimeError with an animate_accretion-specific message if
    # no trajectory was recorded -- _stitched_trajectory's own message
    # is generic (shared with plot_subhalo_history), so translate it.
    try:
        stitched_frames = tree._stitched_trajectory()
    except RuntimeError:
        raise RuntimeError(
            "animate_accretion() needs an evolved tree: call "
            "tree.evolve() first (or load a tree that was saved after "
            "evolving)."
        )

    if not splashback:
        for iz, frame in stitched_frames.items():
            outside = tree._outside_rvir(iz, frame)
            stitched_frames[iz] = [entry for entry in frame if entry[5] not in outside]

    if max_order_colored is None:
        # Default: the actual highest dynamical_order ever recorded
        # (always seen at a subhalo's own accretion step, since order
        # only ever decreases via a release in arborist.evolve afterward) -- not
        # a fixed constant, so the colorbar never shows an order this
        # particular tree/run never reaches.
        all_orders_seen = [
            order for frame in stitched_frames.values()
            for (x, y, z, order, mass, sid) in frame
        ]
        max_order_colored = max(all_orders_seen) if all_orders_seen else 1

    # --- rmax lookup, for marker sizing: each subhalo's r_max at each
    # frame (`rmax_history`, saved with every evolved tree), so markers
    # shrink as subhalos are stripped.
    rmax_at = {}  # (sid, iz) -> r_max [kpc/h]
    for sub in tree.subhalos:
        if sub.rmax_history is None or sub.bound_redshift_history is None:
            continue
        row_iz = np.argmin(
            np.abs(z_grid[None, :] - np.asarray(sub.bound_redshift_history)[:, None]), axis=1)
        for iz, r in zip(row_iz, np.asarray(sub.rmax_history, dtype=float)):
            rmax_at[(id(sub), int(iz))] = r

    # --- pick the render range.
    nonempty_iz = [iz for iz, frame in stitched_frames.items() if frame]
    if start_z is None:
        iz_start = max(nonempty_iz) if nonempty_iz else len(z_grid) - 1
    else:
        idx = int(np.searchsorted(z_grid, float(start_z), side="right")) - 1
        iz_start = int(np.clip(idx, 0, len(z_grid) - 1))
    rendered_iz = list(range(iz_start, -1, -1))

    # --- fixed spatial scale: 1.1x the host's OWN z=0 Rvir (see
    # docstring -- deliberately not rescaled to the much larger
    # high-z extent).
    host_rvir_z0 = float(tree.host.potential_at(0.0).halo_radius)
    scale = 1.1 * host_rvir_z0 if np.isfinite(host_rvir_z0) and host_rvir_z0 > 0 else 1.0

    host_rvir = {
        iz: float(tree.host.potential_at(z_grid[iz]).halo_radius) for iz in rendered_iz
    }
    host_rvir = {iz: (r if np.isfinite(r) else 0.0) for iz, r in host_rvir.items()}

    # --- marker-size scale: marker area linear in log10(r_max) between
    # the 5th and 95th percentiles over every rendered frame (r_max spans
    # decades, so a linear scale would leave most subhalos at the minimum).
    all_rmax = np.array([
        rmax_at.get((sid, iz), np.nan)
        for iz in rendered_iz for (sx, sy, sz, order, mass, sid) in stitched_frames.get(iz, [])
    ])
    all_rmax = all_rmax[np.isfinite(all_rmax) & (all_rmax > 0)]
    if all_rmax.size:
        lg_lo, lg_hi = np.percentile(np.log10(all_rmax), [5, 95])
        if lg_hi <= lg_lo:
            lg_hi = lg_lo + 1e-6
    else:
        lg_lo, lg_hi = 0.0, 1.0
    rmax_lo, rmax_hi = 10.0 ** lg_lo, 10.0 ** lg_hi
    s_lo, s_hi = marker_size_range

    def _marker_size(sid, iz):
        r = rmax_at.get((sid, iz))
        if r is None or not np.isfinite(r) or r <= 0:
            return s_lo
        frac = np.clip((np.log10(r) - lg_lo) / (lg_hi - lg_lo), 0.0, 1.0)
        return s_lo + frac * (s_hi - s_lo)

    # Same color convention as plot_merger_tree: Pastel1's first N colors
    # taken DIRECTLY by order index (0=host->red, 1->blue, 2->green,
    # ...), via a BoundaryNorm rather than cm.get_cmap(name, lut) --
    # that resampled across the full 9-color palette and silently
    # broke the intended order->color mapping whenever
    # max_order_colored+1 != 9 (see plot_merger_tree's comment for the
    # concrete symptom). host_color feeds the Rvir circle below so
    # it matches the SAME scale the subhalo markers use.
    import matplotlib  # matplotlib.colormaps: cm.get_cmap was removed in matplotlib 3.9

    base_colors = matplotlib.colormaps["Pastel1"].colors
    n_colors = max_order_colored + 1
    cmap = mcolors.ListedColormap([base_colors[i % len(base_colors)] for i in range(n_colors)])
    norm = mcolors.BoundaryNorm(np.arange(-0.5, n_colors + 0.5, 1), cmap.N)
    host_color = cmap(norm(0))

    frame_dir = tempfile.mkdtemp(prefix="arborist_animate_accretion_")
    n_written = 0
    try:
        for iz in rendered_iz:  # high z (early) -> z=0 (late)
            entries = sorted(
                stitched_frames.get(iz, []), key=lambda e: e[3]
            )  # ascending order -> higher order drawn LAST (on top)
            fig, ax = plt.subplots(figsize=(6.5, 6.5))

            if entries:
                xs = np.array([e[0] for e in entries])
                ys = np.array([e[1] for e in entries])
                orders = np.array([min(e[3], max_order_colored) for e in entries])
                sizes = np.array([_marker_size(e[5], iz) for e in entries])
                sc = ax.scatter(
                    xs, ys, c=orders, s=sizes, cmap=cmap, norm=norm, alpha=marker_alpha,
                    edgecolors="k", linewidths=0.3, zorder=3,
                )
            else:
                # Dummy, empty-data mappable sharing the same norm/cmap
                # as every other frame -- keeps the colorbar (and the
                # whole figure layout) identical whether or not this
                # frame has any surviving subhalos.
                sc = ax.scatter([], [], c=[], cmap=cmap, norm=norm)

            cbar = fig.colorbar(
                sc, ax=ax, ticks=range(0, max_order_colored + 1),
                fraction=0.045, pad=0.03, aspect=28,
            )
            cbar.set_label("order (0 = host)", fontsize=9)
            cbar.ax.tick_params(labelsize=8)

            rvir = host_rvir[iz]
            theta = np.linspace(0, 2 * np.pi, 200)
            ax.plot(
                rvir * np.cos(theta), rvir * np.sin(theta), "--", color=host_color,
                lw=1.6, label=r"host $R_{\rm vir}$", zorder=2,
            )
            ax.plot([0], [0], marker="+", color="k", ms=10, zorder=4)

            ax.set_xlim(-scale, scale)
            ax.set_ylim(-scale, scale)
            ax.set_aspect("equal")
            ax.set_xlabel(r"X [$h^{-1}{\rm kpc}$] (host frame)")
            ax.set_ylabel(r"Y [$h^{-1}{\rm kpc}$] (host frame)")
            z_here = float(z_grid[iz])
            t_here = float(t_grid[iz])
            ax.set_title(
                f"z={z_here:.2f}  (log(1+z)={np.log10(1 + z_here):.2f}),  "
                f"t={t_here:.2f} Gyr" + "\n" + f"{len(entries)} subhalos in the host"
            )
            ax.legend(loc="upper right", fontsize=8)
            ax.text(
                0.02, 0.02,
                r"marker size: $\log\,r_{\rm max}$ now" f" ({rmax_lo:.1f}–{rmax_hi:.1f} kpc/h)",
                transform=ax.transAxes, fontsize=7, color="0.4", va="bottom", ha="left",
            )

            fig.tight_layout()
            fig.savefig(os.path.join(frame_dir, f"frame_{n_written:04d}.png"), dpi=dpi)
            plt.close(fig)
            n_written += 1

        import imageio.v2 as imageio

        frame_paths = [
            os.path.join(frame_dir, f"frame_{i:04d}.png") for i in range(n_written)
        ]
        root, ext = os.path.splitext(out_path)
        written_path = out_path

        if ext.lower() == ".mp4":
            try:
                with imageio.get_writer(out_path, fps=fps) as writer:
                    for p in frame_paths:
                        writer.append_data(imageio.imread(p))
            except Exception:  # noqa: BLE001 -- ffmpeg plugin may be missing
                written_path = root + ".gif"
                with imageio.get_writer(written_path, fps=fps, loop=0) as writer:
                    for p in frame_paths:
                        writer.append_data(imageio.imread(p))
        else:
            with imageio.get_writer(out_path, fps=fps, loop=0) as writer:
                for p in frame_paths:
                    writer.append_data(imageio.imread(p))

        log.info(
            "wrote %d-frame accretion movie (z=%.2f -> z=0) to %s",
            n_written, z_grid[iz_start], written_path,
        )
        return written_path
    finally:
        shutil.rmtree(frame_dir, ignore_errors=True)
