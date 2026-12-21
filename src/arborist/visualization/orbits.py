"""
arborist.visualization.orbits
==============================

Orbits in the host's frame (positions are stitched from each subhalo's
current host up to the main host; see `Tree._stitched_trajectory`):

- `plot_orbits_3d`: every subhalo's trajectory as a 3D line, coloured by order;
- `animate_accretion`: a movie of the subhalos orbiting the host.

Movies are slow at fine resolution (one marker per subhalo per frame) and
are never made unless asked for.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from arborist.config import get_logger
from arborist.core.subhalo import Status, Subhalo  # noqa: F401

log = get_logger(__name__)


def plot_orbits_3d(tree, ax=None, max_order_colored: Optional[int] = None, splashback: bool = True):
    """
    Static 3D plot of every subhalo's full host-frame trajectory,
    one line each -- mimics galpy's `Orbit.plot3d()`. Arborist's
    own per-subhalo `Orbit` only ever holds the CURRENT
    phase-space state (no retained trajectory history -- unlike
    galpy's `Orbit`), so this lives on `Tree` instead, the same
    way every other visualization here does (`draw`,
    `animate_accretion`, `plot_host_properties`,
    `plot_subhalo_properties`), reusing `_stitched_trajectory()`
    for the host-frame position data rather than re-deriving it.

    Unlike `animate_accretion()` (a frame-by-frame MOVIE), this is
    ONE static figure: each subhalo's whole recorded trajectory
    drawn as a single line, colored by that subhalo's STATIC
    `.order` (not the live, release-event-mutable
    `dynamical_order` that `animate_accretion` colors each frame
    by -- a static line needs one unambiguous color, and `.order`
    is what `draw()` already uses for the same reason). The host
    sits fixed at the origin (every position is already in its
    frame), marked with a star.

    Requires `evolve()` to have been run -- same requirement as
    `animate_accretion`/`plot_subhalo_properties`, raises the same
    `RuntimeError` otherwise (via `_stitched_trajectory`).

    Parameters
    ----------
    ax : mpl_toolkits.mplot3d.axes3d.Axes3D, optional
        Draw onto this 3D axes; otherwise create a new figure with
        one.
    max_order_colored : int, optional
        Same meaning as `draw()`/`animate_accretion()`: the
        colorbar's top band absorbs any order above this value.
        Defaults to the highest `.order` actually present among
        subhalos with a recorded trajectory.
    splashback : bool
        Also draw the parts of each trajectory that are outside the
        host's virial radius at the time (default). False leaves gaps
        there.

    Returns
    -------
    mpl_toolkits.mplot3d.axes3d.Axes3D

    Uses matplotlib (installed with Arborist).
    """
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    stitched = tree._stitched_trajectory()

    # Invert {iz: [(x, y, z, dynamical_order, mass, sid), ...]} into
    # one (x, y, z) sequence per subhalo, walked chronologically
    # (high iz -> low iz, i.e. early accretion -> z=0/present).
    lines: dict = {}
    for iz in sorted(stitched.keys(), reverse=True):
        outside = set() if splashback else tree._outside_rvir(iz, stitched[iz])
        for (x, y, z, _dyn_order, _mass, sid) in stitched[iz]:
            point = (np.nan,) * 3 if sid in outside else (x, y, z)
            lines.setdefault(sid, []).append(point)
    lines = {sid: pts for sid, pts in lines.items() if np.any(np.isfinite(pts))}

    order_by_id = {id(s): int(s.order) for s in tree.subhalos}
    raw_orders = [order_by_id.get(sid, 0) for sid in lines]
    if max_order_colored is None:
        # Same rationale as draw()/animate_accretion(): the actual
        # highest order drawn, not a fixed constant.
        max_order_colored = max(raw_orders) if raw_orders else 0

    # Same Pastel1/BoundaryNorm convention as draw()/animate_accretion()
    # -- see draw()'s own comment for why ListedColormap+BoundaryNorm
    # rather than cm.get_cmap(name, lut) (which resamples across the
    # full 9-color range whenever lut != 9, breaking the fixed
    # order->color mapping).
    import matplotlib  # matplotlib.colormaps: cm.get_cmap was removed in matplotlib 3.9

    base_colors = matplotlib.colormaps["Pastel1"].colors
    n_colors = max_order_colored + 1
    cmap = mcolors.ListedColormap([base_colors[i % len(base_colors)] for i in range(n_colors)])
    norm = mcolors.BoundaryNorm(np.arange(-0.5, n_colors + 0.5, 1), cmap.N)

    if ax is None:
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(projection="3d")

    for sid, pts in lines.items():
        order = min(order_by_id.get(sid, 0), max_order_colored)
        color = cmap(norm(order))
        xs, ys, zs = zip(*pts)
        ax.plot(xs, ys, zs, color=color, lw=1.0, alpha=0.85)

    ax.scatter([0], [0], [0], color="k", marker="*", s=200, zorder=5, label="host")

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = ax.figure.colorbar(sm, ax=ax, ticks=range(0, max_order_colored + 1),
                               fraction=0.045, pad=0.08, aspect=28)
    cbar.set_label("order (0 = host)")

    ax.set_xlabel(r"$x$ [kpc/h]")
    ax.set_ylabel(r"$y$ [kpc/h]")
    ax.set_zlabel(r"$z$ [kpc/h]")
    ax.set_title(f"{len(lines)} subhalo trajectories (host frame)")
    return ax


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
    # is generic (shared with plot_subhalo_properties), so translate it.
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
            ax.set_xlabel("X [kpc/h] (host frame)")
            ax.set_ylabel("Y [kpc/h] (host frame)")
            z_here = float(z_grid[iz])
            t_here = float(t_grid[iz])
            ax.set_title(
                f"z={z_here:.2f}  (log$_{{10}}$(1+z)={np.log10(1 + z_here):.2f}),  "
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
