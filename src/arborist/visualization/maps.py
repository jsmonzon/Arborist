"""
arborist.visualization.maps
============================

Projected (surface) mass density maps of an evolved `Tree`: the smooth
host plus every subhalo's stripped `Green` profile, at any snapshot.
`surface_density` computes a map (a `SurfaceDensity`),
`plot_surface_density` draws one, and `animate_surface_density` makes a
movie with one frame per snapshot.

Masses are inclusive in Arborist, as in SatGen: a halo's mass contains
the bound mass of its own subhalos,

    M_halo = M_smooth + sum of M_sub over its directly nested subhalos.

The maps therefore draw each halo's SMOOTH mass, so nothing is counted
twice (`subtract_substructure`). The host's mass includes splashback
subhalos, which are outside its virial radius now. They are always taken
out of the smooth host; `splashback` sets whether they are drawn. So a
map adds up to the host's full mass with them, and to
`arborist.io.rings.host_growth_track(tree, splashback=False)` without them.

A subhalo is drawn once its mass is part of the host's, one or two
snapshots after its group is accreted (`arborist.io.rings.host_entry_indices`).

Units follow the rest of Arborist: lengths in kpc/h, masses in Msun/h,
so Sigma is in (Msun/h) (kpc/h)^-2 = h Msun kpc^-2.
`SurfaceDensity.physical` converts to Msun kpc^-2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from arborist.config import get_logger
from arborist.core.subhalo import Status
from arborist.io.rings import host_entry_indices, snapshot_indices

log = get_logger(__name__)

_GL_X, _GL_W = np.polynomial.legendre.leggauss(256)
_MAP_AXES = {"x": (1, 2), "y": (0, 2), "z": (0, 1)}  # line of sight -> (horizontal, vertical)
_R_CUTS = ("accretion", "truncation", "tidal")


def project_nfw(R, nfw, r_cut: Optional[float] = None) -> np.ndarray:
    """
    Projected density of an `NFW` halo at projected radius `R`.

    Parameters
    ----------
    R : array
        Projected radius [kpc/h].
    nfw : arborist.potentials.nfw.NFW
    r_cut : float, optional
        Radius [kpc/h] beyond which the halo is empty (Takada & Jain
        2003). None integrates to infinity (Bartelmann 1996).

    Returns
    -------
    ndarray
        Sigma [(Msun/h) (kpc/h)^-2].
    """
    x = np.maximum(np.asarray(R, dtype=float) / nfw.scale_radius, 1e-10)
    x = np.where(np.abs(x - 1.0) < 1e-6, 1.0 + 1e-6, x)  # 0/0 at x = 1
    c = np.inf if r_cut is None else r_cut / nfw.scale_radius
    F = np.zeros_like(x)
    lo, hi = (x < 1.0) & (x < c), (x > 1.0) & (x < c)
    xl, xh = x[lo], x[hi]
    if r_cut is None:
        F[lo] = (np.arccosh(1.0 / xl) / np.sqrt(1.0 - xl**2) - 1.0) / (1.0 - xl**2)
        F[hi] = (1.0 - np.arccos(1.0 / xh) / np.sqrt(xh**2 - 1.0)) / (xh**2 - 1.0)
    else:
        F[lo] = (np.arccosh((xl**2 + c) / (xl * (1.0 + c))) / (1.0 - xl**2) ** 1.5
                 - np.sqrt(c**2 - xl**2) / ((1.0 - xl**2) * (1.0 + c)))
        F[hi] = (np.sqrt(c**2 - xh**2) / ((xh**2 - 1.0) * (1.0 + c))
                 - np.arccos((xh**2 + c) / (xh * (1.0 + c))) / (xh**2 - 1.0) ** 1.5)
    return 2.0 * nfw._rho_0 * nfw.scale_radius * F


def project_profile(potential, r_cut: float, n_radii: int = 200) -> Callable:
    """
    Projected density of any spherical profile truncated at `r_cut`:

        Sigma(R) = 2 int_0^arccosh(r_cut/R) rho(R cosh u) R cosh u du

    (r = R cosh u removes the singularity at r = R), tabulated in log R.

    Returns
    -------
    callable
        Sigma(R) [(Msun/h) (kpc/h)^-2], zero beyond `r_cut`.
    """
    R = np.unique(np.concatenate([
        np.logspace(np.log10(1e-5 * r_cut), np.log10(0.5 * r_cut), n_radii),
        # crowd toward the edge, where Sigma falls like sqrt(r_cut - R)
        r_cut * (1.0 - np.logspace(np.log10(0.5), -8, n_radii)),
    ]))
    u_max = np.arccosh(r_cut / R)[:, None]
    r = R[:, None] * np.cosh(0.5 * u_max * (_GL_X + 1.0))
    table = u_max[:, 0] * np.sum(_GL_W * potential.density(r) * r, axis=1)
    log_R, log_sigma = np.log(R), np.log(np.maximum(table, 1e-300))

    def sigma(R_proj):
        out = np.exp(np.interp(np.log(np.maximum(R_proj, R[0])), log_R, log_sigma))
        return np.where(R_proj < r_cut, out, 0.0)

    return sigma


def mass_within(potential, r: float) -> float:
    """Mass [Msun/h] inside `r` [kpc/h], integrated from `potential.density`."""
    a, b = np.log(1e-7 * r), np.log(r)
    s = np.exp(0.5 * (b - a) * (_GL_X + 1.0) + a)
    return float(np.sum(0.5 * (b - a) * _GL_W * 4.0 * np.pi * s**3 * potential.density(s)))


def _deposit(image, half_width, x, y, sigma, r_cut, mass, oversample):
    """
    Add one halo centred at (x, y) to `image`, in place.

    Sigma is evaluated at pixel centres, except within 3 pixels of the
    halo's centre, where it is averaged over `oversample`^2 sub-pixels.
    For halos up to 32 pixels in radius, whatever `mass` the pixels still
    miss (the unresolved central cusp) goes into the central pixel. A
    halo smaller than half a pixel is added as a point mass.
    `oversample=1` evaluates pixel centres only.
    """
    n = image.shape[0]
    d = 2.0 * half_width / n
    ic, jc = int(np.floor((x + half_width) / d)), int(np.floor((y + half_width) / d))
    if r_cut < 0.5 * d:
        if 0 <= ic < n and 0 <= jc < n:
            image[jc, ic] += mass / d**2
        return

    k = oversample
    conserve = k > 1 and r_cut < 32.0 * d  # needs the whole halo, on the map or not

    def span(center):
        if not np.isfinite(r_cut):
            return 0, n
        lo = int(np.floor((center - r_cut + half_width) / d))
        hi = int(np.floor((center + r_cut + half_width) / d)) + 1
        return (lo, hi) if conserve else (max(lo, 0), min(hi, n))

    def averaged(i0, i1, j0, j1, k):
        """Mean Sigma over k^2 points in each pixel [j0:j1, i0:i1]."""
        xs = -half_width + (i0 + (np.arange((i1 - i0) * k) + 0.5) / k) * d
        ys = -half_width + (j0 + (np.arange((j1 - j0) * k) + 0.5) / k) * d
        fine = sigma(np.hypot(xs[None, :] - x, ys[:, None] - y))
        return fine.reshape(j1 - j0, k, i1 - i0, k).mean(axis=(1, 3))

    (i0, i1), (j0, j1) = span(x), span(y)
    if i0 >= i1 or j0 >= j1 or max(i0, j0) >= n or min(i1, j1) <= 0:
        return
    stamp = averaged(i0, i1, j0, j1, 1)
    if k > 1:
        a0, a1 = max(ic - 3, i0), min(ic + 4, i1)
        b0, b1 = max(jc - 3, j0), min(jc + 4, j1)
        if a0 < a1 and b0 < b1:
            stamp[b0 - j0:b1 - j0, a0 - i0:a1 - i0] = averaged(a0, a1, b0, b1, k)
    if conserve:
        central = stamp[jc - j0, ic - i0] + mass / d**2 - stamp.sum()
        stamp[jc - j0, ic - i0] = max(central, 0.0)

    i_on, j_on = slice(max(i0, 0), min(i1, n)), slice(max(j0, 0), min(j1, n))
    image[j_on, i_on] += stamp[j_on.start - j0:j_on.stop - j0, i_on.start - i0:i_on.stop - i0]


@dataclass
class SurfaceDensity:
    """
    Surface density maps returned by `surface_density`.

    Attributes
    ----------
    host, subhalos : ndarray, shape (npix, npix)
        Sigma [(Msun/h) (kpc/h)^-2] of the smooth host and of all drawn
        subhalos. Pixel ``[j, i]`` is at ``(centers[i], centers[j])``.
    half_width : float
        The map covers ``[-half_width, half_width]`` [kpc/h] on both axes,
        centred on the host.
    r_vir, host_mass : float
        Host virial radius [kpc/h] and total virial mass [Msun/h].
    redshift : float
        The snapshot used.
    line_of_sight : str
    h : float
    drawn : list of Subhalo
    """

    host: np.ndarray
    subhalos: np.ndarray
    half_width: float
    r_vir: float
    host_mass: float
    redshift: float
    line_of_sight: str
    h: float
    drawn: list

    @property
    def total(self) -> np.ndarray:
        """Host plus subhalos [(Msun/h) (kpc/h)^-2]."""
        return self.host + self.subhalos

    @property
    def physical(self) -> np.ndarray:
        """`total` in physical units [Msun kpc^-2]."""
        return self.total * self.h

    @property
    def pixel_size(self) -> float:
        """Pixel side [kpc/h]."""
        return 2.0 * self.half_width / self.host.shape[0]

    @property
    def centers(self) -> np.ndarray:
        """Pixel centres along either axis [kpc/h]."""
        return -self.half_width + (np.arange(self.host.shape[0]) + 0.5) * self.pixel_size

    def plot(self, ax=None, component: str = "total", vmin=None, vmax=None, cmap="magma"):
        """
        Draw log10 Sigma, with the host's virial radius dashed.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
        component : {"total", "host", "subhalos"}
        vmin, vmax : float, optional
            Colour limits in log10 Sigma. Default: the 1st and 99.99th
            percentiles of the non-empty pixels.
        cmap : str

        Returns
        -------
        matplotlib.axes.Axes

        Requires matplotlib (the ``viz`` extra).
        """
        import matplotlib.pyplot as plt

        if component not in ("total", "host", "subhalos"):
            raise ValueError(f"component must be 'total', 'host' or 'subhalos', not {component!r}")
        if ax is None:
            _, ax = plt.subplots(figsize=(6.2, 5))
        sigma = getattr(self, component)
        image = np.full(sigma.shape, np.nan)
        image[sigma > 0] = np.log10(sigma[sigma > 0])
        if np.any(sigma > 0):
            if vmin is None:
                vmin = np.nanpercentile(image, 1)
            if vmax is None:
                vmax = np.nanpercentile(image, 99.99)

        L = self.half_width
        ax.set_facecolor("black")
        im = ax.imshow(image, origin="lower", extent=[-L, L, -L, L], cmap=cmap, vmin=vmin, vmax=vmax)
        ax.add_patch(plt.Circle((0, 0), self.r_vir, fill=False, ls="--", lw=0.8, color="w"))
        horizontal, vertical = (("x", "y", "z")[a] for a in _MAP_AXES[self.line_of_sight])
        ax.set_xlabel(rf"${horizontal}$ [$h^{{-1}}{{\rm kpc}}$]")
        ax.set_ylabel(rf"${vertical}$ [$h^{{-1}}{{\rm kpc}}$]")
        ax.figure.colorbar(im, ax=ax, label=r"$\log\,\Sigma\ [h\,M_\odot\,{\rm kpc}^{-2}]$")
        return ax


def surface_density(
    tree,
    z: float = 0.0,
    line_of_sight: str = "z",
    half_width: Optional[float] = None,
    npix: int = 500,
    r_cut: str = "accretion",
    host_r_cut: Optional[float] = 1.0,
    subtract_substructure: bool = True,
    min_mass: float = 0.0,
    max_order: Optional[int] = None,
    splashback: bool = True,
    artificial_disruption: bool = False,
    oversample: int = 8,
    _shared: Optional[tuple] = None,
    _warned: Optional[set] = None,
) -> SurfaceDensity:
    """
    Surface density map of an evolved tree at one snapshot.

    Syntax
    ------
        smap = surface_density(tree, npix=500)
        smap.total        # (npix, npix) array
        smap.plot()

    Parameters
    ----------
    tree : Tree
        Must have been evolved.
    z : float
        Redshift; the nearest snapshot is used.
    line_of_sight : {"x", "y", "z"}
        Axis to project along.
    half_width : float, optional
        Half the map's side [kpc/h]. Default: the host's virial radius.
    npix : int
        Pixels per side.
    r_cut : {"accretion", "truncation", "tidal"}
        Where each subhalo's profile ends. "accretion" (default): its
        virial radius at accretion, which holds nearly all of its bound
        mass. "truncation": `Green.truncation_radius`, where the stripped
        profile starts to steepen; about a third of the bound mass lies
        beyond it. "tidal": the recorded tidal radius. Never larger than
        the virial radius at accretion.
    host_r_cut : float or None
        Where the host ends, in units of its virial radius. None projects
        the untruncated NFW profile.
    subtract_substructure : bool
        Draw each halo's smooth mass, i.e. its mass minus the bound mass
        of the subhalos directly nested in it (default). Subhalos left
        out by `min_mass`, `max_order` or `artificial_disruption` stay in
        the smooth mass. False draws every halo with its full, inclusive
        mass. A halo whose nested subhalos outweigh it (stripped harder than
        the subhalos it carries) gets no smooth part, and a warning.
    min_mass : float
        Only draw subhalos with a bound mass above this [Msun/h].
    max_order : int, optional
        Only draw subhalos up to this dynamical order.
    splashback : bool
        Also draw subhalos that are outside the host's virial radius (in
        3D) at this snapshot (default).
    artificial_disruption : bool
        Leave out subhalos already below their artificial-disruption mass.
    oversample : int
        Sub-pixels per pixel side near each halo's centre. 1 evaluates
        every pixel at its centre only.

    Returns
    -------
    SurfaceDensity
    """
    if line_of_sight not in _MAP_AXES:
        raise ValueError(f"line_of_sight must be 'x', 'y' or 'z', not {line_of_sight!r}")
    if r_cut not in _R_CUTS:
        raise ValueError(f"r_cut must be one of {_R_CUTS}, not {r_cut!r}")

    # raises if the tree is not evolved
    frames, entry = _shared or (tree._stitched_trajectory(), host_entry_indices(tree))
    iz = int(snapshot_indices(tree, z)[0])
    z_snap = float(tree.host.redshift[iz])
    host = tree.host.potential_at(z_snap)
    r_vir = host.halo_radius
    L = r_vir if half_width is None else float(half_width)

    def row_at(sub):
        return int(np.argmin(np.abs(np.asarray(sub.bound_redshift_history) - z_snap)))

    # -- subhalos in the host at this snapshot ----------------------------
    nodes = list(tree)  # topological order, as in current_host_history
    by_id = {id(s): s for s in nodes}
    rows, positions = {}, {}
    for x, y, zz, order, mass, sid in frames.get(iz, []):
        sub = by_id[sid]
        row = row_at(sub)
        if iz > entry[sub]:
            continue  # its group has not joined the host yet
        if row == len(sub.bound_mass_history) - 1 and sub.status is not Status.SURVIVING:
            continue  # disrupted or merged at this snapshot
        m_ad = sub.artificial_disruption_mass
        if mass <= min_mass or (max_order is not None and order > max_order):
            continue
        if artificial_disruption and m_ad is not None and mass < m_ad:
            continue
        rows[sub], positions[sub] = row, np.array([x, y, zz])

    # -- mass nested directly in each halo -------------------------------
    nested, nested_in_host = dict.fromkeys(rows, 0.0), 0.0
    for sub, row in rows.items():
        node, found = sub, None
        while True:  # up the hosts it is bound to at this snapshot
            index = int(node.current_host_history[row_at(node)])
            if index == -1:
                break
            node = nodes[index]
            if found is None and node in nested:
                found = node
        m = float(sub.bound_mass_history[row])
        if found is None:
            nested_in_host += m
        else:
            nested[found] += m
    if not subtract_substructure:
        nested, nested_in_host = dict.fromkeys(rows, 0.0), 0.0

    if not splashback:
        outside = tree._outside_rvir(iz, frames.get(iz, []))
        rows = {s: row for s, row in rows.items() if id(s) not in outside}

    def smooth_fraction(inner, total, label):
        # A halo whose nested subhalos outweigh it (it was stripped harder
        # than the subhalos it carries) has no smooth part to draw. Warn
        # once per halo: per map here, per movie in animate_surface_density.
        if inner > total and (_warned is None or label not in _warned):
            log.warning("%s: subhalos hold more than its mass, no smooth part drawn", label)
            if _warned is not None:
                _warned.add(label)
        return max(1.0 - inner / total, 0.0)

    # -- draw --------------------------------------------------------------
    host_map, sub_map = np.zeros((npix, npix)), np.zeros((npix, npix))
    f_host = smooth_fraction(nested_in_host, host.mass, "host")
    host_cut = None if host_r_cut is None else host_r_cut * r_vir
    host_drawn_mass = f_host * float(host.enclosed_mass(host_cut)) if host_cut else np.inf
    _deposit(host_map, L, 0.0, 0.0, lambda R: f_host * project_nfw(R, host, host_cut),
             np.inf if host_cut is None else host_cut, host_drawn_mass, oversample)

    a, b = _MAP_AXES[line_of_sight]
    for sub, row in rows.items():
        profile = tree.reconstruct_potential(sub, row)
        cut = profile.rh
        if r_cut == "truncation":
            cut = profile.truncation_radius
        elif r_cut == "tidal":
            cut = min(float(sub.tidal_radius_history[row]), profile.rh)
        f = smooth_fraction(nested[sub], float(sub.bound_mass_history[row]), repr(sub))
        if f == 0.0:
            continue
        sigma = project_profile(profile, cut)
        _deposit(sub_map, L, positions[sub][a], positions[sub][b],
                 lambda R: f * sigma(R), cut, f * mass_within(profile, cut), oversample)

    return SurfaceDensity(
        host=host_map, subhalos=sub_map, half_width=L, r_vir=r_vir, host_mass=host.mass,
        redshift=z_snap, line_of_sight=line_of_sight, h=tree.host.cosmology.h, drawn=list(rows),
    )


def animate_surface_density(
    tree,
    out_path: str = "surface_density.mp4",
    fps: int = 20,
    start_z: Optional[float] = None,
    half_width: Optional[float] = None,
    npix: int = 400,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: str = "magma",
    dpi: int = 120,
    **kwargs,
) -> str:
    """
    Movie of the surface density map, one frame per snapshot down to the
    tree's final redshift. The frame is fixed in proper kpc/h and the
    colour scale is the same throughout, so the host's growth is visible.

    Syntax
    ------
        animate_surface_density(tree, "halo.mp4", start_z=3)

    Parameters
    ----------
    tree : Tree
        Must have been evolved.
    out_path : str
        ``.mp4`` or ``.gif``. The ffmpeg plugin that writes ``.mp4`` is
        installed with Arborist; without it an ``.mp4`` falls back to ``.gif``.
    fps : int
    start_z : float, optional
        First frame. Default: when the first subhalo joins the host.
    half_width : float, optional
        Half the frame's side [kpc/h]. Default: 1.4 times the host's
        final virial radius, so that splashback subhalos stay in view.
    npix : int
        Map pixels per side.
    vmin, vmax : float, optional
        Colour limits in log10 Sigma. Default: from the final map.
    cmap : str
    dpi : int
    **kwargs
        Passed to `surface_density` (`splashback`, `line_of_sight`,
        `min_mass`, ...).

    Returns
    -------
    str
        The path actually written.

    A halo whose nested subhalos outweigh it in some frame is drawn
    without a smooth part there, and is reported once per movie, not once
    per frame (see `surface_density`).

    Uses matplotlib and imageio (installed with Arborist).
    """
    import os

    import imageio.v2 as imageio
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    shared = (tree._stitched_trajectory(), host_entry_indices(tree))
    grid = np.asarray(tree.host.redshift, dtype=float)
    last = float(grid[0])
    if start_z is None:
        first = max(max(shared[1].values()), 0)
    else:
        first = int(snapshot_indices(tree, start_z)[0])
    first = min(first, int(np.flatnonzero(np.isfinite(tree.host.mass))[-1]))
    L = 1.4 * tree.host.potential_at(last).halo_radius if half_width is None else float(half_width)

    warned = set()  # halos already reported as having no smooth part

    def make_map(iz):
        return surface_density(tree, z=grid[iz], half_width=L, npix=npix, _shared=shared,
                               _warned=warned, **kwargs)

    final = make_map(0)
    drawn = final.total[final.total > 0]
    vmin = np.log10(np.percentile(drawn, 1)) if vmin is None else vmin
    vmax = np.log10(np.percentile(drawn, 99.99)) if vmax is None else vmax

    # One figure, updated in place; not pyplot, so the backend is untouched.
    fig = Figure(figsize=(6.4, 5.4), dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    ax = final.plot(ax=fig.add_axes([0.11, 0.11, 0.86, 0.80]), vmin=vmin, vmax=vmax, cmap=cmap)
    image, circle = ax.images[0], ax.patches[0]

    def frames():
        for iz in range(first, -1, -1):
            smap = make_map(iz)
            log_sigma = np.full(smap.total.shape, np.nan)
            log_sigma[smap.total > 0] = np.log10(smap.total[smap.total > 0])
            image.set_data(log_sigma)
            circle.set_radius(smap.r_vir)
            ax.set_title(rf"$z={grid[iz]:.2f}$,  $t={tree.host.cosmic_time[iz]:.2f}$ Gyr,  "
                         rf"{len(smap.drawn)} subhalos", fontsize=11)
            canvas.draw()
            rgb = np.asarray(canvas.buffer_rgba())[..., :3]
            yield rgb[:rgb.shape[0] // 2 * 2, :rgb.shape[1] // 2 * 2].copy()  # h264 needs even sides

    def write(path, **options):
        with imageio.get_writer(path, **options) as writer:
            for frame in frames():
                writer.append_data(frame)
        return path

    root, ext = os.path.splitext(out_path)
    if ext.lower() == ".mp4":
        try:
            import imageio_ffmpeg  # noqa: F401
        except ImportError:
            log.warning("imageio has no ffmpeg plugin, writing a .gif instead")
        else:
            written = write(out_path, fps=fps, macro_block_size=2, quality=8)
            log.info("wrote %d-frame surface density movie to %s", first + 1, written)
            _report_unsmoothed(warned)
            return written
        out_path = root + ".gif"
    written = write(out_path, duration=1000.0 / fps, loop=0)
    log.info("wrote %d-frame surface density movie to %s", first + 1, written)
    _report_unsmoothed(warned)
    return written


def _report_unsmoothed(warned: set) -> None:
    if warned:
        log.info("%d halo(s) were drawn without a smooth part in some frames "
                 "(their nested subhalos outweighed them)", len(warned))


def plot_surface_density(tree, z: Optional[float] = None, ax=None, vmin=None, vmax=None,
                         component: str = "total", cmap: str = "magma", **kwargs):
    """
    Draw `surface_density(tree, z, **kwargs)`.

    `z=None` (default) uses the tree's final snapshot. `vmin`/`vmax` are
    colour limits in log10 Sigma. To restyle a map without recomputing
    it, keep the `SurfaceDensity` from `surface_density` and call its
    `plot`.

    Returns
    -------
    matplotlib.axes.Axes
    """
    if z is None:
        z = float(tree.host.redshift[0])
    return surface_density(tree, z=z, **kwargs).plot(ax=ax, component=component,
                                                       vmin=vmin, vmax=vmax, cmap=cmap)
