"""
arborist.visualization.trees
=============================

`plot_merger_tree`: the merger tree as a diagram, every subhalo placed at
its accretion redshift, sized by accretion mass and coloured by order.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from arborist.config import get_logger
from arborist.core.subhalo import Status, Subhalo  # noqa: F401

log = get_logger(__name__)


import networkx as nx  # noqa: E402,F401


def plot_merger_tree(tree, z: Optional[float] = None, ax=None, max_order_colored: Optional[int] = None):
    """
    Draw this tree's merger-tree structure: y-axis is accretion
    redshift (the `Host` at y=0, inverted so it sits at the
    bottom), x-axis is an arbitrary left-to-right leaf ordering
    (no physical meaning -- purely to keep branches visually
    separated), node size ~ log(accretion mass / host mass), node
    color = structural `order`. Direct adaptation of SatGen's own
    `jsm_visualize.Tree_Vis.plot_acc_tree`, generalized with a `z`
    cutoff so the SAME method shows the tree "as of" any redshift,
    not just the final fully-grown one: pass `z` to only draw
    subhalos already accreted by then (`accretion_redshift >= z`)
    -- e.g. ``plot_merger_tree(tree, z=5)`` for the tree as it stood at z=5,
    ``plot_merger_tree(tree)`` (default z=0) for the full final tree. This is
    exactly what `arborist`'s own graph structure makes easy: no
    separate per-redshift snapshot needs to be built, it's just a
    node filter on `accretion_redshift`.

    If this tree has been evolved (`Tree.evolve()`), DISRUPTED
    subhalos are drawn at reduced alpha, so a `z=0` call also
    reads as a quick survived-vs-disrupted structural summary.

    Uses matplotlib and networkx (installed with Arborist).

    Parameters
    ----------
    z : float, optional
        Only draw the host plus subhalos with
        ``accretion_redshift >= z`` (i.e. already accreted by this
        redshift). Default 0 -- every subhalo the tree ever grew.
    ax : matplotlib.axes.Axes, optional
        Draw onto this axes; otherwise create a new figure.
    max_order_colored : int, optional
        Structural orders above this are all drawn in the same
        (highest) color -- keeps the discrete colormap legible for
        a tree with a long order tail. Default `None`: use the
        actual highest structural order present among the drawn
        nodes, so the colorbar never shows unused orders (e.g. a
        fixed default of 5 previously kept showing an order-5 band
        even for a tree whose deepest branch only reached order 2).
        Pass an explicit value to force a shared color scale across
        multiple `plot_merger_tree` calls (e.g. comparing different `z`
        slices of the same tree, or different trees).

    Returns
    -------
    matplotlib.axes.Axes
    """
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors
    import networkx as nx

    z_cut = 0.0 if z is None else float(z)
    included = [tree.host] + [
        s for s in tree.subhalos if s.accretion_redshift >= z_cut
    ]
    included_set = set(included)
    G = tree.graph.subgraph(included)

    # A subhalo's own accretion_redshift (when it fell onto its
    # immediate parent) is not monotonic with its ancestors'
    # accretion_redshifts -- a branch can pick up its own
    # subhalos long before that branch itself later falls onto the
    # host. So `included_set` alone is not necessarily connected
    # back to the host through `tree.graph`'s edges: an included
    # subhalo can have an EXCLUDED parent. Walk every included
    # subhalo's `.parent` chain up to the host and add those
    # (otherwise-excluded) ancestors to `path_relevant` purely so
    # the recursion below can reach it -- they still won't be
    # drawn (`pos` is only ever set for nodes in `included_set`).
    path_relevant = set(included)
    for s in included:
        if s is tree.host:
            continue
        node = s.parent
        while node is not None and node not in path_relevant:
            path_relevant.add(node)
            if node is tree.host:
                break
            node = getattr(node, "parent", None)

    pos = {}
    x_counter = [0]

    def assign_pos(node, x):
        if node in included_set:
            # log10(1+z), not raw z, per this project's convention that
            # any plot with redshift as an axis uses log10(1+z) unless
            # told otherwise -- host sits at log10(1+0) = 0.
            y = 0.0 if node is tree.host else np.log10(1.0 + node.accretion_redshift)
            pos[node] = (x, y)
        children = [c for c in tree.graph.successors(node) if c in path_relevant]
        if not children:
            x_counter[0] += 5
        for child in children:
            assign_pos(child, x_counter[0])

    assign_pos(tree.host, x=0)

    target_mass = tree.target_mass if tree.target_mass is not None else tree.host.z0_mass
    nodes = list(G.nodes)
    masses = np.array([
        target_mass if n is tree.host else n.accretion_mass for n in nodes
    ])
    log_frac = np.log10(np.clip(masses / target_mass, 1e-6, None))
    lo, hi = float(log_frac.min()), float(log_frac.max())
    span = hi - lo if hi > lo else 1.0
    min_size, max_size = 30.0, 1800.0
    node_sizes = min_size + (log_frac - lo) / span * (max_size - min_size)

    raw_orders = [0 if n is tree.host else int(n.order) for n in nodes]
    if max_order_colored is None:
        # Default: the actual highest order drawn, not a fixed
        # constant -- otherwise the colorbar keeps a band for
        # orders this tree/slice never reaches (see docstring).
        max_order_colored = max(raw_orders) if raw_orders else 0

    # Pastel1 is a 9-color qualitative palette (red, blue, green,
    # purple, orange, yellow, brown, pink, grey); slice its first N
    # colors directly BY INDEX so order 0 (host) = red, order 1 =
    # blue, order 2 = green, etc. `cm.get_cmap(name, lut)` instead
    # RESAMPLES across the full 9-color range whenever `lut != 9`,
    # silently breaking this exact mapping for any tree whose max
    # order isn't 8 -- caught by inspecting a real rendered tree
    # where order-2 came out almost white instead of green.
    import matplotlib  # matplotlib.colormaps: cm.get_cmap was removed in matplotlib 3.9

    base_colors = matplotlib.colormaps["Pastel1"].colors
    n_colors = max_order_colored + 1
    cmap = mcolors.ListedColormap([base_colors[i % len(base_colors)] for i in range(n_colors)])
    norm = mcolors.BoundaryNorm(np.arange(-0.5, n_colors + 0.5, 1), cmap.N)
    order_of = {n: min(o, max_order_colored) for n, o in zip(nodes, raw_orders)}
    # Bake per-node alpha directly into an RGBA color array rather than
    # relying on draw_networkx_nodes's own `alpha=` (which some
    # networkx/matplotlib version combinations don't broadcast
    # per-node) -- this way it's guaranteed to work regardless.
    node_rgba = []
    for n in nodes:
        r, g, b, _a = cmap(norm(order_of[n]))
        disrupted = isinstance(n, Subhalo) and n.status is Status.DISRUPTED
        node_rgba.append((r, g, b, 0.3 if disrupted else 0.9))

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 8))

    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="lightgrey", arrows=False)
    nx.draw_networkx_nodes(
        G, pos, ax=ax, nodelist=nodes, node_size=node_sizes,
        node_color=node_rgba, edgecolors="k", linewidths=0.3,
    )

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = ax.figure.colorbar(sm, ax=ax, ticks=range(0, max_order_colored + 1),
                               fraction=0.045, pad=0.03, aspect=28)
    cbar.set_label("order (0 = host)")

    ax.set_xlabel("(arbitrary horizontal spacing)")
    ax.set_ylabel(r"$\log_{10}(1+z_{\rm acc})$")
    ax.set_title(
        f"{len(nodes) - 1} subhalos accreted by z={z_cut:.2f}"
        if z is not None else f"{len(nodes) - 1} subhalos (full tree)"
    )
    ax.invert_yaxis()  # host (z~0) at the bottom, earliest accretions at the top
    return ax
