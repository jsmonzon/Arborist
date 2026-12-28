"""
arborist.visualization
=======================

Every figure and movie Arborist makes, as functions of a `Tree`, a
`Canopy` (one snapshot) or a potential. All use the Arborist style when
it is on (`use_style()`).

======================  ============================================
Merger tree             `plot_merger_tree`
Histories               `plot_host_mah`, `plot_host_growth`,
                        `plot_branch_growth`, `plot_subhalo_history`,
                        `example_subhalo`
Populations             `plot_mass_function`, `plot_unevolved_shmf`,
                        `plot_radial_distribution`
Maps                    `surface_density`, `plot_surface_density`
Orbits                  `plot_orbits`
Profiles                `plot_density_profile`, `plot_circular_velocity`
Movies                  `animate_accretion`, `animate_surface_density`
Style                   `use_style`, `style_context`, `STYLE_PATH`
======================  ============================================

Syntax
------
    import arborist.visualization as viz

    viz.use_style()
    viz.plot_merger_tree(tree)
    alive = tree.canopy(status=Status.SURVIVING)
    viz.plot_mass_function(alive, mass="bound")
    viz.plot_radial_distribution(alive)
    viz.plot_surface_density(tree)
"""

from arborist.visualization.histories import (
    example_subhalo, plot_branch_growth, plot_host_growth, plot_host_mah, plot_subhalo_history,
)
from arborist.visualization.maps import (
    SurfaceDensity, animate_surface_density, plot_surface_density, surface_density,
)
from arborist.visualization.orbits import animate_accretion, plot_orbits
from arborist.visualization.populations import (
    plot_mass_function, plot_radial_distribution, plot_unevolved_shmf,
)
from arborist.visualization.profiles import plot_circular_velocity, plot_density_profile
from arborist.visualization.style import STYLE_PATH, style_context, use_style
from arborist.visualization.trees import plot_merger_tree

__all__ = [
    "plot_merger_tree",
    "plot_host_mah", "plot_host_growth", "plot_branch_growth", "plot_subhalo_history",
    "example_subhalo",
    "plot_mass_function", "plot_unevolved_shmf", "plot_radial_distribution",
    "surface_density", "plot_surface_density", "SurfaceDensity",
    "plot_orbits", "plot_density_profile", "plot_circular_velocity",
    "animate_accretion", "animate_surface_density",
    "use_style", "style_context", "STYLE_PATH",
]
