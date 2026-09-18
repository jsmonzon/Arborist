"""
tutorials/single_tree.py
=========================

Grows ONE tree, evolves it, and saves it to a single HDF5 file --
nothing else. This is the smallest possible end-to-end Arborist run:
`grow_tree()` + `Tree.evolve()` + `Tree.save()`, the same three calls
every `projects/*/run.py` script wraps in multiprocessing and a
params.yaml -- with none of that scaffolding, so it's a plain read
top-to-bottom for anyone new to the package. See `projects/symphony_mw`
and `projects/cluster_lensing` for the production versions of this
same pattern (many trees, parallelized, driven by a config file).

Every value below is a plain module-level constant rather than a CLI
flag or a params.yaml -- edit this file directly to change what it
grows. The cosmology/resolution-fraction convention here matches
`projects/symphony_mw/params.yaml` (a Symphony-MW-like host); swap in
`projects/cluster_lensing/params.yaml`'s values instead for a
cluster-mass example.

Usage
-----
    python tutorials/single_tree.py

Output
------
One HDF5 file at `local_data/tutorials/single_tree.h5` (gitignored,
like the rest of `local_data/` -- regenerate by re-running this
script).
"""

from __future__ import annotations

import os
import sys
import time

# Make `arborist` importable when this script is run directly (not
# installed as an editable package on the machine running it) --
# harmless no-op if it's already on sys.path via `pip install -e .`.
# One level up from this file's directory (tutorials/ sits directly
# under the repo root), unlike projects/<name>/run.py's two levels.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if os.path.join(_REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from arborist import build_cosmology  # noqa: E402
from arborist.config import PhysicsConfig, ResolutionConfig, get_logger  # noqa: E402
from arborist.core.subhalo import Status  # noqa: E402
from arborist.grow import grow_tree  # noqa: E402

log = get_logger(__name__)

# --- Parameters --------------------------------------------------------
# The two genuinely required values (no sane package-wide default):
# host mass, and the two ResolutionConfig mass knobs derived from it
# below. Everything else here has a real Arborist code default --
# it's made explicit anyway so a first-time reader sees every knob in
# one place, the same reasoning as params.yaml in projects/*.

TARGET_MASS = 8.0e11  # Msun/h, host mass at Z0 -- a Symphony-MW-like host
Z0 = 0.0               # redshift TARGET_MASS is defined at
ZMAX = 20.0            # grow branches back to this redshift

# Symphony-MW suite cosmology (projects/symphony_mw/params.yaml) --
# swap for projects/cluster_lensing/params.yaml's Planck 2018 values
# for a cluster-mass example instead.
COSMOLOGY_KWARGS = dict(h=0.7, Om0=0.286, Ob0=0.048, sigma8=0.82, ns=0.96)

# Same fraction-of-target-mass convention as both projects/*/params.yaml
# -- see projects/symphony_mw/README.md, "A note on resolution units",
# for why this is NOT a literal port of SatGen's phi_res.
LEAF_MASS_RESOLUTION_FRACTION = 1.0e-3
DISRUPTION_MASS_RESOLUTION_FRACTION = 1.0e-3
SPATIAL_RESOLUTION_KPC_H = 1.0e-3

RESOLUTION = ResolutionConfig(
    leaf_mass_resolution=LEAF_MASS_RESOLUTION_FRACTION * TARGET_MASS,
    disruption_mass_resolution=DISRUPTION_MASS_RESOLUTION_FRACTION * TARGET_MASS,
    spatial_resolution_kpc_h=SPATIAL_RESOLUTION_KPC_H,
)

# ParkinsonParams left at grow_tree()'s own default (Benson+21
# recalibration) -- neither projects/symphony_mw nor cluster_lensing
# overrides it either.

# PhysicsConfig at Arborist's production defaults (matching SatGen's
# own jsm_SubEvo.py choices), EXCEPT min_tidal_radius_kpc_h, which is
# set to match SPATIAL_RESOLUTION_KPC_H above per PhysicsConfig's own
# docstring -- left at its own class default here it would be two
# orders of magnitude looser than this run's spatial resolution.
PHYSICS = PhysicsConfig(min_tidal_radius_kpc_h=SPATIAL_RESOLUTION_KPC_H)

GROW_SEED = 1
EVOLVE_SEED = 2
# Almost certainly a no-op for this MW-mass host: the automatic
# artificial-disruption pass Tree.evolve() now runs (see
# arborist.tidal.artificial_disruption) skips any subhalo below its
# 1e10 Msun/h calibration floor, and most subhalos accreted onto an
# ~8e11 Msun/h host fall below that. Still set explicitly, so this
# tree's provenance is fully reproducible either way.
AD_SEED = 3

OUTPUT_PATH = os.path.join(_REPO_ROOT, "local_data", "tutorials", "single_tree.h5")


def main() -> None:
    cosmology = build_cosmology(**COSMOLOGY_KWARGS)

    log.info(
        "growing tree: target_mass=%.3e Msun/h, z0=%.2f, %s",
        TARGET_MASS, Z0, RESOLUTION.describe(),
    )
    t0 = time.time()
    tree = grow_tree(
        cosmology, TARGET_MASS, resolution=RESOLUTION,
        seed=GROW_SEED, z0=Z0, zmax=ZMAX,
    )
    grow_time = time.time() - t0
    log.info("grew %d subhalos in %.2fs", len(tree), grow_time)

    log.info("evolving: %s", PHYSICS.describe())
    t0 = time.time()
    tree.evolve(physics=PHYSICS, seed=EVOLVE_SEED, ad_seed=AD_SEED)
    evolve_time = time.time() - t0
    log.info("evolved in %.2fs", evolve_time)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    tree.save(OUTPUT_PATH)

    n_total = len(tree)
    n_surviving = sum(1 for s in tree.subhalos if s.status is Status.SURVIVING)
    n_disrupted = sum(1 for s in tree.subhalos if s.status is Status.DISRUPTED)
    n_artificially_disrupted = sum(1 for s in tree.subhalos if s.artificially_disrupted)
    log.info(
        "%d total subhalos (%d surviving, %d disrupted, %d artificially-disrupted) "
        "-- grow %.2fs, evolve %.2fs -- saved to %s",
        n_total, n_surviving, n_disrupted, n_artificially_disrupted,
        grow_time, evolve_time, OUTPUT_PATH,
    )


if __name__ == "__main__":
    main()
