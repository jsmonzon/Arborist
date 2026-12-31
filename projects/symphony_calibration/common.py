"""
Shared pieces of the Symphony-MW calibration: settings, hosts, and where
the trees are and how to read them back.

Every quantity in these scripts is in Arborist units: masses in
Msun/h, distances in physical kpc/h.

Trees on disk are Arborist's own files (docs: "Output files"). Each
parameter set is one forest, a folder of rings files, with the z=0 canopy
of every tree next to it:

    <output_dir>/<set>/host_07_tree_00012.h5            rings file: the full tree
    <output_dir>/<set>/canopy/host_07_tree_00012.h5     its z=0 canopy

    Forest.load("<output_dir>/parkinson08", pattern="host_07_*.h5")

The runs with other evolution parameters are forests too, for example
<output_dir>/evolution/parkinson08/A_tidal_0.45/.
"""

from __future__ import annotations

import itertools
import os
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def load_params(path=None) -> dict:
    """Read params.yaml, applying the SYMPHONY_DATA_DIR / SYMCAL_OUTPUT_DIR overrides."""
    p = yaml.safe_load(open(path or HERE / "params.yaml"))
    p["symphony_data_dir"] = os.environ.get("SYMPHONY_DATA_DIR", p["symphony_data_dir"])
    out = os.environ.get("SYMCAL_OUTPUT_DIR", p["output_dir"])
    p["output_dir"] = str(out if os.path.isabs(out) else REPO / out)
    return p


def linspace(spec: dict) -> np.ndarray:
    return np.linspace(spec["start"], spec["stop"], spec["num"])


def targets_path(params: dict) -> Path:
    return Path(params["output_dir"]) / "targets.h5"


def evolution_runs(params: dict) -> dict:
    """{run name: evolution settings} for the `evolution_runs` section of
    params.yaml. A run with the settings of the set itself is left out:
    those trees exist already."""
    spec = params["evolution_runs"]
    if not spec["trees_from"]:
        return {}
    grid = spec.get("grid") or {}
    changes = [{key: value} for key, values in (spec.get("vary") or {}).items() for value in values]
    changes += [dict(zip(grid, values)) for values in itertools.product(*grid.values())] if grid else []
    runs = {}
    for change in changes:
        settings = {**params["evolution"], **change}
        if settings != params["evolution"]:
            name = "_".join(f"{key}_{value}" for key, value in change.items())
            runs[f"evolution/{spec['trees_from']}/{name}"] = settings
    return runs


def satgen_runs(params: dict) -> dict:
    """{name in measurements_satgen.h5: (beta_DF, folder)} of the older SatGen trees."""
    spec = params["satgen"]
    return {f"satgen/beta_DF_{beta}": (beta, Path(spec["dir"]) / folder) for beta, folder in spec["beta_DF"].items()}


def save_tree(tree, path: Path, precision: str):
    """Save a full tree and its z=0 canopy; returns the canopy. Each file
    gets its name only once it is complete, the tree last."""
    canopy = tree.canopy()
    for item, target in ((canopy, canopy_path(path)), (tree, path)):
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(".part")
        item.save(str(part), precision=precision)
        os.replace(part, target)
    return canopy


def tree_path(params: dict, name: str, host: int, j: int) -> Path:
    """Rings file of tree `j` of `host` in parameter set `name`."""
    return Path(params["output_dir"]) / name / f"host_{host:02d}_tree_{j:05d}.h5"


def canopy_path(path: Path) -> Path:
    return path.parent / "canopy" / path.name


def read_hosts(params: dict) -> tuple:
    """(host masses at z=0, cosmology, particle mass), measured by extract_targets.py."""
    import h5py

    with h5py.File(targets_path(params), "r") as f:
        cosmology = {k: float(f.attrs[f"cosmology.{k}"]) for k in ("h", "Om0", "Ob0", "sigma8", "ns")}
        return f["hosts/mvir_z0"][()], cosmology, float(f.attrs["particle_mass_msun_h"])


def finished_trees(params: dict, name: str) -> dict:
    """{host: [rings files]} of the trees finished so far in a parameter set."""
    trees: dict = {}
    for path in sorted((Path(params["output_dir"]) / name).glob("host_*_tree_*.h5")):
        trees.setdefault(int(path.name.split("_")[1]), []).append(path)
    return trees
