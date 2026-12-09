# Installation

Arborist needs Python 3.10 or newer.

## From source

```bash
git clone https://github.com/jsmonzon/Arborist.git
cd Arborist
pip install -e ".[fast]"
```

## Optional extras

| Extra | Installs | Use it for |
|---|---|---|
| `fast` | numba | Compiled orbit integration and tidal radii. Strongly recommended: evolution is about 4× faster (see {doc}`validation`). Without numba, Arborist falls back to NumPy and gives the same results. |
| `viz` | matplotlib | `Tree.draw`, `Tree.plot3d`, `Tree.animate_accretion` and the other plotting methods. |
| `docs` | Sphinx and theme | Building this documentation. |
| `dev` | pytest, numba, matplotlib | Running the test suite. |

Combine them as usual, e.g. `pip install -e ".[fast,viz]"`.

## Dependencies

The core package needs only NumPy, SciPy, h5py, networkx,
[Colossus](https://bdiemer.bitbucket.io/colossus/) (cosmology) and PyYAML
(project configuration files).

## Check the installation

```bash
pip install -e ".[dev]"
pytest tests
```

The suite runs in under a minute. The first call to a numba-compiled
function compiles it (a few seconds); the compiled code is cached on disk
for later sessions.
