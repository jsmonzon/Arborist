# Installation

Arborist needs Python 3.10 or newer.

## From source

```bash
git clone https://github.com/jsmonzon/Arborist.git
cd Arborist
pip install -e .
```

## Optional extras

| Extra | Installs | Use it for |
|---|---|---|
| `docs` | Sphinx and theme | Building this documentation. |
| `dev` | pytest | Running the test suite. |

Combine them as usual, e.g. `pip install -e ".[docs,dev]"`.

Plotting and movies (`Tree.draw`, `Tree.plot3d`, `Tree.animate_accretion`,
`Tree.animate_surface_density`, `arborist.projection`) need matplotlib,
imageio and imageio-ffmpeg, which are installed with Arborist itself. The
old `viz` extra still exists but installs nothing extra.

## Dependencies

The core package needs NumPy, SciPy, numba, h5py, networkx,
[Colossus](https://bdiemer.bitbucket.io/colossus/) (cosmology) and PyYAML
(project configuration files). All install as prebuilt wheels with pip.
numba compiles the orbit integrator and the tidal-radius solver; it
supports a range of Python and NumPy versions that usually lags a brand-new
Python release by a few months.

## Check the installation

```bash
pip install -e ".[dev]"
pytest tests
```

The suite runs in under a minute. The first call to a numba-compiled
function compiles it (a few seconds); the compiled code is cached on disk
for later sessions.
