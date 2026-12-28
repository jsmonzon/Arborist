# Installation

Arborist needs Python 3.10 or newer.

## From source

```bash
git clone https://github.com/jsmonzon/Arborist.git
cd Arborist
pip install -e .
```

## Dependencies

Everything installs with Arborist itself, as prebuilt wheels: NumPy, SciPy,
numba, h5py, networkx, [Colossus](https://bdiemer.bitbucket.io/colossus/)
(cosmology) and PyYAML (project configuration files); matplotlib, imageio
and imageio-ffmpeg for plots and movies ({mod}`arborist.visualization`);
and pytest and Sphinx for the installation check and these docs. There are
no optional extras.
numba compiles the orbit integrator and the tidal-radius solver; it
supports a range of Python and NumPy versions that usually lags a brand-new
Python release by a few months.

## Check the installation

Optional, but quick: from the repository folder,

```bash
pytest tests
```

This grows, evolves, saves and loads one small tree (the docs' reference
cluster at a leaf mass of $10^{-3}$ of the host), cuts it into a canopy,
makes every plot and one short movie. It takes under a minute; every
test should pass. `pytest tests -s` also prints how long growing and
evolving took on your machine. The first call to a numba-compiled function
compiles it (a few seconds); the compiled code is cached on disk for later
sessions.

These tests check that the install works, not the physics. Nothing in them
needs your attention unless one fails; if one does, please open an issue
with the output.
