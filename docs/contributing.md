# Contributing and code conventions

Arborist aims to read the same everywhere. New code should follow these
conventions; the test suite and this documentation assume them.

## Layout

- One concept per module; module names are nouns (`orbit`, `green`) or,
  for the top-level steps, verbs (`grow`, `evolve`).
- Physics lives in the package (`src/arborist`); figures and movies live
  in `arborist.visualization`, as functions of a tree, canopy or potential;
  tutorials live in `tutorial_notebooks/`.
- One implementation per model. Orbits have one integrator (compiled with
  numba; `Orbit.integrate` is a batch of one); batched helpers sit in the
  `base` module of their package (`potentials.base.PackedPotentials`,
  `tidal.base.king62_tidal_radii`).
- `tests/` holds only the quick installation check. Heavier validation
  (physics, bit-identity, SatGen parity) is kept outside the public
  repository.
- Free parameters belong in a config dataclass (`ResolutionConfig`,
  `PhysicsConfig`), never in module constants a user cannot see. Every
  config is saved with the tree.

## Units

Masses in $M_\odot/h$, lengths in kpc/$h$, velocities in physical kpc/Gyr,
times in Gyr. A potential's native methods use these units; its
`*_physical` methods take and return physical kpc and $M_\odot$. Name a
variable after its units when it is ambiguous (`r_phys`, `r_nat`,
`spatial_resolution_kpc_h`).

## Docstrings

NumPy style, so they render on this site:

```python
def king62_tidal_radii(xv, hosts, subhalos, prev_lt, r_min, h):
    """
    One-line summary in the imperative or as a noun phrase.

    Longer description: what it computes and any assumption a caller
    must know.

    Syntax
    ------
        lt, tdyn = king62_tidal_radii(xv, hosts, subs, prev_lt, r_min, h)

    Parameters
    ----------
    xv : ndarray, shape (n, 6)
        Meaning [units].

    Returns
    -------
    lt : ndarray, shape (n,)
        Meaning [units].
    """
```

- Every module starts with a docstring that says what it is for and ends
  with a **References** section listing the papers its models come from.
- Give units in square brackets for every physical quantity.
- Docstrings describe the code as it is. Development history (dates,
  decisions, earlier bugs) belongs in commit messages and `CHANGELOG.md`.
- Compare with SatGen only where it helps a user, e.g. "matches SatGen's
  `evolve.msub`" in a function that ports it.

## Tests

Every change comes with a test in `tests/`, in the file for that part of
the package (see the table on the Validation page). Mark a test that grows
or evolves whole trees with `@pytest.mark.slow`. Run the suite with

```bash
pip install -e ".[dev]"
pytest -m "not slow"      # ~10 s, while working
pytest                    # everything, before pushing
```

Comparisons with SatGen's own code, which need a SatGen checkout, live in
`validation/` and are not part of the test suite.

## Every change updates the docs

A change to the code is not finished until the documentation says the same
thing. In the same commit:

- update the docstrings of what changed (they are the API pages);
- update the user-guide pages that describe it, and {doc}`parameters` for
  any new or changed setting;
- add an entry to the {doc}`changelog`;
- build the docs with warnings as errors (below).

## Building the documentation

```bash
pip install -e ".[docs]"
sphinx-build -W --keep-going -b html docs docs/_build/html
```

Pushing to `main` does two things:

- **GitHub Actions** (`.github/workflows/docs.yml`) builds the docs the
  same strict way and runs `pytest -m "not slow"`, so a broken page or test
  shows up as a red check on the commit.
- **Read the Docs** rebuilds the site from `.readthedocs.yaml`. This needs
  the Read the Docs project connected to GitHub: on readthedocs.org,
  *Admin → Integrations* must list a GitHub integration (or a GitHub
  webhook under the repository's *Settings → Webhooks*). If the site stops
  following `main`, check that first, then the build log under *Builds*.
