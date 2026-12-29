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

## Words, symbols and figures

{doc}`user_guide/concepts` defines the terms; use them in code, docs and figures
alike. In figures:

- subhalo mass functions are ${\rm d}N/{\rm d}\log m$ against $\log m$ (or
  $\log(m/M_{\rm host})$);
- radial distributions are $N(<r/R_{\rm vir})$ against $r/R_{\rm vir}$;
- mass-accretion histories, and anything else against redshift, are drawn against
  $\log(1+z)$ with the present on the left;
- $\log$ is base 10, lowercase $m$ is a subhalo's mass and uppercase $M$ a host's,
  without a "sub" subscript.

Figures are never saved to image files. Plotting functions return their axes, and
figures live in notebooks. A figure on a documentation page is the output of a
tutorial notebook: tag its cell `figure:<name>` and show `_figures/<name>.png`, which
`docs/conf.py` unpacks when the docs are built. (The two diagrams in `docs/_static` are
SVG drawings from `docs/_scripts/diagrams.py`.)

Cite the paper a value or a formula comes from, and check that the paper has it.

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
  decisions, earlier bugs) belongs in commit messages and `docs/changelog.md`.
- Compare with SatGen only where it helps a user, e.g. "matches SatGen's
  `evolve.msub`" in a function that ports it.

## Tests

`tests/test_install.py` is a quick check (under a minute) that the package
installs and that growing, evolving, saving, loading and plotting work. Add to it
when a change could break one of those, or fixes a bug that a small tree can show.
Run it before pushing:

```bash
pytest tests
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
sphinx-build -W --keep-going -b html docs docs/_build/html
```

Sphinx installs with Arborist.

**Read the Docs** rebuilds the site from `.readthedocs.yaml` whenever `main` is
pushed. This needs the Read the Docs project connected to GitHub: on readthedocs.org,
*Admin → Integrations* must list a GitHub integration (or a GitHub
webhook under the repository's *Settings → Webhooks*). If the site stops
following `main`, check that first, then the build log under *Builds*.
