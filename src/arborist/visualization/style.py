"""
arborist.visualization.style
=============================

The Arborist figure style.

Every figure in the Arborist docs and tutorials uses one matplotlib style: the
style of the SatGen and StellarHalo papers (SatGen's
``notebooks/paper1/paper.mplstyle``), shipped next to this module as ``arborist.mplstyle``.
It sets inward ticks on all four sides, 1.5 pt axes, 12 pt labels and a Times
serif font.

Importing Arborist never changes your matplotlib settings. Turn the style on
yourself::

    import arborist
    arborist.use_style()                 # for the rest of the session

    with arborist.style_context():       # for one figure only
        fig, ax = plt.subplots()

or hand the file to matplotlib directly: ``plt.style.use(arborist.STYLE_PATH)``.
"""

import contextlib
import os

STYLE_PATH = os.path.join(os.path.dirname(__file__), "arborist.mplstyle")
"""Absolute path of the shipped ``arborist.mplstyle`` file."""


def use_style():
    """Apply the Arborist figure style to every figure made from now on."""
    import matplotlib.pyplot as plt

    plt.style.use(STYLE_PATH)


@contextlib.contextmanager
def style_context():
    """Apply the Arborist figure style inside a ``with`` block only."""
    import matplotlib.pyplot as plt

    with plt.style.context(STYLE_PATH):
        yield


__all__ = ["STYLE_PATH", "use_style", "style_context"]


def latex_sci(x: float, digits: int = 1) -> str:
    """`x` as LaTeX scientific notation, e.g. ``2.1\\times10^{13}``
    (for figure labels and titles, inside ``$...$``)."""
    import numpy as np

    if not np.isfinite(x) or x == 0:
        return f"{x:g}"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10.0 ** e
    if round(m, digits) >= 10:
        m, e = m / 10, e + 1
    return rf"{m:.{digits}f}\times10^{{{e}}}"
