"""
arborist.baryons.base
======================

Abstract interface for optional, empirical baryonic-physics add-ons:
satellite stellar mass, disk growth, feedback response, and stellar
halo bookkeeping. Every method is optional (default no-op) so
attaching a `BaryonModel` to a `Host`/`Subhalo` never becomes a
requirement for pure dark-matter-only runs -- these should stay light
relationships (e.g. SatGen's ``galhalo.lgMs_B18``/``lgMs_RP17``/
``SFR_B19``/``contra_*``), not new N-body physics.

Plan: these models, and the inference pipelines that apply them to saved,
evolved trees (stellar-to-halo mass relation, luminosity functions,
likelihoods), may be written in JAX, for gradients (HMC sampling) and GPU
execution. Evolved trees are fixed inputs to them, so this layer is smooth
array math; growth and evolution stay in NumPy and numba.
"""

from __future__ import annotations

from typing import Optional


class BaryonModel:
    """
    Optional empirical baryonic-physics model attachable to a `Host` or
    `Subhalo`. Every hook below defaults to a no-op / None, so a
    dark-matter-only `Tree` never has to know this class exists.

    Concrete implementations to port from SatGen's ``galhalo.py``:
    stellar-mass--halo-mass relations (`lgMs_B18`, `lgMs_B13`,
    `lgMs_RP17`), star-formation-history integration (`SFR_B19`,
    `integrate_SFH`), profile contraction (`contra`/`contra_Hernquist`/
    `contra_exp`), and stellar half-light radii (`Reff`, `Reff_A24`).
    """

    def stellar_mass(self, subhalo) -> Optional[float]:
        """Satellite stellar mass [Msun/h] given its halo properties, or
        None. Msun/h, not physical Msun -- matching Arborist's DM-halo
        mass convention everywhere else in the package (a deliberate
        choice: observational stellar-mass-from-luminosity measurements
        conventionally carry h^-2, a different power of h than the
        h^-1 dynamical/simulation mass convention used for DM halo mass
        here -- see Croton 2013, arXiv:1308.4150 -- but Arborist keeps
        one convention throughout rather than special-casing baryons).
        Convert to physical Msun at the point of comparison to
        observations, not inside this interface."""
        return None

    def disc_growth(self, host, z: float) -> Optional[float]:
        """Host disc mass [Msun/h] at redshift `z`, or None -- same
        Msun/h convention as `stellar_mass` above, for the same reason."""
        return None

    def feedback_response(self, subhalo) -> Optional[dict]:
        """Profile-contraction response to baryonic feedback, or None."""
        return None
