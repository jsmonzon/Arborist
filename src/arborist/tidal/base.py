"""
arborist.tidal.base
====================

Abstract interface for tidal-stripping / mass-loss prescriptions
("tidal tracks"), so a `Subhalo` can be handed any implementation
interchangeably -- SatGen's van den Bosch+19 (`GvdB_19`), Green+21
(`g_P10`/`g_EPW18`) and Dekel-profile-based tracks currently living as
separate functions in ``evolve.py``, plus new ones (e.g. the tidal
tracks referenced in the Arborist design discussion), all become
implementations of this one interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class TidalTrack(ABC):
    """
    Interface every tidal-stripping prescription must implement.

    A `TidalTrack` maps a subhalo's current bound fraction (and
    whatever structural parameters it needs) onto how much mass is
    stripped in one timestep, and how the subhalo's structural
    parameters (e.g. Vmax, rmax) respond to that stripping.

    Concrete implementations:
        - `arborist.tidal.gvdb.GvdBTidalTrack` -- IMPLEMENTED (task #13,
          2026-09-10): King62 tidal radius + SatGen's ``evolve.msub``
          mass-loss-rate formula, driving an
          `arborist.potentials.green.Green` profile.
        - EPW18 / P10 (from SatGen's ``evolve.g_EPW18`` / ``g_P10``) --
          not ported.
        - Dekel-profile tracks (from SatGen's ``evolve.Dekel``/``Dekel2``)
          -- not ported.
        - additional tracks noted in the Arborist design discussion

    Required interface
    -------------------
    All masses/lengths below follow Arborist's usual h-scaled
    convention (Msun/h, kpc/h -- see `arborist.config`'s module
    docstring), with the same physical-vs-native distinction
    `arborist.potentials.nfw.NFW` documents: `Vmax` is genuinely
    physical (kpc/Gyr, h-independent, matching `NFW.v_max`), while
    `rmax` is native h-scaled (kpc/h, matching `NFW.r_max`).

    mass_loss(subhalo, host_potential, dt) -> float
        Mass [Msun/h] stripped from `subhalo` in timestep `dt`.
    structural_response(subhalo, bound_fraction) -> dict
        Updated structural parameters -- {"Vmax": ... [kpc/Gyr,
        physical], "rmax": ... [kpc/h, native]} -- for the new bound
        fraction.
    """

    @abstractmethod
    def mass_loss(self, subhalo, host_potential, dt):
        raise NotImplementedError

    @abstractmethod
    def structural_response(self, subhalo, bound_fraction):
        raise NotImplementedError
