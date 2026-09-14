"""
arborist.constants
===================

Physical constants shared across Arborist, kept in exactly one place so
they can never silently drift apart between modules (e.g. `NFW`'s and
`Orbit`'s gravitational constant disagreeing by a rounding error would
reintroduce the same class of tiny-constant-precision residual already
documented in `arborist_progress.md` for the SatGen cross-checks -- not
a units bug, just an avoidable source of one).

These are genuinely PHYSICAL constants (no h-scaling) -- consistent
with Arborist's convention that `_G` combined with h-scaled (Msun/h,
kpc/h) mass/radius inputs still yields physically correct, h-independent
potentials/accelerations once the documented h-corrections are applied
(see `arborist.potentials.nfw.NFW`'s class Notes).
"""

from __future__ import annotations

G = 4.4985e-06  # gravitational constant [kpc^3 Gyr^-2 Msun^-1]
