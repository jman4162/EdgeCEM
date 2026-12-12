"""Physical constants and the conventions every module follows.

Time dependence is ``exp(+j omega t)``, so an outgoing wave is ``exp(-j k r) / r`` and
a passive material has ``Im(eps_r) <= 0``. Units are SI, phasors are peak values and
angles are radians unless a name ends in ``_deg``.
"""

from __future__ import annotations

import math

C0 = 299_792_458.0
MU0 = 1.25663706127e-6
EPS0 = 1.0 / (MU0 * C0**2)
ETA0 = MU0 * C0


def wavelength(frequency: float) -> float:
    """Free-space wavelength in metres at ``frequency`` in hertz."""
    return C0 / frequency


def wavenumber(frequency: float) -> float:
    """Free-space wavenumber in radians per metre at ``frequency`` in hertz."""
    return 2.0 * math.pi * frequency / C0
