"""Near-field surfaces from EdgeFEM as sources for platforms."""

from __future__ import annotations

from typing import Any

import numpy as np

from edgecem.sources import PointSources, huygens_source


def from_huygens_surface(data: Any) -> PointSources:
    """Equivalent currents from an EdgeFEM ``HuygensSurfaceData``.

    Any object with ``r``, ``n``, ``E_tan``, ``H_tan`` and ``area`` works. Both packages use
    ``exp(+j omega t)`` and outward normals, so no sign changes are needed. Pass the result
    to ``po.solve_po`` with the antenna's position as the origin.
    """
    return huygens_source(
        np.asarray(data.r, dtype=float).reshape(-1, 3),
        np.asarray(data.n, dtype=float).reshape(-1, 3),
        np.asarray(data.E_tan, dtype=complex).reshape(-1, 3),
        np.asarray(data.H_tan, dtype=complex).reshape(-1, 3),
        np.asarray(data.area, dtype=float).ravel(),
    )
