"""Surface states shared with metasurface-py (``metasurface_py``)."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from edgecem.results import FloatArray
from edgecem.ris import FiniteRIS, IlluminatedRIS


def lattice(ris: FiniteRIS, nx: int, ny: int) -> Any:
    """The matching ``RectangularLattice``; elements are numbered the same way."""
    try:
        from metasurface_py.geometry.lattice import RectangularLattice
    except ImportError as error:
        raise ImportError("this adapter needs: pip install metasurface-py") from error
    if ris.array.lattice is None or nx * ny != ris.n_cells:
        raise ValueError("the surface is not an nx by ny rectangular lattice")
    out = RectangularLattice(nx, ny, *ris.array.lattice)
    if not np.allclose(out.positions, ris.array.positions, atol=1e-9):
        raise ValueError("element order differs between the two packages for this lattice")
    return out


def load_states(
    lit: IlluminatedRIS, state: Any, loads: ArrayLike
) -> tuple[NDArray[np.int64], FloatArray]:
    """Load states that best realise a desired phase per cell.

    ``state`` is a ``SurfaceState`` or a plain array of phases in radians. Returns the index
    into ``loads`` for each cell and the phase of each load, taken from the full-wave phase
    curve, so that the same codebook can be used on both sides.
    """
    phases = np.asarray(getattr(state, "values", state), dtype=float)
    z = np.asarray(loads, dtype=complex)
    curve = lit.phase_curve(z)
    return lit.nearest_states(phases, list(z), curve), np.angle(curve)
