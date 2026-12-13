"""Physical optics for large conducting platforms lit by a known source."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from edgecem import kernels
from edgecem.constants import wavelength, wavenumber
from edgecem.mesh import Mesh
from edgecem.results import AccuracyWarning, Diagnostics, FloatArray
from edgecem.sources import IncidentField, PlaneWave, PointSources


@dataclass(frozen=True)
class POResult:
    """Currents induced on a conducting surface, ``J = 2 n x H`` where it is lit.

    ``lit`` has shape (n_triangles, n_cases) and gives the lit share of each triangle.
    """

    frequency: float
    platform: Mesh
    currents: PointSources
    lit: FloatArray
    diagnostics: Diagnostics

    @property
    def lit_fraction(self) -> FloatArray:
        """Share of the platform's area that is lit, per excitation."""
        areas = self.platform.areas
        out: FloatArray = areas @ self.lit / areas.sum()
        return out


def solve_po(
    platform: Mesh, frequency: float, source: IncidentField, origins: ArrayLike | None = None
) -> POResult:
    """Physical-optics currents on ``platform``.

    Parameters
    ----------
    platform : Mesh
        Conducting surface. Edges up to a quarter wavelength are adequate.
    frequency : float
        Frequency in hertz.
    source : IncidentField
        Plane wave, or the currents of an antenna (exact near fields are used).
    origins : array, shape (3,) or (n_cases, 3), optional
        Points the light comes from, for deciding what is shadowed: one for all
        excitations or one each. Not needed for a plane wave.
    """
    if platform.n_triangles == 0:
        raise ValueError("platform mesh has no triangles")
    platform = platform.oriented_outward()
    lam, k = wavelength(frequency), wavenumber(frequency)
    notes = []
    if platform.max_edge > 0.36 * lam:
        notes.append(
            f"platform mesh edges reach {platform.max_edge / lam:.2f} wavelengths; keep them "
            "below 0.35 so that the phase is sampled"
        )
        warnings.warn(notes[-1], AccuracyWarning, stacklevel=2)
    pts = np.einsum("qa,tac->tqc", kernels.QUAD3, platform.corners).reshape(-1, 3)
    pts = np.ascontiguousarray(pts)
    owner = np.repeat(np.arange(platform.n_triangles), 3)
    normals = platform.normals[owner]
    _, h = source.fields(k, pts)
    cases = h.shape[2]
    if isinstance(source, PlaneWave):
        reach = 2 * float(np.ptp(platform.vertices, axis=0).sum()) + 1.0
        starts = [pts - reach * source.direction]
    elif origins is None:
        raise ValueError("give the origins that the source's light comes from")
    else:
        o = np.asarray(origins, dtype=float).reshape(-1, 3)
        if len(o) not in (1, cases):
            raise ValueError(f"need one origin, or one for each of the {cases} excitations")
        starts = [np.broadcast_to(x, pts.shape).copy() for x in o]
    lit = np.zeros((len(pts), len(starts)), dtype=bool)
    side = np.zeros((len(pts), len(starts)))
    for c, start in enumerate(starts):
        lit[:, c], side[:, c] = _visible(platform, pts, owner, normals, start)
    if not np.any(lit):
        notes.append(
            "no part of the platform is lit by the source; check placement, occlusion and normals"
        )
        warnings.warn(notes[-1], AccuracyWarning, stacklevel=2)
    factor = np.broadcast_to(2 * side * lit, (len(pts), cases))
    weight = platform.areas[owner] / 3
    j = np.cross(normals[:, :, None], h, axis=1) * (weight[:, None] * factor)[:, None, :]
    shares = np.broadcast_to(lit, (len(pts), cases)).reshape(-1, 3, cases).mean(axis=1)
    report = Diagnostics(
        method="physical optics",
        fidelity="asymptotic",
        approximations=(
            "currents are 2 n x H on lit surfaces and zero in shadow",
            "no edge diffraction, creeping waves or repeated bounces between surfaces",
        ),
        warnings=tuple(notes),
        details={"po_points": len(pts)},
    )
    return POResult(
        frequency, platform, PointSources.electric(pts, np.ascontiguousarray(j)), shares, report
    )


def _visible(
    platform: Mesh,
    pts: FloatArray,
    owner: NDArray[np.int64],
    normals: FloatArray,
    start: FloatArray,
) -> tuple[NDArray[np.bool_], FloatArray]:
    """Which points the source sees, and +1 or -1 for the side of the surface it is on."""
    ray = start - pts
    toward = np.einsum("ij,ij->i", ray, normals) / np.linalg.norm(ray, axis=1)
    side = np.where(toward >= 0, 1.0, -1.0)
    edge_on = np.abs(toward) < 1e-9  # rounding alone decides the side, so call it dark
    # the back of a closed body is always dark, so only its front needs the ray test
    test = toward > 0 if platform.is_closed else np.ones(len(pts), dtype=bool)
    test &= ~edge_on
    lit = np.zeros(len(pts), dtype=bool)
    index = np.flatnonzero(test)
    if len(index):
        lit[index] = ~kernels.occluded(
            np.ascontiguousarray(start[index]), pts[index], platform.corners, owner[index], 1e-6
        )
    return lit, side
