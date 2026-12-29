"""Incident fields and equivalent point sources."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from edgecem import kernels
from edgecem.constants import ETA0
from edgecem.results import ComplexArray, FloatArray, spherical_basis


class IncidentField(Protocol):
    """Anything that can illuminate a structure."""

    def fields(self, k: float, points: FloatArray) -> tuple[ComplexArray, ComplexArray]:
        """E and H at ``points`` (n, 3); each result has shape (n, 3, n_cases)."""
        ...


@dataclass(frozen=True)
class PlaneWave:
    """Plane wave travelling along ``direction`` with peak field vector ``e0`` at the origin."""

    direction: FloatArray
    e0: ComplexArray

    def __post_init__(self) -> None:
        d = np.asarray(self.direction, dtype=float)
        d = d / np.linalg.norm(d)
        e = np.asarray(self.e0, dtype=complex)
        if abs(d @ e) > 1e-9 * np.linalg.norm(e):
            raise ValueError("a plane wave's field must be perpendicular to its direction")
        object.__setattr__(self, "direction", d)
        object.__setattr__(self, "e0", e)

    @classmethod
    def arriving_from(
        cls, theta: float, phi: float, e_theta: complex = 1.0, e_phi: complex = 0.0
    ) -> PlaneWave:
        """Wave arriving from direction (theta, phi) with the given field components."""
        th, ph = spherical_basis(theta, phi)
        r = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
        return cls(-r, e_theta * th + e_phi * ph)

    def fields(self, k: float, points: FloatArray) -> tuple[ComplexArray, ComplexArray]:
        """E and H at ``points``."""
        phase = np.exp(-1j * k * (points @ self.direction))[:, None]
        e = (phase * self.e0)[:, :, None]
        h = (phase * np.cross(self.direction, self.e0) / ETA0)[:, :, None]
        return e, h


@dataclass(frozen=True)
class PointSources:
    """Electric and magnetic current elements, for one or more excitations.

    ``jdl`` (ampere metres) and ``mdl`` (volt metres) have shape (n_points, 3, n_cases);
    ``mdl`` may have zero length when there are no magnetic currents.
    """

    points: FloatArray
    jdl: ComplexArray
    mdl: ComplexArray

    @classmethod
    def electric(cls, points: FloatArray, jdl: ComplexArray) -> PointSources:
        """Electric currents only."""
        return cls(points, jdl, np.zeros((0, 3, jdl.shape[2]), dtype=complex))

    @property
    def n_cases(self) -> int:
        """Number of independent excitations."""
        return int(self.jdl.shape[2])

    @property
    def has_magnetic(self) -> bool:
        """Whether magnetic currents are present."""
        return len(self.mdl) == len(self.points) and len(self.points) > 0

    def fields(
        self, k: float, points: FloatArray, alone: bool = False
    ) -> tuple[ComplexArray, ComplexArray]:
        """Exact near-zone E and H at ``points``.

        ``alone`` keeps to one thread, here and below, for work that may run beside a solve.
        """
        kernel = kernels.dipole_fields_alone if alone else kernels.dipole_fields
        e, h = kernel(k, ETA0, np.ascontiguousarray(points), self.points, self.jdl, self.mdl)
        return e, h

    def far_field(
        self, k: float, theta: ArrayLike, phi: ArrayLike, alone: bool = False
    ) -> tuple[ComplexArray, ...]:
        """``F_theta`` and ``F_phi`` in volts for matching 1-D direction arrays.

        Each result has shape (n_directions, n_cases).
        """
        kernel = kernels.radiation_vector_alone if alone else kernels.radiation_vector
        t, p = np.asarray(theta, float).ravel(), np.asarray(phi, float).ravel()
        th, ph = spherical_basis(t, p)
        r = np.ascontiguousarray(np.cross(th, ph))
        n = kernel(k, r, self.points, self.jdl)
        c = -1j * k / (4 * np.pi)
        f_t = c * ETA0 * np.einsum("ia,iac->ic", th, n)
        f_p = c * ETA0 * np.einsum("ia,iac->ic", ph, n)
        if self.has_magnetic:
            m = kernel(k, r, self.points, self.mdl)
            f_t += c * np.einsum("ia,iac->ic", ph, m)
            f_p -= c * np.einsum("ia,iac->ic", th, m)
        return f_t, f_p

    def radiated_power(self, k: float, alone: bool = False) -> FloatArray:
        """Power through the far sphere in watts per excitation, integrated exactly."""
        _, _, weight, intensity = self.all_around(k, alone)
        out: FloatArray = weight @ intensity
        return out

    def all_around(
        self, k: float, alone: bool = False
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Directions ``theta`` and ``phi``, their solid angles, and the watts per steradian there.

        There are enough directions for the size of the source region to integrate exactly.
        """
        lo, hi = self.points.min(axis=0), self.points.max(axis=0)
        centre = 0.5 * (lo + hi)
        ka = k * 0.5 * float(np.linalg.norm(hi - lo))
        t, p, w = sphere_grid(int(np.ceil(ka + 6 * ka ** (1 / 3))) + 8)
        f_t, f_p = PointSources(self.points - centre, self.jdl, self.mdl).far_field(k, t, p, alone)
        return t, p, w, (np.abs(f_t) ** 2 + np.abs(f_p) ** 2) / (2 * ETA0)

    def beamwidth(
        self, k: float, centre: FloatArray, across: FloatArray, alone: bool = False
    ) -> float:
        """Half-power width in radians of the beam along ``centre``, in the direction ``across``.

        Both are unit vectors at right angles. This is for a single excitation. A side on which the
        power does not fall to half within a right angle counts as a right angle.
        """

        def power(a: FloatArray) -> FloatArray:
            d = np.cos(a)[:, None] * centre + np.sin(a)[:, None] * across
            t, p = np.arccos(np.clip(d[:, 2], -1, 1)), np.arctan2(d[:, 1], d[:, 0])
            f_t, f_p = self.far_field(k, t, p, alone)
            out: FloatArray = np.abs(f_t[:, 0]) ** 2 + np.abs(f_p[:, 0]) ** 2
            return out

        half = 0.5 * power(np.zeros(1))[0]
        # only how the sources lie within this plane sets how fast the pattern changes in it
        within = self.points @ np.column_stack([centre, across])
        extent = k * float(np.linalg.norm(np.ptp(within, axis=0)))
        angles = np.linspace(0, np.pi / 2, 1 + max(180, math.ceil(4 * extent)))
        width = 0.0
        for side in (1, -1):
            for i in range(0, len(angles) - 1, 32):  # stop as soon as it has fallen
                a = angles[i : i + 33]
                values = power(side * a)
                low = np.flatnonzero(values < half)
                if len(low):
                    j = low[0]  # never the first, which was the last of those before
                    width += float(np.interp(half, values[[j, j - 1]], a[[j, j - 1]]))
                    break
            else:
                width += np.pi / 2
        return width

    def combine(self, weights: ArrayLike) -> PointSources:
        """Superpose the excitations with complex ``weights`` (n_cases,) or (n_cases, m)."""
        w = np.asarray(weights, dtype=complex).reshape(self.n_cases, -1)
        return PointSources(self.points, self.jdl @ w, self.mdl @ w)

    def __add__(self, other: PointSources) -> PointSources:
        """Both sets of sources acting together, excitation by excitation."""

        def magnetic(s: PointSources) -> ComplexArray:
            return s.mdl if s.has_magnetic else np.zeros_like(s.jdl)

        m = np.concatenate([magnetic(self), magnetic(other)])
        if not (self.has_magnetic or other.has_magnetic):
            m = m[:0]
        return PointSources(
            np.concatenate([self.points, other.points]), np.concatenate([self.jdl, other.jdl]), m
        )


def sphere_grid(order: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Directions and solid-angle weights that integrate harmonics up to ``order`` exactly."""
    x, w = np.polynomial.legendre.leggauss(order + 1)
    phi = 2 * np.pi * np.arange(2 * order + 2) / (2 * order + 2)
    t, p = np.meshgrid(np.arccos(x), phi, indexing="ij")
    weight = np.repeat(w * 2 * np.pi / len(phi), len(phi))
    return t.ravel(), p.ravel(), weight


def huygens_source(
    points: ArrayLike, normals: ArrayLike, e: ArrayLike, h: ArrayLike, area: ArrayLike
) -> PointSources:
    """Equivalent currents ``J = n x H``, ``M = -n x E`` sampled on a closed surface.

    ``normals`` point away from the enclosed antenna. ``e`` and ``h`` have shape (n, 3) or
    (n, 3, n_cases). The arrays match EdgeFEM's ``HuygensSurfaceData``.
    """
    n = np.asarray(normals, float)
    w = np.asarray(area, float)[:, None, None]

    def cross(field: Any) -> NDArray[np.complex128]:
        f = np.asarray(field, complex)
        f = f[:, :, None] if f.ndim == 2 else f
        out: NDArray[np.complex128] = np.cross(n[:, :, None], f, axis=1)
        return out

    return PointSources(
        np.ascontiguousarray(points, dtype=float),
        np.ascontiguousarray(w * cross(h)),
        np.ascontiguousarray(-w * cross(e)),
    )
