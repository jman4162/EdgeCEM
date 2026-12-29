"""Radiating apertures described by size, taper and polarization, without a feed model.

The field across the aperture is taken as known: one polarization, constant phase, and the ratio
of electric to magnetic field of a plane wave. The equivalent currents of that field radiate
forward. This describes a reflector, a slotted plate or a flat-plate array well near its main
beam. It leaves out what the hardware behind the aperture does to waves that come back.

An aperture is divided into four quadrants, so that one solution gives the sum beam and the two
difference beams of a monopulse radar.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from edgecem.constants import ETA0, wavelength, wavenumber
from edgecem.mesh import Mesh
from edgecem.primitives import plate, revolve
from edgecem.results import ComplexArray, FloatArray
from edgecem.sources import PointSources

_LONGEST_RULE = 500  # nodes in one Gauss-Legendre rule
SPACING = 0.125  # wavelengths between sources; the field holds to 2% from 1.5 times that distance


@dataclass(frozen=True)
class Aperture:
    """A flat aperture in the plane z = 0 that radiates toward +z.

    Parameters
    ----------
    shape : str
        ``"circular"`` or ``"rectangular"``.
    size_x, size_y : float
        Diameters along x and y in metres, or side lengths. A circle needs them equal.
    edge_taper_db : float
        How far the field at the edge is below that at the centre, as a positive number of
        decibels. The field follows a parabola on a pedestal, along the radius of a circle or
        along each side of a rectangle.
    polarization_deg : float
        Direction of the electric field, from the x axis toward the y axis.
    """

    shape: Literal["circular", "rectangular"]
    size_x: float
    size_y: float
    edge_taper_db: float = 0.0
    polarization_deg: float = 0.0

    def __post_init__(self) -> None:
        """Reject what cannot be an aperture."""
        if self.shape not in ("circular", "rectangular"):
            raise ValueError("an aperture is circular or rectangular")
        if not all(np.isfinite(x) and x > 0 for x in (self.size_x, self.size_y)):
            raise ValueError("the sizes of an aperture must be positive and finite")
        if self.shape == "circular" and self.size_x != self.size_y:
            raise ValueError("a circular aperture has one diameter")
        if not 0 <= self.edge_taper_db <= 60:
            raise ValueError("edge_taper_db must lie between 0 and 60")
        if not np.isfinite(self.polarization_deg):
            raise ValueError("polarization_deg must be finite")

    @classmethod
    def circular(cls, diameter: float, **options: float) -> Aperture:
        """A circular aperture."""
        return cls("circular", diameter, diameter, **options)

    @classmethod
    def rectangular(cls, size_x: float, size_y: float, **options: float) -> Aperture:
        """A rectangular aperture."""
        return cls("rectangular", size_x, size_y, **options)

    def samples(self, spacing: float) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Points in the plane, the area each stands for, and the relative field there.

        No point lies on either axis, so every one belongs to a single quadrant.
        """
        low = 10 ** (-self.edge_taper_db / 20)
        if self.shape == "circular":
            radius = self.size_x / 2
            points, area = [], []
            for r, dr in zip(*_gauss(radius, spacing), strict=True):
                angle, arc = _gauss(np.pi / 2, spacing / r)
                turned = (angle + np.pi / 2 * np.arange(4)[:, None]).ravel()
                points.append(np.column_stack([r * np.cos(turned), r * np.sin(turned)]))
                area.append(np.tile(arc, 4) * r * dr)
            xy, w = np.concatenate(points), np.concatenate(area)
            return xy, w, low + (1 - low) * (1 - np.sum(xy**2, axis=1) / radius**2)
        (x, dx), (y, dy) = (_mirrored(*_gauss(s / 2, spacing)) for s in (self.size_x, self.size_y))
        xx, yy = (a.ravel() for a in np.meshgrid(x, y, indexing="ij"))
        along = [
            low + (1 - low) * (1 - (2 * u / s) ** 2)
            for u, s in ((xx, self.size_x), (yy, self.size_y))
        ]
        return np.column_stack([xx, yy]), np.outer(dx, dy).ravel(), along[0] * along[1]

    def count(self, spacing: float) -> int:
        """How many points :meth:`samples` gives: exact for a rectangle, up to a third more for a circle."""
        if self.shape == "circular":
            return int((self.size_x / spacing) ** 2)
        return 4 * _nodes(self.size_x / 2, spacing) * _nodes(self.size_y / 2, spacing)

    def outline(self, max_edge: float) -> Mesh:
        """The flat shape itself, for pictures and distances."""
        if self.shape == "circular":
            return revolve([(0.0, 0.0), (self.size_x / 2, 0.0)], max_edge, "aperture")
        return plate(self.size_x, self.size_y, max_edge, "aperture")

    def sources(self, frequency: float, spacing: float | None = None) -> PointSources:
        """Equivalent currents, with one excitation per quadrant.

        The quadrants are in the order (+x +y), (-x +y), (-x -y), (+x -y). All four driven with
        weights of 1/2, which is unit total power, radiate half a watt.
        """
        out = self.unscaled(spacing or SPACING * wavelength(frequency))
        scale = np.sqrt(0.5 / out.combine(SUM).radiated_power(wavenumber(frequency))[0])
        return PointSources(out.points, scale * out.jdl, scale * out.mdl)

    def unscaled(self, spacing: float) -> PointSources:
        """The same currents for 1 V/m at the centre, without working out what they radiate."""
        xy, area, field = self.samples(spacing)
        points = np.column_stack([xy, np.zeros(len(xy))])
        turn = np.radians(self.polarization_deg)
        e: FloatArray = (area * field)[:, None] * [np.cos(turn), np.sin(turn), 0.0]
        up = np.array([0.0, 0.0, 1.0])
        quadrant = np.where(
            xy[:, 1] > 0, np.where(xy[:, 0] > 0, 0, 1), np.where(xy[:, 0] < 0, 2, 3)
        )
        own = (quadrant[:, None] == np.arange(4)).astype(complex)
        j = (-e / ETA0)[:, :, None] * own[:, None, :]
        m = (-np.cross(up, e))[:, :, None] * own[:, None, :]
        return PointSources(points, j, m)


SUM: ComplexArray = np.array([0.5, 0.5, 0.5, 0.5], dtype=complex)
DIFFERENCE_X: ComplexArray = np.array([0.5, -0.5, -0.5, 0.5], dtype=complex)
DIFFERENCE_Y: ComplexArray = np.array([0.5, 0.5, -0.5, -0.5], dtype=complex)


def _nodes(length: float, spacing: float) -> int:
    """How many points :func:`_gauss` gives."""
    n = max(2, int(np.ceil(length / spacing)))
    pieces = -(-n // _LONGEST_RULE)
    return pieces * -(-n // pieces)


def _gauss(length: float, spacing: float) -> tuple[FloatArray, FloatArray]:
    """Gauss-Legendre points and weights on (0, length), about ``spacing`` apart.

    A long side is cut into equal pieces, because finding n nodes takes a matrix of n by n.
    """
    n = _nodes(length, spacing)
    pieces = -(-n // _LONGEST_RULE)
    x, w = np.polynomial.legendre.leggauss(n // pieces)
    at = (np.arange(pieces)[:, None] + (x + 1) / 2).ravel()
    return length * at / pieces, np.tile(length * w / 2 / pieces, pieces)


def _mirrored(x: FloatArray, w: FloatArray) -> tuple[FloatArray, FloatArray]:
    return np.concatenate([-x[::-1], x]), np.concatenate([w[::-1], w])


def groups_of(points: FloatArray, size: float) -> NDArray[np.int64]:
    """A label for each point; those within one cube of edge ``size`` share it."""
    cells = np.floor(points / size + 1e-9).astype(np.int64)
    _, label = np.unique(cells, axis=0, return_inverse=True)
    out: NDArray[np.int64] = label.reshape(-1)
    return out
