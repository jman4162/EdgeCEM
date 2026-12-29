"""Antennas known by the field they radiate, on a gimbal, with and without a radome.

A :class:`FixedAntenna` holds radiating currents that nothing changes. Waves that a radome sends
back pass through it, and only their effect on the antenna's ports is worked out, by reciprocity.
Its beams point where its gimbal turns it. Each gimbal position is a separate set of excitations,
so one result covers a whole scan like that of an array does.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from edgecem.apertures import DIFFERENCE_X, DIFFERENCE_Y, SPACING, SUM, Aperture, groups_of
from edgecem.array import ArrayBehaviour, FiniteArray
from edgecem.constants import wavelength, wavenumber
from edgecem.mesh import Mesh
from edgecem.radome import (
    WALL_APPROXIMATIONS,
    Radome,
    WallMap,
    _check_geometry,
    _grazing_note,
    _settle,
    _unsettled,
    _Wall,
    map_wall,
)
from edgecem.results import AccuracyWarning, ComplexArray, Diagnostics, FloatArray, directions
from edgecem.sources import PointSources
from edgecem.walls import SmoothWall

METAL_NOTE = (
    "the metal tip is treated as physical optics; in the one comparison with a published solution of "
    "such a radome, whose wall also reflects strongly, the shift of the monopulse null was off by up to "
    "0.8 degrees"
)
GROUP = 1.0  # wavelengths; sources closer than this share a direction of travel at the wall


@dataclass(frozen=True)
class Beam:
    """One gimbal position: where it points and which excitations belong to it, in radians."""

    theta: float
    phi: float
    ports: slice
    turn: FloatArray  # rotation from the antenna's own axes, shape (3, 3)


@dataclass(frozen=True)
class Placement:
    """Where a gimbal puts an antenna, without the currents that radiate."""

    array: FiniteArray  # the outline at every position, tagged by position, and phase centres
    beams: tuple[Beam, ...]

    def outline(self, i: int) -> Mesh:
        """The antenna at one position."""
        return _part_of(self.array.mesh, i)


def place_on_gimbal(
    outline: Mesh, pointing: Sequence[tuple[float, float]], ports: int, arm: float = 0.0
) -> Placement:
    """Turn the outline of an antenna; see :meth:`FixedAntenna.on_gimbal`."""
    unique: list[tuple[float, float]] = []
    for theta, phi in pointing:
        if not any(_apart(theta, phi, *u) < 1e-9 for u in unique):
            unique.append((theta, phi))
    beams = tuple(
        Beam(theta, phi, slice(i * ports, (i + 1) * ports), _turn(theta, phi))
        for i, (theta, phi) in enumerate(unique)
    )
    # side by side and not merged: two positions of one outline may lie on each other
    n, count, forward = outline.n_vertices, len(beams), np.array([0.0, 0.0, arm])
    mesh = Mesh(
        np.concatenate([(outline.vertices + forward) @ b.turn.T for b in beams]),
        np.concatenate([outline.triangles + i * n for i in range(count)]),
        np.repeat(np.arange(count), outline.n_triangles),
        tuple(f"beam {i}" for i in range(count)),
    )
    centres = np.repeat([b.turn @ forward for b in beams], ports, axis=0)
    return Placement(FiniteArray(mesh, centres), beams)


def _part_of(mesh: Mesh, i: int) -> Mesh:
    """The triangles with one tag as a mesh of their own."""
    kept, corner = np.unique(mesh.triangles[mesh.tags == i], return_inverse=True)
    return Mesh(mesh.vertices[kept], corner.reshape(-1, 3), regions=(mesh.regions[i],))


@dataclass(frozen=True)
class FixedAntenna(ArrayBehaviour):
    """Given radiating currents at one or more gimbal positions, perhaps behind a radome.

    ``own`` are the antenna's currents and ``wall`` those of the radome, both with one excitation
    per port and gimbal position. ``combine`` holds the port weights of each kind of beam:
    ``"sum"``, and for a monopulse antenna ``"difference_x"`` and ``"difference_y"``, along the
    axes of the antenna itself.
    """

    array: FiniteArray  # outline and phase centres, for pictures and distances
    own: PointSources
    at_frequency: float
    beams: tuple[Beam, ...]
    combine: dict[str, ComplexArray]
    report: Diagnostics
    size: float  # largest width of the antenna in metres
    grain: float  # distance between neighbouring sources in metres
    z0: float = 50.0
    radome: Radome | None = None
    wall: PointSources | None = None
    scattering: ComplexArray | None = None
    history: tuple[float, ...] = ()

    @classmethod
    def on_gimbal(
        cls,
        source: PointSources,
        outline: Mesh,
        frequency: float,
        pointing: Sequence[tuple[float, float]],
        combine: dict[str, ComplexArray],
        report: Diagnostics,
        grain: float,
        arm: float = 0.0,
    ) -> FixedAntenna:
        """Turn an antenna that faces +z toward each ``(theta, phi)`` in radians.

        The gimbal turns about the origin, around the axis that is square to the plane ``phi``,
        so the polarization does not roll. ``arm`` moves the antenna forward from the origin.
        ``grain`` is the distance between neighbouring sources, which sets how close to the
        antenna its field can be trusted.
        """
        place = place_on_gimbal(outline, pointing, source.n_cases, arm)
        n, total = len(source.points), source.n_cases * len(place.beams)
        forward = np.array([0.0, 0.0, arm])
        points = np.empty((n * len(place.beams), 3))
        j = np.zeros((len(points), 3, total), dtype=complex)
        m = np.zeros_like(j) if source.has_magnetic else np.zeros((0, 3, total), dtype=complex)
        for i, b in enumerate(place.beams):
            at = slice(i * n, (i + 1) * n)
            points[at] = (source.points + forward) @ b.turn.T
            j[at, :, b.ports] = np.einsum("ab,ibc->iac", b.turn, source.jdl)
            if source.has_magnetic:
                m[at, :, b.ports] = np.einsum("ab,ibc->iac", b.turn, source.mdl)
        size = float(np.ptp(outline.vertices, axis=0).max())
        return cls(
            place.array,
            PointSources(points, j, m),
            frequency,
            place.beams,
            combine,
            report,
            size,
            grain,
        )

    @property
    def frequency(self) -> float:
        """Frequency in hertz."""
        return self.at_frequency

    @property
    def s(self) -> ComplexArray:
        """What the radome sends back into the ports; the antenna itself counts as matched."""
        n = self.own.n_cases
        return np.zeros((n, n), dtype=complex) if self.scattering is None else self.scattering

    @property
    def diagnostics(self) -> Diagnostics:
        """What was solved, how, and what to be careful about."""
        return self.report

    def sources(self) -> PointSources:
        """Antenna and wall currents together."""
        return self.own if self.wall is None else self.own + self.wall

    def beam(self, theta: float, phi: float) -> Beam:
        """The gimbal position that points at ``(theta, phi)``."""
        for b in self.beams:
            if _apart(theta, phi, b.theta, b.phi) < 1e-6:
                return b
        known = ", ".join(f"({np.degrees(b.theta):g}, {np.degrees(b.phi):g})" for b in self.beams)
        raise ValueError(
            f"this antenna turns to theta and phi of {known} degrees, not to "
            f"({np.degrees(theta):g}, {np.degrees(phi):g})"
        )

    def summed(self) -> FixedAntenna:
        """The same antenna with one port per gimbal position, which drives its sum beam."""
        w = np.column_stack([self.steering_weights(b.theta, b.phi) for b in self.beams])
        first = [b.ports.start for b in self.beams]
        return replace(
            self,
            array=FiniteArray(self.array.mesh, self.array.positions[first]),
            own=self.own.combine(w),
            beams=tuple(replace(b, ports=slice(i, i + 1)) for i, b in enumerate(self.beams)),
            combine={"sum": np.ones(1, dtype=complex)},
            wall=None if self.wall is None else self.wall.combine(w),
            scattering=None if self.scattering is None else w.T @ self.scattering @ w,
        )

    def one_beam(self, theta: float, phi: float) -> FixedAntenna:
        """The antenna at a single gimbal position, with its sum beam as the only port."""
        b = self.beam(theta, phi)
        w = self.steering_weights(theta, phi)
        outline = _part_of(self.array.mesh, self.beams.index(b))
        own = self.own.combine(w)
        on = np.any(own.jdl != 0, axis=(1, 2))
        if own.has_magnetic:
            on |= np.any(own.mdl != 0, axis=(1, 2))
        own = PointSources(
            own.points[on], own.jdl[on], own.mdl[on] if own.has_magnetic else own.mdl
        )
        return replace(
            self,
            array=FiniteArray(outline, self.array.positions[b.ports][:1]),
            own=own,
            beams=(replace(b, ports=slice(0, 1)),),
            combine={"sum": np.ones(1, dtype=complex)},
            wall=None if self.wall is None else self.wall.combine(w),
            scattering=None if self.scattering is None else np.array([[w @ self.scattering @ w]]),
        )

    def steering_weights(self, theta: float, phi: float, kind: str = "sum") -> ComplexArray:
        """Port weights of the beam at one of the gimbal positions."""
        out: ComplexArray = np.zeros(self.own.n_cases, dtype=complex)
        out[self.beam(theta, phi).ports] = self.combine[kind]
        return out

    def wall_map(self, theta: float, phi: float) -> WallMap:
        """Where and how the sum beam at one gimbal position meets the radome."""
        if self.radome is None:
            raise ValueError("this antenna has no radome to map")
        one = self.one_beam(theta, phi)
        return map_wall(one.own, self.frequency, one.array.positions[0], self.radome)

    def power_balance(self) -> FloatArray:
        """Radiated over accepted power for each sum beam; 1 if nothing is lost."""
        w = np.column_stack([self.steering_weights(b.theta, b.phi) for b in self.beams])
        accepted = 0.5 * (1 - np.sum(np.abs(self.s @ w) ** 2, axis=0))
        return self.sources().combine(w).radiated_power(wavenumber(self.frequency)) / accepted

    def reaction(self, source: PointSources) -> ComplexArray:
        """Waves that outside sources send into the ports, by reciprocity.

        This takes the antenna as matched, and as receiving with the same field that it transmits.
        """
        e, h = self.own.fields(wavenumber(self.frequency), source.points)
        return self._received(e, h, source)

    def _received(self, e: ComplexArray, h: ComplexArray, source: PointSources) -> ComplexArray:
        """``e`` and ``h`` are the antenna's own field where ``source`` is."""
        out = np.einsum("iam,ian->mn", e, source.jdl)
        if source.has_magnetic:
            out -= np.einsum("iam,ian->mn", h, source.mdl)
        same = np.zeros(out.shape, dtype=bool)
        for b in self.beams:
            same[b.ports, b.ports] = True
        result: ComplexArray = np.where(same, -0.5 * out, 0.0)
        return result


def aperture_antenna(
    aperture: Aperture,
    frequency: float,
    pointing: Sequence[tuple[float, float]] = ((0.0, 0.0),),
    arm: float = 0.0,
) -> FixedAntenna:
    """An aperture on a gimbal, with a sum beam and two difference beams at each position."""
    return FixedAntenna.on_gimbal(
        aperture.sources(frequency),
        aperture.outline(0.5 * wavelength(frequency)),
        frequency,
        pointing,
        {"sum": SUM, "difference_x": DIFFERENCE_X, "difference_y": DIFFERENCE_Y},
        Diagnostics(
            "aperture with a given field",
            "given",
            approximations=(
                "the field across the aperture is given, with constant phase",
                "waves that come back pass through the antenna",
            ),
        ),
        SPACING * wavelength(frequency),
        arm,
    )


def cover_fixed(
    antenna: FixedAntenna,
    radome: Radome,
    *,
    tolerance: float = 1e-3,
    max_iterations: int = 20,
) -> FixedAntenna:
    """Put a radome around an antenna whose radiating currents are given.

    The antenna is divided into groups one wavelength across, and the wall answers each group with
    its own direction of travel. That is closer to the exact answer than one direction for the whole
    antenna, whose field near the wall is a mixture of directions. The answer includes how the wave
    changes along the wall, to first order (see :mod:`edgecem.walls`), which
    :func:`edgecem.radome.cover` leaves out. Waves that the wall sends on to itself are treated as
    there. A metal tip gets the currents of physical optics from the antenna's own field.
    """
    if antenna.wall is not None:
        raise ValueError(
            "this antenna already has a radome, and waves between two radomes are not modelled; put "
            "all layers in one wall, or start from the bare antenna"
        )
    k, lam = wavenumber(antenna.frequency), wavelength(antenna.frequency)
    pts = np.ascontiguousarray(radome.mesh.centroids)
    nrm = np.ascontiguousarray(radome.mesh.normals)
    notes: list[str] = []
    _check_geometry(antenna, radome, notes)
    if radome.metal.any():
        notes.append(METAL_NOTE)
        warnings.warn(notes[-1], AccuracyWarning, stacklevel=2)
    flat = _Wall(radome.stack, antenna.frequency, nrm, radome.mesh.areas)
    wall = SmoothWall(pts, flat, radome.metal)
    shape = (len(pts), 3, antenna.own.n_cases)
    e_own, h_own, j, m, back_e, back_h = (np.zeros(shape, dtype=complex) for _ in range(6))
    met = np.zeros((len(antenna.beams), 2))  # power that meets the wall, and that at grazing
    for beam, part, cases in _parts(antenna, GROUP * lam):
        before = wall.met
        e, h = part.fields(k, pts)
        rays = pts - part.points.mean(axis=0)
        distance = np.linalg.norm(rays, axis=1)
        rays = np.repeat((rays / distance[:, None])[:, :, None], e.shape[2], 2)
        (j1, m1), back = wall.respond_to(e, h, rays, distance)
        met[beam] += np.subtract(wall.met, before)
        for total, more in (
            (e_own, e),
            (h_own, h),
            (j, j1),
            (m, m1),
            (back_e, back[0]),
            (back_h, back[1]),
        ):
            total[:, :, cases] += more
    first = ((j, m), (back_e, back_h))
    each = [b.ports for b in antenna.beams]
    (j, m), history = _settle(wall, pts, first, None, None, tolerance, max_iterations, each)
    if history[-1] >= tolerance:
        notes.append(_unsettled(max_iterations, history[-1]))
        warnings.warn(notes[-1], AccuracyWarning, stacklevel=2)
    grazing = max((float(steep / all_) for all_, steep in met if all_ > 0), default=0.0)
    notes += _grazing_note(grazing)
    on_wall = PointSources(pts, j, m)
    s = antenna._received(e_own, h_own, on_wall)
    base = antenna.report
    report = replace(
        base,
        method=f"{base.method} + radome (wall to wall)",
        fidelity="asymptotic",
        approximations=(*base.approximations, *WALL_APPROXIMATIONS),
        warnings=(*base.warnings, *notes),
        details={
            **base.details,
            "radome_points": len(pts),
            "radome_passes": len(history),
            "radome_last_change": history[-1],
            "radome_grazing_fraction": grazing,
            "radome_s_change": float(np.abs(s).max()),
            "radome_s_asymmetry": float(np.abs(s - s.T).max()),
        },
    )
    return replace(
        antenna, radome=radome, wall=on_wall, scattering=s, report=report, history=history
    )


def _parts(antenna: FixedAntenna, size: float) -> list[tuple[int, PointSources, NDArray[np.int64]]]:
    """Groups of neighbouring sources, each with its gimbal position and the excitations driving it.

    Every position is divided on its own and along the axes of the antenna. The answer for one beam
    then does not depend on which others are solved with it.
    """
    own, out = antenna.own, []
    for i, b in enumerate(antenna.beams):
        j = own.jdl[:, :, b.ports]
        m = own.mdl[:, :, b.ports] if own.has_magnetic else np.zeros_like(j)
        on = np.flatnonzero(np.any(j != 0, axis=(1, 2)) | np.any(m != 0, axis=(1, 2)))
        label = groups_of(own.points[on] @ b.turn, size)
        for g in range(int(label.max()) + 1):
            at = on[label == g]
            driven = np.flatnonzero(
                np.any(j[at] != 0, axis=(0, 1)) | np.any(m[at] != 0, axis=(0, 1))
            )
            pick = [np.ascontiguousarray(v[at][:, :, driven]) for v in (j, m)]
            part = PointSources(np.ascontiguousarray(own.points[at]), *pick)
            out.append((i, part, driven + b.ports.start))
    return out


def boresight_error(
    bare: FixedAntenna, covered: FixedAntenna, theta: float, phi: float
) -> tuple[float, float]:
    """How far a radome moves the null of the difference beams, in radians.

    The first number is the shift within the plane ``phi``, positive toward larger theta, and the
    second is the shift across it, positive toward larger phi. A monopulse radar that tracks its
    null reads a target off by this angle.
    """
    shift = _null(covered, bare, theta, phi) - _null(bare, bare, theta, phi)
    return float(shift[0]), float(shift[1])


def _null(antenna: FixedAntenna, bare: FixedAntenna, theta: float, phi: float) -> FloatArray:
    """Offsets from the pointing direction where both difference beams vanish."""
    if "difference_x" not in antenna.combine:
        raise ValueError("this antenna has no difference beams")
    kinds = ("sum", "difference_x", "difference_y")
    w = np.column_stack([antenna.steering_weights(theta, phi, x) for x in kinds])
    centre = directions(theta, phi)
    along = directions(theta + np.pi / 2, phi)
    across = np.cross(centre, along)
    reach = 0.1 * wavelength(antenna.frequency) / antenna.size  # a tenth of a beamwidth or so
    a, b = (x.ravel() for x in np.meshgrid([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]))
    at = np.zeros(2)
    for _ in range(4):
        off = at + reach * np.column_stack([a, b])
        d = centre + np.tan(off[:, :1]) * along + np.tan(off[:, 1:]) * across
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        th, ph = np.arccos(np.clip(d[:, 2], -1, 1)), np.arctan2(d[:, 1], d[:, 0])
        wanted = bare.embedded_field(th, ph) @ w[:, 0]
        got = np.einsum("dp,dpk->dk", wanted.conj(), antenna.embedded_field(th, ph) @ w)
        ratio = np.imag(got[:, 1:] / got[:, :1])
        slope, *_ = np.linalg.lstsq(np.column_stack([off, np.ones(len(off))]), ratio, rcond=None)
        step = -np.linalg.solve(slope[:2].T, slope[2]) - at
        at = at + step
        if np.abs(step).max() < 1e-3 * reach:
            break
    return at


def _turn(theta: float, phi: float) -> FloatArray:
    """Rotation by ``theta`` in the plane ``phi``."""
    c, s, x, y = np.cos(theta), np.sin(theta), np.cos(phi), np.sin(phi)
    return np.array(
        [
            [c * x * x + y * y, (c - 1) * x * y, s * x],
            [(c - 1) * x * y, c * y * y + x * x, s * y],
            [-s * x, -s * y, c],
        ]
    )


def _apart(theta1: float, phi1: float, theta2: float, phi2: float) -> float:
    """Distance between the ends of two unit vectors."""
    return float(np.linalg.norm(directions(theta1, phi1) - directions(theta2, phi2)))
