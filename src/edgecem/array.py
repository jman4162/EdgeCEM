"""Finite arrays: coupling, embedded patterns and scanning from broadside to endfire."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from edgecem.constants import ETA0, wavelength, wavenumber
from edgecem.mesh import Mesh, merge
from edgecem.mom import MoMSystem, solve_mom
from edgecem.primitives import ground_plane
from edgecem.results import (
    ComplexArray,
    Diagnostics,
    EmbeddedPatterns,
    FarField,
    FloatArray,
    db10,
    directions,
)
from edgecem.sources import PointSources


@dataclass(frozen=True)
class FiniteArray:
    """Copies of a one-port element, plus any ground plane or other passive structure.

    Build one with :meth:`rectangular` or :meth:`from_positions`. Ports are numbered in the
    order of ``positions``. ``cell_area`` is the aperture area per element.
    """

    mesh: Mesh
    positions: FloatArray
    cell_area: float | None = None
    lattice: tuple[float, float] | None = None

    @classmethod
    def from_positions(
        cls,
        element: Mesh,
        positions: ArrayLike,
        extras: Sequence[Mesh] = (),
        cell_area: float | None = None,
    ) -> FiniteArray:
        """Place ``element`` at each position; touching neighbours connect electrically."""
        if len(element.ports) != 1:
            raise ValueError(f"an array element needs exactly one port, got {len(element.ports)}")
        p = np.asarray(positions, dtype=float).reshape(-1, 3)
        return cls(merge(*[element.translate(q) for q in p], *extras), p, cell_area)

    @classmethod
    def rectangular(
        cls,
        element: Mesh,
        nx: int,
        ny: int,
        dx: float,
        dy: float,
        extras: Sequence[Mesh] = (),
    ) -> FiniteArray:
        """Centred ``nx`` by ``ny`` lattice in the xy plane.

        Element ``ix * ny + iy`` sits at column ``ix`` and row ``iy``, the numbering
        EdgeFEM uses in its array package.
        """
        x = (np.arange(nx) - (nx - 1) / 2) * dx
        y = (np.arange(ny) - (ny - 1) / 2) * dy
        p = np.array([(a, b, 0.0) for a in x for b in y])
        base = cls.from_positions(element, p, extras, cell_area=dx * dy)
        return cls(base.mesh, p, dx * dy, (dx, dy))

    @property
    def n_elements(self) -> int:
        """Number of elements."""
        return len(self.positions)

    def on_ground(self, margin: float, max_edge: float) -> FiniteArray:
        """The same array standing on, and connected to, a finite ground plane."""
        ground = ground_plane(self.mesh, margin, max_edge)
        return replace(self, mesh=merge(self.mesh, ground))

    def solve(self, frequency: float, z0: float = 50.0, **options: Any) -> ArrayResult:
        """Solve at one frequency. ``options`` go to :func:`edgecem.mom.solve_mom`."""
        return ArrayResult(self, solve_mom(self.mesh, frequency, **options), z0)

    def sweep(
        self, frequencies: Iterable[float], z0: float = 50.0, **options: Any
    ) -> Iterator[ArrayResult]:
        """Solve frequency by frequency, yielding results so each can be freed."""
        for f in frequencies:
            yield self.solve(float(f), z0, **options)

    def grating_lobes(self, frequency: float, theta: float, phi: float) -> int:
        """Grating lobes in visible space when scanned to (theta, phi), lattice arrays only."""
        if self.lattice is None:
            raise ValueError("grating lobes are only defined for a lattice array")
        lam = wavelength(frequency)
        u, v = np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi)
        n = [int(np.ceil(2 * d / lam)) + 1 for d in self.lattice]
        p, q = np.meshgrid(np.arange(-n[0], n[0] + 1), np.arange(-n[1], n[1] + 1))
        r = np.hypot(u + p * lam / self.lattice[0], v + q * lam / self.lattice[1])
        return int(np.sum(r <= 1 + 1e-9)) - 1


@dataclass(frozen=True)
class ScanReport:
    """Array behaviour against scan angle, at one frequency in one scan plane.

    Angles are in degrees and gains in dBi. ``accepted_fraction`` is the share of incident
    power not reflected back into the ports. ``aperture_limit`` is ``4 pi A cos(theta) /
    wavelength^2``; end elements and endfire radiation let a small array exceed it.
    ``beam_theta`` is the gain peak within 45 degrees of the command, or NaN when there is
    none, which is common when a small array is steered near endfire.
    """

    frequency: float
    phi: float
    theta: FloatArray
    active_reflection: ComplexArray
    accepted_fraction: FloatArray
    realized_gain: FloatArray
    peak_realized_gain: FloatArray
    beam_theta: FloatArray
    aperture_limit: FloatArray | None
    grating_lobes: NDArray[np.int64] | None
    blind: NDArray[np.bool_]

    @property
    def active_vswr(self) -> FloatArray:
        """Active VSWR, shape (n_angles, n_elements); ``inf`` where an element reflects all."""
        g = np.abs(self.active_reflection)
        with np.errstate(divide="ignore"):
            return np.where(g < 1, (1 + g) / np.where(g < 1, 1 - g, 1), np.inf)

    @property
    def pointing_error(self) -> FloatArray:
        """Achieved minus commanded beam angle in degrees."""
        return self.beam_theta - self.theta

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible summary with one row per scan angle."""
        rows = []
        for i, th in enumerate(self.theta):
            v = self.active_vswr[i]
            row: dict[str, Any] = {
                "theta_deg": float(th),
                "realized_gain_dbi": float(self.realized_gain[i]),
                "peak_realized_gain_dbi": float(self.peak_realized_gain[i]),
                "beam_theta_deg": _finite(float(self.beam_theta[i])),
                "accepted_fraction": float(self.accepted_fraction[i]),
                "median_active_vswr": _finite(float(np.median(v))),
                "worst_active_vswr": _finite(float(v.max())),
                "blind": bool(self.blind[i]),
            }
            if self.grating_lobes is not None:
                row["grating_lobes"] = int(self.grating_lobes[i])
            rows.append(row)
        return {"frequency_hz": self.frequency, "phi_deg": self.phi, "scan": rows}


def _finite(x: float) -> float | None:
    return x if np.isfinite(x) else None


class ArrayBehaviour(ABC):
    """Steering, scanning and patterns for any solved structure fed at array ports.

    Subclasses supply the scattering matrix and, per port, the sources that radiate when
    that port receives a unit incident wave and the others are matched to ``z0``. An
    incident wave ``a`` carries ``|a|^2 / 2`` watts.
    """

    array: FiniteArray
    z0: float

    @property
    @abstractmethod
    def frequency(self) -> float:
        """Frequency in hertz."""

    @property
    @abstractmethod
    def s(self) -> ComplexArray:
        """Scattering matrix referred to ``z0``."""

    @property
    @abstractmethod
    def diagnostics(self) -> Diagnostics:
        """What was solved, how, and what to be careful about."""

    @abstractmethod
    def sources(self) -> PointSources:
        """Everything that radiates, with one excitation per port."""

    @abstractmethod
    def reaction(self, source: PointSources) -> ComplexArray:
        """Change in S caused by external sources that depend linearly on the ports.

        ``source`` has one excitation per port: what surrounds the antenna when that port
        receives a unit wave.
        """

    def steering_weights(self, theta: float, phi: float) -> ComplexArray:
        """Uniform weights of unit total power that align the elements toward (theta, phi)."""
        return steering_weights(self.array.positions, self.frequency, theta, phi)

    def active_reflection(self, weights: ArrayLike) -> ComplexArray:
        """Reflection coefficient at each driven port, and zero at a port that is not driven."""
        a = np.asarray(weights, dtype=complex)
        out: ComplexArray = np.zeros(a.shape, dtype=complex)
        driven = a != 0
        out[driven] = (self.s @ a)[driven] / a[driven]
        return out

    def embedded_field(self, theta: ArrayLike, phi: ArrayLike) -> ComplexArray:
        """Far field per port in volts for matching directions, (n_directions, 2, n_ports)."""
        f = self.sources().far_field(wavenumber(self.frequency), theta, phi)
        return np.stack(f, axis=1)

    def patterns(self, theta: ArrayLike, phi: ArrayLike) -> EmbeddedPatterns:
        """Embedded element patterns on a theta-phi grid."""
        t, p = np.atleast_1d(np.asarray(theta, float)), np.atleast_1d(np.asarray(phi, float))
        tt, pp = np.meshgrid(t, p, indexing="ij")
        f = self.embedded_field(tt.ravel(), pp.ravel())
        shape = (self.array.n_elements, *tt.shape)
        return EmbeddedPatterns(
            self.frequency,
            t,
            p,
            f[:, 0].T.reshape(shape),
            f[:, 1].T.reshape(shape),
            self.array.mesh.port_positions if self.array.mesh.ports else self.array.positions,
            self.s,
            self.z0,
            self.diagnostics,
        )

    def far_field(self, weights: ArrayLike, theta: ArrayLike, phi: ArrayLike) -> FarField:
        """Far field of the driven array, with incident, accepted and radiated power."""
        a = np.asarray(weights, dtype=complex)
        ff = self.patterns(theta, phi).combine(a)
        power = self.sources().combine(a).radiated_power(wavenumber(self.frequency))
        return replace(ff, radiated_power=float(power[0]))

    def power_balance(self) -> FloatArray:
        """Radiated over accepted power for each embedded excitation; 1 if lossless."""
        accepted = 0.5 * (1 - np.sum(np.abs(self.s) ** 2, axis=0))
        return self.sources().radiated_power(wavenumber(self.frequency)) / accepted

    def scan(self, theta_deg: ArrayLike, phi_deg: float = 0.0) -> ScanReport:
        """Steer through ``theta_deg`` in the plane ``phi_deg`` and report what happens."""
        return scan_report(
            self.array,
            self.frequency,
            self.s,
            self.embedded_field,
            theta_deg,
            phi_deg,
            weights=self.steering_weights,
        )


@dataclass(frozen=True)
class ArrayResult(ArrayBehaviour):
    """A solved array in free space."""

    array: FiniteArray
    system: MoMSystem
    z0: float

    @property
    def frequency(self) -> float:
        """Frequency in hertz."""
        return self.system.frequency

    @property
    def s(self) -> ComplexArray:
        """Scattering matrix referred to ``z0``."""
        return self.system.s_matrix(self.z0)

    @property
    def diagnostics(self) -> Diagnostics:
        """Solver diagnostics."""
        return self.system.diagnostics

    def sources(self) -> PointSources:
        """Surface currents, with one excitation per port."""
        return self.system.sources(self.system.embedded_currents(self.z0))

    def induced(self, source: PointSources) -> ComplexArray:
        """Currents that nearby sources add to the array with its ports matched to ``z0``."""
        e, _ = source.fields(self.system.k, self.system.quadrature_points())
        return self.system.loaded(self.system.solve(self.system.test_field(e)), self.z0)

    def reaction(self, source: PointSources) -> ComplexArray:
        """Change in S caused by external sources that depend linearly on the ports."""
        out: ComplexArray = -np.sqrt(self.z0) * (self.system.incidence.T @ self.induced(source))
        return out

    def with_reference(self, z0: float) -> ArrayResult:
        """The same solution seen from feeds of a different impedance."""
        return ArrayResult(self.array, self.system, z0)


def steering_weights(
    positions: FloatArray, frequency: float, theta: float, phi: float
) -> ComplexArray:
    """Uniform unit-power weights that cophase elements at ``positions``."""
    r = directions(theta, phi)
    out: ComplexArray = np.exp(-1j * wavenumber(frequency) * (positions @ r)) / np.sqrt(
        len(positions)
    )
    return out


def scan_report(
    array: FiniteArray,
    frequency: float,
    s: ComplexArray,
    field: Callable[[FloatArray, FloatArray], ComplexArray],
    theta_deg: ArrayLike,
    phi_deg: float = 0.0,
    blind_threshold: float = 0.5,
    weights: Callable[[float, float], ComplexArray] | None = None,
) -> ScanReport:
    """Build a :class:`ScanReport` from a scattering matrix and embedded fields.

    ``field(theta, phi)`` returns embedded far fields (n_directions, 2, n_ports) in volts.
    An angle is called blind when less than ``blind_threshold`` of the power is accepted.
    ``weights(theta, phi)`` replaces uniform steering.
    """
    angles = np.atleast_1d(np.asarray(theta_deg, dtype=float))
    phi = np.radians(phi_deg)
    cut = np.radians(np.arange(-180.0, 180.0, 0.25))
    f_cut = field(np.abs(cut), np.where(cut >= 0, phi, phi + np.pi))
    f_cmd = field(np.abs(np.radians(angles)), np.where(angles >= 0, phi, phi + np.pi))
    reflection, accepted, gain, peak, beam = [], [], [], [], []
    for i, th in enumerate(np.radians(angles)):
        if weights is None:
            a = steering_weights(array.positions, frequency, float(th), phi)
        else:
            a = weights(float(th), phi)
        b = s @ a
        reflection.append(b[a != 0] / a[a != 0])
        accepted.append(1 - float(np.sum(np.abs(b) ** 2)))
        g_cut = 4 * np.pi * np.sum(np.abs(f_cut @ a) ** 2, axis=1) / ETA0
        gain.append(4 * np.pi * float(np.sum(np.abs(f_cmd[i] @ a) ** 2)) / ETA0)
        angle, height = beam_peak(cut, g_cut, float(th))
        peak.append(height)
        beam.append(np.degrees(angle))
    limit = None
    if array.cell_area is not None:
        area = array.cell_area * array.n_elements
        cos = np.maximum(np.cos(np.radians(angles)), 0)
        limit = db10(4 * np.pi * area * cos / wavelength(frequency) ** 2)
    lobes = None
    if array.lattice is not None:
        lobes = np.array(
            [array.grating_lobes(frequency, float(t), phi) for t in np.radians(angles)]
        )
    accept = np.array(accepted)
    return ScanReport(
        frequency,
        float(phi_deg),
        angles,
        np.array(reflection),
        accept,
        db10(gain),
        db10(peak),
        np.array(beam),
        limit,
        lobes,
        accept < blind_threshold,
    )


def beam_peak(
    angles: FloatArray, gain: FloatArray, near: float, window: float = np.pi / 4
) -> tuple[float, float]:
    """Angle and height of the strongest lobe within ``window`` of ``near``, in radians.

    A parabola through the top three samples in decibels locates the peak between samples.
    The angle is NaN when the maximum sits on the window's edge, so it is not a peak.
    """
    inside = np.flatnonzero(np.abs(angles - near) <= window)
    top = int(inside[np.argmax(gain[inside])])
    if not inside[0] < top < inside[-1]:
        return float("nan"), float(gain[top])
    lo, mid, hi = db10(gain[top - 1 : top + 2])
    bend = lo - 2 * mid + hi
    shift = 0.5 * (lo - hi) / bend if bend < 0 else 0.0
    step = float(angles[top + 1] - angles[top])
    return float(angles[top] + shift * step), float(10 ** ((mid - 0.25 * (lo - hi) * shift) / 10))
