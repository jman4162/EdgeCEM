"""Finite arrays: coupling, embedded patterns and scanning from broadside to endfire."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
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
    EmbeddedPatterns,
    FarField,
    FloatArray,
    db10,
    directions,
)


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


@dataclass(frozen=True)
class ArrayResult:
    """A solved array. Excitations are incident waves at the ports, referred to ``z0``."""

    array: FiniteArray
    system: MoMSystem
    z0: float

    @property
    def frequency(self) -> float:
        """Frequency in hertz."""
        return self.system.frequency

    @property
    def s(self) -> ComplexArray:
        """Scattering matrix."""
        return self.system.s_matrix(self.z0)

    def with_reference(self, z0: float) -> ArrayResult:
        """The same solution seen from feeds of a different impedance."""
        return ArrayResult(self.array, self.system, z0)

    def steering_weights(self, theta: float, phi: float) -> ComplexArray:
        """Uniform weights of unit total power that align the elements toward (theta, phi)."""
        return steering_weights(self.array.positions, self.frequency, theta, phi)

    def active_reflection(self, weights: ArrayLike) -> ComplexArray:
        """Reflection coefficient at each port while all ports are driven."""
        a = np.asarray(weights, dtype=complex)
        out: ComplexArray = (self.s @ a) / a
        return out

    def patterns(self, theta: ArrayLike, phi: ArrayLike) -> EmbeddedPatterns:
        """Embedded element patterns on a theta-phi grid."""
        return self.system.embedded_patterns(theta, phi, self.z0)

    def far_field(self, weights: ArrayLike, theta: ArrayLike, phi: ArrayLike) -> FarField:
        """Far field of the driven array, with incident, accepted and radiated power."""
        a = np.asarray(weights, dtype=complex)
        incident = float(np.sum(np.abs(a) ** 2) / 2)
        reflected = float(np.sum(np.abs(self.s @ a) ** 2) / 2)
        return self.system.far_field(
            self.system.embedded_currents(self.z0) @ a, theta, phi, incident, incident - reflected
        )

    def scan(self, theta_deg: ArrayLike, phi_deg: float = 0.0) -> ScanReport:
        """Steer through ``theta_deg`` in the plane ``phi_deg`` and report what happens."""
        sources = self.system.sources(self.system.embedded_currents(self.z0))

        def field(t: FloatArray, p: FloatArray) -> ComplexArray:
            return np.stack(sources.far_field(self.system.k, t, p), axis=1)

        return scan_report(self.array, self.frequency, self.s, field, theta_deg, phi_deg)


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
    field: Any,
    theta_deg: ArrayLike,
    phi_deg: float = 0.0,
    blind_threshold: float = 0.5,
) -> ScanReport:
    """Build a :class:`ScanReport` from a scattering matrix and embedded fields.

    ``field(theta, phi)`` returns embedded far fields (n_directions, 2, n_ports) in volts.
    An angle is called blind when less than ``blind_threshold`` of the power is accepted.
    """
    angles = np.atleast_1d(np.asarray(theta_deg, dtype=float))
    phi = np.radians(phi_deg)
    cut = np.radians(np.arange(-180.0, 180.0, 0.25))
    f_cut = field(np.abs(cut), np.where(cut >= 0, phi, phi + np.pi))
    f_cmd = field(np.abs(np.radians(angles)), np.where(angles >= 0, phi, phi + np.pi))
    reflection, accepted, gain, peak, beam = [], [], [], [], []
    for i, th in enumerate(np.radians(angles)):
        a = steering_weights(array.positions, frequency, float(th), phi)
        b = s @ a
        reflection.append(b / a)
        accepted.append(1 - float(np.sum(np.abs(b) ** 2)))
        g_cut = 4 * np.pi * np.sum(np.abs(f_cut @ a) ** 2, axis=1) / ETA0
        gain.append(4 * np.pi * float(np.sum(np.abs(f_cmd[i] @ a) ** 2)) / ETA0)
        near = np.flatnonzero(np.abs(cut - th) <= np.radians(45))
        top = int(near[np.argmax(g_cut[near])])
        is_peak = near[0] < top < near[-1]
        peak.append(g_cut[top])
        beam.append(np.degrees(cut[top]) if is_peak else np.nan)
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
