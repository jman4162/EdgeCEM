"""Reconfigurable intelligent surfaces: finite arrays of scatterers with tunable loads.

Each cell is a scatterer with one port, and the port holds the tunable load. One
factorization gives the port admittance matrix, the short-circuit response to the
illumination and the field of each port. After that, every load state costs only a small
solve the size of the number of cells, with all coupling between cells included.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from edgecem.array import FiniteArray
from edgecem.constants import ETA0, wavelength, wavenumber
from edgecem.mesh import Mesh
from edgecem.mom import MoMSystem, solve_mom
from edgecem.primitives import plate
from edgecem.results import ComplexArray, FarField, FloatArray, directions, spherical_basis
from edgecem.sources import IncidentField, PlaneWave

_SHORT = 1e-6  # ohms; stands in for a perfect short so admittances stay finite


@dataclass(frozen=True)
class FiniteRIS:
    """A lattice of loaded cells, usually over a ground plane.

    The surface lies at ``z = 0`` and faces +z. Build one with :meth:`rectangular`.
    """

    array: FiniteArray

    @classmethod
    def rectangular(
        cls,
        cell: Mesh,
        nx: int,
        ny: int,
        dx: float,
        dy: float,
        *,
        ground_spacing: float | None = None,
        ground_margin: float = 0.0,
        ground_edge: float | None = None,
    ) -> FiniteRIS:
        """Lattice of ``cell`` (for example ``loaded_patch``) above an air-spaced ground.

        ``ground_spacing`` is the air gap in metres; ``None`` leaves the ground out, which
        gives a transmissive surface. ``ground_edge`` is the ground's mesh size and
        defaults to the longest edge in the cell.
        """
        extras = []
        if ground_spacing is not None:
            if ground_spacing <= 0:
                raise ValueError("ground_spacing must be positive")
            size = (nx * dx + 2 * ground_margin, ny * dy + 2 * ground_margin)
            edge = cell.max_edge / np.sqrt(2) if ground_edge is None else ground_edge
            extras = [plate(*size, edge, "ground").translate((0, 0, -ground_spacing))]
        return cls(FiniteArray.rectangular(cell, nx, ny, dx, dy, extras))

    @property
    def n_cells(self) -> int:
        """Number of tunable cells."""
        return self.array.n_elements

    @property
    def area(self) -> float:
        """Area covered by the cells in square metres."""
        if self.array.cell_area is None:
            raise ValueError("this surface has no lattice, so its area is undefined")
        return self.array.cell_area * self.n_cells

    def solve(self, frequency: float, **options: Any) -> RISResult:
        """Factor the surface at one frequency; ``options`` go to ``solve_mom``."""
        return RISResult(self, solve_mom(self.array.mesh, frequency, **options))


@dataclass(frozen=True)
class RISResult:
    """A solved surface, ready for any illumination and any load state."""

    ris: FiniteRIS
    system: MoMSystem

    def illuminate(self, source: IncidentField) -> IlluminatedRIS:
        """Attach an incident field: a plane wave, or ``PointSources`` for a nearby feed."""
        currents = self.system.illuminate(source)
        if currents.shape[1] != 1:
            raise ValueError("illuminate the surface with one excitation at a time")
        return IlluminatedRIS(self.ris, self.system, source, currents)


@dataclass(frozen=True)
class IlluminatedRIS:
    """A surface under a fixed illumination, whose loads can be changed cheaply."""

    ris: FiniteRIS
    system: MoMSystem
    source: IncidentField
    shorted: ComplexArray

    def currents(self, loads: ArrayLike) -> ComplexArray:
        """Surface current coefficients for load impedances in ohms."""
        return self.system.loaded(self.shorted, loads)[:, 0]

    def far_field(self, loads: ArrayLike, theta: ArrayLike, phi: ArrayLike) -> FarField:
        """Scattered far field, without the incident wave itself."""
        return self.system.far_field(self.currents(loads), theta, phi)

    def absorbed_power(self, loads: ArrayLike) -> FloatArray:
        """Power dissipated in each load in watts."""
        z = np.broadcast_to(np.asarray(loads, complex), (self.ris.n_cells,))
        i = self.system.incidence.T @ self.currents(z)
        out: FloatArray = 0.5 * np.where(np.isinf(z), 0.0, np.abs(i) ** 2 * np.real(z))
        return out

    def aperture_field(self, theta: float) -> float:
        """Far field in volts of a uniform, lossless aperture this size beaming to ``theta``.

        This is ``|E0| A sqrt(cos(theta_i) cos(theta)) / wavelength``, for plane waves only.
        It is a reference and not a bound: a small surface also scatters from its edges and
        can exceed it by a few percent.
        """
        if not isinstance(self.source, PlaneWave):
            raise TypeError("the aperture reference is defined for plane-wave illumination")
        cos_i = abs(float(self.source.direction[2]))
        amplitude = float(np.linalg.norm(self.source.e0))
        lam = wavelength(self.system.frequency)
        return amplitude * self.ris.area * float(np.sqrt(cos_i * max(np.cos(theta), 0.0))) / lam

    def efficiency(self, loads: ArrayLike, theta: float, phi: float) -> float:
        """Power sent toward (theta, phi) relative to :meth:`aperture_field` squared."""
        ff = self.far_field(loads, [theta], [phi])
        power = float(np.abs(ff.f_theta[0, 0]) ** 2 + np.abs(ff.f_phi[0, 0]) ** 2)
        return power / self.aperture_field(theta) ** 2

    def phase_curve(self, loads: ArrayLike) -> ComplexArray:
        """Effective reflection coefficient of the surface for each uniform load value.

        This is the specular far field divided by that of an ideal reflector of the same
        area lying at ``z = 0``, so a perfect conductor there gives -1. Edges and the
        ground margin of a small surface pull the magnitude away from one.
        """
        if not isinstance(self.source, PlaneWave):
            raise TypeError("the phase curve is defined for plane-wave illumination")
        d, e0 = self.source.direction, self.source.e0
        r = d * np.array([1, 1, -1])
        theta, phi = float(np.arccos(r[2])), float(np.arctan2(r[1], r[0]))
        mirrored = e0 * np.array([1, 1, -1])  # a +1 reflector keeps the tangential field
        k = self.system.k
        ideal = 1j * k / (2 * np.pi) * self.ris.area * abs(d[2]) * mirrored
        out = []
        for z in np.atleast_1d(np.asarray(loads, dtype=complex)):
            ff = self.far_field(np.full(self.ris.n_cells, z), [theta], [phi])
            out.append(np.vdot(ideal, _cartesian(ff)) / np.vdot(ideal, ideal))
        return np.array(out)

    def ideal_phases(self, theta: float, phi: float) -> FloatArray:
        """Reflection phase per cell that steers the wave to (theta, phi), ignoring coupling."""
        if not isinstance(self.source, PlaneWave):
            raise TypeError("ideal phases are defined for plane-wave illumination")
        k = wavenumber(self.system.frequency)
        delta = self.source.direction - directions(theta, phi)
        out: FloatArray = np.mod(k * self.ris.array.positions @ delta, 2 * np.pi)
        return out

    def nearest_states(
        self, phases: ArrayLike, loads: Sequence[complex], reflection: ArrayLike
    ) -> NDArray[np.int64]:
        """Indices of the load states that best realise ``phases`` in an uncoupled model.

        ``reflection`` is the phase curve evaluated at ``loads``. A common phase offset does
        not change the beam, so the one giving the strongest sum is used.
        """
        want = np.exp(1j * np.asarray(phases, dtype=float))
        gamma = np.asarray(reflection, dtype=complex)
        if len(gamma) != len(loads):
            raise ValueError("need one reflection coefficient per load state")
        best, best_sum = np.zeros(len(want), dtype=np.int64), -1.0
        for offset in np.exp(2j * np.pi * np.arange(64) / 64):
            pick = np.argmax(np.real(np.conj(want * offset)[:, None] * gamma[None, :]), axis=1)
            total = abs(np.sum(np.conj(want) * gamma[pick]))
            if total > best_sum * (1 + 1e-9):  # ties go to the first offset on every machine
                best, best_sum = pick, total
        return best

    def optimize_states(
        self,
        loads: Sequence[complex],
        theta: float,
        phi: float,
        start: ArrayLike,
        max_sweeps: int = 50,
    ) -> StateSearch:
        """Improve a discrete state vector for power toward (theta, phi), coupling included.

        Coordinate ascent: cells are visited in turn and each takes the state that sends the
        most power to the target, until a full sweep changes nothing. The result is a local
        optimum, never worse than ``start``.
        """
        z = np.asarray(loads, dtype=complex)
        with np.errstate(divide="ignore"):
            y_state = np.where(np.isinf(z), 0.0, 1.0 / np.where(np.abs(z) < _SHORT, _SHORT, z))
        state = np.array(start, dtype=np.int64)
        if state.shape != (self.ris.n_cells,) or state.min() < 0 or state.max() >= len(z):
            raise ValueError("start must hold one valid state index per cell")
        src = self.system.sources(np.hstack([self.shorted, self.system.port_currents]))
        f = np.stack(src.far_field(self.system.k, [theta], [phi]))[:, 0]
        base, g = f[:, 0], f[:, 1:]
        short = (self.system.incidence.T @ self.shorted)[:, 0]
        history: list[float] = []
        sweeps = 0
        for sweeps in range(1, max_sweeps + 1):  # noqa: B007 - reported below
            inverse = np.linalg.inv(np.diag(y_state[state]) + self.system.y)
            v = -inverse @ short
            total = base + g @ v
            if not history:
                history.append(float(np.sum(np.abs(total) ** 2)))
            changed = 0
            for n in range(len(state)):
                # Sherman-Morrison: effect of changing one load on the far field
                step = y_state - y_state[state[n]]
                scale = step / (1 + step * inverse[n, n])
                toward = g @ inverse[:, n]
                trial = total[:, None] - toward[:, None] * (scale * v[n])
                power = np.sum(np.abs(trial) ** 2, axis=0)
                pick = int(np.argmax(power))
                if power[pick] > power[state[n]] * (1 + 1e-9):
                    v = v - inverse[:, n] * (scale[pick] * v[n])
                    inverse = inverse - scale[pick] * np.outer(inverse[:, n], inverse[n])
                    total = trial[:, pick]
                    state[n] = pick
                    changed += 1
            history.append(float(np.sum(np.abs(total) ** 2)))
            if changed == 0:
                break
        return StateSearch(state, z[state], np.array(history), sweeps)


@dataclass(frozen=True)
class StateSearch:
    """Outcome of :meth:`IlluminatedRIS.optimize_states`.

    ``history`` is the squared far field toward the target, in volts squared, before the
    first sweep and after each one.
    """

    states: NDArray[np.int64]
    loads: ComplexArray
    history: FloatArray
    sweeps: int

    @property
    def improvement_db(self) -> float:
        """Gain over the starting states in decibels."""
        return float(10 * np.log10(self.history[-1] / self.history[0]))


def sheet_impedance_for_phase(
    phase: ArrayLike, ground_spacing: float, frequency: float
) -> ComplexArray:
    """Lossless sheet impedance giving a reflection phase over an air-spaced ground.

    For normal incidence on an infinite surface, with phase referred to the sheet. Use it
    with ``solve_mom(..., sheet_impedance=...)`` to model a metasurface by its averaged
    impedance instead of its cells. The ground must be given zero impedance.
    """
    k = wavenumber(frequency)
    ground = ETA0 * np.tan(k * ground_spacing)  # reactance of the shorted air gap
    if abs(ground) < 1e-9 * ETA0:
        raise ValueError("ground_spacing is a multiple of half a wavelength; it shorts the sheet")
    half = np.asarray(phase, dtype=float) / 2
    # Gamma = (jX - eta) / (jX + eta), so X = eta cot(phase / 2) in parallel with the gap
    susceptance = np.tan(half) / ETA0 - 1 / ground
    with np.errstate(divide="ignore"):
        out: ComplexArray = 1j / susceptance
    return out


def _cartesian(ff: FarField) -> ComplexArray:
    th, ph = spherical_basis(ff.theta[0], ff.phi[0])
    out: ComplexArray = ff.f_theta[0, 0] * th + ff.f_phi[0, 0] * ph
    return out
