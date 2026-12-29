"""Result containers: far fields, embedded element patterns, networks and diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from edgecem.constants import ETA0

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


class AccuracyWarning(UserWarning):
    """The solver ran, but a known condition may limit the accuracy of the result."""


@dataclass(frozen=True)
class Diagnostics:
    """How a result was obtained and what limits it.

    ``fidelity`` is ``"full-wave"`` or ``"asymptotic"``, so approximate results cannot be
    mistaken for full-wave ones.
    """

    method: str
    fidelity: str
    unknowns: int = 0
    residual: float | None = None
    approximations: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible form."""
        return {
            "method": self.method,
            "fidelity": self.fidelity,
            "unknowns": self.unknowns,
            "residual": self.residual,
            "approximations": list(self.approximations),
            "warnings": list(self.warnings),
            "details": dict(self.details),
        }


def directions(theta: ArrayLike, phi: ArrayLike) -> FloatArray:
    """Unit vectors for matching arrays of polar and azimuth angles, shape (..., 3)."""
    t, p = np.broadcast_arrays(np.asarray(theta, float), np.asarray(phi, float))
    return np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], axis=-1)


def spherical_basis(theta: ArrayLike, phi: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Unit vectors theta-hat and phi-hat, each with shape (..., 3)."""
    t, p = np.broadcast_arrays(np.asarray(theta, float), np.asarray(phi, float))
    th = np.stack([np.cos(t) * np.cos(p), np.cos(t) * np.sin(p), -np.sin(t)], axis=-1)
    ph = np.stack([-np.sin(p), np.cos(p), np.zeros_like(p)], axis=-1)
    return th, ph


def db10(x: ArrayLike) -> FloatArray:
    """Power ratio in decibels, floored at -300 dB."""
    out: FloatArray = 10 * np.log10(np.maximum(np.asarray(x, dtype=float), 1e-30))
    return out


def plain(value: Any) -> Any:
    """Copy of nested data that is valid JSON: numbers that are not finite become None."""
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


@dataclass(frozen=True)
class FarField:
    """Complex far field on a theta-phi grid.

    ``E(r) = F exp(-j k r) / r`` with ``F`` in volts and phase referred to the global
    origin. ``f_theta`` and ``f_phi`` have shape (n_theta, n_phi).
    """

    frequency: float
    theta: FloatArray
    phi: FloatArray
    f_theta: ComplexArray
    f_phi: ComplexArray
    incident_power: float | None = None
    accepted_power: float | None = None
    radiated_power: float | None = None
    diagnostics: Diagnostics | None = None

    @property
    def intensity(self) -> FloatArray:
        """Radiation intensity in watts per steradian."""
        out: FloatArray = (np.abs(self.f_theta) ** 2 + np.abs(self.f_phi) ** 2) / (2 * ETA0)
        return out

    def _relative(self, power: float | None, name: str) -> FloatArray:
        if power is None:
            raise ValueError(f"this far field has no {name} power attached")
        return 4 * np.pi * self.intensity / power

    @property
    def directivity(self) -> FloatArray:
        """Linear directivity, relative to the radiated power."""
        return self._relative(self.radiated_power, "radiated")

    @property
    def gain(self) -> FloatArray:
        """Linear gain, relative to the power accepted at the ports."""
        return self._relative(self.accepted_power, "accepted")

    @property
    def realized_gain(self) -> FloatArray:
        """Linear realized gain, relative to the power incident on the ports."""
        return self._relative(self.incident_power, "incident")

    def co_cross(self) -> tuple[ComplexArray, ComplexArray]:
        """Ludwig-3 co- and cross-polar components for an x-polarized reference."""
        c, s = np.cos(self.phi)[None, :], np.sin(self.phi)[None, :]
        return self.f_theta * c - self.f_phi * s, self.f_theta * s + self.f_phi * c

    def peak(self) -> tuple[float, float]:
        """Direction (theta, phi) of the strongest radiation, in radians, on the grid."""
        i, j = np.unravel_index(int(np.argmax(self.intensity)), self.intensity.shape)
        return float(self.theta[i]), float(self.phi[j])


@dataclass(frozen=True)
class EmbeddedPatterns:
    """Far field of each port driven by a one-watt^(1/2) wave with the others matched.

    ``f_theta`` and ``f_phi`` have shape (n_ports, n_theta, n_phi), with phase referred
    to the global origin. An incident wave ``a`` carries ``|a|^2 / 2`` watts.
    """

    frequency: float
    theta: FloatArray
    phi: FloatArray
    f_theta: ComplexArray
    f_phi: ComplexArray
    positions: FloatArray
    s: ComplexArray
    z0: float
    diagnostics: Diagnostics | None = None

    @property
    def n_ports(self) -> int:
        """Number of ports."""
        return len(self.f_theta)

    def combine(self, weights: ArrayLike) -> FarField:
        """Far field when the ports receive incident waves ``weights``."""
        a = np.asarray(weights, dtype=complex)
        if a.shape != (self.n_ports,):
            raise ValueError(f"need {self.n_ports} weights, got shape {a.shape}")
        b = self.s @ a
        incident = float(np.sum(np.abs(a) ** 2) / 2)
        return FarField(
            self.frequency,
            self.theta,
            self.phi,
            np.tensordot(a, self.f_theta, 1),
            np.tensordot(a, self.f_phi, 1),
            incident_power=incident,
            accepted_power=incident - float(np.sum(np.abs(b) ** 2) / 2),
            diagnostics=self.diagnostics,
        )

    def port(self, n: int) -> FarField:
        """Far field with only port ``n`` driven."""
        return self.combine(np.eye(self.n_ports)[n])

    def local_phase(self) -> tuple[ComplexArray, ComplexArray]:
        """Components with each port's phase referred to its own position.

        Array-factor codes add the position phase themselves, so this is what they need.
        """
        k = 2 * np.pi * self.frequency / 299_792_458.0
        t, p = np.meshgrid(self.theta, self.phi, indexing="ij")
        shift = np.exp(-1j * k * np.einsum("ijc,nc->nij", directions(t, p), self.positions))
        return self.f_theta * shift, self.f_phi * shift
