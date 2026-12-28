"""Plane-wave transmission and reflection of multilayer dielectric walls."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

from edgecem.constants import wavelength, wavenumber
from edgecem.results import ComplexArray, FloatArray


@dataclass(frozen=True)
class Layer:
    """One homogeneous dielectric layer, with ``eps = eps_r (1 - j loss_tangent)``."""

    thickness: float
    eps_r: float
    loss_tangent: float = 0.0
    name: str = ""

    def __post_init__(self) -> None:
        """Reject values that are unphysical or outside the model."""
        if not (
            math.isfinite(self.thickness)
            and self.thickness > 0
            and math.isfinite(self.eps_r)
            and self.eps_r >= 1
            and math.isfinite(self.loss_tangent)
            and self.loss_tangent >= 0
        ):
            raise ValueError(
                "a layer needs finite thickness > 0, eps_r >= 1 and loss_tangent >= 0, got "
                f"{self.thickness}, {self.eps_r}, {self.loss_tangent}"
            )

    @property
    def permittivity(self) -> complex:
        """Complex relative permittivity."""
        return complex(self.eps_r, -self.eps_r * self.loss_tangent)

    def at(self, frequency: float) -> Layer:  # noqa: ARG002 - the constants hold everywhere
        """The layer itself, since its constants do not depend on frequency."""
        return self


class AnyLayer(Protocol):
    """A :class:`Layer`, or one whose constants follow from the frequency."""

    @property
    def thickness(self) -> float:
        """Thickness in metres."""

    def at(self, frequency: float) -> Layer:
        """The layer with its constants at one frequency."""


@dataclass(frozen=True)
class WallResponse:
    """Transmission and reflection for both polarizations.

    All four refer to the tangential electric field, so a conducting wall has reflection -1
    for TE and TM alike. ``t`` relates the field leaving the far face to the field arriving
    at the near face; ``r`` refers to the near face.
    """

    t_te: ComplexArray
    r_te: ComplexArray
    t_tm: ComplexArray
    r_tm: ComplexArray


@dataclass(frozen=True)
class LayerStack:
    """Dielectric layers in air, listed from the side the wave arrives on."""

    layers: tuple[AnyLayer, ...]

    def __init__(self, layers: Sequence[AnyLayer]) -> None:
        """Store the layers in order."""
        if not layers:
            raise ValueError("a wall needs at least one layer")
        object.__setattr__(self, "layers", tuple(layers))

    @classmethod
    def half_wave(
        cls, frequency: float, eps_r: float, loss_tangent: float = 0.0, theta: float = 0.0
    ) -> LayerStack:
        """Monolithic wall half a wavelength thick at incidence angle ``theta``."""
        d = wavelength(frequency) / (2 * np.sqrt(eps_r - np.sin(theta) ** 2))
        return cls([Layer(float(d), eps_r, loss_tangent, "wall")])

    @classmethod
    def a_sandwich(cls, skin: Layer, core: Layer) -> LayerStack:
        """Two equal skins around a lighter core."""
        return cls([skin, core, skin])

    @property
    def thickness(self) -> float:
        """Total thickness in metres."""
        return sum(layer.thickness for layer in self.layers)

    @property
    def reversed(self) -> LayerStack:
        """The same wall seen from its other side."""
        return LayerStack(self.layers[::-1])

    def at(self, frequency: float) -> tuple[Layer, ...]:
        """The layers with their constants at one frequency."""
        return tuple(layer.at(frequency) for layer in self.layers)

    def response(self, frequency: float, cos_theta: ArrayLike) -> WallResponse:
        """Exact response at incidence angles given by their cosines.

        Scattering matrices are cascaded layer by layer, which stays accurate for thick
        lossy layers where a plain product of transfer matrices overflows.
        """
        if not (math.isfinite(frequency) and frequency > 0):
            raise ValueError(f"frequency must be positive and finite, got {frequency!r}")
        c0 = np.asarray(cos_theta, dtype=float)
        if not np.all(np.isfinite(c0)) or np.any(c0 <= 0) or np.any(c0 > 1 + 1e-12):
            raise ValueError("cos_theta must lie in (0, 1]")
        k = wavenumber(frequency)
        sin2 = 1 - np.minimum(c0, 1.0) ** 2
        layers = self.at(frequency)
        out = []
        for tm in (False, True):
            t, r_front, r_back = np.ones_like(c0, complex), 0 * c0 + 0j, 0 * c0 + 0j
            y_air = np.asarray(1 / c0 if tm else c0, dtype=complex)
            y_prev = y_air
            for layer in (*layers, None):
                if layer is None:
                    y, phase = y_air, np.ones_like(c0, complex)
                else:
                    eps = layer.permittivity
                    root = np.sqrt(eps - sin2 + 0j)
                    root = np.where(root.imag > 0, -root, root)  # decay along +z
                    y = eps / root if tm else root + 0j
                    phase = np.exp(-1j * k * layer.thickness * root)
                step_r = (y_prev - y) / (y_prev + y)
                forward, backward = 1 + step_r, 1 - step_r
                loop = 1 / (1 - r_back * step_r)
                r_front = r_front + t * step_r * loop * _back(t, y_air, y_prev)
                new_back = -step_r + forward * r_back * loop * backward
                t = t * loop * forward
                t, r_back = t * phase, new_back * phase**2
                y_prev = y
            out += [t, r_front]
        return WallResponse(*out)

    def transmission_loss_db(self, frequency: float, cos_theta: ArrayLike) -> FloatArray:
        """One-way loss in decibels, TE then TM along the first axis."""
        w = self.response(frequency, cos_theta)
        out: FloatArray = -20 * np.log10(np.abs(np.stack([w.t_te, w.t_tm])))
        return out


def _back(t: ComplexArray, y_front: ComplexArray, y_here: ComplexArray) -> ComplexArray:
    """Right-to-left transmission of a reciprocal section, from its left-to-right value."""
    return t * y_here / y_front
