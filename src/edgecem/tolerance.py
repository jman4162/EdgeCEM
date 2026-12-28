"""How far a wall's loss and phase move when its layers are not exactly as designed."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from edgecem.constants import wavenumber
from edgecem.layers import Layer, LayerStack
from edgecem.materials import MaterialLayer
from edgecem.results import FloatArray

_MAX_CORNERS = 512


@dataclass(frozen=True)
class Tolerance:
    """Limits on one layer, each to either side of its nominal value.

    ``eps_r`` is a fraction of the permittivity, ``loss_tangent`` a difference. Left out, they are
    the uncertainty stated by the layer's material, or zero for a layer of constants.
    """

    thickness: float = 0.0
    eps_r: float | None = None
    loss_tangent: float | None = None

    def __post_init__(self) -> None:
        """Reject limits that are not limits."""
        for x in (self.thickness, self.eps_r, self.loss_tangent):
            if x is not None and not (math.isfinite(x) and x >= 0):
                raise ValueError("a tolerance must be finite and at least 0")
        if self.eps_r is not None and self.eps_r >= 1:
            raise ValueError("the tolerance of eps_r is a fraction and must be below 1")


@dataclass(frozen=True)
class WallSpread:
    """Nominal values and the extremes found. The first axis is TE then TM, the second the angle.

    ``phase`` is the change of the phase put on a wave, against air of the same thickness,
    from its nominal value, in radians.
    """

    loss_db: FloatArray
    loss_low_db: FloatArray
    loss_high_db: FloatArray
    phase_low: FloatArray
    phase_high: FloatArray
    walls: int
    """How many walls were computed."""


def wall_spread(
    stack: LayerStack,
    frequency: float,
    cos_theta: ArrayLike,
    tolerances: Tolerance | Sequence[Tolerance],
    samples: int = 1000,
    seed: int = 0,
) -> WallSpread:
    """Extremes of loss and phase over walls whose layers lie anywhere within their limits.

    Every combination of the limits is computed when there are at most 512 of them, and
    ``samples`` walls drawn at random in between, because loss is not monotonic in thickness: a wall
    tuned for low loss is best in the middle of its range. The layers vary independently. The
    extremes are those found, which for many layers can fall short of the worst there is.

    Parameters
    ----------
    stack : LayerStack
    frequency : float
    cos_theta : array_like
        Cosines of the angles of incidence.
    tolerances : Tolerance or sequence of Tolerance
        One for all layers, or one per layer.
    samples, seed : int
        Number of random walls, and the seed that makes them repeatable.
    """
    layers = stack.at(frequency)
    if isinstance(tolerances, Tolerance):
        tolerances = [tolerances] * len(layers)
    if len(tolerances) != len(layers):
        raise ValueError(f"{len(tolerances)} tolerances for {len(layers)} layers")
    if samples < 0:
        raise ValueError("samples must not be negative")
    centre = np.array([[x.thickness, x.eps_r, x.loss_tangent] for x in layers])
    reach = np.array(
        [
            [t.thickness, *_material_limits(t, source, x)]
            for t, source, x in zip(tolerances, stack.layers, layers, strict=True)
        ]
    )
    if np.any(reach[:, 0] >= centre[:, 0]):
        raise ValueError("a thickness tolerance must be smaller than the layer's thickness")

    free = np.argwhere(reach > 0)
    moves = [np.zeros_like(centre)]
    if len(free) > 0 and 2 ** len(free) <= _MAX_CORNERS:
        for signs in itertools.product((-1.0, 1.0), repeat=len(free)):
            corner = np.zeros_like(centre)
            corner[tuple(free.T)] = signs
            moves.append(corner)
    if len(free) > 0:
        draw = np.random.default_rng(seed)
        moves += list(draw.uniform(-1, 1, (samples, *centre.shape)))

    c = np.asarray(cos_theta, dtype=float).reshape(-1)
    k = wavenumber(frequency)
    waves = np.empty((len(moves), 2, len(c)), complex)
    for i, move in enumerate(moves):
        d, eps, loss = (centre + move * reach).T
        eps, loss = np.maximum(eps, 1.0), np.maximum(loss, 0.0)
        wall = LayerStack(
            [Layer(float(a), float(b), float(t)) for a, b, t in zip(d, eps, loss, strict=True)]
        )
        w = wall.response(frequency, c)
        waves[i] = np.stack([w.t_te, w.t_tm]) * np.exp(1j * k * c * d.sum())
    loss_db = -20 * np.log10(np.maximum(np.abs(waves), 1e-100))
    phase = np.angle(waves * waves[0].conj())
    return WallSpread(
        loss_db[0],
        loss_db.min(axis=0),
        loss_db.max(axis=0),
        phase.min(axis=0),
        phase.max(axis=0),
        len(moves),
    )


def _material_limits(t: Tolerance, source: object, layer: Layer) -> tuple[float, float]:
    known = source.material if isinstance(source, MaterialLayer) else None
    eps_r, loss = t.eps_r, t.loss_tangent
    if eps_r is None:
        eps_r = (known.eps_r_error if known else None) or 0.0
    if loss is None:
        loss = (known.loss_tangent_error if known else None) or 0.0
    return eps_r * layer.eps_r, loss
