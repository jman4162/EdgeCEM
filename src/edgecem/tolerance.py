"""How far a wall's loss and phase move when its layers are not exactly as designed."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from edgecem.constants import wavenumber
from edgecem.layers import Layer, LayerStack
from edgecem.materials import MaterialLayer
from edgecem.results import FloatArray

_MAX_CORNERS = 512
_AT_ONCE = 2**20  # numbers per array, to keep memory small for thousands of walls


@dataclass(frozen=True)
class Tolerance:
    """Limits on one layer, each to either side of its nominal value.

    ``eps_r`` is a fraction of the permittivity, ``loss_tangent`` a difference. Left out, they are
    the uncertainty stated by the layer's material, or zero for a layer of constants.
    """

    # a misspelled limit must not pass for no limit
    __pydantic_config__: ClassVar[dict[str, str]] = {"extra": "forbid"}

    thickness_m: float = 0.0
    eps_r: float | None = None
    loss_tangent: float | None = None

    def __post_init__(self) -> None:
        """Reject limits that are not limits."""
        for x in (self.thickness_m, self.eps_r, self.loss_tangent):
            if x is not None and not (math.isfinite(x) and x >= 0):
                raise ValueError("a tolerance must be finite and at least 0")
        if self.eps_r is not None and self.eps_r >= 1:
            raise ValueError("the tolerance of eps_r is a fraction and must be below 1")


@dataclass(frozen=True)
class WallSpread:
    """Nominal values and the extremes found. The first axis is TE then TM, the second the angle.

    ``phase`` is the change of the phase put on a wave, against air of the same thickness,
    from its nominal value, in radians. It is continuous and can exceed half a turn.
    """

    loss_db: FloatArray
    loss_low_db: FloatArray
    loss_high_db: FloatArray
    phase_low: FloatArray
    phase_high: FloatArray
    walls: int
    """How many walls were computed."""
    every_corner: bool
    """Whether all combinations of the limits are among them."""


def wall_spread(
    stack: LayerStack,
    frequency: float,
    cos_theta: ArrayLike,
    tolerances: Tolerance | Sequence[Tolerance],
    samples: int = 1000,
    seed: int = 0,
) -> WallSpread:
    """Extremes of loss and phase over walls whose layers lie anywhere within their limits.

    ``samples`` walls are drawn at random within the limits, because loss is not monotonic in
    thickness: a wall tuned for low loss is best in the middle of its range. To them come all
    combinations of the limits, if there are at most 512. If there are more, 512 are drawn at
    random, and those are added to which the slope of each loss and phase at the nominal wall
    points. The layers vary independently. The extremes are those found, which can fall short of
    the worst there is.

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
            [t.thickness_m, *_material_limits(t, source, x)]
            for t, source, x in zip(tolerances, stack.layers, layers, strict=True)
        ]
    )
    if np.any(reach[:, 0] >= centre[:, 0]):
        raise ValueError("a thickness tolerance must be smaller than the layer's thickness")
    c = np.asarray(cos_theta, dtype=float).reshape(-1)
    stack.response(frequency, c)  # checks both

    def solve(moves: FloatArray) -> tuple[FloatArray, FloatArray]:
        walls = centre + moves * reach
        walls[..., 1] = np.maximum(walls[..., 1], 1.0)
        walls[..., 2] = np.maximum(walls[..., 2], 0.0)
        return _loss_and_phase(walls, wavenumber(frequency), c)

    free = np.argwhere(reach > 0)
    n = len(free)
    every = 2**n <= _MAX_CORNERS
    draw = np.random.default_rng(seed)
    signs: NDArray[Any]
    if n == 0:
        signs, samples = np.zeros((0, 0)), 0
    elif every:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)))
    else:
        one = _place(np.concatenate([np.eye(n), -np.eye(n)]), free, centre.shape)
        slopes = [np.sign(x[:n] - x[n:]).reshape(n, -1).T for x in solve(0.01 * one)]
        steepest = np.unique(np.concatenate([*slopes, *(-s for s in slopes)]), axis=0)
        signs = np.concatenate([steepest, draw.choice((-1.0, 1.0), (_MAX_CORNERS, n))])
    moves = np.concatenate(
        [
            np.zeros((1, *centre.shape)),
            _place(signs, free, centre.shape),
            draw.uniform(-1, 1, (samples, *centre.shape)),
        ]
    )
    loss_db, phase = solve(moves)
    phase = phase - phase[0]
    return WallSpread(
        loss_db[0],
        loss_db.min(axis=0),
        loss_db.max(axis=0),
        phase.min(axis=0),
        phase.max(axis=0),
        len(moves),
        every,
    )


def _place(values: FloatArray, free: NDArray[Any], shape: tuple[int, ...]) -> FloatArray:
    """Rows of values for the quantities that vary, as moves of all layers."""
    out = np.zeros((len(values), *shape))
    if len(free):
        out[:, free[:, 0], free[:, 1]] = values
    return out


def _loss_and_phase(walls: FloatArray, k: float, c: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Loss in decibels, and phase in radians against air, as walls by polarization by angle.

    ``walls`` holds thickness, eps_r and loss tangent of every layer. This is the recursion of
    :meth:`LayerStack.response` for many walls together. Transmission is a product of factors
    whose own phase stays within a quarter turn, and of the delay in each layer. Adding their
    phases, and not taking the angle of the product, keeps the sum continuous over any thickness.
    """
    if walls.shape[0] * len(c) > _AT_ONCE:
        parts = np.array_split(walls, math.ceil(walls.shape[0] * len(c) / _AT_ONCE))
        loss, phase = zip(*(_loss_and_phase(w, k, c) for w in parts), strict=True)
        return np.concatenate(loss), np.concatenate(phase)
    sin2 = 1 - np.minimum(c, 1.0) ** 2
    log = np.zeros((len(walls), 2, len(c)), complex)
    for p in range(2):
        y_air = (1 / c if p else c)[None] + 0j
        y_prev, r_back, last = y_air, np.zeros((len(walls), len(c)), complex), walls.shape[1]
        for i in range(last + 1):
            if i == last:
                y, step = y_air, np.zeros((1, 1), complex)
            else:
                d, eps_r, tangent = walls[:, i].T[:, :, None]
                eps = eps_r * (1 - 1j * tangent)
                root = np.sqrt(eps - sin2)
                root = np.where(root.imag > 0, -root, root)  # decay along +z
                y = eps / root if p else root
                step = -1j * k * d * root
            r = (y_prev - y) / (y_prev + y)
            loop = 1 - r_back * r
            log[:, p] += np.log(1 + r) - np.log(loop) + step
            r_back = (-r + (1 - r * r) * r_back / loop) * np.exp(2 * step)
            y_prev = y
    air = k * c * walls[:, :, 0].sum(axis=1)[:, None]
    return -20 / math.log(10) * log.real, log.imag + air[:, None, :]


def _material_limits(t: Tolerance, source: object, layer: Layer) -> tuple[float, float]:
    known = source.material if isinstance(source, MaterialLayer) else None
    eps_r, loss = t.eps_r, t.loss_tangent
    if eps_r is None:
        eps_r = (known.eps_r_error if known else None) or 0.0
    if loss is None:
        loss = (known.loss_tangent_error if known else None) or 0.0
    return eps_r * layer.eps_r, loss
