"""A layered wall as an operator on the field that arrives at it, to first order.

A flat wall multiplies each plane wave by a matrix ``D(k)`` that depends on the part ``k`` of the
wave vector along the wall. On a field ``a(s) exp(j psi(s))`` with fast phase ``psi`` and slow
amplitude ``a``, its effect is

    D a + (j/2) [G_i d_i a + d_i (G_i a)],     G_i = dD/dk_i at k = grad(psi),

where ``d_i`` are derivatives along the surface. The first term is the locally flat rule that
:func:`edgecem.radome.cover` uses. The second is all that is left to first order in how fast the
amplitude, the direction of travel and the wall's own direction change from place to place. In terms
of rays, a ray leaves a thick wall further along than it entered, and a bundle of rays has another
width there. Under a slanted wall half a wavelength thick, those effects reach half a decibel.

A plane wave can be named by its electric or by its magnetic field. Close to an antenna the wave is
not quite plane, and the two then differ by second-order terms with opposite signs. The wall answers to
half of one plus half of the other. That is a choice made from comparisons; ``docs/methods.md`` has them.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from edgecem.constants import ETA0
from edgecem.radome import _least_aligned, _Wall
from edgecem.results import ComplexArray, FloatArray

_NEAR = 12  # neighbours from which a derivative along the surface is fitted
_MOST = 0.5  # largest first-order term, as a share of the arriving field
_STEPS = 4001  # of the sine of the angle, in the tables of the flat wall
FROM_E = 0.5  # share of the wall's answer worked out from E; the rest comes from H
_Pair = tuple[ComplexArray, ComplexArray]


class Slopes:
    """Derivatives along a surface, from a plane fitted to the nearest points."""

    def __init__(self, points: FloatArray, normals: FloatArray) -> None:
        """Work out the weights of the neighbours once, for any number of fields."""
        if len(points) <= _NEAR:
            raise ValueError(f"a radome needs more than {_NEAR} triangles")
        self.near: NDArray[np.int64] = cKDTree(points).query(points, k=_NEAR + 1)[1][:, 1:]
        first = np.cross(normals, _least_aligned(normals))
        first /= np.linalg.norm(first, axis=1, keepdims=True)
        axes = np.stack([first, np.cross(normals, first)], axis=2)
        flat = (points[self.near] - points[:, None]) @ axes
        inverse = np.linalg.solve(np.swapaxes(flat, 1, 2) @ flat, np.swapaxes(flat, 1, 2))
        self.weights: FloatArray = axes @ inverse  # (points, 3, neighbours)

    def gradient(self, f: ComplexArray) -> ComplexArray:
        """Derivative along x, y and z of ``f`` with shape (points, ...), as a new second axis."""
        out: ComplexArray = np.einsum(
            "nik,nk...->ni...", self.weights, f[self.near] - f[:, None], optimize=True
        )
        return out

    def divergence(self, f: ComplexArray) -> ComplexArray:
        """Sum over ``i`` of the derivative along ``i`` of ``f`` with shape (points, i, ...)."""
        out: ComplexArray = np.einsum(
            "nik,nki...->n...", self.weights, f[self.near] - f[:, None], optimize=True
        )
        return out


class SmoothWall(_Wall):
    """A radome wall that also answers to how the arriving wave changes along it."""

    def __init__(
        self, points: FloatArray, wall: _Wall, metal: NDArray[np.bool_] | None = None
    ) -> None:
        """``points`` are where the normals of ``wall`` belong, and ``metal`` which are metal.

        Metal takes the currents of physical optics from the antenna's own field, and ignores what
        the rest of the wall sends to it.
        """
        super().__init__(wall.stack, wall.frequency, wall.normals, wall.area)
        self._slopes = Slopes(points, wall.normals)
        self._metal = np.zeros(len(points), dtype=bool) if metal is None else metal
        self._sine = np.linspace(0, 0.9999, _STEPS)
        cosine = np.sqrt(1 - self._sine**2)
        centre = np.exp(1j * self.k * self.stack.thickness * cosine)  # refer to the mid-surface
        self._table: dict[tuple[int, str], _Pair] = {}
        for side, stack in ((1, self.stack), (-1, self.stack.reversed)):
            w = stack.response(self.frequency, cosine)
            for pol, t, r, y in (
                ("te", w.t_te, w.r_te, cosine),
                ("tm", w.t_tm, w.r_tm, 1 / cosine),
            ):
                on, back = t * centre - 1, r * centre
                for name, value in (
                    # electric currents take the sum of both waves, magnetic the difference;
                    # y is the wave's own ratio of eta H to E along the wall
                    (f"j_{pol}", on + back),
                    (f"m_{pol}", on - back),
                    (f"r_{pol}", back),
                    (f"j_e_{pol}", (on + back) * y / ETA0),
                    (f"m_h_{pol}", (on - back) / y * ETA0),
                    (f"r_e_{pol}", back * y / ETA0),
                    (f"r_h_{pol}", back / y * ETA0),
                ):
                    slope = np.gradient(value, self._sine, edge_order=2) / self.k
                    self._table[side, name] = value, slope

    def respond_to(
        self, e: ComplexArray, h: ComplexArray, rays: FloatArray, distance: FloatArray
    ) -> tuple[_Pair, _Pair]:
        """As :meth:`respond`, to a wave from one small source ``distance`` away along ``rays``.

        ``distance`` gives the fast part of the phase, which is taken out before anything is
        differentiated.
        """
        f = self.frame(e, h, rays)
        self._record_grazing(f.strength * np.abs(f.along), f.cos)
        sine = np.sqrt(np.maximum(1 - f.cos**2, 0))
        fast = np.exp(1j * self.k * distance)[:, None, None]
        normal, area = self.normals[:, :, None], self.area[:, None, None]
        one_way = bool(np.all(f.side > 0))

        def look_up(name: str, i: int) -> ComplexArray:
            out = np.interp(sine, self._sine, self._table[1, name][i])
            if not one_way:
                behind = np.interp(sine, self._sine, self._table[-1, name][i])
                out = np.where(f.side > 0, out, behind)
            return np.asarray(out[:, None], dtype=complex)

        def split(v: ComplexArray) -> _Pair:
            return np.sum(f.te * v, axis=1, keepdims=True), np.sum(f.tm * v, axis=1, keepdims=True)

        class Arriving:
            """One field, taken apart once for all the operators that act on it."""

            def __init__(self, field: ComplexArray, unit: float, slopes: Slopes) -> None:
                slow = field * fast
                slope = slopes.gradient(slow)
                self.here, self.slow = split(field), split(slow)
                self.onward = split(np.einsum("nic,nijc->njc", f.tm, slope))
                self.across = split(np.einsum("nic,nijc->njc", f.te, slope))
                self.limit = _MOST * np.linalg.norm(field, axis=1, keepdims=True) * unit
                self.slopes = slopes

        k = self.k

        def act(on_te: str, on_tm: str, a: Arriving, unit: float = 1.0) -> ComplexArray:
            """The operator with the values ``on_te`` along ``te`` and ``on_tm`` along ``tm``."""
            x, y, dx, dy = (look_up(name, i) for i in (0, 1) for name in (on_te, on_tm))
            # turning k across the plane of incidence turns the two axes into each other
            turn = (y - x) / (k * np.maximum(sine, 1e-3))[:, None]
            moved = (dx * a.onward[0] + turn * a.across[1]) * f.te
            moved = moved + (dy * a.onward[1] + turn * a.across[0]) * f.tm
            onward = dx * a.slow[0] * f.te + dy * a.slow[1] * f.tm
            across = turn * (a.slow[1] * f.te + a.slow[0] * f.tm)
            spread = a.slopes.divergence(
                f.tm[:, :, None] * onward[:, None] + f.te[:, :, None] * across[:, None]
            )
            first = 0.5j * (moved + spread)
            first -= normal * np.sum(normal * first, axis=1, keepdims=True)
            size = np.linalg.norm(first, axis=1, keepdims=True)
            first *= np.minimum(1, unit * a.limit / np.maximum(size, 1e-300)) * np.conj(fast)
            out: ComplexArray = x * a.here[0] * f.te + y * a.here[1] * f.tm + first
            return out

        out = normal * f.side[:, None, :]
        from_e, from_h = Arriving(e, 1.0, self._slopes), Arriving(h, 1.0, self._slopes)

        def currents(j: str, m: str, sign: float) -> _Pair:
            """Part from each field; ``m`` changes ``sign`` for the reflected wave alone."""
            by_e, by_h = FROM_E, 1 - FROM_E
            electric = by_h * np.cross(out, act(f"{j}_tm", f"{j}_te", from_h), axis=1)
            electric = electric - by_e * act(f"{j}_e_te", f"{j}_e_tm", from_e, 1 / ETA0)
            magnetic = -by_e * np.cross(out, act(f"{m}_te", f"{m}_tm", from_e), axis=1)
            magnetic = magnetic - by_h * act(f"{m}_h_tm", f"{m}_h_te", from_h, ETA0)
            return (
                np.ascontiguousarray(area * electric),
                np.ascontiguousarray(sign * area * magnetic),
            )

        whole, back = currents("j", "m", 1.0), currents("r", "r", -1.0)
        if self._metal.any():
            on = self._metal
            j = -np.cross(out[on], h[on], axis=1) * area[on]  # half the current of a flat mirror
            whole[0][on], whole[1][on] = 2 * j, 0
            back[0][on], back[1][on] = j, -np.cross(out[on], e[on], axis=1) * area[on]
        return whole, back

    def respond(
        self, e: ComplexArray, h: ComplexArray, rays: FloatArray | None, first: bool = False
    ) -> tuple[_Pair, _Pair]:
        """As for any wall, with no answer from metal."""
        answer = super().respond(e, h, rays, first)
        if self._metal.any():
            for part in (*answer[0], *answer[1]):
                part[self._metal] = 0
        return answer
