"""Near fields on a plane through a solved antenna, for pictures and for checking.

The currents of a solution are stored as point sources, so their field is wrong close to any
surface that carries them. Inside a radome wall the solver has no field at all: it replaces the
wall by currents on its middle surface. Those places hold NaN here, so nothing can show them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from edgecem.array import ArrayBehaviour, ArrayResult
from edgecem.constants import wavelength, wavenumber
from edgecem.fixed import FixedAntenna
from edgecem.installed import InstalledResult
from edgecem.mesh import Mesh, encloses, within
from edgecem.radome import Radome, RadomeResult
from edgecem.results import ComplexArray, FloatArray, directions

# Wavelengths. Beyond this, refining a radome's mesh changes the field by under 1%; at 0.05 it
# changed by about 30%. docs/validation.md has the numbers for antennas and platforms.
FIELD_MARGIN = 0.15
# Distances between the sources of a given antenna field. Closer than this, the field of an
# aperture or of imported samples was off by more than 2% of its peak; at 1 it was 3 to 13%.
GRAIN_MARGIN = 1.5
_COARSEST = 1 / 6  # wavelengths between samples; coarser ones show waves that are not there
_MAX_POINTS = 241  # along each side when the spacing is chosen here
_LIMIT = 2_000_000  # points in one slice


@dataclass(frozen=True)
class FieldSlice:
    """Complex E and H on the plane that contains the z axis and the direction ``phi_deg``.

    Row ``i``, column ``j`` is the point ``origin + a[j] u + b[i] v``, in metres. ``e`` (V/m) and
    ``h`` (A/m) are peak phasors with shape (n_beams, n_b, n_a, 3), for a beam whose incident
    waves carry half a watt in total. Both are NaN where ``valid`` is false: within ``margin`` of
    a surface that carries currents, inside a radome wall and inside solid bodies.
    """

    frequency: float
    phi_deg: float
    origin: FloatArray
    u: FloatArray
    v: FloatArray
    a: FloatArray
    b: FloatArray
    beams_deg: tuple[tuple[float, float], ...]
    e: ComplexArray
    h: ComplexArray
    valid: NDArray[np.bool_]
    margin: float

    @property
    def spacing(self) -> float:
        """Distance between samples along both axes, in metres."""
        return float((self.a[-1] - self.a[0]) / (len(self.a) - 1))

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """``(a_min, a_max, b_min, b_max)`` in metres."""
        return float(self.a[0]), float(self.a[-1]), float(self.b[0]), float(self.b[-1])

    def _parts(self, beam: int) -> tuple[ComplexArray, ComplexArray]:
        """E across the plane, and E in the plane at right angles to the radius."""
        across = np.cross(self.v, self.u)
        a, b = np.meshgrid(self.a, self.b)
        r = np.maximum(np.hypot(a, b), 1e-30)
        turned = (b / r)[..., None] * self.u - (a / r)[..., None] * self.v
        e = self.e[beam]
        return e @ across, np.sum(e * turned, axis=-1)

    def polarization(self, beam: int) -> str:
        """``"across plane"`` or ``"in plane"``: where most of the electric field points."""
        across, along = self._parts(beam)
        strong = np.nansum(np.abs(across) ** 2) >= np.nansum(np.abs(along) ** 2)
        return "across plane" if strong else "in plane"

    def wave(self, beam: int, polarization: str | None = None) -> ComplexArray:
        """One component of E as a complex phasor, by default the stronger one."""
        across, along = self._parts(beam)
        return across if (polarization or self.polarization(beam)) == "across plane" else along

    def at(self, beam: int, phase: float) -> FloatArray:
        """:meth:`wave` at the instant ``omega t = phase``, in radians."""
        out: FloatArray = np.real(self.wave(beam) * np.exp(1j * phase))
        return out

    def magnitude(self, beam: int) -> FloatArray:
        """Length of the complex vector E, in volts per metre."""
        out: FloatArray = np.sqrt(np.sum(np.abs(self.e[beam]) ** 2, axis=-1))
        return out

    def power_flow(self, beam: int) -> FloatArray:
        """Time-averaged power flow in watts per square metre, shape (n_b, n_a, 3)."""
        out: FloatArray = 0.5 * np.real(np.cross(self.e[beam], np.conj(self.h[beam])))
        return out


@dataclass(frozen=True)
class FieldPlane:
    """E on a plane for every beam steered within that plane.

    Elements at the same distance along the plane and the same height always get the same phase
    there, so one field per distinct ``offsets`` row is enough: a square array needs one per row
    of elements. ``basis`` has shape (n_offsets, n_b, n_a, 3), the field with those elements
    driven by unit incident waves. The rest is as in :class:`FieldSlice`. An antenna that a gimbal
    turns has the one beam ``only_deg``, its theta and phi.
    """

    frequency: float
    phi_deg: float
    origin: FloatArray
    u: FloatArray
    v: FloatArray
    a: FloatArray
    b: FloatArray
    offsets: FloatArray
    n_ports: int
    basis: ComplexArray
    valid: NDArray[np.bool_]
    margin: float
    only_deg: tuple[float, float] | None = None

    @property
    def spacing(self) -> float:
        """Distance between samples along both axes, in metres."""
        return float((self.a[-1] - self.a[0]) / (len(self.a) - 1))

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """``(a_min, a_max, b_min, b_max)`` in metres."""
        return float(self.a[0]), float(self.a[-1]), float(self.b[0]), float(self.b[-1])

    def beam(self, theta_deg: float) -> FieldSlice:
        """The field with the beam steered to ``theta_deg``. H is not kept and is NaN."""
        t = math.radians(theta_deg)
        path = self.offsets @ np.array([math.sin(t), math.cos(t)])
        if self.only_deg is not None:
            there = directions(*np.radians(self.only_deg))
            if np.linalg.norm(directions(t, math.radians(self.phi_deg)) - there) > 1e-6:
                raise ValueError(
                    f"this antenna turns to theta and phi of ({self.only_deg[0]:g}, "
                    f"{self.only_deg[1]:g}) degrees, not to ({theta_deg:g}, {self.phi_deg:g})"
                )
            path = 0 * path  # its phase is the one it was solved with
        weights = np.exp(-1j * wavenumber(self.frequency) * path) / math.sqrt(self.n_ports)
        e = np.tensordot(weights, self.basis, 1)[None]
        return FieldSlice(
            self.frequency,
            self.phi_deg,
            self.origin,
            self.u,
            self.v,
            self.a,
            self.b,
            ((float(theta_deg), self.phi_deg),),
            e,
            np.full_like(e, np.nan),
            self.valid,
            self.margin,
        )


def element_offsets(
    positions: FloatArray, phi_deg: float, limit: int = 64
) -> tuple[FloatArray, NDArray[np.int64]]:
    """Distinct (distance along the plane ``phi_deg``, height) of elements, and which each has."""
    phi = math.radians(phi_deg)
    along = np.stack([positions[:, :2] @ [math.cos(phi), math.sin(phi)], positions[:, 2]], axis=1)
    size = max(float(np.ptp(positions, axis=0).max()), 1e-9)
    # positions that differ by rounding only belong together
    _, first, group = np.unique(
        np.round(along / (1e-6 * size)), axis=0, return_index=True, return_inverse=True
    )
    if len(first) > limit:
        raise ValueError(
            f"the elements have {len(first)} different offsets along phi {phi_deg:g}, and near "
            f"fields are computed for at most {limit}; choose a plane along the rows of the array"
        )
    return along[first], group.ravel().astype(np.int64)


def field_plane(
    result: ArrayBehaviour, phi_deg: float = 0.0, *, limit: int = 64, **options: Any
) -> FieldPlane:
    """Fields from which every beam steered within the plane ``phi_deg`` can be added up.

    Parameters
    ----------
    result : ArrayBehaviour
        A solved array, with or without a radome and a platform, or a
        :class:`~edgecem.fixed.FixedAntenna` at a single gimbal position (see its ``one_beam``).
    phi_deg : float
        Azimuth of the plane's horizontal axis, and of the beams.
    limit : int
        Most fields to compute. Each costs about half as much as one beam alone.
    **options
        ``radome``, ``platform``, ``extent`` and ``spacing`` as for :func:`field_slice`.
    """
    only = None
    if isinstance(result, FixedAntenna):
        if len(result.beams) > 1 or result.own.n_cases > 1:
            raise ValueError(
                "every beam of an antenna on a gimbal has a field of its own; ask for the plane of "
                "one_beam(theta, phi), or use field_slice"
            )
        only = (math.degrees(result.beams[0].theta), math.degrees(result.beams[0].phi))
    grid = _Grid.build(result, phi_deg, **options)
    offsets, group = element_offsets(result.array.positions, phi_deg, limit)
    weights = np.zeros((len(group), len(offsets)))
    weights[np.arange(len(group)), group] = 1.0
    e, _ = grid.evaluate(result, weights)
    return FieldPlane(
        result.frequency,
        float(phi_deg),
        np.zeros(3),
        grid.u,
        grid.v,
        grid.a,
        grid.b,
        offsets,
        len(group),
        e,
        grid.valid,
        grid.margin,
        only,
    )


def field_slice(
    result: ArrayBehaviour,
    beams_deg: Sequence[tuple[float, float]],
    phi_deg: float = 0.0,
    *,
    radome: Radome | None = None,
    platform: Mesh | None = None,
    extent: tuple[float, float, float, float] | None = None,
    spacing: float | None = None,
) -> FieldSlice:
    """Fields of a solved antenna on the plane through the z axis at azimuth ``phi_deg``.

    Parameters
    ----------
    result : ArrayBehaviour
        A solved array, with or without a radome and a platform.
    beams_deg : sequence of (theta, phi)
        Directions to steer to, in degrees. All beams share the cost of one evaluation.
    phi_deg : float
        Azimuth of the plane's horizontal axis.
    radome, platform : optional
        Needed only when they were solved inside the array's matrix, where the result no longer
        knows which triangles they are.
    extent : (a_min, a_max, b_min, b_max), optional
        Region in metres, widened at both ends to a whole number of samples. Default: the
        antenna and its radome with 2.5 wavelengths around them.
    spacing : float, optional
        Distance between samples. Default: a sixteenth of a wavelength, or wider in a big region.
    """
    beams = tuple((float(t), float(p)) for t, p in beams_deg)
    if not beams:
        raise ValueError("name at least one beam")
    if not all(math.isfinite(t) and abs(t) <= 90 and math.isfinite(p) for t, p in beams):
        raise ValueError("beam theta must lie within 90 degrees and phi must be finite")
    grid = _Grid.build(
        result, phi_deg, radome=radome, platform=platform, extent=extent, spacing=spacing
    )
    weights = np.stack(
        [result.steering_weights(math.radians(t), math.radians(p)) for t, p in beams], axis=1
    )
    e, h = grid.evaluate(result, weights)
    return FieldSlice(
        result.frequency,
        float(phi_deg),
        np.zeros(3),
        grid.u,
        grid.v,
        grid.a,
        grid.b,
        beams,
        e,
        h,
        grid.valid,
        grid.margin,
    )


@dataclass(frozen=True)
class _Grid:
    """Sample points on a plane, and which of them have a trustworthy field."""

    u: FloatArray
    v: FloatArray
    a: FloatArray
    b: FloatArray
    valid: NDArray[np.bool_]
    margin: float

    @classmethod
    def build(
        cls,
        result: ArrayBehaviour,
        phi_deg: float,
        radome: Radome | None = None,
        platform: Mesh | None = None,
        extent: tuple[float, float, float, float] | None = None,
        spacing: float | None = None,
    ) -> _Grid:
        lam = wavelength(result.frequency)
        shapes = _surroundings(result, radome, platform)
        check_solids(shapes.solids)
        phi = math.radians(phi_deg)
        u, v = np.array([math.cos(phi), math.sin(phi), 0.0]), np.array([0.0, 0.0, 1.0])
        if extent is None:
            extent = default_extent(shapes.framed, result.frequency, phi_deg)
        a, b = _samples(lam, extent, spacing)
        points = cls._points(u, v, a, b)
        hidden = np.zeros(len(points), dtype=bool)
        margin = FIELD_MARGIN * lam
        for mesh, blurred in shapes.surfaces:
            reach = max(FIELD_MARGIN * lam, blurred)
            margin = max(margin, reach)
            hidden |= within(mesh, points, reach)
        for body in shapes.solids:
            low, high = body.corners.min(axis=(0, 1)), body.corners.max(axis=(0, 1))
            near = np.flatnonzero(~hidden & np.all((points >= low) & (points <= high), axis=1))
            hidden[near] = encloses(body, points[near])
        return cls(u, v, a, b, ~hidden.reshape(len(b), len(a)), margin)

    @staticmethod
    def _points(u: FloatArray, v: FloatArray, a: FloatArray, b: FloatArray) -> FloatArray:
        aa, bb = np.meshgrid(a, b)
        out: FloatArray = aa.ravel()[:, None] * u + bb.ravel()[:, None] * v
        return out

    def evaluate(
        self, result: ArrayBehaviour, weights: NDArray[Any]
    ) -> tuple[ComplexArray, ComplexArray]:
        """E and H for each column of port weights, shape (n_columns, n_b, n_a, 3)."""
        points, shown = self._points(self.u, self.v, self.a, self.b), self.valid.ravel()
        e = np.full((len(points), 3, weights.shape[1]), np.nan + 0j, dtype=complex)
        h = e.copy()
        if shown.any():
            source = result.sources().combine(weights)
            e[shown], h[shown] = source.fields(wavenumber(result.frequency), points[shown])
        shape = (len(self.b), len(self.a), 3, weights.shape[1])
        return np.moveaxis(e.reshape(shape), 3, 0), np.moveaxis(h.reshape(shape), 3, 0)


@dataclass(frozen=True)
class _Surroundings:
    """Surfaces with the distance up to which their own field is wrong, and solid bodies."""

    surfaces: list[tuple[Mesh, float]]
    solids: list[Mesh]
    framed: list[Mesh]  # what a picture should show whole


def _surroundings(
    result: ArrayBehaviour, radome: Radome | None, platform: Mesh | None
) -> _Surroundings:
    surfaces: list[tuple[Mesh, float]] = []
    solids: list[Mesh] = []
    inner = result
    if isinstance(inner, InstalledResult):
        platform = inner.platform.platform
        inner = inner.antenna
    if isinstance(inner, RadomeResult):
        radome = inner.radome
        inner = inner.bare
    if isinstance(inner, FixedAntenna) and inner.radome is not None:
        radome = inner.radome
    metal = inner.array.mesh
    if isinstance(inner, ArrayResult) and inner.system.sheet is not None:
        # sheets such as a thin radome wall carry current but do not enclose metal
        solids += metal.closed_parts(np.asarray(inner.system.sheet) == 0)
    else:
        solids += metal.closed_parts()
    grain = GRAIN_MARGIN * inner.grain if isinstance(inner, FixedAntenna) else _typical_edge(metal)
    surfaces.append((metal, grain))
    framed = [metal]
    if radome is not None:
        surfaces.append((radome.mesh, max(_typical_edge(radome.mesh), radome.stack.thickness / 2)))
        framed.append(radome.mesh)
    if platform is not None:
        surfaces.append((platform, _typical_edge(platform)))
        solids += platform.closed_parts()
    return _Surroundings(surfaces, solids, framed)


def check_solids(solids: Sequence[Mesh]) -> None:
    """Refuse bodies with walls inside them, whose inside and outside cannot be told apart."""
    if any(body.has_inner_walls for body in solids):
        raise ValueError(
            "a closed body has walls inside it or surfaces that meet along an edge, so the places "
            "with no field cannot be found; near fields need a body with an outer skin only"
        )


def default_extent(
    meshes: Sequence[Mesh], frequency: float, phi_deg: float
) -> tuple[float, float, float, float]:
    """The part of the plane ``phi_deg`` that holds ``meshes`` and 2.5 wavelengths around them."""
    phi, lam = math.radians(phi_deg), wavelength(frequency)
    corners = np.concatenate([m.vertices for m in meshes])
    along = corners[:, :2] @ [math.cos(phi), math.sin(phi)]
    extent = (
        float(along.min()) - 2.5 * lam,
        float(along.max()) + 2.5 * lam,
        float(corners[:, 2].min()) - 2.5 * lam,
        float(corners[:, 2].max()) + 2.5 * lam,
    )
    size = max(extent[1] - extent[0], extent[3] - extent[2]) / lam
    if size / (_MAX_POINTS - 1) > _COARSEST:
        raise ValueError(
            f"the plane phi {phi_deg:g} would be {size:.0f} wavelengths across, too wide to show "
            "single waves; near fields need a smaller extent, a plane across the short side of "
            "the array, or have to be left out"
        )
    return extent


def _typical_edge(mesh: Mesh) -> float:
    """Mean edge length, weighted by area so that small feed triangles do not lower it."""
    return float(np.average(mesh.edge_lengths.mean(axis=1), weights=mesh.areas))


def _samples(
    lam: float, extent: tuple[float, float, float, float], spacing: float | None
) -> tuple[FloatArray, FloatArray]:
    a0, a1, b0, b1 = extent
    if not (all(math.isfinite(x) for x in extent) and a1 > a0 and b1 > b0):
        raise ValueError(
            "extent must be finite and run from low to high: a_min, a_max, b_min, b_max"
        )
    if spacing is None:
        spacing = max(lam / 16, max(a1 - a0, b1 - b0) / (_MAX_POINTS - 1))
        if spacing > _COARSEST * lam:
            raise ValueError(
                f"the extent is {max(a1 - a0, b1 - b0) / lam:.0f} wavelengths across, too wide to "
                "show single waves; give a smaller extent, or a spacing below a sixth of a "
                "wavelength"
            )
    if not (math.isfinite(spacing) and 0 < spacing <= _COARSEST * lam * (1 + 1e-9)):
        raise ValueError(
            "spacing must be positive and at most a sixth of a wavelength, or the samples show "
            "waves that are not there"
        )
    n = [math.ceil((hi - lo) / spacing - 1e-9) + 1 for lo, hi in ((a0, a1), (b0, b1))]
    if n[0] * n[1] > _LIMIT:
        raise ValueError(
            f"the extent and spacing ask for {n[0]} by {n[1]} points; the limit is 2e6"
        )

    def centred(low: float, high: float, count: int) -> FloatArray:
        steps = np.arange(count, dtype=np.float64) - (count - 1) / 2
        out: FloatArray = (low + high) / 2 + spacing * steps
        return out

    return centred(a0, a1, n[0]), centred(b0, b1, n[1])
