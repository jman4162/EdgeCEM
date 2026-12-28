"""Arrays behind multilayer dielectric radomes, with coupling in both directions.

The wall is treated as locally flat and the field arriving at each point as locally a plane
wave. Within that approximation the layer stack is exact for any number of layers. The wall
is replaced by the sheets of electric and magnetic current that produce its transmitted and
reflected fields, so a transparent wall produces nothing. Those currents radiate onto the
array, whose currents are solved again, and onto the rest of the wall, until the changes
fall below a tolerance.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from edgecem import kernels
from edgecem.array import ArrayBehaviour, ArrayResult, FiniteArray, beam_peak
from edgecem.constants import ETA0, wavelength, wavenumber
from edgecem.installed import InstalledResult
from edgecem.layers import LayerStack
from edgecem.mesh import Mesh, clearance, merge
from edgecem.mom import solve_mom
from edgecem.primitives import plate, revolve
from edgecem.results import (
    AccuracyWarning,
    ComplexArray,
    Diagnostics,
    FloatArray,
    db10,
)
from edgecem.sources import PointSources

_MIN_COS = 0.02  # grazing incidence is evaluated no closer than 88.9 degrees
WALL_APPROXIMATIONS = (
    "radome wall locally flat, incident field locally a plane wave",
    "no waves guided along the wall and no diffraction from its edges or tip",
)
THIN_LIMIT = 0.07  # largest transmission error at which the sheet model is used quietly
_FACING = (0.1, 0.3)  # sines between which two wall points start to see each other


METAL_TIP = "metal tip"  # name of that part of a radome's mesh
_Currents = tuple[ComplexArray, ComplexArray]  # electric and magnetic


@dataclass(frozen=True)
class Radome:
    """A wall: its mid-surface mesh and its layers, listed along the mesh normals.

    For the shapes built here the normals point away from the antenna, so the first layer
    is the innermost one.
    """

    mesh: Mesh
    stack: LayerStack

    @classmethod
    def flat(
        cls, stack: LayerStack, size_x: float, size_y: float, height: float, max_edge: float
    ) -> Radome:
        """Flat panel parallel to the xy plane, centred over the origin."""
        panel = plate(size_x, size_y, max_edge, "radome")
        return cls(panel.translate((0, 0, height)), stack)

    @classmethod
    def dome(
        cls, stack: LayerStack, radius: float, max_edge: float, half_angle: float = np.pi / 2
    ) -> Radome:
        """Spherical cap centred on the origin, reaching ``half_angle`` from the z axis."""
        if not (np.isfinite(radius) and radius > 0 and np.isfinite(max_edge) and max_edge > 0):
            raise ValueError("radius and max_edge must be positive and finite")
        if not 0 < half_angle <= np.pi:
            raise ValueError("half_angle must lie in (0, pi]")
        t = np.linspace(half_angle, 0, _steps(radius * half_angle, max_edge) + 1)
        profile = np.column_stack([radius * np.sin(t), radius * np.cos(t)])
        profile[-1, 0] = 0.0
        if half_angle == np.pi:
            profile[0, 0] = 0.0
        return cls(revolve(profile, 1.01 * max_edge, "radome"), stack)

    @classmethod
    def ogive(
        cls,
        stack: LayerStack,
        base_radius: float,
        length: float,
        max_edge: float,
        metal_tip: float = 0.0,
    ) -> Radome:
        """Tangent ogive with its base on ``z = 0`` and its tip on the z axis.

        The last ``metal_tip`` metres along the axis are metal instead of layers. Only
        :func:`edgecem.fixed.cover_fixed` can solve that, and it warns: the one comparison there
        is, in ``docs/validation.md``, found large pointing errors.
        """
        if not (
            np.isfinite(base_radius)
            and base_radius > 0
            and np.isfinite(length)
            and length > 0
            and np.isfinite(max_edge)
            and max_edge > 0
        ):
            raise ValueError("base_radius, length and max_edge must be positive and finite")
        if length < base_radius:
            raise ValueError("a tangent ogive is at least as long as its base radius")
        if not (np.isfinite(metal_tip) and 0 <= metal_tip < length):
            raise ValueError("metal_tip must be at least zero and less than length")
        rho = (base_radius**2 + length**2) / (2 * base_radius)
        sweep = np.arcsin(length / rho)
        t = np.linspace(0, sweep, _steps(rho * sweep, max_edge) + 1)
        if metal_tip:  # a ring of the mesh where the metal starts
            cut = np.arcsin((length - metal_tip) / rho)
            wall, tip = (_steps(rho * x, max_edge) + 1 for x in (cut, sweep - cut))
            t = np.append(np.linspace(0, cut, wall), np.linspace(cut, sweep, tip)[1:])
        r, z = rho * np.cos(t) + base_radius - rho, rho * np.sin(t)
        r[-1] = 0.0
        mesh = revolve(np.column_stack([r, z]), 1.01 * max_edge, "radome")
        if metal_tip:
            on = mesh.centroids[:, 2] > length - metal_tip
            mesh = replace(mesh, tags=on.astype(np.int64), regions=("radome", METAL_TIP))
        return cls(mesh, stack)

    @property
    def metal(self) -> NDArray[np.bool_]:
        """Which triangles are a metal tip."""
        if METAL_TIP not in self.mesh.regions:
            return np.zeros(self.mesh.n_triangles, dtype=bool)
        on: NDArray[np.bool_] = self.mesh.tags == self.mesh.regions.index(METAL_TIP)
        return on

    def translate(self, offset: ArrayLike) -> Radome:
        """The same radome moved by ``offset``."""
        return Radome(self.mesh.translate(offset), self.stack)


def _steps(length: float, max_edge: float) -> int:
    return max(1, int(np.ceil(length / max_edge)))


@dataclass(frozen=True)
class RadomeResult(ArrayBehaviour):
    """An array solved together with its radome.

    ``currents`` are the array's surface currents including the reaction of the wall, and
    ``wall`` holds the equivalent currents of the radome, per port.
    """

    bare: ArrayResult
    radome: Radome
    currents: ComplexArray
    wall: PointSources
    scattering: ComplexArray
    report: Diagnostics
    history: tuple[float, ...] = field(default=())

    @property
    def array(self) -> FiniteArray:  # type: ignore[override]
        """The array under the radome."""
        return self.bare.array

    @property
    def z0(self) -> float:  # type: ignore[override]
        """Reference impedance of the ports."""
        return self.bare.z0

    @property
    def frequency(self) -> float:
        """Frequency in hertz."""
        return self.bare.frequency

    @property
    def s(self) -> ComplexArray:
        """Scattering matrix including reflections from the radome."""
        return self.scattering

    @property
    def diagnostics(self) -> Diagnostics:
        """What was solved, how, and what to be careful about."""
        return self.report

    def sources(self) -> PointSources:
        """Array and wall currents together."""
        return self.bare.system.sources(self.currents) + self.wall

    def reaction(self, source: PointSources) -> ComplexArray:
        """Change in S caused by external sources, ignoring the wall between them."""
        return self.bare.reaction(source)

    def compare(self, theta_deg: ArrayLike, phi_deg: float = 0.0) -> RadomeReport:
        """Scan with and without the radome and report what it changes."""
        return compare(self.bare, self, theta_deg, phi_deg)


def cover(
    antenna: ArrayResult,
    radome: Radome,
    *,
    tolerance: float = 1e-3,
    max_iterations: int = 20,
    coupled: bool = True,
) -> RadomeResult:
    """Solve an array together with a radome.

    Parameters
    ----------
    antenna : ArrayResult
        The array solved without the radome; its factorization is reused.
    radome : Radome
        Wall shape and layers. Mesh it at a fifth of a wavelength or finer.
    tolerance : float
        Stop when the latest pass adds less than this fraction of the first pass's wall
        currents.
    max_iterations : int
        Most passes to make; a warning is issued if the tolerance is not met by then.
    coupled : bool
        ``False`` stops after the first pass: the wall filters the radiated field, with no
        reflection back to the array or across the radome.
    """
    system, k, z0 = antenna.system, antenna.system.k, antenna.z0
    pts = np.ascontiguousarray(radome.mesh.centroids)
    nrm = np.ascontiguousarray(radome.mesh.normals)
    area = radome.mesh.areas
    notes: list[str] = []
    _refuse_metal(radome)
    _check_geometry(antenna, radome, notes)
    wall = _Wall(radome.stack, antenna.frequency, nrm, area)

    currents = antenna.system.embedded_currents(z0)
    feed = antenna.array.positions
    rays = pts[:, :, None] - feed.T[None]
    rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    e, h = system.sources(currents).fields(k, pts)

    def react(step: PointSources) -> tuple[ComplexArray, ComplexArray]:
        nonlocal currents
        change = antenna.induced(step)
        currents = currents + change
        return system.sources(change).fields(k, pts)

    first = wall.respond(e, h, rays, first=True)
    grazing = wall.grazing_fraction
    (j, m), history = _settle(
        wall, pts, first, react, rays, tolerance, max_iterations if coupled else 0
    )
    if coupled and history[-1] >= tolerance:
        notes.append(_unsettled(max_iterations, history[-1]))
        warnings.warn(notes[-1], AccuracyWarning, stacklevel=2)
    notes += _grazing_note(grazing)
    extra = currents - system.embedded_currents(z0)
    s = antenna.s - np.sqrt(z0) * (system.incidence.T @ extra)
    base = antenna.diagnostics
    report = replace(
        base,
        method=f"{base.method} + radome ({'two-way' if coupled else 'one-way'})",
        fidelity="hybrid",
        approximations=(*base.approximations, *WALL_APPROXIMATIONS),
        warnings=(*base.warnings, *notes),
        details={
            **base.details,
            "radome_points": len(pts),
            "radome_passes": len(history),
            "radome_last_change": history[-1],
            "radome_grazing_fraction": grazing,
            "radome_s_change": float(np.abs(s - antenna.s).max()),
            "radome_s_asymmetry": float(np.abs((s - antenna.s) - (s - antenna.s).T).max()),
        },
    )
    return RadomeResult(antenna, radome, currents, PointSources(pts, j, m), s, report, history)


def _settle(
    wall: _Wall,
    pts: FloatArray,
    first: tuple[_Currents, _Currents],
    react: Callable[[PointSources], _Currents] | None,
    rays: FloatArray | None,
    tolerance: float,
    most: int,
    each: Sequence[slice] = (slice(None),),
) -> tuple[_Currents, tuple[float, ...]]:
    """Add what the wall sends to itself, and what the antenna sends back, until little is left.

    ``first`` is the wall's response to the antenna's own field. ``react`` takes the wall currents
    of the latest pass and returns the field that the antenna answers with, or is ``None`` for an
    antenna that lets waves from outside pass. Returns the wall currents and the size of each pass
    relative to the first, for the worst of the sets of excitations in ``each``.
    """
    (j, m), back = first
    reference = [_size(j[:, :, x], m[:, :, x]) for x in each]
    step_j, step_m = j, m
    history = [1.0]
    for _ in range(most):
        answer = None
        if react is not None:
            answer = wall.respond(*react(PointSources(pts, step_j, step_m)), rays)
        e, h = kernels.facing_fields(wall.k, ETA0, pts, wall.normals, *back, *_FACING)
        (step_j, step_m), back = wall.respond(e, h, None)
        if answer is not None:
            (j1, m1), back1 = answer
            step_j, step_m = j1 + step_j, m1 + step_m
            back = (back1[0] + back[0], back1[1] + back[1])
        j, m = j + step_j, m + step_m
        steps = [_size(step_j[:, :, x], step_m[:, :, x]) for x in each]
        history.append(max(s / r if r > 0 else 0.0 for s, r in zip(steps, reference, strict=True)))
        if history[-1] < tolerance:
            break
    return (j, m), tuple(history)


def _grazing_note(grazing: float) -> list[str]:
    if grazing <= 0.1:
        return []
    note = (
        f"{100 * grazing:.0f}% of the power meets the wall beyond 70 degrees from its "
        "normal, where the locally flat wall model is least reliable"
    )
    return [note]


def _unsettled(passes: int, last: float) -> str:
    return (
        f"coupling stopped after {passes} passes with the last one still adding {last:.1e} of the "
        "first; results are not converged"
    )


def _size(j: ComplexArray, m: ComplexArray) -> float:
    return float(np.sqrt(np.sum(np.abs(j) ** 2) + np.sum(np.abs(m) ** 2) / ETA0**2))


def _refuse_metal(radome: Radome) -> None:
    if radome.metal.any():
        raise ValueError(
            "a radome with a metal tip can be solved only around an antenna whose field is given, "
            "with edgecem.fixed.cover_fixed"
        )


def _check_geometry(antenna: ArrayBehaviour, radome: Radome, notes: list[str]) -> None:
    lam = wavelength(antenna.frequency)
    if radome.mesh.max_edge > 0.3 * lam:
        notes.append(
            f"radome mesh edges reach {radome.mesh.max_edge / lam:.2f} wavelengths; use 0.2 or less"
        )
        warnings.warn(notes[-1], AccuracyWarning, stacklevel=3)
    strong = reflects_too_much(radome.stack, antenna.frequency)
    if strong is not None:
        notes.append(strong)
        warnings.warn(notes[-1], AccuracyWarning, stacklevel=3)
    gap = clearance(antenna.array.mesh, radome.mesh) - radome.stack.thickness / 2
    if gap <= 0:
        raise ValueError("the radome wall touches or cuts through the antenna")
    if gap < 0.25 * lam:
        notes.append(
            f"the radome comes within {gap / lam:.2f} wavelengths of the antenna, or of a "
            "platform solved with it, where the field is not locally a plane wave"
        )
        warnings.warn(notes[-1], AccuracyWarning, stacklevel=3)


@dataclass(frozen=True)
class _Frame:
    """How a wave meets the wall at each point (rows) for each port or beam (columns)."""

    strength: FloatArray  # size of the power flow, twice the time average in W/m^2
    along: FloatArray  # cosine between travel and normal, with its sign
    side: FloatArray
    cos: FloatArray  # its size, kept above _MIN_COS
    te: FloatArray
    tm: FloatArray


class _Wall:
    """Turns fields arriving at the wall into its equivalent currents."""

    def __init__(
        self, stack: LayerStack, frequency: float, normals: FloatArray, area: FloatArray
    ) -> None:
        self.stack, self.frequency = stack, frequency
        self.k = wavenumber(frequency)
        self.normals, self.area = normals, area
        self._arriving = self._steep = 0.0

    @property
    def met(self) -> tuple[float, float]:
        """Power of the antenna that met the wall so far, and the part beyond 70 degrees."""
        return self._arriving, self._steep

    @property
    def grazing_fraction(self) -> float:
        """Share of the antenna's power that meets the wall beyond 70 degrees from its normal."""
        return self._steep / self._arriving if self._arriving > 0 else 0.0

    def frame(self, e: ComplexArray, h: ComplexArray, rays: FloatArray | None) -> _Frame:
        """Direction in which power arrives at each point, and the polarization axes there."""
        n = self.normals[:, :, None]
        flow = np.real(np.cross(e, np.conj(h), axis=1))
        strength = np.linalg.norm(flow, axis=1, keepdims=True)
        scale = np.linalg.norm(e, axis=1, keepdims=True) * np.linalg.norm(h, axis=1, keepdims=True)
        usable = strength > 0.1 * np.maximum(scale, 1e-300)
        d = flow / np.where(strength > 0, strength, 1.0)
        fallback = n if rays is None else rays
        d = np.where(usable, d, fallback)
        along = np.sum(d * n, axis=1)  # (n_points, n_ports)
        side = np.where(along >= 0, 1.0, -1.0)
        c = np.clip(np.abs(along), _MIN_COS, 1.0)

        # te: unit vector across the plane of incidence; tm: in the wall, along it
        te = np.cross(np.broadcast_to(n, d.shape), d, axis=1)
        size = np.linalg.norm(te, axis=1, keepdims=True)
        spare = np.cross(self.normals, _least_aligned(self.normals))
        spare = (spare / np.linalg.norm(spare, axis=1, keepdims=True))[:, :, None]
        te = np.where(size > 1e-9, te / np.where(size > 1e-9, size, 1.0), spare)
        tm = np.cross(te, np.broadcast_to(n, te.shape), axis=1)
        return _Frame(strength[:, 0], along, side, c, te, tm)

    def respond(
        self, e: ComplexArray, h: ComplexArray, rays: FloatArray | None, first: bool = False
    ) -> tuple[_Currents, _Currents]:
        """Currents ``(J, M)`` of the whole response, and of the reflected wave alone.

        Fields have shape (n_points, 3, n_ports). The direction of travel comes from each
        port's own power flow, so the response stays linear in the port excitations. Where
        power barely flows, ``rays`` (same shape) supplies the direction instead. ``first`` marks
        fields that come from the antenna itself, which count toward :attr:`grazing_fraction`.
        """
        frame = self.frame(e, h, rays)
        side, c, te, tm = frame.side, frame.cos, frame.te, frame.tm
        if first:
            self._record_grazing(frame.strength * np.abs(frame.along), c)

        front = self.stack.response(self.frequency, c)
        behind = self.stack.reversed.response(self.frequency, c)
        centre = np.exp(1j * self.k * c * self.stack.thickness)  # refer to the mid-surface

        def pick(name: str) -> ComplexArray:
            a = np.where(side > 0, getattr(front, name), getattr(behind, name))
            out: ComplexArray = (a * centre)[:, None, :]
            return out

        def part(f: ComplexArray, axis: FloatArray) -> ComplexArray:
            out: ComplexArray = np.sum(f * axis, axis=1, keepdims=True) * axis
            return out

        e_te, e_tm, h_te, h_tm = part(e, te), part(e, tm), part(h, tm), part(h, te)
        r_te, r_tm = pick("r_te"), pick("r_tm")
        back_e = -(r_te * e_te + r_tm * e_tm)
        back_h = r_te * h_te + r_tm * h_tm
        on_e = (pick("t_te") - 1) * e_te + (pick("t_tm") - 1) * e_tm
        on_h = (pick("t_te") - 1) * h_te + (pick("t_tm") - 1) * h_tm
        back = self._currents(frame, back_e, back_h)
        return self._currents(frame, on_e + back_e, on_h + back_h), back

    def _currents(self, frame: _Frame, de: ComplexArray, dh: ComplexArray) -> _Currents:
        """Currents that make the fields jump by ``de`` and ``dh`` where the wave leaves."""
        out = self.normals[:, :, None] * frame.side[:, None, :]
        w = self.area[:, None, None]
        return (
            np.ascontiguousarray(w * np.cross(out, dh, axis=1)),
            np.ascontiguousarray(-w * np.cross(out, de, axis=1)),
        )

    def _record_grazing(self, flux: FloatArray, c: FloatArray) -> None:
        power = self.area[:, None] * flux
        self._arriving += float(power.sum())
        self._steep += float(power[c < np.cos(np.radians(70))].sum())


@dataclass(frozen=True)
class WallMap:
    """How one beam meets a radome, for each triangle of the wall.

    It describes the first pass of the antenna's own field, before anything is reflected across
    the radome. ``incidence_deg`` is the angle between the arriving power and the wall's normal,
    and ``power_density`` the power arriving per square metre of wall, for a beam whose incident
    waves carry half a watt. ``loss_db`` and ``phase_deg`` are what a flat wall does to that wave:
    the power it loses, by reflection and absorption, and the phase it adds to an equal path in
    air. The solver applies the same flat-wall rule to each port rather than to the whole beam.
    """

    incidence_deg: FloatArray
    power_density: FloatArray
    loss_db: FloatArray
    phase_deg: FloatArray


def wall_map(result: ArrayBehaviour, weights: ArrayLike, radome: Radome | None = None) -> WallMap:
    """Where and how the beam with port ``weights`` meets the radome.

    ``radome`` is needed only for a wall that was solved inside the array's matrix.
    """
    inner = result.antenna if isinstance(result, InstalledResult) else result
    if isinstance(inner, RadomeResult):
        radome = inner.radome
        source = inner.bare.system.sources(inner.currents)
    elif isinstance(inner, ArrayResult) and radome is not None:
        source = inner.sources()
        if inner.system.sheet is not None:  # leave out the wall's own currents
            metal = np.repeat(np.asarray(inner.system.sheet) == 0, len(kernels.WEIGHT3))
            source = PointSources.electric(
                np.ascontiguousarray(source.points[metal]), np.ascontiguousarray(source.jdl[metal])
            )
    else:
        raise ValueError("this result has no radome to map")
    centre = result.array.positions.mean(axis=0)
    return map_wall(source.combine(weights), result.frequency, centre, radome)


def map_wall(source: PointSources, frequency: float, centre: FloatArray, radome: Radome) -> WallMap:
    """The same for the only excitation of ``source``, an antenna around ``centre``."""
    k = wavenumber(frequency)
    points = np.ascontiguousarray(radome.mesh.centroids)
    normals = np.ascontiguousarray(radome.mesh.normals)
    e, h = source.fields(k, points)
    rays = points - centre
    rays = (rays / np.linalg.norm(rays, axis=1, keepdims=True))[:, :, None]
    f = _Wall(radome.stack, frequency, normals, radome.mesh.areas).frame(e, h, rays)
    c = f.cos[:, 0]
    # tangential E gives the power through the wall: |E_te|^2 cos / eta and |E_tm|^2 / (cos eta)
    te = np.abs(np.sum(e * f.te, axis=1)[:, 0]) ** 2 * c / (2 * ETA0)
    tm = np.abs(np.sum(e * f.tm, axis=1)[:, 0]) ** 2 / c / (2 * ETA0)
    w = radome.stack.response(frequency, c)
    arriving = te + tm
    share = np.maximum(arriving, 1e-300)
    passed = (np.abs(w.t_te) ** 2 * te + np.abs(w.t_tm) ** 2 * tm) / share
    in_air = np.exp(1j * k * c * radome.stack.thickness)
    mean_t = (w.t_te * te + w.t_tm * tm) / share * in_air
    passed, mean_t = np.where(radome.metal, 0.0, passed), np.where(radome.metal, np.nan, mean_t)
    return WallMap(
        np.degrees(np.arccos(np.clip(np.abs(f.along[:, 0]), 0, 1))),
        arriving,
        -db10(passed),
        np.degrees(np.angle(mean_t)),
    )


def _least_aligned(normals: FloatArray) -> FloatArray:
    out: FloatArray = np.eye(3)[np.argmin(np.abs(normals), axis=1)]
    return out


def cover_thin(
    array: FiniteArray,
    radome: Radome,
    frequency: float,
    z0: float = 50.0,
    **options: Any,
) -> ArrayResult:
    """Full-wave check for electrically thin walls: the radome joins the MoM matrix.

    Each layer becomes part of one impedance sheet carrying the polarization current of the
    wall, ``Zs = 1 / (j omega eps0 sum((eps - 1) d))``. This keeps all coupling, edges and
    curvature. It ignores polarization normal to the wall, so it needs a wall much thinner
    than a wavelength. The radome mesh adds to the number of unknowns.
    """
    _refuse_metal(radome)
    contrast = sum((x.permittivity - 1) * x.thickness for x in radome.stack.at(frequency))
    if contrast == 0:
        return array.solve(frequency, z0, **options)
    error = thin_sheet_error(radome.stack, frequency)
    if error > THIN_LIMIT:
        warnings.warn(
            f"the thin-sheet model misses this wall's transmission by up to {error:.2f} at "
            "incidence below 60 degrees; it suits thinner or less dense walls",
            AccuracyWarning,
            stacklevel=2,
        )
    zs = ETA0 / (1j * wavenumber(frequency) * contrast)
    mesh = merge(array.mesh, radome.mesh)
    on_wall = np.arange(mesh.n_triangles) >= array.mesh.n_triangles
    system = solve_mom(mesh, frequency, sheet_impedance=np.where(on_wall, zs, 0.0), **options)
    return ArrayResult(replace(array, mesh=mesh), system, z0)


def thin_sheet_error(stack: LayerStack, frequency: float, up_to: float = np.pi / 3) -> float:
    """Largest error of the impedance-sheet model's transmission coefficient for a flat wall.

    Compared with the exact layered result for both polarizations at incidence angles from
    zero to ``up_to`` radians, with phase referred to the middle of the wall.
    """
    k = wavenumber(frequency)
    c = np.cos(np.linspace(0, up_to, 13))
    exact = stack.response(frequency, c)
    centre = np.exp(1j * k * c * stack.thickness)
    y = 1j * k * sum((x.permittivity - 1) * x.thickness for x in stack.at(frequency))
    te = np.abs(2 * c / (2 * c + y) - exact.t_te * centre)
    tm = np.abs(2 / (2 + y * c) - exact.t_tm * centre)
    return float(max(te.max(), tm.max()))


def wall_reflection(stack: LayerStack, frequency: float) -> tuple[float, float, bool]:
    """Field reflected by a flat wall: head-on, at most within 60 degrees, and its trend.

    The last value is true when reflection falls as incidence steepens, which is so for walls
    thicker than the one that lets a head-on wave through.
    """
    r = stack.response(frequency, np.cos(np.radians(np.linspace(0.0, 60.0, 13))))
    te, tm = np.abs(r.r_te), np.abs(r.r_tm)
    return float(te[0]), float(max(te.max(), tm.max())), bool(te[6] < te[0])


def reflects_too_much(stack: LayerStack, frequency: float) -> str | None:
    """Why the locally flat model should not be trusted for this wall, or ``None``.

    The model adds up the waves thrown back across the radome one pass at a time, each with the
    locally flat approximation. Errors grow with every pass, so they follow the reflection. The
    limits come from closed shells solved exactly; see ``docs/validation.md``.
    """
    head_on, worst, falling = wall_reflection(stack, frequency)
    limit = 0.1 if falling else 0.35
    if head_on <= limit and worst <= 0.6:
        return None
    return (
        f"the wall reflects {head_on:.2f} of the field head-on (limit {limit:g}) and up to "
        f"{worst:.2f} within 60 degrees (limit 0.6); the locally flat wall model was off by 1 dB "
        "or more for some walls like this. A half-wave, thinner or sandwich wall reflects less"
    )


@dataclass(frozen=True)
class RadomeReport:
    """What a radome does to a scanned array, in one plane at one frequency.

    Angles are in degrees. ``insertion_loss`` is the drop in peak realized gain in decibels
    and so includes the change in match; ``loss_at_command`` is the drop in the commanded
    direction. ``boresight_error`` is the covered beam direction
    minus the bare one. ``sidelobe_*`` are the highest lobes outside the main beam relative
    to its peak. ``depolarization`` is the strongest field within the half-power beam that is
    orthogonal to the bare array's polarization, relative to the beam peak.
    """

    frequency: float
    phi: float
    theta: FloatArray
    insertion_loss: FloatArray
    loss_at_command: FloatArray
    boresight_error: FloatArray
    sidelobe_bare: FloatArray
    sidelobe_covered: FloatArray
    depolarization: FloatArray
    worst_vswr_bare: FloatArray
    worst_vswr_covered: FloatArray

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible summary with one row per scan angle."""
        columns: Sequence[tuple[str, FloatArray]] = (
            ("theta_deg", self.theta),
            ("insertion_loss_db", self.insertion_loss),
            ("loss_at_command_db", self.loss_at_command),
            ("boresight_error_deg", self.boresight_error),
            ("sidelobe_bare_db", self.sidelobe_bare),
            ("sidelobe_covered_db", self.sidelobe_covered),
            ("depolarization_db", self.depolarization),
            ("worst_vswr_bare", self.worst_vswr_bare),
            ("worst_vswr_covered", self.worst_vswr_covered),
        )
        rows = [
            {name: (float(v[i]) if np.isfinite(v[i]) else None) for name, v in columns}
            for i in range(len(self.theta))
        ]
        return {"frequency_hz": self.frequency, "phi_deg": self.phi, "scan": rows}


def compare(
    bare: ArrayBehaviour, covered: ArrayBehaviour, theta_deg: ArrayLike, phi_deg: float = 0.0
) -> RadomeReport:
    """Compare two solutions of the same array while both scan with the same weights."""
    angles = np.atleast_1d(np.asarray(theta_deg, dtype=float))
    phi = np.radians(phi_deg)
    cut = np.radians(np.arange(-180.0, 180.0, 0.25))
    grid = (np.abs(cut), np.where(cut >= 0, phi, phi + np.pi))
    f_bare, f_cov = bare.embedded_field(*grid), covered.embedded_field(*grid)
    rows = []
    for th in np.radians(angles):
        a = bare.steering_weights(float(th), phi)
        fb, fc = f_bare @ a, f_cov @ a
        gb, gc = np.sum(np.abs(fb) ** 2, axis=1), np.sum(np.abs(fc) ** 2, axis=1)
        angle_b, peak_b = beam_peak(cut, gb, float(th))
        angle_c, peak_c = beam_peak(cut, gc, float(th))
        main = (gc > 0.5 * peak_c) & (np.abs(cut - th) < np.pi / 4) & (gb > 0)
        cross = np.abs(fc[:, 0] * fb[:, 1] - fc[:, 1] * fb[:, 0]) ** 2 / np.where(gb > 0, gb, 1)
        g = [np.abs(x.active_reflection(a)).max() for x in (bare, covered)]
        rows.append(
            [
                float(db10(peak_b / peak_c)),
                float(db10(np.interp(th, cut, gb) / np.interp(th, cut, gc))),
                np.degrees(angle_c - angle_b),
                _sidelobe(cut, gb, angle_b, peak_b),
                _sidelobe(cut, gc, angle_c, peak_c),
                float(db10(cross[main].max() / peak_c)) if main.any() else np.nan,
                *[(1 + x) / (1 - x) if x < 1 else np.inf for x in g],
            ]
        )
    return RadomeReport(bare.frequency, float(phi_deg), angles, *np.array(rows, dtype=float).T)


def _sidelobe(cut: FloatArray, gain: FloatArray, beam: float, peak: float) -> float:
    """Highest lobe outside the first minima around the beam, in decibels below its peak."""
    if not np.isfinite(beam):
        return float("nan")
    n = len(cut)
    top = int(np.argmin(np.abs(cut - beam)))
    g = np.roll(gain, n // 2 - top)
    right = n // 2
    while right + 1 < n and g[right + 1] <= g[right]:
        right += 1
    left = n // 2
    while left > 0 and g[left - 1] <= g[left]:
        left -= 1
    outside = np.concatenate([g[:left], g[right + 1 :]])
    return float(db10(outside.max() / peak)) if len(outside) else float("nan")
