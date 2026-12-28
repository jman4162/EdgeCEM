"""Split an installed-array problem into domains and pick a solver for each.

The choice is made by fixed rules, not by whoever asks. Every way of splitting the problem
that this package supports is checked for validity, expected error, memory and time. The
cheapest one that meets the accuracy goal is chosen, and the others are listed with the
reason they were not. If none qualifies, the plan says so and refuses to run.

After a run, quantities the methods do not control (power balance, reciprocity of the radome
coupling, the reaction a platform sends back) are tested against limits. A result that fails
is returned as ``"suspect"``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import platform as machine
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from edgecem import planner_fixed
from edgecem.array import ArrayBehaviour, ArrayResult, FiniteArray, ScanReport
from edgecem.bundle import check_fields, clear_view, write_view
from edgecem.cad import load_mesh
from edgecem.constants import wavelength
from edgecem.fixed import FixedAntenna
from edgecem.installed import InstalledResult, _ray_origins, install
from edgecem.interop.nearfield import NearField
from edgecem.interop.touchstone import write_touchstone
from edgecem.materials import Material, material, materials_in, wall_of
from edgecem.mesh import Mesh, clearance, encloses, merge
from edgecem.methods import Method
from edgecem.mom import estimate_memory, physical_memory
from edgecem.primitives import box, cylinder, plate, sphere, strip_dipole, vivaldi
from edgecem.problem import PlatformSpec, Problem, RadomeSpec
from edgecem.radome import (
    THIN_LIMIT,
    Radome,
    RadomeResult,
    compare,
    cover,
    cover_thin,
    reflects_too_much,
    thin_sheet_error,
    wall_reflection,
)
from edgecem.results import AccuracyWarning, db10, directions, plain
from edgecem.rwg import build_rwg

MAX_MESH_TRIANGLES = 100_000
_MAX_TOTAL_TRIANGLES = 150_000


MOM = Method(
    "method of moments",
    0.2,
    "sphere series 0.01 to 0.1 dB, NEC2 arrays 0.2 dB, Bempp-cl currents 0.1%",
    ("strip dipole impedance differs from NEC2 by up to 10%; the Vivaldi feed is unchecked",),
)
SHEET = Method(
    "radome as impedance sheet inside the method of moments",
    0.3,
    "impedance sphere series 0.1 dB or better; needs a wall whose flat-panel transmission it "
    "reproduces, which is checked for each wall",
    ("polarization current normal to the wall is ignored",),
)
LOCAL_WALL = Method(
    "two-way coupled, locally flat wall",
    0.6,
    "exact layered sphere series, radius 2 to 4 wavelengths: at most 0.51 dB RMS for walls whose "
    "reflection is within the limits",
    (
        "wall locally flat and incident field locally a plane wave",
        "no waves guided in the wall",
        "changes in S smaller than about 0.01 are not resolved",
    ),
    "boresight error under domes was wrong by up to 1 degree on a 34 degree beam and 1.3 degrees "
    "on a 2x2 array's broad beam, which can exceed the true value; use it for trends, not for a "
    "pointing budget",
)
LOCAL_WALL_SMALL = replace(
    LOCAL_WALL,
    error_db=0.8,
    evidence="exact layered sphere series, radius 1.5 to 2 wavelengths: at most 0.75 dB RMS for "
    "walls whose reflection is within the limits",
)
LOCAL_WALL_OGIVE = Method(
    LOCAL_WALL.name,
    0.8,
    "full-wave thin sheets on ogives of 1.8 to 3 wavelengths base radius: insertion loss within "
    "0.6 dB for single walls and 0.5 dB for a sandwich of two sheets; worst for long shapes and "
    "dense walls",
    (*LOCAL_WALL.approximations, "the tip is sharper than the model allows for"),
    "boresight error was wrong by up to 4 degrees on a 34 degree beam, and by 33 degrees under a "
    "long ogive on a 2x2 array, whose broad beam can peak on either side; use it for trends, not "
    "for a pointing budget",
)
PO = Method(
    "one-way physical optics",
    0.7,
    "full method of moments for 2x2 and 4x4 arrays with a ground plane above aircraft 8 and 12 "
    "wavelengths long: main beam within 0.5 dB RMS and 0.8 dB at worst, scanned to 60 degrees; "
    "the ground plane must reach 0.1 wavelengths beyond the array cells",
    (
        "no edge diffraction or creeping waves, so shadowed directions are unreliable",
        "no repeated bounces in concave corners",
        "the platform does not change the antenna's S-parameters",
    ),
)
PO_OPEN = Method(
    PO.name,
    1.5,
    "full method of moments for a dipole without a ground plane, half a wavelength above an "
    "aircraft 8 wavelengths long: 1.4 dB RMS and 2.9 dB at worst within 3 dB of the peak; 3x3 "
    "dipoles with a ground plane no larger than the array: 0.8 dB RMS at 60 degrees",
    (*PO.approximations, "half the radiated power strikes the platform, so its error shows fully"),
)
JOINT = Method("method of moments together with the array", 0.0, "same matrix as the array")


@dataclass(frozen=True)
class Choice:
    """One way to split the problem, with its cost and any reasons against it."""

    solvers: dict[str, Method]
    unknowns: int
    memory_gb: float
    minutes: float
    precision: str
    objections: tuple[str, ...]

    @property
    def error_db(self) -> float:
        """Sum of the methods' errors: an upper estimate, since they need not add up."""
        return round(sum(m.error_db for m in self.solvers.values()), 3)

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible form."""
        return {
            "solvers": {k: m.name for k, m in self.solvers.items()},
            "expected_error_db": self.error_db,
            "unknowns": self.unknowns,
            "memory_gb": round(self.memory_gb, 2),
            "estimated_minutes": round(self.minutes, 2),
            "precision": self.precision,
        }


@dataclass(frozen=True)
class Plan:
    """The chosen split, or the reasons there is none."""

    problem: Problem
    choice: Choice | None
    rejected: tuple[Choice, ...]
    notes: tuple[str, ...]
    geometry: Geometry
    problem_sha256: str = ""  # of what was planned; empty if refused before reading any file

    @property
    def feasible(self) -> bool:
        """Whether some supported split meets the accuracy goal within the limits."""
        return self.choice is not None

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible form for reports and agents."""
        out: dict[str, Any] = {
            "feasible": self.feasible,
            "accuracy_goal_db": self.problem.accuracy_db,
            "geometry": self.geometry.facts,
            "notes": list(self.notes),
            "alternatives": [{**c.to_dict(), "why_not": list(c.objections)} for c in self.rejected],
        }
        if self.choice is not None:
            out["chosen"] = self.choice.to_dict()
            out["domains"] = [
                {
                    "domain": name,
                    "solver": m.name,
                    "measured_error_db": m.error_db,
                    "evidence": m.evidence,
                    "approximations": list(m.approximations),
                    **({"pointing": m.pointing} if m.pointing else {}),
                }
                for name, m in self.choice.solvers.items()
            ]
            out["couplings"] = _couplings(self.choice)
        return out


def _couplings(choice: Choice) -> list[str]:
    wall, body = choice.solvers.get("radome"), choice.solvers.get("platform")
    if "antenna" in choice.solvers:
        out = ["nothing acts back on the antenna, whose field is given"]
        if wall is not None:
            out.append("the parts of the radome act on each other, iterated to convergence")
        return out
    out = ["all array elements interact fully"]
    if wall is SHEET:
        out.append("array and radome interact fully")
    elif wall is not None:
        out.append("array and radome act on each other, iterated to convergence")
    if body is JOINT:
        out.append("array and platform interact fully")
        if wall is not None and wall is not SHEET:
            out.append("radome and platform act on each other through the same iteration")
    elif body in (PO, PO_OPEN):
        out.append("array and radome light the platform; the platform does not act back")
    return out


@dataclass
class Geometry:
    """Meshes built from a problem at its highest frequency, and distances between them."""

    array: FiniteArray | None
    radome: Radome | None
    platform: Mesh | None
    facts: dict[str, Any] = field(default_factory=dict)
    near_fields: tuple[NearField, ...] = ()  # as they were read, one for each frequency

    @property
    def materials(self) -> list[Material]:
        """The materials of the radome as they were read, whatever has become of their files."""
        return [] if self.radome is None else materials_in(self.radome.stack)


def _memory_limit_gb(p: Problem) -> float:
    return 0.5 * physical_memory() / 1e9 if p.memory_limit_gb is None else p.memory_limit_gb


def _array_triangles(problem: Problem, short: float) -> int:
    """Roughly how many triangles the elements and their ground plane need."""
    assert problem.array is not None
    a, e = problem.array, problem.array.element
    middle = wavelength(0.5 * (min(problem.frequencies_hz) + max(problem.frequencies_hz)))
    edge = 0.13 * short
    margin = _ground_margin(problem, short)
    if e.type == "vivaldi":
        length = e.length_m or 1.5 * short
        per_elem = max(24, 4 * math.ceil(a.dx_m / edge) * math.ceil(length / edge))
        arr_tris = a.nx * a.ny * per_elem
        if a.ground:
            gx, gy = a.nx * a.dx_m + 2 * margin, a.ny * a.dy_m + 2 * margin
            arr_tris += 2 * math.ceil(gx / edge) * math.ceil(gy / edge)
    else:
        length = e.length_m or 0.46 * middle
        segs = max(6, 2 * math.ceil(length / (0.12 * short)))
        arr_tris = a.nx * a.ny * 2 * segs
        if a.ground_spacing_m is not None:
            gx, gy = a.nx * a.dx_m + 2 * margin, a.ny * a.dy_m + 2 * margin
            arr_tris += 2 * math.ceil(gx / edge) * math.ceil(gy / edge)
    return int(arr_tris)


def _estimate_triangles(problem: Problem, short: float) -> dict[str, int]:
    """Cheap analytical triangle count estimates used to refuse huge problems before meshing."""
    out = {} if problem.array is None else {"array": _array_triangles(problem, short)}
    r_edge = 0.14 * short
    if problem.radome is not None:
        r = problem.radome
        if r.shape == "flat":
            assert r.size_x_m is not None
            assert r.size_y_m is not None
            out["radome"] = int(2 * math.ceil(r.size_x_m / r_edge) * math.ceil(r.size_y_m / r_edge))
        elif r.shape == "dome":
            assert r.radius_m is not None
            area = 2 * math.pi * r.radius_m**2 * (1 - math.cos(math.radians(r.half_angle_deg)))
            out["radome"] = int(max(12, math.ceil(area / (0.43 * r_edge**2))))
        else:
            assert r.radius_m is not None
            assert r.length_m is not None
            area = math.pi * r.radius_m * math.hypot(r.radius_m, r.length_m)
            out["radome"] = int(max(12, math.ceil(area / (0.43 * r_edge**2))))
    if problem.platform is not None and problem.platform.shape != "file":
        pl = problem.platform
        if pl.shape == "plate":
            assert pl.size_m is not None
            out["platform"] = int(
                2 * math.ceil(pl.size_m[0] / r_edge) * math.ceil(pl.size_m[1] / r_edge)
            )
        elif pl.shape == "box":
            assert pl.size_m is not None
            x, y, z = pl.size_m
            area = 2 * (x * y + y * z + z * x)
            out["platform"] = int(max(12, math.ceil(2 * area / r_edge**2)))
        elif pl.shape == "sphere":
            assert pl.radius_m is not None
            area = 4 * math.pi * pl.radius_m**2
            out["platform"] = int(max(20, math.ceil(area / (0.43 * r_edge**2))))
        else:
            assert pl.radius_m is not None
            assert pl.length_m is not None
            area = 2 * math.pi * pl.radius_m * (pl.length_m + pl.radius_m)
            out["platform"] = int(max(24, math.ceil(area / (0.43 * r_edge**2))))
    return out


def _pre_mesh_refusal(p: Problem, near: tuple[NearField, ...] = ()) -> Plan | None:
    """Return an infeasible Plan without building huge meshes when limits cannot be met."""
    short = wavelength(max(p.frequencies_hz))
    long = wavelength(min(p.frequencies_hz))
    est = _estimate_triangles(p, short)
    limit = _memory_limit_gb(p)
    reasons: list[str] = []
    for part, count in est.items():
        if count > MAX_MESH_TRIANGLES:
            reasons.append(
                f"{part} needs roughly {count:,} triangles at {max(p.frequencies_hz) / 1e9:g} GHz, "
                f"above the {MAX_MESH_TRIANGLES:,}-triangle meshing limit"
            )
    if p.radome is not None:
        reasons += [
            f"{m.gap(f)}; give a layer of it measured values that reach there"
            for m in _materials(p)
            for f in p.frequencies_hz
            if not m.covers(f)
        ]
    if p.array is None:
        return _refuse_fixed_early(p, near, est, reasons)
    total = sum(est.values())
    if not reasons and total > _MAX_TOTAL_TRIANGLES:
        reasons.append(
            f"problem needs roughly {total:,} triangles in total, above the "
            f"{_MAX_TOTAL_TRIANGLES:,}-triangle meshing limit"
        )
    # Conservative lower bound on unknowns for the array matrix (and joint matrix when PO cannot meet accuracy)
    arr_unknowns = int(0.8 * est["array"])
    arr_mem = estimate_memory(arr_unknowns, "mixed") / 1e9
    if arr_mem > limit:
        reasons.append(
            f"array alone has at least ~{arr_unknowns:,} unknowns needing ~{arr_mem:.1f} GB even "
            f"in mixed precision, above the limit of {limit:.1f} GB"
        )
    po_possible = p.platform is not None and (MOM.error_db + PO.error_db) <= p.accuracy_db
    if p.platform is not None and "platform" in est and not po_possible:
        joint_unknowns = int(0.8 * (est["array"] + est["platform"]))
        joint_mem = estimate_memory(joint_unknowns, "mixed") / 1e9
        if joint_mem > limit:
            reasons.append(
                f"accuracy_db={p.accuracy_db:g} rules out physical optics, and array + platform "
                f"have at least ~{joint_unknowns:,} unknowns needing ~{joint_mem:.1f} GB even in "
                f"mixed precision, above the limit of {limit:.1f} GB"
            )
    if not reasons:
        return None
    facts: dict[str, Any] = {
        "longest_wavelength_m": long,
        "shortest_wavelength_m": short,
        "elements": p.array.nx * p.array.ny,
        "estimated_triangles": est,
    }
    solvers: dict[str, Method] = {"array": MOM}
    if p.radome is not None:
        solvers["radome"] = _local_wall(p.radome, long)
    if p.platform is not None:
        solvers["platform"] = JOINT if not po_possible else PO
    rejected = Choice(
        solvers,
        int(1.2 * total),
        estimate_memory(int(1.2 * total), "mixed") / 1e9,
        0.0,
        "mixed",
        tuple(reasons),
    )
    return Plan(p, None, (rejected,), (), Geometry(None, None, None, facts))


def _refuse_fixed_early(
    p: Problem, near: tuple[NearField, ...], est: dict[str, int], reasons: list[str]
) -> Plan | None:
    """The same for an antenna whose field is given."""
    sources = planner_fixed.source_count(p, near)
    if sources > MAX_MESH_TRIANGLES:
        reasons.append(
            f"the antenna needs roughly {sources:,} point sources, above the limit of "
            f"{MAX_MESH_TRIANGLES:,}"
        )
    if p.platform is not None:
        reasons.append(
            "a platform is supported only with an array; how a given antenna field lights one has "
            "not been checked"
        )
    if not reasons:
        return None
    solvers = {"antenna": planner_fixed.antenna_method(p)}
    if p.radome is not None:
        solvers["radome"] = planner_fixed.wall_method(p.radome)
    facts: dict[str, Any] = {
        "longest_wavelength_m": wavelength(min(p.frequencies_hz)),
        "shortest_wavelength_m": wavelength(max(p.frequencies_hz)),
        "estimated_triangles": est,
        "estimated_sources": sources,
    }
    rejected = Choice(solvers, 0, 0.0, 0.0, "double", tuple(reasons))
    return Plan(p, None, (rejected,), (), Geometry(None, None, None, facts))


def build_geometry(problem: Problem, near: tuple[NearField, ...] = ()) -> Geometry:
    """Create every mesh the solvers need, sized for the highest frequency.

    ``near`` is the imported near field at each frequency, if that is the antenna.
    """
    short = wavelength(max(problem.frequencies_hz))
    long = wavelength(min(problem.frequencies_hz))
    fixed = None if problem.array is not None else planner_fixed.placement(problem, near)
    array = _build_array(problem, short) if fixed is None else fixed.array
    radome = None if problem.radome is None else _build_radome(problem.radome, 0.14 * short)
    platform = None
    if problem.platform is not None:
        platform = _build_platform(problem.platform, 0.14 * short)
        target = 0.14 * short
        while platform.max_edge > 0.2 * short and target > 0.08 * short:
            target *= 0.85  # gmsh overshoots on some edges
            platform = _build_platform(problem.platform, target)
    facts: dict[str, Any] = {
        "longest_wavelength_m": long,
        "shortest_wavelength_m": short,
    }
    if fixed is None:
        facts |= {
            "elements": array.n_elements,
            "spacing_wavelengths_at_top": [round(d / short, 3) for d in array.lattice or ()],
            "ground_margin_wavelengths": round(_ground_margin(problem, short) / long, 3),
        }
    else:
        facts |= planner_fixed.facts(problem, fixed, near, radome)
    if radome is not None and problem.radome is not None:
        optical = sum(
            np.sqrt(x.eps_r) * x.thickness for x in radome.stack.at(max(problem.frequencies_hz))
        )
        # from the face of the wall, not the middle surface that carries the mesh
        half = radome.stack.thickness / 2
        facts["radome_gap_wavelengths"] = _gap(array.mesh, radome.mesh, long, half)
        facts["radome_optical_thickness_wavelengths"] = round(float(optical / short), 4)
        widest = min(max(abs(t) for t in problem.scan.theta_deg), 85.0)
        check_up_to = max(np.pi / 3, float(np.radians(widest)))
        facts["radome_thin_sheet_error"] = round(
            max(
                thin_sheet_error(radome.stack, f, up_to=check_up_to) for f in problem.frequencies_hz
            ),
            3,
        )
        facts["radome_head_on_reflection"] = round(
            max(wall_reflection(radome.stack, f)[0] for f in problem.frequencies_hz), 3
        )
        facts["radome_reflects_too_much"] = [
            f"at {f / 1e9:g} GHz {why}"
            for f in problem.frequencies_hz
            if (why := reflects_too_much(radome.stack, f)) is not None
        ]
        facts["radome_thin_sheet_check_deg"] = round(float(np.degrees(check_up_to)), 1)
        if problem.radome.shape == "flat" and problem.array is not None:
            assert problem.radome.size_x_m is not None
            assert problem.radome.size_y_m is not None
            foot_x = float(np.ptp(array.positions[:, 0])) + problem.array.dx_m
            foot_y = float(np.ptp(array.positions[:, 1])) + problem.array.dy_m
            facts["radome_covers_array"] = bool(
                problem.radome.size_x_m >= foot_x - 1e-9
                and problem.radome.size_y_m >= foot_y - 1e-9
            )
    if platform is not None:
        size = np.sort(np.ptp(platform.vertices, axis=0))[::-1] / long
        facts["platform_gap_wavelengths"] = _gap(array.mesh, platform, long)
        facts["platform_size_wavelengths"] = [round(float(x), 2) for x in size]
        centre = _ray_origins(array).mean(axis=0)
        away = platform.vertices - centre
        polar = np.arctan2(np.hypot(away[:, 0], away[:, 1]), away[:, 2])
        facts["platform_angle_from_beam_deg"] = round(float(np.degrees(polar.min())), 1)
        unit_away = away / np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-12)
        scan_dirs = np.array(
            [
                directions(float(np.radians(t)), float(np.radians(ph)))
                for t in problem.scan.theta_deg
                for ph in problem.scan.phi_deg
            ]
        )
        cos_sep = np.clip(unit_away @ scan_dirs.T, -1.0, 1.0)
        facts["platform_beam_clearance_deg"] = round(float(np.degrees(np.arccos(cos_sep.max()))), 1)
        facts["array_bounds_m"] = _bounds(array.mesh)
        facts["platform_bounds_m"] = _bounds(platform)
        inner = [*array.mesh.port_positions, array.mesh.vertices[-1]]
        if radome is not None:
            inner.extend([radome.mesh.vertices[0], radome.mesh.vertices[-1]])
        facts["inside_platform"] = any(
            encloses(body, inner).any() for body in platform.closed_parts()
        )
        if radome is not None:
            facts["radome_to_platform_wavelengths"] = _gap(
                radome.mesh, platform, long, radome.stack.thickness / 2
            )
    return Geometry(array, radome, platform, facts, near)


def _materials(p: Problem) -> list[Material]:
    """The materials in the radome, each once."""
    names = [x.material for x in p.radome.layers if x.material] if p.radome is not None else []
    return [material(name) for name in dict.fromkeys(names)]


def _ground_margin(p: Problem, short: float) -> float:
    """How far the ground plane reaches beyond the outer cells, or 0 without one."""
    a = p.array
    assert a is not None
    backed = a.ground if a.element.type == "vivaldi" else a.ground_spacing_m is not None
    if not backed:
        return 0.0
    return 0.25 * short if a.ground_margin_m is None else a.ground_margin_m


def _bounds(m: Mesh) -> list[list[float]]:
    """Lowest and highest corner in metres."""
    ends = (m.vertices.min(axis=0), m.vertices.max(axis=0))
    return [[round(float(x), 5) for x in end] for end in ends]


def _gap(a: Mesh, b: Mesh, lam: float, less: float = 0.0) -> float:
    return round(max(clearance(a, b) - less, 0.0) / lam, 4)


def _build_array(problem: Problem, short: float) -> FiniteArray:
    assert problem.array is not None
    a, e = problem.array, problem.array.element
    middle = wavelength(0.5 * (min(problem.frequencies_hz) + max(problem.frequencies_hz)))
    margin = _ground_margin(problem, short)
    edge = 0.13 * short
    if e.type == "vivaldi":
        element = vivaldi(
            pitch=a.dx_m,
            length=e.length_m or 1.5 * short,
            mouth=e.mouth_m or 0.9 * a.dx_m,
            slot=e.slot_m or 0.04 * short,
            max_edge=edge,
        )
        array = FiniteArray.rectangular(element, a.nx, a.ny, a.dx_m, a.dy_m)
        return array.on_ground(margin, edge) if a.ground else array
    length, width = e.length_m or 0.46 * middle, e.width_m or 0.02 * middle
    if (a.nx > 1 and length >= a.dx_m) or (a.ny > 1 and width >= a.dy_m):
        raise ValueError(
            f"dipoles {length:.4g} m long and {width:.4g} m wide overlap at spacings of "
            f"{a.dx_m:g} by {a.dy_m:g} m; shorten array.element.length_m or widen the spacing"
        )
    element = strip_dipole(length, width, max(6, 2 * int(np.ceil(length / (0.12 * short)))))
    extras = []
    if a.ground_spacing_m is not None:
        size = (a.nx * a.dx_m + 2 * margin, a.ny * a.dy_m + 2 * margin)
        extras = [plate(*size, edge, "ground").translate((0, 0, -a.ground_spacing_m))]
    return FiniteArray.rectangular(element, a.nx, a.ny, a.dx_m, a.dy_m, extras)


def _build_radome(r: RadomeSpec, edge: float) -> Radome:
    stack = wall_of(r.layers)
    if r.shape == "flat":
        assert r.size_x_m
        assert r.size_y_m
        assert r.height_m is not None
        return Radome.flat(stack, r.size_x_m, r.size_y_m, r.height_m, edge)
    assert r.radius_m
    if r.shape == "dome":
        shape = Radome.dome(stack, r.radius_m, edge, float(np.radians(r.half_angle_deg)))
    else:
        assert r.length_m
        shape = Radome.ogive(stack, r.radius_m, r.length_m, edge)
    return shape.translate((0, 0, r.offset_z_m))


def _build_platform(p: PlatformSpec, edge: float) -> Mesh:
    if p.shape == "file":
        assert p.path
        return load_mesh(p.path, edge, p.unit, "platform").translate(p.center_m)
    if p.shape in ("plate", "box"):
        assert p.size_m
        x, y, z = p.size_m
        mesh = plate(x, y, edge, "platform") if p.shape == "plate" else box(x, y, z, edge)
    elif p.shape == "sphere":
        assert p.radius_m
        mesh = sphere(p.radius_m, edge)
    else:
        assert p.radius_m
        assert p.length_m
        mesh = cylinder(p.radius_m, p.length_m, edge)
        if p.axis != "z":
            mesh = mesh.rotate("y" if p.axis == "x" else "x", 90)
    return mesh.translate(p.center_m)


def plan(problem: Problem | dict[str, Any]) -> Plan:
    """Choose a solver for every domain of ``problem``."""
    p = problem if isinstance(problem, Problem) else Problem.from_dict(problem)
    near = planner_fixed.near_fields(p)
    refused = _pre_mesh_refusal(p, near)
    if refused is not None:
        return refused
    geometry = build_geometry(p, near)
    # now, because a file may change or go away later, and with the materials as they were read
    digest = problem_hash(p, geometry.materials)
    if p.array is None:
        only = _assess_fixed(p, geometry)
        fits = not only.objections
        notes = _general_notes(geometry) + tuple(planner_fixed.notes(p))
        return Plan(p, only if fits else None, () if fits else (only,), notes, geometry, digest)
    walls: list[Method | None] = [None]
    if p.radome is not None:
        walls = [_local_wall(p.radome, geometry.facts["longest_wavelength_m"]), SHEET]
    optics = PO if geometry.facts["ground_margin_wavelengths"] >= 0.1 else PO_OPEN
    bodies: list[Method | None] = [None] if geometry.platform is None else [optics, JOINT]
    choices = [_assess(p, geometry, w, b) for w, b in itertools.product(walls, bodies)]
    valid = sorted((c for c in choices if not c.objections), key=lambda c: (c.minutes, c.error_db))
    chosen = valid[0] if valid else None
    rejected = []
    for c in choices:
        if c is chosen:
            continue
        if not c.objections and chosen is not None:
            more = f"also valid, but slower ({c.minutes:.2g} min against {chosen.minutes:.2g})"
            if c.error_db < chosen.error_db:
                more += f"; set accuracy_db to {c.error_db:g} to get this more accurate one"
            c = Choice(c.solvers, c.unknowns, c.memory_gb, c.minutes, c.precision, (more,))
        rejected.append(c)
    return Plan(p, chosen, tuple(rejected), _notes(p, geometry), geometry, digest)


def _assess_fixed(p: Problem, g: Geometry) -> Choice:
    """The one way to solve an antenna whose field is given, and any reasons against it."""
    solvers = {"antenna": planner_fixed.antenna_method(p)}
    if p.radome is not None:
        solvers["radome"] = planner_fixed.wall_method(p.radome)
    against = planner_fixed.objections(p, g.facts)
    wall = 0 if g.radome is None else g.radome.mesh.n_triangles
    ports = 4 if p.aperture is not None else 1
    cases = ports * g.facts["gimbal_positions"]
    sources = planner_fixed.source_count(p, g.near_fields)
    memory = planner_fixed.memory_gb(cases, wall, sources * g.facts["gimbal_positions"])
    limit = _memory_limit_gb(p)
    if memory > limit:
        against.append(
            f"{g.facts['gimbal_positions']} gimbal positions need {memory:.1f} GB and the limit is "
            f"{limit:.1f} GB; scan fewer angles at a time"
        )
    minutes = planner_fixed.minutes(p, sources, cases, wall)
    if minutes > p.time_limit_min:
        against.append(f"about {minutes:.0f} min against a limit of {p.time_limit_min:g}")
    # unknowns: two components of the electric and of the magnetic current on each triangle
    out = Choice(solvers, 4 * wall, memory, minutes, "double", ())
    if out.error_db > p.accuracy_db:
        against.append(f"expected error {out.error_db} dB is above the goal of {p.accuracy_db} dB")
    return replace(out, objections=tuple(against))


def _assess(p: Problem, g: Geometry, wall: Method | None, body: Method | None) -> Choice:
    assert g.array is not None
    solvers = {"array": MOM}
    solvers |= {} if wall is None else {"radome": wall}
    solvers |= {} if body is None else {"platform": body}
    against: list[str] = []
    f = g.facts
    matrix = [g.array.mesh]
    if body is JOINT and g.platform is not None:
        matrix.append(g.platform)
    if wall is SHEET and g.radome is not None:
        matrix.append(g.radome.mesh)
        if f["radome_thin_sheet_error"] > THIN_LIMIT:
            deg = f.get("radome_thin_sheet_check_deg", 60.0)
            against.append(
                f"a thin sheet misses this wall's transmission by {f['radome_thin_sheet_error']} "
                f"up to {deg:g} degrees and the limit is {THIN_LIMIT}"
            )
        if f["radome_gap_wavelengths"] == 0:
            against.append("the radome touches the array")
    if wall is not None and wall is not SHEET and p.radome is not None:
        _check_local_wall(p, p.radome, f, against)
    if body in (PO, PO_OPEN):
        _check_po(f, against)
    if body is not None:
        _check_mounting(f, against)

    unknowns = sum(build_rwg(m).n for m in matrix)
    precision = "double"
    limit = _memory_limit_gb(p)
    memory = estimate_memory(unknowns, "double") / 1e9
    if memory > limit:
        precision, memory = "mixed", estimate_memory(unknowns, "mixed") / 1e9
    if memory > limit:
        against.append(
            f"{unknowns} unknowns need {memory:.1f} GB even in mixed precision and the limit "
            f"is {limit:.1f} GB"
        )
    minutes = _minutes(p, g, matrix, unknowns, wall, body, precision)
    if minutes > p.time_limit_min:
        against.append(f"about {minutes:.0f} min against a limit of {p.time_limit_min:g}")
    out = Choice(solvers, unknowns, memory, minutes, precision, ())
    if out.error_db > p.accuracy_db:
        against.append(f"expected error {out.error_db} dB is above the goal of {p.accuracy_db} dB")
    return Choice(solvers, unknowns, memory, minutes, precision, tuple(against))


def _local_wall(r: RadomeSpec, lam: float) -> Method:
    """The locally flat wall model, with the error measured for this shape and size."""
    if r.shape == "ogive":
        return LOCAL_WALL_OGIVE
    return LOCAL_WALL_SMALL if r.shape == "dome" and (r.radius_m or 0) < 2 * lam else LOCAL_WALL


def _check_local_wall(p: Problem, r: RadomeSpec, f: dict[str, Any], against: list[str]) -> None:
    if f["radome_gap_wavelengths"] < 0.5:
        against.append(
            f"the radome is {f['radome_gap_wavelengths']} wavelengths from the array; the "
            "locally flat wall model was checked down to 0.5. A larger radome, a different "
            "offset_z_m or a smaller ground_margin_m would open the gap"
        )
    radius = (r.radius_m or np.inf) / f["longest_wavelength_m"]
    least = 1.8 if r.shape == "ogive" else 1.5
    if radius < least:
        against.append(
            f"the radome's radius is {radius:.2f} wavelengths; the model was checked down to "
            f"{least:g}"
        )
    against.extend(f["radome_reflects_too_much"])
    if r.shape == "flat" and not f.get("radome_covers_array", True):
        against.append(
            "the flat radome is smaller than the array footprint; edge diffraction is not modelled"
        )
    if r.shape == "dome":
        widest = max(abs(t) for t in p.scan.theta_deg)
        if r.half_angle_deg < widest:
            against.append(
                f"the dome extends only {r.half_angle_deg:g} degrees from the axis, less than "
                f"the {widest:g}-degree scan angle, so the beam crosses its open rim"
            )


def _check_mounting(f: dict[str, Any], against: list[str]) -> None:
    if f["inside_platform"]:
        against.append(
            "the array or radome is inside the closed platform; compare array_bounds_m with "
            "platform_bounds_m and change platform.center_m"
        )
    elif f["platform_gap_wavelengths"] == 0:
        against.append(
            "the platform touches or cuts through the array. Their meshes share no edges, so a "
            "joint there would not conduct; leave a gap, which can be as small as 0.01 "
            "wavelengths for a ground plane lying on a skin"
        )
    if f.get("radome_to_platform_wavelengths", 1.0) < 0.03:
        against.append(
            "the radome touches or cuts through the platform; leave a gap of 0.03 wavelengths"
        )


def _check_po(f: dict[str, Any], against: list[str]) -> None:
    if 0 < f["platform_gap_wavelengths"] < 0.5:
        against.append(
            f"the platform is {f['platform_gap_wavelengths']} wavelengths from the array; "
            "one-way physical optics was checked down to 0.5"
        )
    if f["platform_angle_from_beam_deg"] < 75:
        against.append(
            f"the platform reaches within {f['platform_angle_from_beam_deg']} degrees of the "
            "array's forward axis; physical optics was checked only for platforms beside or "
            "behind the array"
        )
    if f.get("platform_beam_clearance_deg", 90.0) < 30:
        against.append(
            f"the platform comes within {f['platform_beam_clearance_deg']} degrees of a "
            "commanded scan beam; physical optics is unreliable when the platform blocks or "
            "fills the beam"
        )
    size = f["platform_size_wavelengths"]
    if size[0] < 3 or size[1] < 1.5:
        against.append(
            f"the platform measures {size[0]} by {size[1]} wavelengths; physical optics was "
            "checked from 3 by 1.5"
        )


def _minutes(
    p: Problem,
    g: Geometry,
    matrix: list[Mesh],
    unknowns: int,
    wall: Method | None,
    body: Method | None,
    precision: str = "double",
) -> float:
    """Rough run time, from timings on a 14-core laptop; expect a factor of two or three."""
    assert g.array is not None
    triangles = sum(m.n_triangles for m in matrix)
    ports = g.array.n_elements
    assembly = 3.5e-8 * triangles**2
    # mixed precision reassembles the matrix on each refinement step (~3 per solve, plus radome passes)
    reassemblies = 1.0
    if precision == "mixed":
        reassemblies = 3.0 + (12.0 if wall is not None and wall is not SHEET else 0.0)
    seconds = assembly * reassemblies + 5e-12 * unknowns**3
    if body is JOINT:
        arr_tris = g.array.mesh.n_triangles
        seconds += 3.5e-8 * arr_tris**2 * reassemblies
    fields = 0.0
    radiators = triangles
    if wall is not None and wall is not SHEET and g.radome is not None:
        n = g.radome.mesh.n_triangles
        radiators += n
        fields += 6 * (6 * triangles * n + n * n)
    if body in (PO, PO_OPEN) and g.platform is not None:
        n = 3 * g.platform.n_triangles
        fields += 3 * radiators * n * (2 if wall is None else 4)  # with and without the wall
        seconds += 2e-10 * ports * n * g.platform.n_triangles
        radiators += n
    planes = len(p.scan.phi_deg)
    fields += 3 * radiators * 1500 * planes
    seconds += fields * (4e-9 + 4e-10 * ports)
    return float((2 + seconds) * len(p.frequencies_hz) / 60)


def _notes(p: Problem, g: Geometry) -> tuple[str, ...]:
    assert g.array is not None
    notes = []
    top = max(p.frequencies_hz)
    widest = max(abs(t) for t in p.scan.theta_deg)
    lobes = max(
        g.array.grating_lobes(top, float(np.radians(t)), float(np.radians(ph)))
        for t in p.scan.theta_deg
        for ph in p.scan.phi_deg
    )
    if lobes:
        notes.append(
            f"the lattice lets {lobes} grating lobe(s) into real space within this scan range "
            f"at {top / 1e9:g} GHz"
        )
    a = p.array
    assert a is not None
    if a.element.type == "dipole" and a.ground_spacing_m is None:
        notes.append(
            "the dipoles have no ground plane, so they radiate up and down alike; set "
            "array.ground_spacing_m to add one"
        )
    if widest > 60:
        notes.append(
            "beams beyond 60 degrees broaden and pull away from the commanded angle on a small "
            "array; read beam_theta_deg rather than assuming the command was met"
        )
    return (*notes, *_general_notes(g))


def _general_notes(g: Geometry) -> tuple[str, ...]:
    """What to know whatever the antenna."""
    notes = []
    known = [
        m.name + (" (not stated)" if m.eps_r_error is None else f" ({100 * m.eps_r_error:.2g}%)")
        for m in g.materials
    ]
    if known:
        notes.append(
            "the expected error is that of the solvers and leaves out the uncertainty in the "
            f"permittivity of {', '.join(known)}; 'edgecem wall --tolerance' shows what it does"
        )
    return tuple(notes)


@dataclass(frozen=True)
class Outcome:
    """Results of a plan, with the solved objects kept for further use."""

    plan: Plan
    results: tuple[ArrayBehaviour, ...]
    summary: dict[str, Any]
    without_radome: tuple[ArrayBehaviour, ...] = ()  # one per frequency if there is a radome

    @property
    def status(self) -> str:
        """``"ok"``, or ``"suspect"`` when a check after the run failed."""
        return str(self.summary["status"])

    @property
    def approximate(self) -> bool:
        """Whether any part was solved by something other than a full-wave method."""
        return any(r.diagnostics.fidelity != "full-wave" for r in self.results)

    @property
    def label(self) -> str:
        """What must be said next to any number or picture taken from this run."""
        assert self.plan.choice is not None
        parts = [f"main-beam gain expected within {self.plan.choice.error_db:g} dB"]
        if self.approximate:
            rough = [
                f"{domain} by {m.name}"
                for domain, m in self.plan.choice.solvers.items()
                if m not in (MOM, SHEET, JOINT)
            ]
            parts.append(f"approximate: {', '.join(rough)}")
        if self.status == "ok":
            return "; ".join(["checks passed", *parts])
        failed = self.summary["failed_checks"]
        why = "; ".join(failed[:3]) + (f"; and {len(failed) - 3} more" if len(failed) > 3 else "")
        return f"{self.status.upper()}, do not rely on this: {why}; {'; '.join(parts)}"


def run(
    work: Plan | Problem | dict[str, Any],
    out_dir: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
    fields: bool = False,
) -> Outcome:
    """Execute a plan, check the results, and optionally write them to ``out_dir``.

    Files written: ``summary.json``, the S-parameters of an array as Touchstone, one far-field cut
    table per frequency for the first scan angle, and ``view.json`` with the arrays that pictures
    need (see :mod:`edgecem.bundle`). ``fields`` adds near fields to those, which takes longer.
    """
    work = work if isinstance(work, Plan) else plan(work)
    if work.choice is None:
        reasons = "; ".join(dict.fromkeys(r for c in work.rejected for r in c.objections))
        raise ValueError(f"no supported method fits this problem: {reasons}")
    say = progress or (lambda _: None)
    p, rows, results, bare = work.problem, [], [], []
    if fields:
        check_fields(work)  # before the long part
    for f in p.frequencies_hz:
        say(f"solving {f / 1e9:g} GHz with {work.choice.unknowns} unknowns")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", AccuracyWarning)
            solved = _solve(work, f)
        results.append(solved.full)
        if solved.without_radome is not None:
            bare.append(solved.without_radome)
        rows.append(_describe(work, solved, sorted({str(w.message) for w in caught})))
    failed = [f"{r['frequency_hz'] / 1e9:g} GHz: {c}" for r in rows for c in r["failed_checks"]]
    summary = {
        "status": "suspect" if failed else "ok",
        "failed_checks": failed,
        "plan": work.to_dict(),
        "results": rows,
        "definitions": DEFINITIONS,
        "materials": [m.to_dict() for m in work.geometry.materials],
        "problem_sha256": work.problem_sha256,
        "software": {
            "python": machine.python_version(),
            **{name: version(name) for name in ("edgecem", "numpy", "scipy", "numba")},
        },
    }
    outcome = Outcome(work, tuple(results), summary, tuple(bare))
    if out_dir is not None:
        say("writing results" + (" and near fields" if fields else ""))
        write_run(Path(out_dir), outcome, fields)
    return outcome


def problem_hash(problem: Problem, materials: Sequence[Material] | None = None) -> str:
    """SHA-256 of a problem, including the files it names and the values of its materials.

    ``materials`` are those of the radome, if they have been read already.
    """
    text = json.dumps(problem.to_dict(), sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(text.encode())
    if problem.platform is not None and problem.platform.shape == "file" and problem.platform.path:
        digest.update(Path(problem.platform.path).read_bytes())
    if problem.near_field is not None:
        digest.update(Path(problem.near_field.path).read_bytes())
    for m in (
        _materials(problem) if materials is None else materials
    ):  # a file, or a library entry that a later version may change
        digest.update(json.dumps(m.to_dict(), sort_keys=True).encode())
    return digest.hexdigest()


DEFINITIONS = {
    "realized_gain_dbi": "gain in the commanded direction, mismatch included",
    "peak_realized_gain_dbi": "highest gain within 45 degrees of the command, at beam_theta_deg",
    "accepted_fraction": "share of the incident power not reflected into the ports",
    "blind": "less than half of the incident power is accepted",
    "insertion_loss_db": "drop in peak realized gain caused by the radome, wherever the two peaks "
    "are; includes the change in match",
    "loss_at_command_db": "drop in realized gain in the commanded direction",
    "boresight_error_deg": "beam peak with the radome minus beam peak without it",
    "radome_effect": "with against without the radome; any platform is present in both",
    "platform_effect": "with against without the platform; any radome is present in both",
    "null_shift_deg": "how far the radome moves the null of the monopulse difference beams within the "
    "phi plane, positive toward larger theta; apertures only",
    "null_shift_across_deg": "the same across that plane, positive toward larger phi",
    "null_shift_error_deg": "expected error of both null shifts",
}


@dataclass(frozen=True)
class _Solved:
    """The complete problem, and the same with one part left out."""

    full: ArrayBehaviour
    without_radome: ArrayBehaviour | None
    without_platform: ArrayBehaviour | None


def _release_lu(result: ArrayBehaviour | None) -> None:
    """Free dense LU factorizations inside a finished result while keeping patterns and S."""
    if result is None:
        return
    if isinstance(result, InstalledResult):
        _release_lu(result.antenna)
    elif isinstance(result, RadomeResult):
        result.bare.system.release_factorization()
    elif isinstance(result, ArrayResult):
        result.system.release_factorization()


def _solve(work: Plan, frequency: float) -> _Solved:
    assert work.choice is not None
    p, g = work.problem, work.geometry
    if p.array is None:
        return _Solved(*planner_fixed.solve(p, g.near_fields, g.radome, frequency), None)
    assert g.array is not None
    wall, body = work.choice.solvers.get("radome"), work.choice.solvers.get("platform")
    z0 = p.array.z0_ohm
    options: dict[str, Any] = {
        "precision": work.choice.precision,
        "memory_limit": _memory_limit_gb(p) * 1e9,
    }

    def covered(array: FiniteArray, bare: ArrayResult) -> ArrayBehaviour:
        if wall is None:
            return bare
        assert g.radome is not None
        if wall is SHEET:
            return cover_thin(array, g.radome, frequency, z0, **options)
        return cover(bare, g.radome)

    alone = g.array.solve(frequency, z0, **options)
    plain = covered(g.array, alone)
    if body is None:
        _release_lu(plain)
        _release_lu(alone)
        return _Solved(plain, None if wall is None else alone, None)
    assert g.platform is not None
    if body is JOINT:
        _release_lu(plain)
        _release_lu(alone)
        both = replace(g.array, mesh=merge(g.array.mesh, g.platform))
        bare = both.solve(frequency, z0, **options)
        full_joint = covered(both, bare)
        _release_lu(full_joint)
        _release_lu(bare)
        return _Solved(full_joint, None if wall is None else bare, plain)
    full = install(plain, g.platform)
    without_radome = None if wall is None else install(alone, g.platform)
    _release_lu(full)
    _release_lu(without_radome)
    _release_lu(plain)
    _release_lu(alone)
    return _Solved(full, without_radome, plain)


def _describe(work: Plan, solved: _Solved, caught: list[str]) -> dict[str, Any]:
    p, full = work.problem, solved.full
    balance = full.power_balance()
    failed = []
    wall = work.geometry.radome
    lossless = wall is None or all(x.loss_tangent == 0 for x in wall.stack.at(full.frequency))
    # full-wave balances to a fraction of a percent; PO and the wall model do not conserve exactly
    slack = 0.02
    coupled = isinstance(full, FixedAntenna) and full.wall is not None
    slack += 0.03 if coupled or isinstance(_inner(full), RadomeResult) else 0.0
    slack += 0.08 if isinstance(full, InstalledResult) else 0.0
    if not np.all(np.isfinite(balance)):
        failed.append("power balance is non-finite (NaN or infinite accepted/radiated power)")
    elif balance.min() < 0:
        failed.append(
            f"negative power balance ({balance.min():.3f}): S-parameters are non-passive (|S| > 1)"
        )
    elif balance.max() > 1 + slack or (lossless and balance.min() < 1 - slack):
        failed.append(
            f"radiated power is {balance.min():.3f} to {balance.max():.3f} of the accepted "
            f"power, outside 1 +/- {slack:.2f}"
        )
    details = full.diagnostics.details
    last_change = float(details.get("radome_last_change", 0.0))
    if not math.isfinite(last_change) or last_change > 1e-2:
        failed.append("the radome iteration did not converge")
    # exact reciprocity is not built in; valid cases stayed below 0.01
    asym = float(details.get("radome_s_asymmetry", 0.0))
    if not math.isfinite(asym) or asym > 0.03:
        failed.append(f"the radome's effect on S departs from reciprocity by up to {asym:.3f}")
    grazing = float(details.get("radome_grazing_fraction", 0.0))
    if not math.isfinite(grazing) or grazing > 0.3:
        failed.append("over 30% of the power meets the radome beyond 70 degrees incidence")
    reaction = float(details.get("platform_reaction", 0.0))
    if not math.isfinite(reaction) or reaction > 0.1:
        failed.append(
            f"the platform would change S by up to {reaction:.2f}, which "
            "one-way physical optics leaves out; lower accuracy_db to force the full method"
        )
    if isinstance(full, InstalledResult):
        lit = float(details.get("platform_lit_fraction", 1.0))
        if not math.isfinite(lit) or lit <= 0.0:
            failed.append(
                "no part of the platform was lit by physical optics; check placement and normals"
            )
    scans = [full.scan(p.scan.theta_deg, ph) for ph in p.scan.phi_deg]
    caught = list(caught)
    for scan in scans:
        if scan.blind.any():
            angles = ", ".join(f"{t:g}" for t in scan.theta[scan.blind])
            caught.append(
                f"more than half of the power is reflected at theta {angles} in the phi "
                f"{scan.phi:g} plane"
            )
    radome_effect = None
    if solved.without_radome is not None:
        assert work.choice is not None
        radome_method = work.choice.solvers["radome"]
        reliable = radome_method is SHEET  # solved in full, unlike the locally flat wall
        radome_effect = []
        for ph in p.scan.phi_deg:
            item = compare(solved.without_radome, full, p.scan.theta_deg, ph).to_dict()
            item["boresight_error_reliable"] = reliable
            bare = solved.without_radome
            if (
                isinstance(bare, FixedAntenna)
                and isinstance(full, FixedAntenna)
                and "difference_x" in bare.combine
            ):
                assert p.radome is not None
                shape = p.radome.shape
                for beam in item["scan"]:
                    beam |= planner_fixed.null_shifts(shape, bare, full, beam["theta_deg"], ph)
            if radome_method.pointing:
                item["pointing_note"] = radome_method.pointing
            radome_effect.append(item)
        if radome_method.pointing:
            caught.append(f"pointing: {radome_method.pointing}")
    row: dict[str, Any] = {
        "frequency_hz": full.frequency,
        "failed_checks": failed,
        "warnings": caught,
        "power_balance": [
            float(balance.min()) if np.isfinite(balance.min()) else None,
            float(balance.max()) if np.isfinite(balance.max()) else None,
        ],
        "scans": [scan.to_dict() for scan in scans],
        "diagnostics": full.diagnostics.to_dict(),
    }
    if radome_effect is not None:
        row["radome_effect"] = radome_effect
    if solved.without_platform is not None:
        before = [solved.without_platform.scan(p.scan.theta_deg, ph) for ph in p.scan.phi_deg]
        row["platform_effect"] = [_difference(a, b) for a, b in zip(before, scans, strict=True)]
    return row


def _difference(before: ScanReport, after: ScanReport) -> dict[str, Any]:
    columns = {
        "gain_change_db": after.realized_gain - before.realized_gain,
        "peak_gain_change_db": after.peak_realized_gain - before.peak_realized_gain,
        "beam_shift_deg": after.beam_theta - before.beam_theta,
    }
    rows: list[dict[str, float | None]] = []
    for i, t in enumerate(after.theta):
        row: dict[str, float | None] = {"theta_deg": float(t)}
        row |= {k: float(v[i]) if np.isfinite(v[i]) else None for k, v in columns.items()}
        rows.append(row)
    return {"phi_deg": after.phi, "scan": rows}


def _inner(result: ArrayBehaviour) -> ArrayBehaviour:
    return result.antenna if isinstance(result, InstalledResult) else result


def write_run(folder: Path, outcome: Outcome, fields: bool = False) -> list[str]:
    """Write every file listed in :func:`run` and return their paths."""
    files = write_results(folder, outcome) + write_view(folder, outcome, fields)
    _write_summary(folder, outcome.summary, files)
    return files


def write_results(folder: Path, outcome: Outcome) -> list[str]:
    """Write the numbers of a run, without what pictures need, and return the paths.

    The view of an earlier run in the same folder is removed, since it no longer applies.
    """
    p, results, summary = outcome.plan.problem, outcome.results, outcome.summary
    folder.mkdir(parents=True, exist_ok=True)
    # first, so that a run stopped halfway leaves no old summary beside new files
    (folder / "summary.json").unlink(missing_ok=True)
    clear_view(folder)
    files = []
    if p.array is not None:  # a given field has no feed, so it has no S-parameters
        order = np.argsort(p.frequencies_hz)
        s = np.stack([results[i].s for i in order])
        f = np.array(p.frequencies_hz)[order]
        files.append(
            write_touchstone(folder / "array", f, s, p.array.z0_ohm, "EdgeCEM array S-parameters")
        )
    short_names = [f"farfield_{r.frequency / 1e9:.6g}GHz.csv" for r in results]
    fmt = "{:.12g}" if len(set(short_names)) < len(short_names) else "{:.6g}"
    for result in results:
        path = folder / f"farfield_{fmt.format(result.frequency / 1e9)}GHz.csv"
        _write_cut(path, p, result)
        files.append(path)
    problem_path = folder / "problem.json"
    problem_path.write_text(json.dumps(p.to_dict(), indent=2) + "\n")
    files.append(problem_path)
    paths = [str(x) for x in [*files, folder / "summary.json"]]
    _write_summary(folder, summary, paths)
    return paths


def _write_summary(folder: Path, summary: dict[str, Any], files: list[str]) -> None:
    summary["files"] = files
    text = json.dumps(plain(summary), indent=2, allow_nan=False)
    (folder / "summary.json").write_text(text + "\n")


def _write_cut(path: Path, p: Problem, result: ArrayBehaviour) -> None:
    """Realized gain over the sphere for the first scan angle, as theta, phi, dBi rows."""
    th, ph = np.arange(0, 181, 2.0), np.arange(0, 360, 5.0)
    weights = result.steering_weights(
        float(np.radians(p.scan.theta_deg[0])), float(np.radians(p.scan.phi_deg[0]))
    )
    gain = result.patterns(np.radians(th), np.radians(ph)).combine(weights).realized_gain
    tt, pp = np.meshgrid(th, ph, indexing="ij")
    table = np.column_stack([tt.ravel(), pp.ravel(), db10(gain).ravel()])
    with path.open("w", encoding="ascii") as out:
        out.write(f"# source: EdgeCEM realized gain\n# frequency_hz: {result.frequency:.9g}\n")
        out.write(f"# steered_theta_deg: {p.scan.theta_deg[0]:g}\n")
        out.write(f"# steered_phi_deg: {p.scan.phi_deg[0]:g}\n")
        out.write("theta_deg,phi_deg,gain_dB\n")
        np.savetxt(out, table, delimiter=",", fmt="%.4f")
