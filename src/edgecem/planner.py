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

import itertools
import json
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from edgecem.array import ArrayBehaviour, ArrayResult, FiniteArray, ScanReport
from edgecem.cad import load_mesh
from edgecem.constants import wavelength
from edgecem.installed import InstalledResult, install
from edgecem.interop.touchstone import write_touchstone
from edgecem.layers import Layer, LayerStack
from edgecem.mesh import Mesh, clearance, encloses, merge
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
    thin_sheet_error,
)
from edgecem.results import AccuracyWarning, db10
from edgecem.rwg import build_rwg


@dataclass(frozen=True)
class Method:
    """A solver and what was measured about it. ``error_db`` is for the main-beam gain."""

    name: str
    error_db: float
    evidence: str
    approximations: tuple[str, ...] = ()
    pointing: str = ""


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
    0.5,
    "exact layered sphere series: 0.01 to 0.43 dB RMS",
    (
        "wall locally flat and incident field locally a plane wave",
        "no waves guided in the wall",
        "changes in S smaller than about 0.01 are not resolved",
    ),
    "boresight error within 0.2 degrees RMS of the full-wave sheet on low-contrast domes (34 "
    "degree beam), and 0.8 degrees RMS on denser ones",
)
LOCAL_WALL_OGIVE = Method(
    LOCAL_WALL.name,
    0.8,
    "full-wave thin sheets on ogives of 1.8 to 3 wavelengths base radius: insertion loss within "
    "0.6 dB for single walls and 0.3 dB for a sandwich of two sheets; worst for long shapes and "
    "dense walls",
    (*LOCAL_WALL.approximations, "the tip is sharper than the model allows for"),
    "boresight error was wrong by up to 4 degrees on a 34 degree beam in the cases checked; use "
    "it for trends, not for a pointing budget",
)
PO = Method(
    "one-way physical optics",
    0.7,
    "full method of moments for 2x2 and 4x4 arrays with a ground plane above aircraft 8 and 12 "
    "wavelengths long: main beam within 0.5 dB RMS and 0.8 dB at worst, scanned to 60 degrees; "
    "the ground plane must reach 0.1 wavelengths beyond the array cells",
    (
        "no edge diffraction or creeping waves, so shadowed directions are unreliable",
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

    array: FiniteArray
    radome: Radome | None
    platform: Mesh | None
    facts: dict[str, Any] = field(default_factory=dict)


def build_geometry(problem: Problem) -> Geometry:
    """Create every mesh the solvers need, sized for the highest frequency."""
    short = wavelength(max(problem.frequencies_hz))
    long = wavelength(min(problem.frequencies_hz))
    array = _build_array(problem, short)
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
        "elements": array.n_elements,
        "spacing_wavelengths_at_top": [round(d / short, 3) for d in array.lattice or ()],
        "ground_margin_wavelengths": round(_ground_margin(problem, short) / long, 3),
    }
    if radome is not None:
        optical = sum(np.sqrt(x.eps_r) * x.thickness for x in radome.stack.layers)
        # from the face of the wall, not the middle surface that carries the mesh
        half = radome.stack.thickness / 2
        facts["radome_gap_wavelengths"] = _gap(array.mesh, radome.mesh, long, half)
        facts["radome_optical_thickness_wavelengths"] = round(float(optical / short), 4)
        facts["radome_thin_sheet_error"] = round(
            max(thin_sheet_error(radome.stack, f) for f in problem.frequencies_hz), 3
        )
    if platform is not None:
        size = np.sort(np.ptp(platform.vertices, axis=0))[::-1] / long
        facts["platform_gap_wavelengths"] = _gap(array.mesh, platform, long)
        facts["platform_size_wavelengths"] = [round(float(x), 2) for x in size]
        centre = [*array.positions[:, :2].mean(axis=0), array.mesh.vertices[:, 2].max()]
        away = platform.vertices - centre
        polar = np.arctan2(np.hypot(away[:, 0], away[:, 1]), away[:, 2])
        facts["platform_angle_from_beam_deg"] = round(float(np.degrees(polar.min())), 1)
        facts["array_bounds_m"] = _bounds(array.mesh)
        facts["platform_bounds_m"] = _bounds(platform)
        inner = [*array.mesh.port_positions, array.mesh.vertices[-1]]
        if radome is not None:
            inner.append(radome.mesh.vertices[0])
        facts["inside_platform"] = platform.is_closed and bool(encloses(platform, inner).any())
        if radome is not None:
            facts["radome_to_platform_wavelengths"] = _gap(
                radome.mesh, platform, long, radome.stack.thickness / 2
            )
    return Geometry(array, radome, platform, facts)


def _ground_margin(p: Problem, short: float) -> float:
    """How far the ground plane reaches beyond the outer cells, or 0 without one."""
    a = p.array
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
    element = strip_dipole(length, width, max(6, 2 * int(np.ceil(length / (0.12 * short)))))
    extras = []
    if a.ground_spacing_m is not None:
        size = (a.nx * a.dx_m + 2 * margin, a.ny * a.dy_m + 2 * margin)
        extras = [plate(*size, edge, "ground").translate((0, 0, -a.ground_spacing_m))]
    return FiniteArray.rectangular(element, a.nx, a.ny, a.dx_m, a.dy_m, extras)


def _build_radome(r: RadomeSpec, edge: float) -> Radome:
    stack = LayerStack([Layer(x.thickness_m, x.eps_r, x.loss_tangent) for x in r.layers])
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
    geometry = build_geometry(p)
    walls: list[Method | None] = [None]
    if p.radome is not None:
        walls = [LOCAL_WALL_OGIVE if p.radome.shape == "ogive" else LOCAL_WALL, SHEET]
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
    return Plan(p, chosen, tuple(rejected), _notes(p, geometry), geometry)


def _assess(p: Problem, g: Geometry, wall: Method | None, body: Method | None) -> Choice:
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
            against.append(
                f"a thin sheet misses this wall's transmission by {f['radome_thin_sheet_error']} "
                f"and the limit is {THIN_LIMIT}"
            )
        if f["radome_gap_wavelengths"] == 0:
            against.append("the radome touches the array")
    if wall is not None and wall is not SHEET and p.radome is not None:
        _check_local_wall(p.radome, f, against)
    if body in (PO, PO_OPEN):
        _check_po(f, against)
    if body is not None:
        _check_mounting(f, against)

    unknowns = sum(build_rwg(m).n for m in matrix)
    precision = "double"
    limit = p.memory_limit_gb or 0.5 * physical_memory() / 1e9
    memory = estimate_memory(unknowns, "double") / 1e9
    if memory > limit:
        precision, memory = "mixed", estimate_memory(unknowns, "mixed") / 1e9
    if memory > limit:
        against.append(
            f"{unknowns} unknowns need {memory:.1f} GB even in mixed precision and the limit "
            f"is {limit:.1f} GB"
        )
    minutes = _minutes(p, g, matrix, unknowns, wall, body)
    if minutes > p.time_limit_min:
        against.append(f"about {minutes:.0f} min against a limit of {p.time_limit_min:g}")
    out = Choice(solvers, unknowns, memory, minutes, precision, ())
    if out.error_db > p.accuracy_db:
        against.append(f"expected error {out.error_db} dB is above the goal of {p.accuracy_db} dB")
    return Choice(solvers, unknowns, memory, minutes, precision, tuple(against))


def _check_local_wall(r: RadomeSpec, f: dict[str, Any], against: list[str]) -> None:
    if f["radome_gap_wavelengths"] < 0.5:
        against.append(
            f"the radome is {f['radome_gap_wavelengths']} wavelengths from the array; the "
            "locally flat wall model was checked down to 0.5. A larger radome, a different "
            "offset_z_m or a smaller ground_margin_m would open the gap"
        )
    radius = (r.radius_m or np.inf) / f["longest_wavelength_m"]
    if radius < 1.5:
        against.append(
            f"the radome's radius is {radius:.2f} wavelengths; the model was checked down to 1.5"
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
) -> float:
    """Rough run time, from timings on a 14-core laptop; expect a factor of two or three."""
    triangles = sum(m.n_triangles for m in matrix)
    ports = g.array.n_elements
    seconds = 3.5e-8 * triangles**2 + 5e-12 * unknowns**3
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
    return tuple(notes)


@dataclass(frozen=True)
class Outcome:
    """Results of a plan, with the solved objects kept for further use."""

    plan: Plan
    results: tuple[ArrayBehaviour, ...]
    summary: dict[str, Any]

    @property
    def status(self) -> str:
        """``"ok"``, or ``"suspect"`` when a check after the run failed."""
        return str(self.summary["status"])


def run(
    work: Plan | Problem | dict[str, Any],
    out_dir: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> Outcome:
    """Execute a plan, check the results, and optionally write them to ``out_dir``.

    Files written: ``summary.json``, the S-parameters as Touchstone, and one far-field cut
    table per frequency for the first scan angle.
    """
    work = work if isinstance(work, Plan) else plan(work)
    if work.choice is None:
        reasons = "; ".join(dict.fromkeys(r for c in work.rejected for r in c.objections))
        raise ValueError(f"no supported method fits this problem: {reasons}")
    say = progress or (lambda _: None)
    p, rows, results = work.problem, [], []
    for f in p.frequencies_hz:
        say(f"solving {f / 1e9:g} GHz with {work.choice.unknowns} unknowns")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", AccuracyWarning)
            solved = _solve(work, f)
        results.append(solved.full)
        rows.append(_describe(work, solved, sorted({str(w.message) for w in caught})))
    failed = [f"{r['frequency_hz'] / 1e9:g} GHz: {c}" for r in rows for c in r["failed_checks"]]
    summary = {
        "status": "suspect" if failed else "ok",
        "failed_checks": failed,
        "plan": work.to_dict(),
        "results": rows,
        "definitions": DEFINITIONS,
    }
    outcome = Outcome(work, tuple(results), summary)
    if out_dir is not None:
        summary["files"] = write_results(Path(out_dir), outcome)
    return outcome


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
}


@dataclass(frozen=True)
class _Solved:
    """The complete problem, and the same with one part left out."""

    full: ArrayBehaviour
    without_radome: ArrayBehaviour | None
    without_platform: ArrayBehaviour | None


def _solve(work: Plan, frequency: float) -> _Solved:
    assert work.choice is not None
    p, g = work.problem, work.geometry
    wall, body = work.choice.solvers.get("radome"), work.choice.solvers.get("platform")
    z0, options = p.array.z0_ohm, {"precision": work.choice.precision}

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
        return _Solved(plain, None if wall is None else alone, None)
    assert g.platform is not None
    if body is JOINT:
        both = replace(g.array, mesh=merge(g.array.mesh, g.platform))
        bare = both.solve(frequency, z0, **options)
        return _Solved(covered(both, bare), None if wall is None else bare, plain)
    full = install(plain, g.platform)
    return _Solved(full, None if wall is None else install(alone, g.platform), plain)


def _describe(work: Plan, solved: _Solved, caught: list[str]) -> dict[str, Any]:
    p, full = work.problem, solved.full
    balance = full.power_balance()
    failed = []
    lossless = p.radome is None or all(x.loss_tangent == 0 for x in p.radome.layers)
    # full-wave balances to a fraction of a percent; PO and the wall model do not conserve exactly
    slack = 0.02
    slack += 0.03 if isinstance(_inner(full), RadomeResult) else 0.0
    slack += 0.08 if isinstance(full, InstalledResult) else 0.0
    if balance.max() > 1 + slack or (lossless and balance.min() < 1 - slack):
        failed.append(
            f"radiated power is {balance.min():.3f} to {balance.max():.3f} of the accepted "
            f"power, outside 1 +/- {slack:.2f}"
        )
    details = full.diagnostics.details
    if details.get("radome_last_change", 0) > 1e-2:
        failed.append("the array-radome iteration did not converge")
    # exact reciprocity is not built in; valid cases stayed below 0.01
    if details.get("radome_s_asymmetry", 0) > 0.03:
        failed.append(
            f"the radome's effect on S departs from reciprocity by up to "
            f"{details['radome_s_asymmetry']:.3f}"
        )
    if details.get("radome_grazing_fraction", 0) > 0.3:
        failed.append("over 30% of the power meets the radome beyond 70 degrees incidence")
    if details.get("platform_reaction", 0) > 0.1:
        failed.append(
            f"the platform would change S by up to {details['platform_reaction']:.2f}, which "
            "one-way physical optics leaves out; lower accuracy_db to force the full method"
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
    row: dict[str, Any] = {
        "frequency_hz": full.frequency,
        "failed_checks": failed,
        "warnings": caught,
        "power_balance": [float(balance.min()), float(balance.max())],
        "scans": [scan.to_dict() for scan in scans],
        "diagnostics": full.diagnostics.to_dict(),
    }
    if solved.without_radome is not None:
        row["radome_effect"] = [
            compare(solved.without_radome, full, p.scan.theta_deg, ph).to_dict()
            for ph in p.scan.phi_deg
        ]
        assert work.choice is not None
        if work.choice.solvers["radome"].pointing:
            caught.append(f"pointing: {work.choice.solvers['radome'].pointing}")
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


def write_results(folder: Path, outcome: Outcome) -> list[str]:
    """Write the files listed in :func:`run` and return their paths."""
    p, results, summary = outcome.plan.problem, outcome.results, outcome.summary
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    order = np.argsort(p.frequencies_hz)
    s = np.stack([results[i].s for i in order])
    f = np.array(p.frequencies_hz)[order]
    files.append(
        write_touchstone(folder / "array", f, s, p.array.z0_ohm, "EdgeCEM array S-parameters")
    )
    for result in results:
        path = folder / f"farfield_{result.frequency / 1e9:.6g}GHz.csv"
        _write_cut(path, p, result)
        files.append(path)
    files.append(folder / "problem.json")
    files[-1].write_text(json.dumps(p.to_dict(), indent=2) + "\n")
    files.append(folder / "summary.json")
    files[-1].write_text(json.dumps(summary, indent=2) + "\n")
    return [str(x) for x in files]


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
