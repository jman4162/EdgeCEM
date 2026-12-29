"""What a run saves for viewers: meshes, embedded patterns, wall maps and near fields.

``view.json`` describes raw little-endian arrays under ``view/``. It repeats the status, the
expected error and whether the method is approximate, because a picture travels further than the
summary it came from. :func:`load_view` refuses a view without those labels, one that belongs to
another run, and one that names files outside its own folder.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Self

import numpy as np
from numpy.typing import NDArray

from edgecem.array import ArrayBehaviour
from edgecem.fields import (
    FieldPlane,
    FieldSlice,
    check_solids,
    default_extent,
    element_offsets,
    field_plane,
)
from edgecem.fixed import FixedAntenna
from edgecem.layers import LayerStack
from edgecem.materials import MaterialLayer
from edgecem.mesh import Mesh
from edgecem.radome import wall_map
from edgecem.results import db10

if TYPE_CHECKING:
    from edgecem.planner import Outcome

VERSION = 1
MAX_FIELDS = 512  # near fields in one run; each takes up to a megabyte and a second or more
MAX_BEAMS = 64  # beams with their own wall map; each can take a megabyte
_WEAK = 1e-12  # share of the peak power density below which a field component is left out
_NAME = "view.json"
_FOLDER = "view"
_OWN_FILES = re.compile(r"(meshes|wall)\.bin|(patterns|walls|planes)_\d+\.bin")
_OWN_PICTURES = re.compile(
    r"[a-z]+(_[a-z]+)?_[^_]+GHz_theta[^_]+_phi[^_]+\.png"
)  # as render names them
_DTYPES = ("<f4", "<f8", "<u4", "<c8")
_LABELS: dict[str, type | tuple[type, ...]] = {
    "status": str,
    "label": str,
    "expected_error_db": (int, float),
    "approximate": bool,
    "failed_checks": list,
}
CONVENTION = {
    "time": "exp(+j omega t)",
    "phasors": "peak; the field at an instant is Re(phasor exp(+j omega t))",
    "units": "SI; angles in radians except in names ending _deg",
    "far_field": "E(r) = F exp(-j k r) / r, F in volts, phase at the global origin",
    "port_wave": "an incident wave a carries |a|^2 / 2 watts",
    "planes": "E is the sum over offsets (s, z) of exp(-j k (s sin(theta) + z cos(theta))) / "
    "sqrt(n_ports) times basis; components along the plane (u), along z (v) and across it (v x u)",
    "steering": "a_n = exp(-j k position_n . direction) / sqrt(number of ports)",
    "beams": "if present, the antenna is turned and not steered: each beam listed there drives "
    "the port it names with 1 and no other, and there are no beams in between. Triangles of the "
    "antenna's mesh with that port as their tag show it there, and a plane belongs to one theta_deg",
    "complex": "pairs of real and imaginary parts",
    "cuts": "signed theta; negative values lie on the far side, and unit vectors turn with it",
    "missing": "NaN marks places where the solver has no trustworthy field",
}
_NOTES = (
    "The expected error is for the main-beam gain. Near fields and wall maps have no stated error.",
    "EdgeCEM has been compared with exact solutions and other solvers, not with a measurement.",
)


class _Blob:
    """Appends arrays to one binary file and returns how to find each of them."""

    def __init__(self, folder: Path, name: str) -> None:
        self.name = f"{_FOLDER}/{name}"
        self.path = folder / _FOLDER / name
        self._file: BinaryIO | None = None
        self._offset = 0

    def __enter__(self) -> Self:
        self._file = self.path.open("wb")
        return self

    def __exit__(self, *_: object) -> None:
        assert self._file is not None
        self._file.close()

    def add(self, values: NDArray[Any], dtype: str) -> dict[str, Any]:
        assert self._file is not None
        data = np.ascontiguousarray(values, dtype=np.dtype(dtype)).tobytes()
        entry = {
            "file": self.name,
            "offset": self._offset,
            "dtype": dtype,
            "shape": list(values.shape),
        }
        padding = -len(data) % 8  # keeps every array aligned for typed arrays in a browser
        self._file.write(data + b"\0" * padding)
        self._offset += len(data) + padding
        return entry


def clear_view(folder: Path) -> None:
    """Remove the view, report and pictures of an earlier run, and nothing that others wrote.

    A picture stays if someone chose its name.
    """
    (folder / _NAME).unlink(missing_ok=True)
    for path in folder.glob("*.png"):
        if (
            _OWN_PICTURES.fullmatch(path.name)
            and path.is_file()
            and b"tEXtSoftware\0EdgeCEM" in path.read_bytes()
        ):
            path.unlink()
    page = folder / "report.html"
    if page.is_file() and b'"kind":"edgecem-payload"' in page.read_bytes():
        page.unlink()
    inner = folder / _FOLDER
    if inner.is_symlink():
        raise ValueError(f"{inner} is a link; the view must be stored in the run folder itself")
    if inner.is_dir():
        for path in inner.iterdir():
            if _OWN_FILES.fullmatch(path.name):
                path.unlink()


def write_view(folder: str | Path, outcome: Outcome, fields: bool = False) -> list[str]:
    """Write ``view.json`` and its arrays, and return their paths.

    Meshes, embedded patterns and wall maps are always written. ``fields`` adds near fields in
    every scan plane, with and without the radome, from which any beam in that plane can be added
    up. That can take longer than the solution itself.
    """
    folder = Path(folder)
    problem, geometry = outcome.plan.problem, outcome.plan.geometry
    choice = outcome.plan.choice
    assert choice is not None
    assert geometry.array is not None
    beams = [(t, p) for p in problem.scan.phi_deg for t in problem.scan.theta_deg]
    if fields:
        check_fields(outcome.plan)
    folder.mkdir(parents=True, exist_ok=True)
    clear_view(folder)
    (folder / _FOLDER).mkdir(exist_ok=True)

    notes: list[str] = list(_NOTES)
    files = []
    with _Blob(folder, "meshes.bin") as blob:
        meshes = _store(blob, geometry_meshes(geometry))
    files.append(blob.path)
    if geometry.radome is not None and len(beams) > MAX_BEAMS:
        notes.append(f"No wall maps: {len(beams)} beams were scanned, the limit is {MAX_BEAMS}.")

    rows = []
    for i, full in enumerate(outcome.results):
        cases: dict[str, ArrayBehaviour] = {"bare": full}
        if geometry.radome is not None:
            cases = {"covered": full, "bare": outcome.without_radome[i]}
        row: dict[str, Any] = {"frequency_hz": full.frequency, "wall_maps": [], "planes": []}
        with _Blob(folder, f"patterns_{i}.bin") as blob:
            row["patterns"] = {k: _patterns(blob, r, beams) for k, r in cases.items()}
        files.append(blob.path)
        if geometry.radome is not None and len(beams) <= MAX_BEAMS:
            with _Blob(folder, f"walls_{i}.bin") as blob:
                for theta, phi in beams:
                    t, p = math.radians(theta), math.radians(phi)
                    if isinstance(full, FixedAntenna):
                        m = full.wall_map(t, p)
                    else:
                        m = wall_map(full, full.steering_weights(t, p), geometry.radome)
                    entry: dict[str, Any] = {"theta_deg": theta, "phi_deg": phi}
                    for name in ("incidence_deg", "power_density", "loss_db", "phase_deg"):
                        entry[name] = blob.add(getattr(m, name), "<f4")
                    row["wall_maps"].append(entry)
            files.append(blob.path)
        if fields:
            with _Blob(folder, f"planes_{i}.bin") as blob:
                for phi in dict.fromkeys(problem.scan.phi_deg):
                    if isinstance(full, FixedAntenna):  # it moves, so each beam has its own mask
                        for theta in dict.fromkeys(problem.scan.theta_deg):
                            at = (math.radians(theta), math.radians(phi))
                            turned = {k: _fixed(r).one_beam(*at) for k, r in cases.items()}
                            saved = _planes(blob, turned, geometry, phi)
                            row["planes"] += [{"theta_deg": theta, **x} for x in saved]
                    else:
                        row["planes"] += _planes(blob, cases, geometry, phi)
            files.append(blob.path)
        rows.append(row)

    view = {
        "kind": "edgecem-view",
        "version": VERSION,
        "status": outcome.status,
        "label": outcome.label,
        "expected_error_db": choice.error_db,
        "approximate": outcome.approximate,
        "failed_checks": outcome.summary["failed_checks"],
        "notes": notes,
        "problem_sha256": outcome.summary["problem_sha256"],
        "software": outcome.summary["software"],
        "convention": CONVENTION,
        "scan": {"theta_deg": problem.scan.theta_deg, "phi_deg": problem.scan.phi_deg},
        "meshes": meshes,
        "frequencies": rows,
    }
    first = outcome.results[0]
    if isinstance(first, FixedAntenna):
        view["beams"] = [
            {
                "theta_deg": t,
                "phi_deg": p,
                "port": first.beams.index(first.beam(math.radians(t), math.radians(p))),
            }
            for t, p in beams
        ]
    if geometry.radome is not None:
        with _Blob(folder, "wall.bin") as blob:
            view["wall"] = _store(blob, wall_loss(geometry.radome.stack, problem.frequencies_hz))
        files.append(blob.path)
    # last, and in one step, so a reader never finds a description of files that are not there
    path = folder / _NAME
    draft = folder / f".{_NAME}.part"
    draft.write_text(json.dumps(view, indent=1, allow_nan=False) + "\n")
    draft.replace(path)
    return [str(path), *(str(f) for f in files)]


def check_fields(work: Any) -> None:
    """Refuse near fields that a plan's run could not save, before the long part.

    ``work`` is an :class:`edgecem.planner.Plan`.
    """
    p, geometry = work.problem, work.geometry
    fields = 0
    for phi in dict.fromkeys(p.scan.phi_deg):
        default_extent(_framed(geometry), max(p.frequencies_hz), phi)
        fields += (
            len(dict.fromkeys(p.scan.theta_deg))
            if p.array is None
            else len(element_offsets(geometry.array.positions, phi)[0])
        )
    fields *= len(p.frequencies_hz) * (1 if geometry.radome is None else 2)
    if fields > MAX_FIELDS:
        raise ValueError(
            f"near fields for every plane and frequency of this problem take {fields} fields, and "
            f"the limit is {MAX_FIELDS}; scan fewer phi planes or frequencies"
        )
    if geometry.platform is not None:
        check_solids(geometry.platform.closed_parts())


def _fixed(result: ArrayBehaviour) -> FixedAntenna:
    assert isinstance(result, FixedAntenna)
    return result


def _framed(geometry: Any) -> list[Mesh]:
    """What a picture must hold: not the platform, which may be far larger than the antenna."""
    return [geometry.array.mesh] + ([] if geometry.radome is None else [geometry.radome.mesh])


def load_view(folder: str | Path) -> dict[str, Any]:
    """Read ``view.json`` with every array loaded in place of its description."""
    folder = Path(folder)
    view = json.loads((folder / _NAME).read_text())
    if not isinstance(view, dict) or view.get("kind") != "edgecem-view":
        raise ValueError(f"{folder / _NAME} is not an EdgeCEM view")
    if view.get("version") != VERSION:
        raise ValueError(
            f"view version {view.get('version')!r} is not the version {VERSION} this release reads"
        )
    check_labels(view)
    summary = folder / "summary.json"
    if summary.is_file():
        ran = json.loads(summary.read_text())
        same = ("problem_sha256", "status")
        if any(ran.get(k) != view.get(k) for k in same):
            raise ValueError("view.json belongs to a different run than summary.json")
    loaded: dict[str, Any] = _load(view, folder)
    return loaded


def check_labels(what: dict[str, Any]) -> None:
    """Refuse a result that does not state its status, expected error and approximations."""
    for name, kind in _LABELS.items():
        value = what.get(name)
        if not isinstance(value, kind) or (name == "label" and not str(value).strip()):
            raise ValueError(f"the view does not state {name}, so it must not be shown")


def _load(node: Any, folder: Path) -> Any:
    if isinstance(node, dict):
        if {"file", "dtype", "shape", "offset"} <= node.keys():
            return _array(node, folder)
        return {k: _load(v, folder) for k, v in node.items()}
    if isinstance(node, list):
        return [_load(v, folder) for v in node]
    return node


def _array(entry: dict[str, Any], folder: Path) -> NDArray[Any]:
    root = (folder / _FOLDER).resolve()
    path = (folder / str(entry["file"])).resolve()
    if not path.is_relative_to(root) or not root.is_relative_to(folder.resolve()):
        raise ValueError(f"the view names {entry['file']!r}, which is outside its folder")
    dtype, shape, offset = entry["dtype"], entry["shape"], entry["offset"]
    whole = [offset, *shape] if isinstance(shape, list) else [None]
    if dtype not in _DTYPES or not all(type(n) is int and n >= 0 for n in whole):
        raise ValueError(f"the view describes an array in {entry['file']!r} that cannot be read")
    count = math.prod(shape)
    if offset + count * np.dtype(dtype).itemsize > path.stat().st_size:
        raise ValueError(f"{entry['file']!r} is shorter than the size the view states")
    out: NDArray[Any] = np.fromfile(path, dtype=dtype, count=count, offset=offset).reshape(shape)
    return out


def geometry_meshes(geometry: Any) -> dict[str, Any]:
    """Meshes of a :class:`edgecem.planner.Geometry` as a viewer needs them, in metres."""
    parts = {
        "array": geometry.array.mesh if geometry.array else None,
        "radome": geometry.radome.mesh if geometry.radome else None,
        "platform": geometry.platform,
    }
    out: dict[str, Any] = {
        k: {
            "vertices": m.vertices.astype("f4"),
            "triangles": m.triangles.astype("u4"),
            "tags": m.tags.astype("u4"),
            "regions": list(m.regions),
        }
        for k, m in parts.items()
        if m is not None
    }
    if geometry.radome is not None:
        stack = geometry.radome.stack
        out["radome"]["thickness_m"] = stack.thickness
        out["radome"]["layers"] = [
            {
                "thickness_m": x.thickness,
                "eps_r": x.eps_r,
                "loss_tangent": x.loss_tangent,
                "material": x.name or None,
            }
            for x in stack.at(299792458.0 / geometry.facts["shortest_wavelength_m"])
        ]
    return out


def _store(blob: _Blob, node: Any) -> Any:
    """Copy nested dictionaries with every array moved to the file."""
    if isinstance(node, dict):
        return {k: _store(blob, v) for k, v in node.items()}
    return blob.add(node, f"<{node.dtype.str[1:]}") if isinstance(node, np.ndarray) else node


def _patterns(
    blob: _Blob, result: ArrayBehaviour, beams: list[tuple[float, float]]
) -> dict[str, Any]:
    if isinstance(result, FixedAntenna):
        result = result.summed()
    p = result.patterns(np.radians(np.arange(0, 181, 2.0)), np.radians(np.arange(0, 360, 5.0)))
    along = np.arange(-180, 181, 1.0)
    cuts = []
    for phi in dict.fromkeys(p for _, p in beams):  # every scan plane, in finer steps
        f = result.embedded_field(np.radians(along), np.full(len(along), np.radians(phi)))
        cuts.append(
            {
                "phi_deg": phi,
                "theta_deg": blob.add(along, "<f8"),
                "f_theta": blob.add(f[:, 0].T, "<c8"),
                "f_phi": blob.add(f[:, 1].T, "<c8"),
            }
        )
    return {
        "theta": blob.add(p.theta, "<f8"),
        "phi": blob.add(p.phi, "<f8"),
        "positions": blob.add(result.array.positions, "<f8"),
        "s": blob.add(p.s, "<c8"),
        "f_theta": blob.add(p.f_theta, "<c8"),
        "f_phi": blob.add(p.f_phi, "<c8"),
        "cuts": cuts,
    }


def _planes(
    blob: _Blob, cases: Mapping[str, ArrayBehaviour], geometry: Any, phi_deg: float
) -> list[dict[str, Any]]:
    out = []
    extent = default_extent(_framed(geometry), next(iter(cases.values())).frequency, phi_deg)
    for case, result in cases.items():
        p = field_plane(
            result,
            phi_deg,
            radome=geometry.radome if case == "covered" else None,
            platform=geometry.platform,
            extent=extent,  # the same samples with and without a radome
        )
        axes = {"across": np.cross(p.v, p.u), "u": p.u, "v": p.v}
        parts = {name: p.basis @ axis for name, axis in axes.items()}
        peaks = {name: float(np.nanmax(np.abs(x) ** 2, initial=0.0)) for name, x in parts.items()}
        kept = [name for name in axes if peaks[name] > _WEAK * max(peaks.values())]
        out.append(
            {
                "phi_deg": phi_deg,
                "case": case,
                "u": p.u.tolist(),
                "v": p.v.tolist(),
                "a": blob.add(p.a, "<f8"),
                "b": blob.add(p.b, "<f8"),
                "offsets": blob.add(p.offsets, "<f8"),
                "n_ports": p.n_ports,
                "margin_m": p.margin,
                "components": kept,
                "basis": blob.add(np.stack([parts[name] for name in kept], axis=1), "<c8"),
            }
        )
    return out


def plane_beam(plane: dict[str, Any], frequency: float, theta_deg: float) -> FieldSlice:
    """The field of one beam, added up from a plane that :func:`load_view` returned."""
    if abs(plane.get("theta_deg", theta_deg) - theta_deg) > 1e-6:
        raise ValueError(f"this plane holds the beam at theta {plane['theta_deg']:g} only")
    u, v = np.array(plane["u"]), np.array(plane["v"])
    axes = {"across": np.cross(v, u), "u": u, "v": v}
    basis = sum(
        plane["basis"][:, i, ..., None] * axes[name] for i, name in enumerate(plane["components"])
    )
    return FieldPlane(
        frequency,
        plane["phi_deg"],
        np.zeros(3),
        u,
        v,
        plane["a"],
        plane["b"],
        plane["offsets"],
        plane["n_ports"],
        np.asarray(basis, dtype=complex),
        np.isfinite(plane["basis"][0, 0]),
        plane["margin_m"],
    ).beam(theta_deg)


def wall_loss(stack: LayerStack, frequencies: Sequence[float]) -> dict[str, NDArray[Any]]:
    """Loss of the flat wall over angle and over a band wider than ``frequencies``.

    The band stops where the data of a material in the wall stops.
    """
    angles = np.arange(0, 86, 1.0)
    low, high = 0.6 * min(frequencies), 1.4 * max(frequencies)
    for x in stack.layers:
        if isinstance(x, MaterialLayer):
            low, high = max(low, x.material.low_hz), min(high, x.material.high_hz)
    if not low < high:  # known at one frequency, whose values then stand for a sliver around it
        stack = LayerStack(stack.at(frequencies[0]))
        low, high = 0.999 * frequencies[0], 1.001 * frequencies[0]
    band = np.linspace(low, high, 101)
    cos = np.cos(np.radians(angles))
    waves = [stack.response(float(f), cos) for f in band]
    return {
        "incidence_deg": angles,
        "frequency_hz": band,
        "loss_te_db": np.stack([-db10(np.abs(w.t_te) ** 2) for w in waves]).astype("f4"),
        "loss_tm_db": np.stack([-db10(np.abs(w.t_tm) ** 2) for w in waves]).astype("f4"),
    }
