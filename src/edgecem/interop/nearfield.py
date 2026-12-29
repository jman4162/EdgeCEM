"""Antennas known by their electric and magnetic field on a closed surface around them.

The field may come from another solver or from a measurement. The CSV format has one row for each
sample point and frequency, in SI units, with peak phasors and ``exp(+j omega t)``::

    # anything after a hash is a comment
    frequency_hz,x_m,y_m,z_m,nx,ny,nz,area_m2,ex_re,ex_im,ey_re,ey_im,ez_re,ez_im,hx_re,hx_im,hy_re,hy_im,hz_re,hz_im

``n`` is the unit normal that points away from the antenna and ``area_m2`` the part of the surface
that the point stands for. The surface must be closed and convex, with samples a quarter of a
wavelength apart or closer. The antenna faces +z.

:meth:`NearField.check` needs no other data to find most mistakes. The currents that stand for a
correct field radiate nothing toward the inside of the surface. They do if E or H has the wrong
sign or scale, or if the samples are too far apart. Phases for ``exp(-j omega t)`` leave little
inside a large smooth surface, so the check also turns every phase around and compares: the right
convention leaves less. A scale that is wrong for both fields alike cannot be seen this way, so the
radiated power is reported for a person to judge.
"""

from __future__ import annotations

import hashlib
import itertools
import os
import re
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from edgecem.constants import ETA0, wavelength, wavenumber
from edgecem.fixed import FixedAntenna
from edgecem.mesh import Mesh
from edgecem.results import AccuracyWarning, ComplexArray, Diagnostics, FloatArray, directions
from edgecem.sources import PointSources, huygens_source

COLUMNS = (
    "frequency_hz,x_m,y_m,z_m,nx,ny,nz,area_m2,ex_re,ex_im,ey_re,ey_im,ez_re,ez_im,"
    "hx_re,hx_im,hy_re,hy_im,hz_re,hz_im"
)
INSIDE_LIMIT = 0.05  # field left inside, as a share of the field on the surface
CLEAR = 2.0  # how much more the opposite time convention must leave inside to be ruled out
_POWER_LIMIT = 0.05  # difference between power through the surface and power radiated
MAX_ROWS = 400_000  # in one file, over all frequencies
_CHECKED: dict[str, dict[str, float]] = {}  # the last few answers of NearField.check
_LENGTHS = {
    "m": 1.0, "meter": 1.0, "cm": 1e-2, "mm": 1e-3, "um": 1e-6, "nm": 1e-9,
    "ft": 0.3048, "in": 0.0254, "mil": 2.54e-5, "uin": 2.54e-8,
}  # fmt: skip
_FREQUENCIES = {"hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9, "thz": 1e12}
_ANGLES = {"rad": 1.0, "deg": np.pi / 180}


@dataclass(frozen=True)
class NearField:
    """E and H at points of a closed surface around an antenna, at one frequency.

    ``points`` and outward unit ``normals`` have shape (n, 3), ``area`` (n,), and the peak phasors
    ``e`` and ``h`` (n, 3).
    """

    frequency: float
    points: FloatArray
    normals: FloatArray
    area: FloatArray
    e: ComplexArray
    h: ComplexArray
    name: str = field(default="near field", compare=False)

    def __post_init__(self) -> None:
        """Reject values that cannot be a field on a surface."""
        n = len(self.points)
        shapes = {"points": (n, 3), "normals": (n, 3), "area": (n,), "e": (n, 3), "h": (n, 3)}
        for key, shape in shapes.items():
            kind = complex if key in "eh" else float
            value = np.ascontiguousarray(getattr(self, key), dtype=kind)
            if value.shape != shape:
                raise ValueError(f"{self.name}: {key} must have shape {shape}, got {value.shape}")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{self.name}: {key} holds a value that is not finite")
            object.__setattr__(self, key, value)
        if n < 8:
            raise ValueError(f"{self.name}: a closed surface needs more than {n} points")
        if not (np.isfinite(self.frequency) and self.frequency > 0):
            raise ValueError(f"{self.name}: the frequency must be positive")
        if self.area.min() <= 0:
            raise ValueError(f"{self.name}: every area must be positive")
        if np.abs(np.linalg.norm(self.normals, axis=1) - 1).max() > 1e-3:
            raise ValueError(f"{self.name}: the normals must have length 1")
        if not (np.any(self.e) and np.any(self.h)):
            raise ValueError(f"{self.name}: E and H are both needed, and one of them is zero")

    @classmethod
    def from_huygens(cls, data: Any, frequency: float, name: str = "near field") -> NearField:
        """From EdgeFEM's ``HuygensSurfaceData``, or anything with the same attributes."""
        return cls(frequency, data.r, data.n, np.ravel(data.area), data.E_tan, data.H_tan, name)

    @property
    def power(self) -> float:
        """Power that flows out through the surface, in watts."""
        flow = 0.5 * np.real(np.cross(self.e, np.conj(self.h)))
        return float(np.sum(self.area * np.sum(flow * self.normals, axis=1)))

    def currents(self) -> PointSources:
        """Equivalent currents, with the strength that the data has."""
        return huygens_source(self.points, self.normals, self.e, self.h, self.area)

    def outline(self) -> Mesh:
        """The convex surface around the points, for distances and pictures."""
        return enclosing([self])

    def check(self) -> dict[str, float]:
        """Test that this is the field of an antenna inside the surface; refuse it if not.

        Returns the power through the surface and the power that the equivalent currents radiate,
        in watts, the field they leave inside, as a share of the field on the surface, and how many
        times more the opposite time convention would leave. If that is below :data:`CLEAR`, the
        data does not tell which convention it has; far below 1, it has the wrong one. Two more describe
        the beam in degrees: how far from z it points, and its half-power width where it is widest.

        It keeps to one thread, so it may run beside a solve, and remembers the last few answers.
        """
        digest = hashlib.sha256(repr((self.name, self.frequency)).encode())
        for x in (self.points, self.normals, self.area, self.e, self.h):
            digest.update(x.tobytes())
        key = digest.hexdigest()
        facts = _CHECKED.get(key)
        if facts is None:
            facts = _CHECKED[key] = self._check()
            for old in list(_CHECKED)[:-16]:
                _CHECKED.pop(old, None)
        return dict(facts)

    def _check(self) -> dict[str, float]:
        total = float(self.area.sum())
        if np.linalg.norm(self.area @ self.normals) > 0.02 * total:
            self._refuse(
                "the surface is not closed: its normals times areas do not add up to zero. A side is "
                "missing, or some normals point inward"
            )
        middle = self.area @ self.points / total
        spread = self.points - middle
        if np.sum(self.area * np.sum(spread * self.normals, axis=1)) <= 0:
            self._refuse("the normals point inward; they must point away from the antenna")
        some = self.points[:: max(1, len(self.points) // 2000)]
        highest = np.full(len(some), -np.inf)
        facets = _hull(self.points, self.name).equations
        for few in np.array_split(facets, len(facets) // 1000 + 1):  # 130,000 on a fine sphere
            highest = np.maximum(highest, (some @ few[:, :3].T + few[:, 3]).max(axis=1))
        depth = -highest
        if depth.max() > 0.05 * np.ptp(self.points, axis=0).max():
            self._refuse("the surface is not convex, so points lie well inside its outline")
        if self.power <= 0:
            self._refuse("power flows into the surface; E or H has the wrong sign")
        k, source = wavenumber(self.frequency), self.currents()
        chosen = spread[:: max(1, len(spread) // 60)]
        inside = middle + np.concatenate([0 * chosen[:1], 0.25 * chosen, 0.5 * chosen])
        on = np.sqrt(np.sum(self.area[:, None] * np.abs(self.e) ** 2) / total)

        def left(currents: PointSources) -> float:
            e, _ = currents.fields(k, np.ascontiguousarray(inside), alone=True)
            return float(np.sqrt(np.mean(np.sum(np.abs(e[:, :, 0]) ** 2, axis=1))) / on)

        share = left(source)
        turned = left(PointSources(source.points, source.jdl.conj(), source.mdl.conj()))
        theta, phi, weight, intensity = source.all_around(k, alone=True)
        radiated = float(weight @ intensity[:, 0])
        facts = {
            "power_through_surface_w": self.power,
            "radiated_power_w": radiated,
            "field_left_inside": share,
            "opposite_convention_leaves_times": turned / max(share, 1e-300),
        }
        if CLEAR * turned < share and turned <= INSIDE_LIMIT:
            self._refuse(
                f"with every phase turned around, its currents leave {turned:.2%} of the surface "
                f"field inside, against {share:.2%} as it is. So the phases look like those for "
                "exp(-j omega t); change the sign of every imaginary part"
            )
        if share > INSIDE_LIMIT:
            size = [np.sqrt(self.area @ np.sum(np.abs(x) ** 2, axis=1)) for x in (self.e, self.h)]
            self._refuse(
                f"its currents leave {share:.0%} of the surface field inside, where a correct field "
                f"leaves none; the limit is {INSIDE_LIMIT:.0%}. Likely causes: samples more "
                "than a quarter of a wavelength apart, a surface too close around the antenna for "
                "them, or wrong units of E or H, whose ratio is "
                f"{size[0] / size[1]:.3g} ohms here and near 377 for most antennas"
            )
        if abs(radiated / self.power - 1) > _POWER_LIMIT:
            self._refuse(
                f"{self.power:.3g} W flow through the surface but its currents radiate "
                f"{radiated:.3g} W; the areas or the samples do not fit the field"
            )
        f_z = source.far_field(k, [0.0], [0.0], alone=True)
        on_axis = sum(float(np.abs(x[0, 0]) ** 2) for x in f_z) / (2 * ETA0)
        top = int(np.argmax(intensity[:, 0]))
        off = 0.0 if on_axis >= intensity[top, 0] else float(theta[top])
        azimuth = float(phi[top]) if off else 0.0
        ahead, up = directions(off, azimuth), directions(off + np.pi / 2, azimuth)
        turns = np.radians(np.arange(0, 180, 15))
        planes = [np.cos(a) * up + np.sin(a) * np.cross(ahead, up) for a in turns]
        widths = [source.beamwidth(k, ahead, u, alone=True) for u in planes]
        return facts | {
            "beam_points_off_z_deg": float(np.degrees(off)),
            "widest_beamwidth_deg": float(np.degrees(max(widths))),
        }

    def _refuse(self, why: str) -> NoReturn:
        raise ValueError(f"{self.name} at {self.frequency / 1e9:g} GHz: {why}")


def enclosing(data: Sequence[NearField]) -> Mesh:
    """The convex surface around the points of every entry, for distances and pictures."""
    hull = _hull(np.concatenate([d.points for d in data]), data[0].name)
    mesh = Mesh(hull.points[hull.vertices], _renumber(hull), regions=("near field",))
    limit = 0.3 * wavelength(max(d.frequency for d in data))
    while mesh.max_edge > limit:
        mesh = _split(mesh, limit)
    return mesh.oriented_outward()


def _hull(points: FloatArray, name: str) -> ConvexHull:
    grid = 1e-6 * float(np.ptp(points, axis=0).max())  # points at a pole are one point
    distinct = np.unique(np.round(points / grid), axis=0) * grid
    try:
        return ConvexHull(distinct)
    except QhullError as error:
        raise ValueError(f"{name}: the points do not enclose a volume") from error


def near_field_antenna(
    data: NearField, pointing: Sequence[tuple[float, float]] = ((0.0, 0.0),), arm: float = 0.0
) -> FixedAntenna:
    """An antenna on a gimbal that radiates the given field, with one port and a sum beam only.

    The field is scaled so that the antenna radiates half a watt. Realized gain is therefore its
    directivity: what the antenna loses to heat or mismatch is not in the data.
    """
    facts = data.check()
    notes = []
    if facts["opposite_convention_leaves_times"] < CLEAR:
        notes.append(
            f"{data.name} does not tell whether its phases are for exp(+j omega t), which is taken "
            "for granted here; finer samples or a surface closer to the antenna would"
        )
        warnings.warn(notes[-1], AccuracyWarning, stacklevel=2)
    source = data.currents()
    source = source.combine([np.sqrt(0.5 / facts["radiated_power_w"])])
    return FixedAntenna.on_gimbal(
        source,
        data.outline(),
        data.frequency,
        pointing,
        {"sum": np.ones(1, dtype=complex)},
        Diagnostics(
            "imported near field",
            "given",
            approximations=(
                "the field on the surface around the antenna is given",
                "waves that come back pass through the antenna",
            ),
            warnings=tuple(notes),
            details=dict(facts),
        ),
        float(np.sqrt(data.area.max())),
        arm,
    )


def read_csv(path: str | Path) -> list[NearField]:
    """Every frequency in a file, in the order in which each first appears."""
    path = Path(path)
    rows, header = [], ""
    with path.open(encoding="utf-8-sig") as file:
        for number, raw in enumerate(file, 1):
            line = raw.strip().rstrip(",")
            if not line or line.lstrip('"').startswith("#"):
                continue
            if not header:
                header = line.replace(" ", "")
                if header != COLUMNS:
                    raise ValueError(f"{path.name} must start with the columns {COLUMNS}")
                continue
            try:
                row = [float(x) for x in line.split(",")]
            except ValueError as error:
                raise ValueError(f"{path.name} line {number} holds more than numbers") from error
            if len(row) != 20:
                raise ValueError(f"{path.name} line {number} has {len(row)} values, not 20")
            rows.append(row)
            if len(rows) > MAX_ROWS:
                raise ValueError(f"{path.name} has more than {MAX_ROWS:,} rows")
    if not rows:
        raise ValueError(f"{path.name} has no rows")
    table = np.array(rows)
    out = []
    for f in dict.fromkeys(table[:, 0]):
        t = table[table[:, 0] == f]
        e, h = (t[:, a : a + 6 : 2] + 1j * t[:, a + 1 : a + 7 : 2] for a in (8, 14))
        out.append(NearField(float(f), t[:, 1:4], t[:, 4:7], t[:, 7], e, h, path.name))
    return out


def write_csv(path: str | Path, data: NearField | Iterable[NearField], comment: str = "") -> Path:
    """Write one or more frequencies in the format that :func:`read_csv` reads.

    A file of that name is replaced only once the new one is complete. More than ``MAX_ROWS`` rows are
    refused, because :func:`read_csv` would refuse them.
    """
    path = Path(path)
    data = [data] if isinstance(data, NearField) else list(data)
    rows = sum(len(d.points) for d in data)
    if rows > MAX_ROWS:
        raise ValueError(
            f"{path.name} would have {rows:,} rows and a problem can name a file of up to {MAX_ROWS:,}; "
            "write fewer frequencies or coarser samples"
        )
    unfinished = path.with_name(f".{path.name}.{os.getpid()}")
    try:
        with unfinished.open("w", encoding="ascii", errors="replace") as out:
            out.writelines(f"# {line}\n" for line in comment.splitlines())
            out.write("# peak phasors, exp(+j omega t), SI units\n" + COLUMNS + "\n")
            for d in data:
                parts = [np.stack([v.real, v.imag], axis=2).reshape(len(v), 6) for v in (d.e, d.h)]
                first = np.full((len(d.points), 1), d.frequency)
                table = np.hstack([first, d.points, d.normals, d.area[:, None], *parts])
                np.savetxt(out, table, delimiter=",", fmt="%.10g")
        unfinished.replace(path)
    finally:
        unfinished.unlink(missing_ok=True)
    return path


def at_frequency(data: Sequence[NearField], frequency: float) -> NearField:
    """The entry for one frequency."""
    for d in data:
        if abs(d.frequency - frequency) <= 1e-6 * frequency:
            return d
    have = ", ".join(f"{d.frequency / 1e9:g}" for d in data)
    raise ValueError(f"{data[0].name} has no field at {frequency / 1e9:g} GHz; it has {have} GHz")


# ------------------------------------------------------------------ HFSS near-field description


def read_hfss(path: str | Path) -> list[NearField]:
    """Read an Ansys near-field description, ``.and``, with the ``.nfd`` files beside it.

    This follows the format that Ansys publishes in its help for HFSS. That text does not say
    where on the surface the samples lie, or what the time convention is; the first is worked out
    from the samples and :meth:`NearField.check` finds out about the second. Supported are a box
    with cartesian and a sphere with spherical components, with both E and H. No file written by
    HFSS itself has been read yet.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    header = _block(text, "NearFieldHeader", path.name)
    facts = {k.lower(): v for k, v in re.findall(r"(\w+)\s*=\s*['\"]([^'\"]*)['\"]", header)}
    shape = facts.get("geometry", "").strip().lower()
    natural = {"box": "cartesian", "sphere": "spherical"}
    if shape not in natural:
        raise ValueError(f"{path.name}: geometry {shape!r} is not a box or a sphere")
    if facts.get("fcoords", natural[shape]).strip().lower() != natural[shape]:
        raise ValueError(f"{path.name}: a {shape} needs {natural[shape]} components")
    if facts.get("fields", "EH").strip().upper() != "EH":
        raise ValueError(f"{path.name}: both E and H are needed")
    axes = (
        3 if shape == "box" else 2
    )  # coordinates in a row; those of a sphere leave out its radius
    centre = np.array(_lengths(facts.get("center", ""), 3, "center", path.name))
    blocks: dict[float, list[FloatArray]] = {}
    calls = re.findall(r"FreqData\(([^)]*)\)", _block(text, "NearFieldData", path.name))
    for call in calls:
        first, *names = re.findall(r"['\"]([^'\"]*)['\"]", call)
        wanted = 0.0 if first.strip() == "0" else _quantity(first, _FREQUENCIES, path.name)
        if len(names) not in (1, 2):
            raise ValueError(f"{path.name}: FreqData needs one or two file names")
        tables = [_read_nfd(path.parent, n, axes) for n in names]
        for f in tables[0]:
            if wanted == 0.0 or abs(f - wanted) <= 1e-6 * wanted:
                if any(f not in t for t in tables):
                    raise ValueError(f"{path.name}: the files for E and H differ in frequency")
                if wanted != 0.0 or f not in blocks:
                    blocks[f] = [t[f] for t in tables]
    if not blocks:
        raise ValueError(f"{path.name} names no field at a frequency that its files have")
    out = []
    for f, parts in sorted(blocks.items()):
        table = parts[0] if len(parts) == 1 else np.hstack([parts[0], parts[1][:, axes:]])
        same = all(np.allclose(p[:, :axes], table[:, :axes]) for p in parts)
        if table.shape[1] != axes + 12 or not same:
            raise ValueError(f"{path.name}: E and H are needed at the same points")
        where, eh = table[:, :axes], table[:, axes::2] + 1j * table[:, axes + 1 :: 2]
        if shape == "box":
            size = np.array(_lengths(facts.get("size", ""), 3, "size", path.name))
            pick, normals, area = _box_faces(where - centre, size, path.name)
            points, vectors = where[pick], eh[pick].reshape(-1, 2, 3)
        else:
            radius = _lengths(facts.get("radius", ""), 1, "radius", path.name)[0]
            pick, area = _sphere_cells(where, path.name)
            unit = _spherical_axes(where[pick, 0], where[pick, 1])
            normals, area = unit[:, 0], area * radius**2
            points = centre + radius * normals
            vectors = np.einsum("nfc,ncx->nfx", eh[pick].reshape(-1, 2, 3), unit)
        e, h = np.asarray(vectors, dtype=complex).transpose(1, 0, 2)
        out.append(NearField(f, points, normals, area, e, h, path.name))
    return out


def _block(text: str, name: str, where: str) -> str:
    found = re.search(rf"\$begin\s+'{name}\s*'(.*?)\$end\s+'{name}\s*'", text, re.DOTALL)
    if found is None:
        raise ValueError(f"{where} has no block {name}")
    return found[1]


def _quantity(text: str, units: dict[str, float], where: str, bare: float | None = None) -> float:
    found = re.fullmatch(r"\s*([-+]?[\d.]+(?:[eE][-+]?\d+)?)\s*([a-zA-Z]*)\s*", text)
    unit = found[2].lower() if found else ""
    if found is None or (unit not in units and (unit or bare is None)):
        raise ValueError(f"{where}: cannot read {text.strip()!r}")
    return float(found[1]) * (units[unit] if unit else float(bare or 1.0))


def _lengths(text: str, count: int, key: str, where: str) -> list[float]:
    out = [_quantity(x, _LENGTHS, where, 1.0) for x in text.split(",") if x.strip()]
    if len(out) != count:
        raise ValueError(f"{where}: {key} needs {count} lengths")
    return out


def _read_nfd(folder: Path, name: str, axes: int) -> dict[float, FloatArray]:
    """Coordinates and real numbers of each frequency in one file, without the index column."""
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError(f"{name!r} must be the name of a file in the same folder")
    source = (folder / name).resolve()
    if source.parent != folder.resolve():
        raise ValueError(f"{name!r} is a link to a file in another folder")
    text = source.read_text(encoding="utf-8-sig")
    text = re.sub(r"\n\s*\\", " ", text)  # a row that goes on in the next line
    out: dict[float, list[list[float]]] = {}
    rows: list[list[float]] | None = None
    for line in text.splitlines():
        words = [w for w in re.split(r"[,\s]+", line.strip()) if w]
        if not words or words[0].startswith("#") or words[0].lower() == "frequencies":
            continue
        if words[0].lower() == "frequency":
            rows = out.setdefault(_quantity(words[1], _FREQUENCIES, name, 1.0), [])
            continue
        if rows is None or len(words) not in (axes + 7, axes + 13):
            raise ValueError(f"{name}: a row needs an index, {axes} coordinates and the fields")
        units = _LENGTHS | _ANGLES
        rows.append([_quantity(w, units, name, 1.0) for w in words[1:]])
    if not out or any(len({len(r) for r in v}) != 1 for v in out.values()):
        raise ValueError(f"{name} has no field, or rows of different lengths")
    return {f: np.array(v) for f, v in out.items()}


def _cells(values: FloatArray, low: float, high: float) -> FloatArray:
    """Borders halfway between sorted values, and at both ends."""
    return np.concatenate([[low], (values[1:] + values[:-1]) / 2, [high]])


def _box_faces(p: FloatArray, size: FloatArray, where: str) -> tuple[Any, FloatArray, FloatArray]:
    """Which sample stands for which part of each face. One on an edge serves two faces."""
    half, close = size / 2, 1e-4 * size.max()
    picks, normals, areas = [], [], []
    for axis, side in itertools.product(range(3), (-1, 1)):
        at = np.flatnonzero(np.abs(p[:, axis] - side * half[axis]) < close)
        u, v = (a for a in range(3) if a != axis)
        lines = [np.unique(np.round(p[at, a] / close).astype(np.int64)) for a in (u, v)]
        number = [
            np.searchsorted(x, np.round(p[at, a] / close))
            for x, a in zip(lines, (u, v), strict=True)
        ]
        _, first = np.unique(number[0] * max(len(lines[1]), 1) + number[1], return_index=True)
        if len(first) != len(lines[0]) * len(lines[1]) or min(map(len, lines)) < 2:
            raise ValueError(
                f"{where}: the samples on the {'+' if side > 0 else '-'}{'xyz'[axis]} face do not form a "
                "full grid; 'size' must be the full extent of the box"
            )
        widths = []
        for x, a in zip(lines, (u, v), strict=True):
            width = np.diff(_cells(np.asarray(x * close, dtype=float), -half[a], half[a]))
            gap = float(np.diff(x).max()) * close  # more than that beside a border is a gap
            if width.min() < -close or max(width[0], width[-1]) > 1.01 * gap + close:
                raise ValueError(f"{where}: the samples do not reach from edge to edge of the box")
            widths.append(np.maximum(width, 0))
        area = widths[0][number[0][first]] * widths[1][number[1][first]]
        used = area > 0
        picks.append(at[first][used])
        areas.append(area[used])
        normal = np.zeros((int(used.sum()), 3))
        normal[:, axis] = side
        normals.append(normal)
    return np.concatenate(picks), np.concatenate(normals), np.concatenate(areas)


def _sphere_cells(angles: FloatArray, where: str) -> tuple[Any, FloatArray]:
    """Samples of a full grid over theta and phi, and the solid angle each stands for."""
    step = 1e-6
    theta, phi = angles[:, 0], np.mod(angles[:, 1] + step / 2, 2 * np.pi) - step / 2
    t, p = (np.unique(np.round(x / step).astype(np.int64)) for x in (theta, phi))
    row, column = (
        np.searchsorted(t, np.round(theta / step)),
        np.searchsorted(p, np.round(phi / step)),
    )
    _, first = np.unique(row * len(p) + column, return_index=True)
    if len(first) != len(t) * len(p) or min(len(t), len(p)) < 3:
        raise ValueError(f"{where}: the samples do not form a full grid over the sphere")
    rings = -np.diff(np.cos(_cells(np.asarray(t * step, dtype=float), 0.0, np.pi)))
    turn = p * step
    ahead = np.diff(np.append(turn, turn[0] + 2 * np.pi))
    arcs = (ahead + np.roll(ahead, 1)) / 2
    return first, rings[row[first]] * arcs[column[first]]


def _spherical_axes(theta: FloatArray, phi: FloatArray) -> FloatArray:
    """Unit vectors along r, theta and phi, shape (n, 3, 3)."""
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    rows = [[st * cp, st * sp, ct], [ct * cp, ct * sp, -st], [-sp, cp, 0 * sp]]
    out: FloatArray = np.moveaxis(np.array(rows), 2, 0)
    return out


def _renumber(hull: ConvexHull) -> Any:
    number = np.zeros(hull.points.shape[0], dtype=np.int64)
    number[hull.vertices] = np.arange(len(hull.vertices))
    return number[hull.simplices]


def _split(mesh: Mesh, limit: float) -> Mesh:
    """Cut every edge longer than ``limit`` in two, and the triangles beside it with it."""
    t = mesh.triangles
    pairs = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    edges, which = np.unique(pairs, axis=0, return_inverse=True)
    ends = mesh.vertices[edges]
    long = np.flatnonzero(np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1) > limit)
    middle = np.full(len(edges), -1)
    middle[long] = mesh.n_vertices + np.arange(len(long))
    cut = middle[which.ravel()].reshape(3, -1).T  # new vertex on edge 01, 12 and 20, or -1
    out = [t[(cut < 0).all(axis=1)]]
    for turn in range(3):
        a, b, c = np.roll(t, -turn, axis=1).T
        ab, bc, ca = np.roll(cut, -turn, axis=1).T
        one = (ab >= 0) & (bc < 0) & (ca < 0)
        out += [np.column_stack(x)[one] for x in ((a, ab, c), (ab, b, c))]
        two = (ab >= 0) & (bc >= 0) & (ca < 0)
        out += [np.column_stack(x)[two] for x in ((ab, b, bc), (a, ab, bc), (a, bc, c))]
    a, b, c, (ab, bc, ca) = *t.T, cut.T
    every = (cut >= 0).all(axis=1)
    parts = ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
    out += [np.column_stack(x)[every] for x in parts]
    vertices = np.concatenate([mesh.vertices, ends[long].mean(axis=1)])
    return Mesh(vertices, np.concatenate(out), regions=mesh.regions)
