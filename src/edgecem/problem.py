"""Plain-data description of an antenna problem.

Everything here maps to and from JSON, so a problem can be written by hand, stored with its
results, or produced by an agent. All lengths are metres and angles degrees. The antenna is an
array, an aperture or a measured or computed near field. It lies at the origin and faces +z.
"""

from __future__ import annotations

import dataclasses
import math
import types
import typing
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal, TypeVar

T = TypeVar("T")
_STRICT = {"extra": "forbid"}


def _about(text: str, **extra: Any) -> Any:
    """Describe a field; the text reaches the JSON schema that agents read."""
    return field(metadata={"description": text}, **extra)


@dataclass(frozen=True)
class ElementSpec:
    """One array element. Lengths left out are chosen from the frequency band."""

    __pydantic_config__: ClassVar[dict[str, str]] = _STRICT
    type: Literal["dipole", "vivaldi"] = _about(
        "dipole: x-directed strip dipole. vivaldi: all-metal tapered slot along z, E-plane x, "
        "electrically connected to its x neighbours. There are no others: patches and anything "
        "else printed on a dielectric are not supported."
    )
    length_m: float | None = _about(
        "dipole: tip to tip. vivaldi: height along z. Default 0.46 wavelengths at mid-band "
        "for a dipole and 1.5 wavelengths at the top frequency for a vivaldi.",
        default=None,
    )
    width_m: float | None = _about("dipole: strip width. Default 0.02 wavelengths.", default=None)
    mouth_m: float | None = _about("vivaldi: slot width at the top. Default 0.9 dx.", default=None)
    slot_m: float | None = _about(
        "vivaldi: slot width at the feed. Default 0.04 wavelengths at the top frequency.",
        default=None,
    )


@dataclass(frozen=True)
class ArraySpec:
    """Rectangular lattice of identical elements."""

    __pydantic_config__: ClassVar[dict[str, str]] = _STRICT
    element: ElementSpec
    nx: int
    ny: int
    dx_m: float
    dy_m: float
    z0_ohm: float = _about(
        "Feed reference impedance. Half-wave dipoles a quarter wave above ground suit about 70, "
        "the default vivaldi 100 to 150.",
        default=50.0,
    )
    ground_spacing_m: float | None = _about(
        "dipole: distance to a finite ground plane below the array; omit for none. "
        "vivaldi: ignored, because the element stands on its ground.",
        default=None,
    )
    ground: bool = _about("vivaldi: connect the elements to a finite back plate.", default=True)
    ground_margin_m: float | None = _about(
        "Ground overhang beyond the outer cells. Default 0.25 wavelengths.", default=None
    )


@dataclass(frozen=True)
class ApertureSpec:
    """A radiating aperture on a gimbal, such as a dish or a slotted plate.

    Its field is given: one polarization, constant phase, and strongest in the middle. What the
    antenna's own hardware does to waves that a radome sends back is left out.
    """

    __pydantic_config__: ClassVar[dict[str, str]] = _STRICT
    shape: Literal["circular", "rectangular"]
    size_x_m: float = _about("circular: diameter. rectangular: side along x.")
    size_y_m: float | None = _about("rectangular: side along y.", default=None)
    edge_taper_db: float = _about(
        "How far the field at the edge lies below that at the centre, 0 to 60 dB. A dish fed by a "
        "horn has about 10.",
        default=10.0,
    )
    polarization_deg: float = _about(
        "Direction of the electric field, from the x axis toward the y axis.", default=0.0
    )
    arm_m: float = _about(
        "Distance from the centre of the gimbal, which is the origin, forward to the aperture.",
        default=0.0,
    )


@dataclass(frozen=True)
class NearFieldSpec:
    """An antenna known by its electric and magnetic field on a surface in front of or around it."""

    __pydantic_config__: ClassVar[dict[str, str]] = _STRICT
    path: str = _about(
        "A .csv file in the format of edgecem.interop.nearfield, with one block of rows for each "
        "frequency of the problem. The antenna in it faces +z."
    )
    arm_m: float = _about(
        "Distance from the centre of the gimbal, which is the origin, forward to the origin of the "
        "file's coordinates.",
        default=0.0,
    )


@dataclass(frozen=True)
class LayerSpec:
    """One dielectric layer of a radome wall."""

    __pydantic_config__: ClassVar[dict[str, str]] = _STRICT
    thickness_m: float
    eps_r: float | None = _about(
        "Relative permittivity, the same at every frequency. Give this or material.", default=None
    )
    loss_tangent: float | None = _about("With eps_r. Default 0.", default=None)
    material: str | None = _about(
        "Instead of eps_r: a name from capabilities.materials, or a .csv file with the columns "
        "frequency_hz,eps_r,loss_tangent.",
        default=None,
    )

    @classmethod
    def from_dict(cls, data: Any) -> LayerSpec:
        """Build from JSON data; unknown or missing keys raise an error that names them."""
        return _build(cls, data, "layer")


@dataclass(frozen=True)
class RadomeSpec:
    """Radome shape and wall, with layers listed from the antenna side outward."""

    __pydantic_config__: ClassVar[dict[str, str]] = _STRICT
    shape: Literal["flat", "dome", "ogive"]
    layers: tuple[LayerSpec, ...]
    height_m: float | None = _about("flat: height above the array origin.", default=None)
    size_x_m: float | None = _about("flat: panel size along x.", default=None)
    size_y_m: float | None = _about("flat: panel size along y.", default=None)
    radius_m: float | None = _about("dome: sphere radius. ogive: base radius.", default=None)
    length_m: float | None = _about("ogive: base to tip.", default=None)
    half_angle_deg: float = _about("dome: extent from the z axis.", default=90.0)
    offset_z_m: float = _about("dome and ogive: height of the centre or base.", default=0.0)


@dataclass(frozen=True)
class PlatformSpec:
    """Conducting structure near the array."""

    __pydantic_config__: ClassVar[dict[str, str]] = _STRICT
    shape: Literal["plate", "box", "cylinder", "sphere", "file"]
    center_m: tuple[float, float, float] = _about(
        "Position of the shape's centre relative to the array origin, which is at the centre of "
        "the dipole layer or of the vivaldi bases. For a file, the offset added to its coordinates. "
        "The plan reports array_bounds_m and platform_bounds_m to check the placement.",
        default=(0.0, 0.0, 0.0),
    )
    size_m: tuple[float, float, float] | None = _about(
        "plate: x and y sizes (z ignored). box: x, y and z sizes.", default=None
    )
    radius_m: float | None = _about("cylinder and sphere.", default=None)
    length_m: float | None = _about("cylinder: length.", default=None)
    axis: Literal["x", "y", "z"] = _about("cylinder: direction of its axis.", default="x")
    path: str | None = _about("file: STEP, IGES, BREP, STL or MSH.", default=None)
    unit: Literal["m", "cm", "mm", "in", "ft"] = _about(
        "file: unit of STL, BREP and MSH coordinates. STEP and IGES state their own.", default="m"
    )


@dataclass(frozen=True)
class ScanSpec:
    """Beam positions to evaluate."""

    __pydantic_config__: ClassVar[dict[str, str]] = _STRICT
    theta_deg: tuple[float, ...] = _about(
        "Angles from the +z axis; 90 is endfire. An array is steered there by phase. An aperture or "
        "near field is turned there by its gimbal.",
        default=(0.0, 30.0, 60.0),
    )
    phi_deg: tuple[float, ...] = _about("Scan planes; 0 is the E-plane.", default=(0.0, 90.0))


@dataclass(frozen=True)
class Problem:
    """An antenna, what surrounds it, and how good the answer has to be.

    Give exactly one of ``array``, ``aperture`` and ``near_field``.
    """

    __pydantic_config__: ClassVar[dict[str, str]] = _STRICT
    frequencies_hz: tuple[float, ...]
    array: ArraySpec | None = None
    radome: RadomeSpec | None = None
    platform: PlatformSpec | None = None
    scan: ScanSpec = field(default_factory=ScanSpec)
    accuracy_db: float = _about(
        "Largest acceptable expected error of the main-beam gain in decibels. The fastest split "
        "within it is chosen, so ask for less to get full-wave methods or a refusal.",
        default=1.5,
    )
    memory_limit_gb: float | None = _about("Default: half of the installed memory.", default=None)
    time_limit_min: float = _about("Limit on the estimated run time.", default=30.0)
    aperture: ApertureSpec | None = field(
        default=None, metadata={"description": "Instead of an array."}
    )
    near_field: NearFieldSpec | None = field(
        default=None, metadata={"description": "Instead of an array."}
    )

    def __post_init__(self) -> None:
        """Reject values that cannot describe a physical problem."""
        given = [x for x in (self.array, self.aperture, self.near_field) if x is not None]
        if len(given) != 1:
            raise ValueError("a problem needs exactly one of array, aperture and near_field")
        checks = [
            (bool(self.frequencies_hz), "frequencies_hz is empty"),
            (
                all(_pos(f) for f in self.frequencies_hz),
                "frequencies_hz must be positive and finite",
            ),
            (
                len(set(self.frequencies_hz)) == len(self.frequencies_hz),
                "frequencies_hz must not contain duplicate frequencies",
            ),
            (_pos(self.accuracy_db), "accuracy_db must be positive"),
            (
                self.memory_limit_gb is None or _pos(self.memory_limit_gb),
                "memory_limit_gb must be positive",
            ),
            (_pos(self.time_limit_min), "time_limit_min must be positive"),
            (bool(self.scan.theta_deg and self.scan.phi_deg), "scan has no angles"),
            (
                all(math.isfinite(t) and abs(t) <= 90 for t in self.scan.theta_deg),
                "scan.theta_deg must be within 90",
            ),
            (all(math.isfinite(p) for p in self.scan.phi_deg), "scan.phi_deg must be finite"),
            *_antenna_checks(self),
        ]
        for ok, message in checks:
            if not ok:
                raise ValueError(message)
        if self.radome is not None:
            r = self.radome
            needs = {
                "flat": ("height_m", "size_x_m", "size_y_m"),
                "dome": ("radius_m",),
                "ogive": ("radius_m", "length_m"),
            }
            _require(r, "radome", needs[r.shape])
            if not r.layers:
                raise ValueError("radome.layers is empty")
            for i, layer in enumerate(r.layers):
                if (layer.material is None) == (layer.eps_r is None):
                    raise ValueError(f"radome.layers[{i}] needs either eps_r or a material")
                if layer.material is not None and layer.loss_tangent is not None:
                    raise ValueError(
                        f"radome.layers[{i}] has a material, which brings its own loss_tangent"
                    )
                eps_r = 1.0 if layer.eps_r is None else layer.eps_r
                if not (
                    _pos(layer.thickness_m)
                    and math.isfinite(eps_r)
                    and eps_r >= 1
                    and _nonneg(layer.loss_tangent or 0.0)
                ):
                    raise ValueError(
                        f"radome.layers[{i}] needs finite thickness_m > 0, eps_r >= 1 and "
                        "loss_tangent >= 0"
                    )
            if not math.isfinite(r.offset_z_m):
                raise ValueError("radome.offset_z_m must be finite")
            if r.shape == "flat":
                assert r.height_m is not None
                assert r.size_x_m is not None
                assert r.size_y_m is not None
                if not (_pos(r.height_m) and _pos(r.size_x_m) and _pos(r.size_y_m)):
                    raise ValueError("flat radome needs positive height_m, size_x_m and size_y_m")
            else:
                assert r.radius_m is not None
                if not _pos(r.radius_m):
                    raise ValueError("radome.radius_m must be positive")
                if r.shape == "dome":
                    if not (math.isfinite(r.half_angle_deg) and 0 < r.half_angle_deg <= 180):
                        raise ValueError("radome.half_angle_deg must lie in (0, 180]")
                else:
                    assert r.length_m is not None
                    if not (_pos(r.length_m) and r.length_m >= r.radius_m):
                        raise ValueError("ogive radome needs length_m >= radius_m > 0")
        if self.platform is not None:
            pl = self.platform
            needs = {
                "plate": ("size_m",),
                "box": ("size_m",),
                "cylinder": ("radius_m", "length_m"),
                "sphere": ("radius_m",),
                "file": ("path",),
            }
            _require(pl, "platform", needs[pl.shape])
            if not all(math.isfinite(c) for c in pl.center_m):
                raise ValueError("platform.center_m must be finite")
            if pl.shape == "plate":
                assert pl.size_m is not None
                if not (_pos(pl.size_m[0]) and _pos(pl.size_m[1]) and math.isfinite(pl.size_m[2])):
                    raise ValueError("plate platform needs positive x and y in size_m")
            elif pl.shape == "box":
                assert pl.size_m is not None
                if not all(_pos(s) for s in pl.size_m):
                    raise ValueError("box platform needs positive size_m")
            elif pl.shape == "sphere":
                assert pl.radius_m is not None
                if not _pos(pl.radius_m):
                    raise ValueError("sphere platform needs positive radius_m")
            elif pl.shape == "cylinder":
                assert pl.radius_m is not None
                assert pl.length_m is not None
                if not (_pos(pl.radius_m) and _pos(pl.length_m)):
                    raise ValueError("cylinder platform needs positive radius_m and length_m")
            elif pl.shape == "file":
                assert pl.path is not None
                if not pl.path.strip():
                    raise ValueError("platform.path must not be empty")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Problem:
        """Build from JSON data; unknown or missing keys raise an error that names them."""
        return _build(cls, data, "problem")

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible form that :meth:`from_dict` reads back."""
        out: dict[str, Any] = _plain(dataclasses.asdict(self))
        return out


def _antenna_checks(p: Problem) -> list[tuple[bool, str]]:
    """Conditions on the antenna, each with what to say when it does not hold."""
    if p.near_field is not None:
        return [
            (bool(p.near_field.path.strip()), "near_field.path must not be empty"),
            (math.isfinite(p.near_field.arm_m), "near_field.arm_m must be finite"),
        ]
    if p.aperture is not None:
        d = p.aperture
        round_one = d.shape == "circular"
        return [
            (_pos(d.size_x_m), "aperture.size_x_m must be positive"),
            (
                d.size_y_m is None if round_one else d.size_y_m is not None and _pos(d.size_y_m),
                "a circular aperture has only size_x_m, its diameter"
                if round_one
                else "a rectangular aperture needs a positive size_y_m",
            ),
            (0 <= d.edge_taper_db <= 60, "aperture.edge_taper_db must lie between 0 and 60"),
            (math.isfinite(d.polarization_deg), "aperture.polarization_deg must be finite"),
            (math.isfinite(d.arm_m), "aperture.arm_m must be finite"),
        ]
    assert p.array is not None
    a, e = p.array, p.array.element
    return [
        (a.nx >= 1 and a.ny >= 1, "array.nx and array.ny must be at least 1"),
        (_pos(a.dx_m) and _pos(a.dy_m), "array.dx_m and array.dy_m must be positive"),
        (_pos(a.z0_ohm), "array.z0_ohm must be positive"),
        (
            a.ground_spacing_m is None or _pos(a.ground_spacing_m),
            "array.ground_spacing_m must be positive",
        ),
        (
            a.ground_margin_m is None or _nonneg(a.ground_margin_m),
            "array.ground_margin_m must be non-negative",
        ),
        (e.length_m is None or _pos(e.length_m), "array.element.length_m must be positive"),
        (e.width_m is None or _pos(e.width_m), "array.element.width_m must be positive"),
        (e.mouth_m is None or _pos(e.mouth_m), "array.element.mouth_m must be positive"),
        (e.slot_m is None or _pos(e.slot_m), "array.element.slot_m must be positive"),
    ]


def _pos(x: float) -> bool:
    return math.isfinite(x) and x > 0


def _nonneg(x: float) -> bool:
    return math.isfinite(x) and x >= 0


def _require(spec: Any, where: str, names: tuple[str, ...]) -> None:
    missing = [n for n in names if getattr(spec, n) is None]
    if missing:
        raise ValueError(f"{where} of shape {spec.shape!r} needs {', '.join(missing)}")


def _plain(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items() if v is not None}
    return [_plain(v) for v in x] if isinstance(x, (list, tuple)) else x


def _build(cls: type[T], data: Any, where: str) -> T:
    if not isinstance(data, dict):
        raise ValueError(  # noqa: TRY004 - bad input data, reported like every other field
            f"{where} must be an object, got {type(data).__name__}"
        )
    hints = typing.get_type_hints(cls)
    known = {f.name: f for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ValueError(f"{where} has unknown keys {unknown}; known keys are {sorted(known)}")
    values = {}
    for name, f in known.items():
        if name in data:
            values[name] = _convert(hints[name], data[name], f"{where}.{name}")
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            raise ValueError(f"{where} needs {name}")
    return cls(**values)


def _convert(kind: Any, value: Any, where: str) -> Any:
    origin, args = typing.get_origin(kind), typing.get_args(kind)
    if origin in (typing.Union, types.UnionType):
        if value is None:
            return None
        return _convert(next(a for a in args if a is not type(None)), value, where)
    if origin is Literal:
        if value not in args:
            raise ValueError(f"{where} must be one of {list(args)}, got {value!r}")
        return value
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{where} must be a list")
        if args[-1] is not Ellipsis and len(value) != len(args):
            raise ValueError(f"{where} needs {len(args)} values, got {len(value)}")
        return tuple(_convert(args[0], v, f"{where}[{i}]") for i, v in enumerate(value))
    if dataclasses.is_dataclass(kind):
        return _build(typing.cast("type[Any]", kind), value, where)
    if kind is float and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if kind in (int, str, bool) and type(value) is kind:
        return value
    raise ValueError(f"{where} must be {kind.__name__}, got {value!r}")
