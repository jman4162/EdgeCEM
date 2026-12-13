"""Plain-data description of an installed phased-array problem.

Everything here maps to and from JSON, so a problem can be written by hand, stored with its
results, or produced by an agent. All lengths are metres and angles degrees. The array lies
at the origin and faces +z.
"""

from __future__ import annotations

import dataclasses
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
class LayerSpec:
    """One dielectric layer of a radome wall."""

    __pydantic_config__: ClassVar[dict[str, str]] = _STRICT
    thickness_m: float
    eps_r: float
    loss_tangent: float = 0.0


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
        "Angles from the array normal; 90 is endfire.", default=(0.0, 30.0, 60.0)
    )
    phi_deg: tuple[float, ...] = _about("Scan planes; 0 is the E-plane.", default=(0.0, 90.0))


@dataclass(frozen=True)
class Problem:
    """An array, what surrounds it, and how good the answer has to be."""

    __pydantic_config__: ClassVar[dict[str, str]] = _STRICT
    frequencies_hz: tuple[float, ...]
    array: ArraySpec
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

    def __post_init__(self) -> None:
        """Reject values that cannot describe a physical problem."""
        a = self.array
        checks = [
            (bool(self.frequencies_hz), "frequencies_hz is empty"),
            (all(f > 0 for f in self.frequencies_hz), "frequencies_hz must be positive"),
            (a.nx >= 1 and a.ny >= 1, "array.nx and array.ny must be at least 1"),
            (a.dx_m > 0 and a.dy_m > 0, "array.dx_m and array.dy_m must be positive"),
            (a.z0_ohm > 0, "array.z0_ohm must be positive"),
            (self.accuracy_db > 0, "accuracy_db must be positive"),
            (self.time_limit_min > 0, "time_limit_min must be positive"),
            (bool(self.scan.theta_deg and self.scan.phi_deg), "scan has no angles"),
            (all(abs(t) <= 90 for t in self.scan.theta_deg), "scan.theta_deg must be within 90"),
        ]
        for ok, message in checks:
            if not ok:
                raise ValueError(message)
        if self.radome is not None:
            needs = {
                "flat": ("height_m", "size_x_m", "size_y_m"),
                "dome": ("radius_m",),
                "ogive": ("radius_m", "length_m"),
            }
            _require(self.radome, "radome", needs[self.radome.shape])
            if not self.radome.layers:
                raise ValueError("radome.layers is empty")
        if self.platform is not None:
            needs = {
                "plate": ("size_m",),
                "box": ("size_m",),
                "cylinder": ("radius_m", "length_m"),
                "sphere": ("radius_m",),
                "file": ("path",),
            }
            _require(self.platform, "platform", needs[self.platform.shape])

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Problem:
        """Build from JSON data; unknown or missing keys raise an error that names them."""
        return _build(cls, data, "problem")

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible form that :meth:`from_dict` reads back."""
        out: dict[str, Any] = _plain(dataclasses.asdict(self))
        return out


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
