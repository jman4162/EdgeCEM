"""Plans for antennas whose field is given, on a gimbal: apertures and imported near fields.

:mod:`edgecem.planner` calls this for problems without an array. The limits below are those of the
comparisons that the evidence names; outside them the planner refuses.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from typing import Any

import numpy as np

from edgecem.apertures import SPACING, Aperture
from edgecem.constants import wavelength
from edgecem.fixed import FixedAntenna, aperture_antenna, boresight_error, cover_fixed
from edgecem.interop.nearfield import CLEAR, NearField, at_frequency, near_field_antenna, read_csv
from edgecem.methods import Method
from edgecem.problem import Problem, RadomeSpec
from edgecem.radome import Radome
from edgecem.results import AccuracyWarning, FloatArray

_NO_SCATTERING = (
    "waves that the radome sends back pass through the antenna, whose hardware would scatter them"
)
APERTURE = Method(
    "given aperture field",
    0.1,
    "directivity of tapered dishes against the closed form: within 0.07 dB",
    (
        (
            "the field across the aperture is taken from its size and taper, with constant phase; "
            "blockage, spillover and surface errors are left out"
        ),
        _NO_SCATTERING,
    ),
)
NEAR_FIELD = Method(
    "imported near field",
    0.1,
    "a dish and an array sampled on boxes and spheres: peak gain within 0.07 dB whenever the "
    "import check accepts the samples; the error of the file itself comes on top",
    (_NO_SCATTERING,),
)
# Worst error found in the shift of the monopulse null, as a share of the half-power beamwidth.
NULL_ERROR = {"dome": 0.005, "ogive": 0.02, "flat": 0.01}
_PEAK = "boresight_error_deg, the shift of the beam's peak, was not checked"


def _nulls(shape: str, found: str) -> str:
    return (
        f"the shift of the monopulse null, null_shift_deg, was within {NULL_ERROR[shape]:.1%} of the "
        f"half-power beamwidth, {found}; {_PEAK}"
    )


_WALL_LEFT_OUT = (
    "wall locally flat, with the change of the arriving wave along it to first order",
    "no waves guided in the wall",
)
WALL_DOME = Method(
    "locally flat wall with first-order terms",
    0.1,
    "dishes in spherical shells: exact series within 0.05 dB, Meep within 0.07 dB RMS over the main "
    "beam for a half-wave wall; moment-method sheets on a dome of 2.4 wavelengths radius, gimbal to "
    "60 degrees: loss within 0.04 dB",
    _WALL_LEFT_OUT,
    _nulls("dome", "0.1 degrees for a dish 3 wavelengths wide, where the true shift is close to 0"),
)
WALL_OGIVE = replace(
    WALL_DOME,
    error_db=0.3,
    evidence="dishes under ogives of 1.8 to 2.5 wavelengths base radius, gimbal to 60 degrees in both "
    "planes: loss within 0.27 dB of moment-method sheets, and within 0.14 dB of Meep for solid "
    "half-wave walls; main beam within 0.23 dB RMS",
    approximations=(*_WALL_LEFT_OUT, "the tip is sharper than the model allows for"),
    pointing=_nulls(
        "ogive",
        "0.2 degrees for a dish 3 wavelengths wide and 0.6 for one of 2, and mostly too large rather "
        "than too small",
    ),
)
WALL_FLAT = replace(
    WALL_DOME,
    error_db=0.3,
    evidence="dish behind flat panels that its beam just fits through, gimbal to 45 degrees: loss "
    "within 0.09 dB of moment-method sheets; behind an endless half-wave wall, exact answer: within "
    "0.11 dB up to 30 degrees and 0.27 dB at 45",
    pointing=_nulls("flat", "0.2 degrees for a dish 3 wavelengths wide"),
)
METHODS = (APERTURE, NEAR_FIELD, WALL_DOME, WALL_OGIVE, WALL_FLAT)

_GAP = 0.5  # wavelengths from the antenna to the face of the wall
_LEAST_RADIUS = {"dome": 2.2, "ogive": 1.8}
_SLENDEREST = 2.5  # length over base radius of an ogive
_THICKEST = 0.32  # wavelengths
_SMALLEST = 2.0  # wavelengths across the antenna
_WIDEST = {"dome": 60.0, "ogive": 60.0, "flat": 45.0}  # degrees


def wall_method(r: RadomeSpec) -> Method:
    """The wall model with the error measured for this shape."""
    return {"dome": WALL_DOME, "ogive": WALL_OGIVE, "flat": WALL_FLAT}[r.shape]


def antenna_method(p: Problem) -> Method:
    """How the antenna's own field is known."""
    return APERTURE if p.aperture is not None else NEAR_FIELD


def pointing_of(p: Problem) -> list[tuple[float, float]]:
    """Every gimbal position in radians."""
    return [
        (float(np.radians(t)), float(np.radians(ph)))
        for ph in p.scan.phi_deg
        for t in p.scan.theta_deg
    ]


def near_fields(p: Problem) -> tuple[NearField, ...]:
    """The imported field at each frequency of the problem; empty for an aperture."""
    if p.near_field is None:
        return ()
    if not p.near_field.path.lower().endswith(".csv"):
        raise ValueError(
            "near_field.path must be a .csv file; 'edgecem nearfield' converts what HFSS exports"
        )
    data = read_csv(p.near_field.path)
    return tuple(at_frequency(data, f) for f in p.frequencies_hz)


def build(p: Problem, data: tuple[NearField, ...], frequency: float) -> FixedAntenna:
    """The bare antenna at every gimbal position."""
    if p.aperture is not None:
        a = p.aperture
        size_y = a.size_x_m if a.size_y_m is None else a.size_y_m
        shape = Aperture(a.shape, a.size_x_m, size_y, a.edge_taper_db, a.polarization_deg)
        return aperture_antenna(shape, frequency, pointing_of(p), a.arm_m)
    assert p.near_field is not None
    return near_field_antenna(at_frequency(data, frequency), pointing_of(p), p.near_field.arm_m)


def source_count(p: Problem, data: tuple[NearField, ...]) -> int:
    """About how many point sources stand for the antenna at one gimbal position."""
    if p.aperture is None:
        return max(len(d.points) for d in data)
    short = wavelength(max(p.frequencies_hz))
    a = p.aperture
    area = a.size_x_m * (a.size_x_m if a.size_y_m is None else a.size_y_m)
    return int(area / (SPACING * short) ** 2)


def facts(
    p: Problem, antenna: FixedAntenna, data: tuple[NearField, ...], radome: Radome | None
) -> dict[str, Any]:
    """What the choice depends on, and an agent may want to know."""
    long = wavelength(min(p.frequencies_hz))
    if p.aperture is not None:  # its outline is a polygon, which is a little narrower
        across = [p.aperture.size_x_m, p.aperture.size_y_m or p.aperture.size_x_m]
    else:
        first = antenna.one_beam(*pointing_of(p)[0])
        across = list(np.ptp(first.array.mesh.vertices @ first.beams[0].turn, axis=0)[:2])
    out: dict[str, Any] = {
        "gimbal_positions": len(antenna.beams),
        "antenna_size_wavelengths": [round(float(x) / long, 2) for x in sorted(across)],
    }
    if data:
        checked = [d.check() for d in data]
        out["near_field_check"] = checked
        out["near_field_convention_unclear"] = any(
            c["opposite_convention_leaves_times"] < CLEAR for c in checked
        )
    if radome is not None:
        out["beam_share_on_wall"] = {
            f"theta {np.degrees(b.theta):g}, phi {np.degrees(b.phi):g}": share
            for b in antenna.beams
            if (share := round(share_on_wall(antenna.one_beam(b.theta, b.phi), radome), 3)) < 1
        }
    return out


def share_on_wall(one: FixedAntenna, radome: Radome) -> float:
    """Share of the rays along the beam, from points all over the antenna, that meet the wall."""
    beam = one.beams[0].turn @ np.array([0.0, 0.0, 1.0])
    start: FloatArray = one.array.mesh.vertices
    c = radome.mesh.corners
    e1, e2 = c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
    h = np.cross(beam, e2)
    det = np.sum(e1 * h, axis=1)
    facing = np.abs(det) > 1e-9 * np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
    e1, e2, h, det, at = e1[facing], e2[facing], h[facing], det[facing], c[facing, 0]
    close = 1e-6
    met = 0
    for p in start:
        s = p - at
        u = np.sum(s * h, axis=1) / det
        g = np.cross(s, e1)
        v = g @ beam / det
        ahead = np.sum(e2 * g, axis=1) / det > 0
        met += bool(np.any((u > -close) & (v > -close) & (u + v < 1 + close) & ahead))
    return met / len(start)


def objections(p: Problem, f: dict[str, Any]) -> list[str]:
    """Why the wall model or the antenna lies outside what was checked."""
    out = []
    if f.get("near_field_convention_unclear"):
        out.append(
            "the near field does not tell whether its phases are for exp(+j omega t); give finer "
            "samples or a surface closer to the antenna"
        )
    r = p.radome
    if r is None:
        return out
    long, short = f["longest_wavelength_m"], f["shortest_wavelength_m"]
    if f["radome_gap_wavelengths"] < _GAP:
        whom = "the antenna" if p.near_field is None else "the surface with the imported field"
        out.append(
            f"the radome comes within {f['radome_gap_wavelengths']} wavelengths of {whom} at "
            f"some gimbal position; the wall model was checked down to {_GAP}. A larger radome, "
            "another offset_z_m or a shorter arm_m would open the gap"
        )
    radius = (r.radius_m or np.inf) / long
    if radius < _LEAST_RADIUS.get(r.shape, 0):
        out.append(
            f"the radome's radius is {radius:.2f} wavelengths; the model was checked down to "
            f"{_LEAST_RADIUS[r.shape]:g} for this shape"
        )
    if r.shape == "ogive":
        assert r.length_m is not None
        assert r.radius_m is not None
        slender = r.length_m / r.radius_m
        if slender > _SLENDEREST * (1 + 1e-9):
            out.append(
                f"the ogive is {slender:.2f} times as long as its base radius; the model was checked "
                f"up to {_SLENDEREST:g}"
            )
    thick = sum(x.thickness_m for x in r.layers) / short
    if thick > _THICKEST:
        out.append(
            f"the wall is {thick:.2f} wavelengths thick; the model was checked up to {_THICKEST:g}"
        )
    out += f["radome_reflects_too_much"]
    smallest = f["antenna_size_wavelengths"][0]
    if smallest < _SMALLEST:  # rounded to a hundredth of a wavelength
        out.append(
            f"the antenna is {smallest:g} wavelengths across; the model was checked down to "
            f"{_SMALLEST:g}"
        )
    widest = max(abs(t) for t in p.scan.theta_deg)
    if widest > _WIDEST[r.shape]:
        out.append(
            f"the gimbal turns to {widest:g} degrees; the model was checked up to "
            f"{_WIDEST[r.shape]:g} for a {r.shape} radome"
        )
    for beam, share in f["beam_share_on_wall"].items():
        out.append(
            f"at {beam} only {share:.0%} of the beam meets the radome; the rest passes its rim, "
            "which is not modelled"
        )
    return out


def memory_gb(cases: int, wall: int) -> float:
    """Fields and currents on the wall for every excitation, and what the solver needs beside."""
    return 16 * 3 * cases * wall * 40 / 1e9


def minutes(p: Problem, sources: int, cases: int, wall: int) -> float:
    """Rough run time, from timings on a 14-core laptop; expect a factor of two or three."""
    beams = max(1, len(pointing_of(p)))
    each = 5e-9 + 3e-9 * cases
    seconds = 12.0 * wall**2 * each  # six passes, J and M
    seconds += 12.0 * sources * wall * beams * (5e-9 + 3e-9 * cases / beams)
    seconds += 3 * (beams * sources + 2 * wall) * 8000 * len(p.scan.phi_deg) * each / 4
    return float((2 + seconds) * len(p.frequencies_hz) / 60)


def notes(p: Problem) -> list[str]:
    """What to know before reading the numbers."""
    out = []
    out.append(
        "the antenna's field is given and scaled to half a watt radiated, so realized gain is its "
        "directivity less what the radome takes; feed, ohmic and mismatch losses are not in it"
    )
    if p.near_field is not None:
        out.append("an imported field has a sum beam only, so there is no null_shift_deg")
    return out


def solve(
    p: Problem, data: tuple[NearField, ...], radome: Radome | None, frequency: float
) -> tuple[FixedAntenna, FixedAntenna | None]:
    """The antenna with its radome, and without it if there is one."""
    bare = build(p, data, frequency)
    return (bare, None) if radome is None else (cover_fixed(bare, radome), bare)


def outline_at_top(p: Problem, data: tuple[NearField, ...]) -> FixedAntenna:
    """The antenna at the highest frequency, for its outline. What is unclear is reported later."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AccuracyWarning)
        return build(p, data, max(p.frequencies_hz))


def null_shifts(
    shape: str, bare: FixedAntenna, covered: FixedAntenna, theta_deg: float, phi_deg: float
) -> dict[str, float]:
    """Shift of the monopulse null in and across the plane of the gimbal angle, and its error."""
    along, across = boresight_error(
        bare, covered, float(np.radians(theta_deg)), float(np.radians(phi_deg))
    )
    beamwidth = 70 * wavelength(bare.frequency) / bare.size  # of a dish with a 10 dB taper
    return {
        "null_shift_deg": float(np.degrees(along)),
        "null_shift_across_deg": float(np.degrees(across)),
        "null_shift_error_deg": round(NULL_ERROR[shape] * beamwidth, 3),
    }
