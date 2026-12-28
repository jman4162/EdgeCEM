"""Dishes behind walls that something other than the wall model solves too.

The slow tests and ``scripts/validation_report.py`` share these comparisons, so that the numbers in
the documentation are the ones that are tested. Lengths are in wavelengths.
"""

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from edgecem.apertures import Aperture
from edgecem.constants import C0, ETA0, wavenumber
from edgecem.fixed import FixedAntenna, aperture_antenna, boresight_error, cover_fixed
from edgecem.layers import Layer, LayerStack
from edgecem.mesh import merge
from edgecem.mom import solve_mom
from edgecem.primitives import sphere
from edgecem.radome import Radome, compare
from two_sheets import TwoSheets

F = C0  # one metre is one wavelength
K = wavenumber(F)
DATA = Path(__file__).parent / "data"
MEEP = DATA / "meep_radomes.json"
PUBLISHED = DATA / "cannon_jordan_2016.json"

ONE = TwoSheets(4.0, 0.015, 1e-7)
TWO = TwoSheets(4.0, 0.03, 0.2)
LIGHT = TwoSheets(3.0, 0.025, 0.25)


@dataclass(frozen=True)
class Errors:
    """Worst errors over the beams of a case, and the largest effects that they are errors of."""

    loss_db: float
    beam_db: float  # RMS over the main beam to -10 dB, in the scan plane
    null_deg: float  # in and across the scan plane
    null_share: float  # of the half-power beamwidth
    largest_loss_db: float
    largest_null_deg: float


def beam_error(bare, exact, got, theta_deg, phi_deg=0.0):
    """RMS error in decibels over the main beam to -10 dB, in the scan plane."""
    a = np.radians(theta_deg + np.arange(-30, 30.1, 1.0))
    phi = np.radians(phi_deg)
    grid = (np.abs(a), np.where(a >= 0, phi, phi + np.pi))
    w = bare.steering_weights(np.radians(theta_deg), phi)
    power = [np.sum(np.abs(x.embedded_field(*grid) @ w) ** 2, axis=1) for x in (exact, got)]
    lit = power[0] > 0.1 * power[0].max()
    return float(np.sqrt(np.mean((10 * np.log10(power[1] / power[0]))[lit] ** 2)))


def beamwidth(antenna: FixedAntenna) -> float:
    """Half-power beamwidth in degrees along the narrower side of the antenna."""
    b = antenna.beams[0]
    one = antenna.one_beam(b.theta, b.phi).own
    return float(np.degrees(max(one.beamwidth(K, b.turn[:, 2], b.turn[:, i]) for i in (0, 1))))


def errors(bare, exact, got, beams) -> Errors:
    """What ``got`` gets wrong about the effect of the wall, over ``beams`` in degrees."""
    loss = np.array(
        [[compare(bare, x, [t], p).insertion_loss[0] for t, p in beams] for x in (exact, got)]
    )
    null = np.array(
        [
            [np.degrees(boresight_error(bare, x, *np.radians([t, p]))) for t, p in beams]
            for x in (exact, got)
        ]
    )
    off = float(np.abs(null[1] - null[0]).max())
    return Errors(
        loss_db=float(np.abs(loss[1] - loss[0]).max()),
        beam_db=max(beam_error(bare, exact, got, t, p) for t, p in beams),
        null_deg=off,
        null_share=off / beamwidth(bare),
        largest_loss_db=float(np.abs(loss[0]).max()),
        largest_null_deg=float(np.abs(null[0]).max()),
    )


def by_sheets(antenna: FixedAntenna, radome: Radome) -> FixedAntenna:
    """The antenna behind its wall of one or two sheets, solved whole by the moment method."""
    m, wall = radome.mesh, radome.stack
    z = ETA0 / (1j * K * wall.contrast)
    if wall.thickness < 1e-3:
        mesh, impedance = m, np.full(m.n_triangles, z / 2)  # the two skins touch
    else:
        normal = np.zeros_like(m.vertices)
        for corner in range(3):
            np.add.at(normal, m.triangles[:, corner], m.normals * m.areas[:, None])
        normal *= wall.thickness / 2 / np.linalg.norm(normal, axis=1, keepdims=True)
        mesh = merge(
            *(
                replace(m, vertices=m.vertices + side * normal, regions=(name,))
                for side, name in ((-1, "inner"), (1, "outer"))
            )
        )
        impedance = {"inner": z, "outer": z}
    system = solve_mom(mesh, F, sheet_impedance=impedance, precision="mixed")
    return replace(antenna, wall=system.sources(system.illuminate(antenna.own)))


def turned(angles, planes=(0.0, 90.0)):
    """Beams in degrees, with straight ahead once."""
    return [(float(t), p) for p in planes for t in angles if t or p == planes[0]]


def _panel(stack):
    """Flat, and only just as wide as what the dish sees through it at 45 degrees."""
    height = 0.6 + 1.5 * np.sin(np.radians(45)) + stack.thickness / 2
    width = 2 * (height + 3 / np.sqrt(2) + 0.3)
    return Radome.flat(stack, width, width, height, 0.17)


def _nose(stack, radius, length):
    return Radome.ogive(stack, radius, length, 0.15).translate((0, 0, -1.0))


WIDE = (0, 15, 30, 45, 60)
DISH, SMALL = (Aperture.circular(d, edge_taper_db=10) for d in (3.0, 2.0))
SHEETS = {
    "ogive 2.4 by 5, one sheet": (lambda: _nose(ONE, 2.4, 5.0), DISH, 0.3, turned(WIDE)),
    "ogive 2.4 by 5, sandwich": (lambda: _nose(TWO, 2.4, 5.0), DISH, 0.3, turned(WIDE)),
    "ogive 2.4 by 5, light sandwich": (lambda: _nose(LIGHT, 2.4, 5.0), DISH, 0.3, turned(WIDE)),
    "ogive 2 by 5, sandwich, dish of 2": (lambda: _nose(TWO, 2.0, 5.0), SMALL, 0.3, turned(WIDE)),
    "ogive 2 by 4, sandwich": (
        lambda: Radome.ogive(TWO, 2.0, 4.0, 0.14),
        DISH,
        0.4,
        turned((0, 10, 20), (0.0,)),
    ),
    "ogive 1.8 by 4.5, sandwich, dish of 2": (
        lambda: Radome.ogive(TWO, 1.8, 4.5, 0.14),
        SMALL,
        0.4,
        turned((0, 10, 20), (0.0,)),
    ),
    "ogive 2.4 by 5, sandwich, dish without taper": (
        lambda: _nose(TWO, 2.4, 5.0),
        Aperture.circular(3.0),
        0.3,
        turned(WIDE),
    ),
    "ogive 2.4 by 5, sandwich, panel of 3 by 2": (
        lambda: _nose(TWO, 2.4, 5.0),
        Aperture.rectangular(3.0, 2.0),
        0.3,
        turned(WIDE),
    ),
    "dome 2.4, sandwich": (
        lambda: Radome.dome(TWO, 2.4, 0.15, np.radians(115)),
        DISH,
        0.3,
        turned(WIDE),
    ),
    "dome 2.2, light sandwich, dish of 2": (
        lambda: Radome.dome(LIGHT, 2.2, 0.14),
        SMALL,
        0.4,
        turned((0, 10, 20), (0.0,)),
    ),
    "flat, one sheet": (lambda: _panel(ONE), DISH, 0.0, turned((0, 15, 30, 45))),
    "flat, sandwich": (lambda: _panel(TWO), DISH, 0.0, turned((0, 15, 30, 45))),
}


def against_sheets(name: str) -> Errors:
    """The wall model against the moment method."""
    make, antenna, arm, beams = SHEETS[name]
    radome = make()
    where = [tuple(np.radians(b)) for b in beams]
    a = aperture_antenna(antenna, F, where, arm)
    return errors(a, by_sheets(a, radome), cover_fixed(a, radome), beams)


class BehindEndlessWall:
    """A bare antenna whose far field is multiplied by the transmission of a flat wall.

    That is the exact answer for a wall square to z that never ends.
    """

    def __init__(self, bare: FixedAntenna, stack: LayerStack):
        self.bare, self.stack = bare, stack

    def __getattr__(self, name):
        return getattr(self.bare, name)

    def embedded_field(self, theta, phi):
        t, p = (np.atleast_1d(np.asarray(x, float)).ravel() for x in (theta, phi))
        c = np.cos(t)
        through = self.stack.response(F, np.maximum(c, 0.02))
        path = np.where(c > 0.02, np.exp(1j * K * self.stack.thickness * c), 0)
        f = self.bare.embedded_field(t, p)
        by = np.stack([through.t_tm * path, through.t_te * path], axis=1)
        return f * by[:, :, None]


def against_endless_wall(polarization_deg: float, angles=(0, 15, 30, 45)) -> Errors:
    """Behind a half-wave wall wide enough that its edges do not matter.

    They still do with 5.5 in place of 12 wavelengths beside the antenna: at 45 degrees the panel's
    end then changes the loss by another 0.12 dB.
    """
    stack = LayerStack([Layer(0.5 / np.sqrt(3.2), 3.2, 0.01)])
    beams = turned(angles, (0.0,))
    dish = Aperture.circular(3.0, edge_taper_db=10, polarization_deg=polarization_deg)
    a = aperture_antenna(dish, F, [tuple(np.radians(b)) for b in beams])
    height = 0.6 + 1.5 * np.sin(np.radians(45)) + stack.thickness / 2
    wall = Radome.flat(stack, 2 * (height + 12.0), 24.0, height, 0.2)
    return errors(a, BehindEndlessWall(a, stack), cover_fixed(a, wall), beams)


def tip_rise(radius: float, length: float, thickness: float) -> float:
    """How far the tip of an ogive's outer surface stands above the tip of its middle surface."""
    return thickness / 2 / (2 * radius * length / (radius**2 + length**2))


@dataclass(frozen=True)
class MeepErrors:
    """The wall model against Meep, and Meep against itself on half as fine a grid."""

    loss_db: float
    beam_db: float
    meep_loss_db: float
    meep_change_db: float


def meep_cases() -> dict[str, dict]:
    return json.loads(MEEP.read_text())["cases"]


def against_meep(name: str) -> MeepErrors:
    """Solid walls, straight ahead; see scripts/crosscheck_meep.py."""
    data = json.loads(MEEP.read_text())
    row = data["cases"][name]
    c = row["case"]
    dish = Aperture.circular(c["diameter"], edge_taper_db=c["taper_db"])
    a = aperture_antenna(dish, F)
    stack = LayerStack([Layer(c["thickness"], c["eps_r"], c["tan"])])
    if c["shape"] == "sphere":
        radome = Radome(sphere(c["radius"], 0.15), stack)
    else:
        nose = Radome.ogive(stack, c["radius"], c["length"], 0.15)
        radome = nose.translate((0, 0, -c["at"]))
    th = np.radians(data["about"]["theta_deg"])
    w = a.steering_weights(0.0, 0.0)

    def cuts(x):
        return [
            np.abs(x.embedded_field(th, np.full_like(th, phi))[:, i] @ w) ** 2
            for i, phi in ((0, 0.0), (1, np.pi / 2))
        ]

    top = cuts(a)[0].max()
    mine = np.array(cuts(cover_fixed(a, radome))) / top
    coarse, fine = (
        np.array([row[r]["covered"][plane] for plane in ("e_plane", "h_plane")])
        for r in ("resolution_60", "resolution_120")
    )

    def loss(p):
        return float(-10 * np.log10(p[0].max()))

    lit = fine > 0.1 * fine.max()
    off = 10 * np.log10(mine / fine)
    return MeepErrors(
        loss_db=abs(loss(mine) - loss(fine)),
        beam_db=max(float(np.sqrt(np.mean(o[u] ** 2))) for o, u in zip(off, lit, strict=True)),
        meep_loss_db=loss(fine),
        meep_change_db=abs(loss(coarse) - loss(fine)),
    )


@dataclass(frozen=True)
class Published:
    """Loss and size of the null's shift at each gimbal angle: ours and two published curves each.

    Shape (planes, 3, angles), the middle axis being ours, the paper's slot array and its aperture.
    """

    gimbal_deg: list[float]
    loss_db: np.ndarray
    shift_deg: np.ndarray

    def worst(self, name: str, curve: int) -> float:
        values = getattr(self, name)
        return float(np.abs(values[:, 0] - values[:, curve]).max())


def published_ogive(edge: float = 0.18) -> Published:
    """The 7 GHz ogive with a metal tip that Cannon and Jordan solved with CST.

    Its wall reflects more, and its antenna sits closer to it, than the planner accepts. The paper
    does not define the sign of its angles in both planes, so only the sizes of the shifts compare.
    """
    data = json.loads(PUBLISHED.read_text())
    c = data["case"]
    inch = 0.0254 * c["frequency_hz"] / C0
    d = c["thickness_in"]
    stack = LayerStack([Layer(d * inch, c["eps_r"])])
    # the middle of the wall lies half its thickness outside the inner surface
    radius = c["inner_base_radius_in"] + d / 2
    rise = tip_rise(radius, c["inner_length_in"], d)
    nose = Radome.ogive(
        stack,
        radius * inch,
        (c["inner_length_in"] + rise) * inch,
        edge,
        metal_tip=(c["metal_tip_in"] - rise) * inch,
    ).translate((0, 0, -c["gimbal_height_in"] * inch))
    dish = Aperture.circular(c["aperture_diameter_in"] * inch, polarization_deg=90)
    angles = data["gimbal_deg"]
    planes = (("elevation", 90.0), ("azimuth", 0.0))
    at = sorted({(t, p if t else 0.0) for _, p in planes for t in angles})
    a = aperture_antenna(dish, F, [tuple(np.radians(b)) for b in at], arm=c["arm_in"] * inch)
    got = cover_fixed(a, nose)
    loss, shift = [], []
    for name, phi in planes:
        beams = [(t, phi if t else 0.0) for t in angles]
        ours = [compare(a, got, [t], p).insertion_loss[0] for t, p in beams]
        null = [
            np.degrees(boresight_error(a, got, np.radians(t), np.radians(p))[0]) for t, p in beams
        ]
        row = data[name]
        loss.append([ours, row["loss_db"]["slot_array"], row["loss_db"]["aperture"]])
        shift.append([null, row["shift_deg"]["slot_array"], row["shift_deg"]["aperture"]])
    return Published(angles, np.array(loss), np.abs(shift))
