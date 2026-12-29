"""Run every reference comparison and write docs/validation.md with the numbers measured now.

    uv run python scripts/validation_report.py

Takes about nine minutes on a 14-core laptop and needs the ``dev`` dependency group. The
Bempp-cl comparison needs its own environment and is the only number copied in by hand; see
``scripts/crosscheck_bempp.py``.
"""

from __future__ import annotations

import platform
import sys
import tempfile
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import phased_array as pa

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "examples")]

from _aircraft import write_aircraft

import nec
import test_array
import test_installed
import test_layers
import test_radome
import test_sphere
from edgecem.array import ArrayResult, FiniteArray
from edgecem.cad import load_mesh
from edgecem.constants import C0
from edgecem.fields import field_slice
from edgecem.installed import install, solve_installed
from edgecem.layers import Layer, LayerStack
from edgecem.mesh import merge
from edgecem.mom import solve_mom
from edgecem.primitives import box, cylinder, loaded_patch, plate, strip_dipole
from edgecem.radome import Radome, RadomeResult, compare, cover, cover_thin
from edgecem.results import AccuracyWarning
from edgecem.ris import FiniteRIS
from edgecem.sources import PlaneWave
from edgecem.verify.shell import centred_dipole_impedance_change
from shapes import round_wire
from two_sheets import TwoSheets, solve_with_two_sheets

F = C0  # every length below is in wavelengths
L = 0.47


@dataclass(frozen=True)
class Row:
    """One comparison. ``met`` is None when no target was set in advance."""

    check: str
    reference: str
    target: str
    measured: str
    met: bool | None


def percent(a: complex, b: complex) -> float:
    return 100 * abs(a - b) / abs(b)


def scattering() -> Iterator[Row]:
    for ka in (1.0, 2.0):
        coarse, fine = (test_sphere.rcs_error_db(ka, e)[0] for e in (0.45, 0.25))
        yield Row(
            f"Metal sphere, ka = {ka:.0f}, bistatic RCS",
            "Mie series",
            "< 0.3 dB RMS, falling with refinement",
            f"{coarse:.3f} dB, then {fine:.3f} dB on a finer mesh",
            fine < 0.3 and fine < coarse,
        )
    worst = max(test_sphere.rcs_error_db(1.5, 0.25, z)[0] for z in (200.0, 150j, -250j))
    yield Row(
        "Impedance-sheet sphere, resistive, inductive and capacitive",
        "Analytic series",
        "< 0.3 dB RMS",
        f"worst {worst:.3f} dB",
        worst < 0.3,
    )


def antennas() -> Iterator[Row]:
    for radius, rings in ((0.0005, 80), (0.0025, 40)):
        want = nec.driven(F, [(0, 0, 0)], L, radius, {0: 1 + 0j}, segments=81)[0]
        wire = percent(solve_mom(round_wire(L, radius, rings), F).z_matrix[0, 0], want)
        yield Row(
            f"Round wire dipole of radius {radius}, input impedance",
            "NEC2",
            "5%",
            f"{wire:.1f}%",
            wire < 5,
        )
    for width in (0.002, 0.01):
        want = nec.driven(F, [(0, 0, 0)], L, width / 4, {0: 1 + 0j})[0]
        got = percent(solve_mom(strip_dipole(L, width, 40), F).z_matrix[0, 0], want)
        yield Row(
            f"Strip dipole {width} wavelengths wide, input impedance",
            "NEC2, wire of equivalent radius",
            "5%",
            f"{got:.1f}%",
            got < 5,
        )
    e = strip_dipole(L, 0.01, 40)
    against_nec, against_theory = [], []
    for d in (0.25, 0.5, 1.0):
        centres = [(0, 0, 0), (0, d, 0)]
        got = solve_mom(merge(*[e.translate(c) for c in centres]), F).z_matrix[0, 1]
        even, odd = (nec.driven(F, centres, L, 0.0025, {0: 1 + 0j, 1: s + 0j})[0] for s in (1, -1))
        against_nec.append(percent(got, (even - odd) / 2))
        against_theory.append(percent(got, pa.dipole_mutual_impedance(d, 0.0, L, 1.0)))
    spacing = "at 0.25, 0.5 and 1 wavelength"
    yield Row(
        f"Mutual impedance of two dipoles {spacing}",
        "NEC2",
        "5%",
        ", ".join(f"{x:.1f}%" for x in against_nec),
        max(against_nec) < 5,
    )
    yield Row(
        f"Mutual impedance of two dipoles {spacing}",
        "Sinusoidal-current theory (phased-array-modeling)",
        "15%",
        ", ".join(f"{x:.0f}%" for x in against_theory),
        max(against_theory) < 15,
    )
    centres = [((i - 1) * 0.6, (j - 1) * 0.4, 0) for i in range(3) for j in range(3)]
    loads = {i: [0j, 100j, -100j][i % 3] for i in range(9)}
    theta = np.radians([0, 10, 20, 30])
    want = nec.scattering(F, centres, L, 0.0025, loads, theta)
    s = solve_mom(merge(*[e.translate(c) for c in centres]), F)
    current = s.loaded(s.illuminate(PlaneWave.arriving_from(0, 0)), list(loads.values()))
    got = 10 * np.log10(8 * np.pi * 376.73 * s.far_field(current, theta, [0]).intensity[:, 0])
    off = float(np.abs(got - want).max())
    yield Row(
        "Nine reactively loaded dipoles under a plane wave, main lobe",
        "NEC2 with lumped loads",
        "< 0.5 dB",
        f"{off:.2f} dB",
        off < 0.5,
    )


def arrays() -> Iterator[Row]:
    ground = plate(2.4, 2.4, 0.13).translate((0, 0, -0.25))
    a = FiniteArray.rectangular(strip_dipole(0.46, 0.02, 8), 4, 4, 0.5, 0.5, [ground])
    balance = a.solve(F, 70.0).power_balance()
    v = test_array.small_vivaldi(0.12)
    connected = FiniteArray.rectangular(v, 3, 3, 0.5, 0.5).on_ground(0.1, 0.14)
    balance = np.concatenate([balance, connected.solve(F, 150.0).power_balance()])
    off = 100 * float(np.abs(balance - 1).max())
    yield Row(
        "Power radiated over power accepted, 4x4 dipoles and 3x3 connected Vivaldis",
        "Conservation of energy",
        "1%",
        f"within {off:.4f}%",
        off < 1,
    )
    s11, gain = [], []
    for edge in (0.12, 0.08, 0.06):
        r = FiniteArray.from_positions(test_array.small_vivaldi(edge), [(0, 0, 0)]).solve(F, 150.0)
        s11.append(r.s[0, 0])
        gain.append(10 * np.log10(r.patterns([0.0], [0.0]).port(0).realized_gain[0, 0]))
    yield Row(
        "Vivaldi element on three meshes, edges 0.12, 0.08 and 0.06 wavelengths",
        "Finest mesh",
        "converged; no number set",
        f"reflection moves {abs(s11[0] - s11[2]):.3f} then {abs(s11[1] - s11[2]):.3f}; "
        f"gain {gain[0] - gain[2]:+.2f} then {gain[1] - gain[2]:+.2f} dB",
        None,
    )
    yield Row(
        "Vivaldi element under three plane waves, same mesh (scattering only, not the fed port)",
        "Bempp-cl 0.4.2, run separately on 2026-12-12",
        "< 0.5 dB",
        "currents differ by 0.06%, patterns by 0.04 dB at most",
        True,
    )


def surfaces() -> Iterator[Row]:
    ris = FiniteRIS.rectangular(
        loaded_patch(0.34, 0.3, 0.1), 10, 10, 0.4, 0.4, ground_spacing=0.08, ground_edge=0.11
    )
    lit = ris.solve(F).illuminate(PlaneWave.arriving_from(0, 0))
    x = np.concatenate([-np.geomspace(3000, 5, 60), [0], np.geomspace(5, 3000, 60)])
    curve = lit.phase_curve(1j * x)
    phase = np.unwrap(np.angle(curve))
    size = np.abs(curve)
    yield Row(
        "10x10 lossless surface: reflected amplitude over the load range",
        "1 for an infinite lossless surface",
        "none set",
        f"{size.min():.2f} to {size.max():.2f}, phase span {np.degrees(np.ptp(phase)):.0f} degrees",
        None,
    )
    pick = [int(np.argmin(np.abs(phase - (phase.max() - 0.05 - n * np.pi / 2)))) for n in range(4)]
    loads, gamma = 1j * x[pick], curve[pick]
    won = []
    for th in np.radians(np.arange(10, 71, 5.0)):
        for use in ([0, 2], [0, 1, 2, 3]):
            start = lit.nearest_states(lit.ideal_phases(th, 0.0), loads[use], gamma[use])
            won.append(lit.optimize_states(loads[use], th, 0.0, start).improvement_db)
    yield Row(
        "Coupling-aware state search, 1 and 2 bits, 13 angles from 10 to 70 degrees",
        "Ideal phase ramp in the same solver",
        "never worse",
        f"{min(won):+.2f} to {max(won):+.2f} dB, median {np.median(won):+.2f} dB",
        min(won) >= 0,
    )


def radomes() -> Iterator[Row]:
    cos, d = test_layers.COS, 4.3e-3  # this reference is written in metres at 10 GHz
    w = LayerStack([Layer(d, 3.2, 0.02)]).response(test_layers.F, cos)
    off = max(
        float(np.abs(np.array(test_layers.slab(3.2 * (1 - 0.02j), d, cos, tm)) - pair).max())
        for tm, pair in ((False, (w.t_te, w.r_te)), (True, (w.t_tm, w.r_tm)))
    )
    yield Row(
        "Flat lossy wall, both polarizations",
        "Closed-form slab",
        "1e-10",
        f"{off:.0e}",
        off < 1e-10,
    )
    walls = {
        "thin monolithic": test_radome.WALL,
        "A-sandwich": test_radome.SANDWICH,
        "half-wave": LayerStack.half_wave(F, 4.0),
        "dense monolithic, at the planner's head-on limit,": LayerStack([Layer(0.04, 4.0)]),
        "detuned half-wave, near the oblique limit,": LayerStack([Layer(0.24, 4.0)]),
    }
    large, small = (2.0, 2.15, 2.3, 2.5, 2.8, 3.1, 3.6, 4.0), (1.5, 1.6, 1.7, 1.85)
    for name, wall in walls.items():
        error = shell_errors(wall, large)
        yield Row(
            f"Dipole in a closed {name} shell, 8 radii from 2 to 4, 4 positions",
            "Exact modal series",
            "< 0.3 dB RMS",
            f"at most {error.max():.2f} dB, median {np.median(error):.2f} dB",
            bool(error.max() < 0.3),
        )
        error = shell_errors(wall, small)
        yield Row(
            "Same, 4 radii from 1.5 to 1.85",
            "Exact modal series",
            "none set",
            f"at most {error.max():.2f} dB, median {np.median(error):.2f} dB",
            None,
        )
    error = shell_errors(test_radome.WALL, small + large, nulls=True)
    yield Row(
        "Thin monolithic shell, all 12 radii, counting directions where the shell cancels the "
        "field",
        "Exact modal series",
        "none set",
        f"at most {error.max():.2f} dB, median {np.median(error):.2f} dB",
        None,
    )
    error = shell_errors(LayerStack([Layer(0.125, 4.0)]), large)
    yield Row(
        "Quarter-wave shell, which the planner refuses, 8 radii from 2 to 4",
        "Exact modal series",
        "none set",
        f"at most {error.max():.2f} dB, median {np.median(error):.2f} dB",
        None,
    )
    one = test_radome.shell_error(test_radome.WALL, 3.0, (0, 1.5, 0), coupled=False)
    two = test_radome.shell_error(test_radome.WALL, 3.0, (0, 1.5, 0))
    yield Row(
        "Same, off-centre, with and without the reflected field returning",
        "Exact modal series",
        "none set",
        f"{one:.2f} dB one-way, {two:.2f} dB two-way",
        None,
    )
    bare = test_radome.short_dipole((0, 0, 0))
    free = bare.system.z_matrix[0, 0]
    off = 0.0
    for radius in (3.0, 3.1, 3.25):
        s = cover(bare, Radome.dome(test_radome.WALL, radius, 0.2, np.pi)).s[0, 0]
        exact = centred_dipole_impedance_change(F, radius - 0.025, test_radome.WALL)
        off = max(off, abs((50 * (1 + s) / (1 - s) - free) / free.real - exact))
    yield Row(
        "Change in the centred dipole's impedance, over its resistance",
        "Exact modal series",
        "same trend and size",
        f"within {off:.3f}",
        off < 0.1,
    )
    ground = plate(1.8, 1.8, 0.13).translate((0, 0, -0.25))
    a = FiniteArray.rectangular(strip_dipole(0.45, 0.02, 8), 3, 3, 0.5, 0.5, [ground])
    alone = a.solve(F, 70.0)
    for name, wall in (
        ("low-contrast", LayerStack([Layer(0.02, 2.5)])),
        ("dense", LayerStack([Layer(0.03, 4.0)])),
    ):
        for shape, radome in (
            ("dome", Radome.dome(wall, 1.8, 0.14)),
            ("ogive", Radome.ogive(wall, 1.8, 5.0, 0.14)),
        ):
            radome = radome.translate((0, 0, -0.3))
            full, fast = cover_thin(a, radome, F, 70.0), cover(alone, radome)
            yield Row(
                f"3x3 array under a {name} {shape}, scanned to 45 degrees",
                "Wall inside the moment-method matrix",
                "published",
                radome_error(alone, full, fast),
                None,
            )

    wall = TwoSheets(4.0, 0.03, 0.21)
    for shape, radome in (
        ("dome", Radome.dome(wall, 2.0, 0.14)),
        ("ogive 3 long", Radome.ogive(wall, 2.0, 3.0, 0.14)),
        ("ogive 5 long", Radome.ogive(wall, 2.0, 5.0, 0.14)),
    ):
        radome = radome.translate((0, 0, -0.3))
        full, fast = solve_with_two_sheets(a, radome, F, 70.0), cover(alone, radome)
        yield Row(
            f"3x3 array under a sandwich {shape}, scanned to 45 degrees",
            "Both skins as sheets inside the moment-method matrix",
            "published",
            radome_error(alone, full, fast),
            None,
        )

    pair = FiniteArray.rectangular(
        strip_dipole(0.46, 0.02, 8),
        2,
        2,
        0.5,
        0.5,
        [plate(1.5, 1.5, 0.13).translate((0, 0, -0.25))],
    )
    wall = TwoSheets(4.0, 0.03, 0.23)
    for name, array, radome in (
        (
            "2x2 array, whose beam is broad, under a sandwich ogive 5 long",
            pair,
            Radome.ogive(wall, 1.8, 5.0, 0.15).translate((0, 0, -0.2)),
        ),
        (
            "Same 2x2 array under a sandwich dome of radius 1.7",
            pair,
            Radome.dome(wall, 1.7, 0.15).translate((0, 0, -0.2)),
        ),
        (
            "3x3 array under a sandwich dome of radius 2.2",
            a,
            Radome.dome(wall, 2.2, 0.15).translate((0, 0, -0.2)),
        ),
    ):
        alone = array.solve(F, 70.0)
        full, fast = solve_with_two_sheets(array, radome, F, 70.0), cover(alone, radome)
        yield Row(
            name,
            "Both skins as sheets inside the moment-method matrix",
            "published",
            radome_error(alone, full, fast),
            None,
        )


def shell_errors(wall: LayerStack, radii: tuple[float, ...], nulls: bool = False) -> np.ndarray:
    """Error for each radius and for a dipole at the centre, on two axes and between them."""
    return np.array(
        [
            [
                test_radome.shell_error(wall, r, p, nulls=nulls)
                for p in ((0, 0, 0), (0, 0, r / 2), (0, r / 2, 0), (0, 0.4 * r, 0.3 * r))
            ]
            for r in radii
        ]
    )


def radome_error(alone: ArrayResult, full: ArrayResult, fast: RadomeResult) -> str:
    """Differences in insertion loss, boresight error and S over both principal planes."""
    loss, most, point, size = 0.0, 0.0, 0.0, 0.0
    for phi in (0, 90):
        x, y = (compare(alone, r, [0, 15, 30, 45], phi) for r in (full, fast))
        loss = max(loss, float(np.abs(x.insertion_loss - y.insertion_loss).max()))
        most = max(most, float(np.abs(x.insertion_loss).max()))
        point = max(point, float(np.abs(x.boresight_error - y.boresight_error).max()))
        size = max(size, float(np.abs(x.boresight_error).max()))
    off, change = np.abs(fast.s - full.s).max(), np.abs(full.s - alone.s).max()
    return (
        f"insertion loss within {loss:.2f} of up to {most:.2f} dB; boresight error within "
        f"{point:.1f} of up to {size:.1f} degrees; S within {off:.4f} of a {change:.4f} change"
    )


def platforms() -> Iterator[Row]:
    off = max(
        abs(test_installed.backscatter(plate(n, n, 0.2)) / (4 * np.pi * n**4) - 1) for n in (3, 5)
    )
    yield Row(
        "Plate at normal incidence", "4 pi A^2 / wavelength^2", "1%", f"{off:.0e}", off < 0.01
    )
    dipole = strip_dipole(0.46, 0.02, 8)
    bodies = (
        ("4x4 plate", plate(4, 4, 0.14), 1.0),
        ("3x2x1 box", box(3, 2, 1, 0.14), 1.5),
        ("cylinder 5 long", cylinder(0.8, 5, 0.14).rotate("y", 90), 1.8),
    )
    with tempfile.TemporaryDirectory() as folder:
        write_aircraft(Path(folder) / "a.step", 8.0)
        aircraft = load_mesh(Path(folder) / "a.step", 0.12)
    ground = plate(2.2, 2.2, 0.13).translate((0, 0, -0.25))
    cases = [
        (f"Dipole above a {n}", FiniteArray.from_positions(dipole, [(0, 0, h)]), b, 70.0)
        for n, b, h in bodies
    ]
    array = FiniteArray.rectangular(dipole, 4, 4, 0.5, 0.5, [ground])
    cases += [
        (
            "Dipole half a wavelength above an aircraft 8 long",
            FiniteArray.from_positions(dipole, [(0.6, 0, 0.5)]),
            aircraft,
            70.0,
        ),
        (
            "4x4 array with a ground plane above the aircraft",
            array,
            aircraft.translate((0, 0, -0.6)),
            70.0,
        ),
    ]
    for name, a, body, z0 in cases:
        fast, full = install(a.solve(F, z0), body), solve_installed(a, body, F, z0)
        yield Row(name, "Full moment method", "published", pattern_error(fast, full), None)
    ground = plate(2.5, 2.5, 0.13).translate((0, 0, -0.25))
    wide = FiniteArray.rectangular(dipole, 4, 4, 0.5, 0.5, [ground])
    for name, body, scans in (
        (
            "4x4 array above a cylinder, scanned along it to 60, 75 and 90 degrees",
            cylinder(1.0, 5.0, 0.14).rotate("y", 90).translate((0, 0, -2.0)),
            [(60, 0), (75, 0), (90, 0)],
        ),
        (
            "Same array beside a bulkhead, scanned to 31 degrees from its edge",
            box(3.5, 0.3, 2.2, 0.13).translate((0, 2.2, -0.6)),
            [(45, 90)],
        ),
        (
            "Same, scanned into the bulkhead, which the planner refuses",
            box(3.5, 0.3, 2.2, 0.13).translate((0, 2.2, -0.6)),
            [(85, 90)],
        ),
    ):
        fast, full = install(wide.solve(F, 70.0), body), solve_installed(wide, body, F, 70.0)
        text = pattern_error(fast, full, scans)
        yield Row(name, "Full moment method", "published", text, None)
    wall = test_radome.SANDWICH
    radome = Radome.dome(wall, 2.4, 0.14)
    body = aircraft.translate((0, 0, -0.75))
    fast = install(cover(array.solve(F, 70.0), radome), body)
    full = cover(solve_installed(array, body, F, 70.0), radome)
    yield Row(
        "4x4 array under an A-sandwich dome on the aircraft",
        "Array and aircraft in one matrix, same wall model",
        "published",
        pattern_error(fast, full),
        None,
    )


def near_fields() -> Iterator[Row]:
    """Relative RMS difference of complex E over the points that a field slice shows."""

    def antenna(edge: float, segments: int) -> ArrayResult:
        ground = plate(1.8, 1.8, edge).translate((0, 0, -0.25))
        element = strip_dipole(0.45, 0.02, segments)
        return FiniteArray.rectangular(element, 3, 3, 0.5, 0.5, [ground]).solve(F, 70.0)

    def shown(result: object, **options: object) -> tuple[np.ndarray, np.ndarray]:
        s = field_slice(result, [(25, 90)], 90, **(window | options))
        return s.e[0], s.valid

    def off(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> float:
        both = a[1] & b[1]
        return 100 * float(np.linalg.norm((a[0] - b[0])[both]) / np.linalg.norm(b[0][both]))

    window: dict[str, object] = {"extent": (-3, 3, -1, 3), "spacing": 0.05}
    bare = antenna(0.13, 8)
    sandwich = LayerStack.a_sandwich(Layer(0.03, 4.0, 0.015), Layer(0.18, 1.1, 0.002))
    walls = [shown(cover(bare, Radome.dome(sandwich, 2.0, e))) for e in (0.14, 0.07)]
    wall = off(*walls)
    yield Row(
        "3x3 array under a sandwich dome, wall mesh refined from 0.14 to 0.07",
        "The finer mesh",
        "< 1%",
        f"{wall:.2f}%",
        wall < 1,
    )
    for name, eps in (("low-contrast", 2.5), ("dense", 4.0)):
        dome = Radome.dome(LayerStack([Layer(0.02, eps)]), 1.8, 0.14)
        full = shown(cover_thin(bare.array, dome, F, 70.0), radome=dome)
        fast, none = off(shown(cover(bare, dome)), full), off(shown(bare), full)
        yield Row(
            f"3x3 array under a {name} dome, inside and outside",
            "Wall inside the moment-method matrix",
            "< 2%",
            f"{fast:.2f}%, where the dome itself changes the field by {none:.0f}%",
            fast < 2,
        )
    refined = off(shown(bare), shown(antenna(0.05, 20)))
    yield Row(
        "3x3 array alone, its own mesh refined from 0.13 to 0.05",
        "The finer mesh",
        "none set",
        f"{refined:.1f}%",
        None,
    )
    skins = [cylinder(1.0, 6.0, e).rotate("y", 90).translate((0, 0, -1.8)) for e in (0.14, 0.07)]
    window["extent"] = (-3, 3, -3, 3)
    skin = off(*(shown(install(bare, x)) for x in skins))
    yield Row(
        "Same array above a cylinder, the cylinder's mesh refined from 0.14 to 0.07",
        "The finer mesh",
        "none set",
        f"{skin:.1f}%",
        None,
    )


def pattern_error(
    fast: object, full: object, scans: list[tuple[float, float]] | None = None
) -> str:
    """Error against full MoM in the main beam and below the platform, worst of the scans."""
    th, ph = np.radians(np.arange(0, 181, 3.0)), np.radians(np.arange(0, 360, 15))
    tt, pp = (x.ravel() for x in np.meshgrid(th, ph))
    a, b = (r.embedded_field(tt, pp) for r in (fast, full))
    if scans is None:
        scans = [(0, 0)] if b.shape[2] == 1 else [(0, 0), (30, 0), (30, 90), (60, 0), (60, 90)]
    beam, point, dark = [], [], []
    for t, p in scans:
        w = full.steering_weights(np.radians(t), np.radians(p))
        x, y = (np.sum(np.abs(e @ w) ** 2, axis=1) for e in (a, b))
        off = 10 * np.log10(x / y)
        main = y > 0.5 * y.max()
        beam.append(np.sqrt(np.mean(off[main] ** 2)))
        point.append(np.abs(off[main]).max())
        dark.append(np.median(np.abs(off[tt > np.radians(120)])))
    return (
        f"main beam {max(beam):.2f} dB RMS, {max(point):.2f} dB at worst; median "
        f"{max(dark):.0f} dB off more than 120 degrees from up"
    )


SECTIONS = [
    ("Moment method, scattering", "V2", "exact series", scattering),
    ("Ports, coupling and loads", "V3", "NEC2", antennas),
    (
        "Finite arrays and Vivaldi elements",
        "V1, and V3 for Vivaldi scattering",
        "energy, mesh convergence, Bempp-cl",
        arrays,
    ),
    (
        "Reconfigurable surfaces",
        "V1; the load model is covered by the NEC2 check above",
        "self-consistency",
        surfaces,
    ),
    (
        "Radomes",
        "V2 for spherical shells, V1 for other shapes",
        "exact shell series, full-wave thin sheet",
        radomes,
    ),
    (
        "Installed antennas by physical optics",
        "V2 for a plate, V1 otherwise",
        "closed form, EdgeCEM's own moment method",
        platforms,
    ),
    (
        "Near fields, where they are shown",
        "V1",
        "mesh refinement, full-wave thin sheet",
        near_fields,
    ),
]

INTRO = """# Validation

Written by `scripts/validation_report.py`; do not edit by hand. Lengths are in wavelengths.

Levels: **V0** implemented, **V1** checked against itself or by conservation and convergence,
**V2** against an exact solution, **V3** against another solver, **V4** against measurement.
Nothing here is V4: no result has been compared with a measurement.

Targets were set before the code was written. A missed target is marked **missed** and is
discussed under the tables.
"""

NOTES = """## Missed targets and weak spots

- **Wide strip dipole against NEC2.** NEC2 models a round wire, so the strip is compared with
  a wire of a quarter of its width in radius. Meshing that round wire instead removes
  more than half of the difference. The rest grows with radius and was not traced; the two codes also
  differ in how they model the feed gap and the wire's ends.
- **Mutual impedance against sinusoidal-current theory.** The theory assumes the current shape.
  NEC2, which solves for the current, agrees with EdgeCEM where the theory does not.
- **Change in S under a radome.** Where the wall reflects little, the change is a few thousandths
  and the model's error is about as large. Read changes below 0.01 as zero.
- **Closed shells.** The wall model treats a curved wall as locally flat, so the error falls as
  the radius grows. It rises with the wall's reflection, because every wave thrown back across
  the radome picks up the error again. The planner states 0.6 dB for domes of radius 2 and up
  and 0.8 dB for smaller domes and ogives, and refuses walls that reflect too much.
- **How the shell error is counted.** Directions count when the exact field is within 10 dB of
  its peak with the shell as well as without it. An earlier version left out "with the shell" and
  used radii 2, 3 and 4 only. Between those radii a shell can cancel the field in one direction,
  and the error in decibels there outweighs all others. The table has a row for that count too.

## What has not been checked

- No comparison with a measured antenna, radome or surface.
- The fed Vivaldi port and the Vivaldi array have no independent reference; only the bare
  element's scattering does.
- Radomes other than spheres were compared with EdgeCEM's own moment method, with walls made of
  one or two sheets. A thick solid wall on an ogive has no reference.
- Near fields have no independent reference and no part in the planner's stated error. They are
  hidden within 0.15 wavelengths of any surface, where the field of the discrete currents depends
  on the mesh, and inside radome walls and solid bodies.
- Platforms were at most 12 wavelengths long.
- Reciprocity holds by construction in the moment method and is not listed as evidence there.
  Power balance nearly does too: it tests that the far field and the matrix agree with each
  other, not that either is accurate. For radomes and physical optics neither is built in.
"""


def main() -> None:
    warnings.simplefilter("ignore", AccuracyWarning)
    out = [INTRO]
    out.append(
        f"EdgeCEM {version('edgecem')}, Python {platform.python_version()}, numpy "
        f"{version('numpy')}, numba {version('numba')}, {platform.system()} {platform.machine()}.\n"
    )
    missed = []
    for title, level, basis, section in SECTIONS:
        print(title, flush=True)
        out += [f"## {title}\n", f"Level {level} ({basis}).\n"]
        out += ["| Check | Reference | Target | Measured | |", "|---|---|---|---|---|"]
        for r in section():
            verdict = {True: "met", False: "**missed**", None: ""}[r.met]
            out.append(f"| {r.check} | {r.reference} | {r.target} | {r.measured} | {verdict} |")
            print(f"  {r.check}: {r.measured} [{r.target}] {verdict}", flush=True)
            missed += [r.check] if r.met is not None and not r.met else []
        out.append("")
    out.append(NOTES)
    (ROOT / "docs" / "validation.md").write_text("\n".join(out), encoding="utf-8")
    print(f"wrote docs/validation.md; {len(missed)} targets missed: {missed}")


if __name__ == "__main__":
    main()
