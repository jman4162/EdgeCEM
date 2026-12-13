import json
from dataclasses import replace

import numpy as np
import pytest

from edgecem.array import FiniteArray
from edgecem.constants import C0, ETA0
from edgecem.installed import install, solve_installed
from edgecem.layers import Layer, LayerStack
from edgecem.mesh import clearance, merge
from edgecem.po import solve_po
from edgecem.primitives import (
    box,
    cylinder,
    ground_plane,
    plate,
    sphere,
    strip_dipole,
    strip_monopole,
)
from edgecem.radome import Radome, cover, cover_thin
from edgecem.results import AccuracyWarning
from edgecem.sources import PlaneWave
from two_sheets import TwoSheets, solve_with_two_sheets

F = C0  # one-metre wavelength
K = 2 * np.pi
DIPOLE = strip_dipole(0.46, 0.02, 8)


def backscatter(platform, theta=0.0):
    po = solve_po(platform, F, PlaneWave.arriving_from(theta, 0))
    f = po.currents.far_field(K, [theta], [0.0])
    return 4 * np.pi * float(abs(f[0][0, 0]) ** 2 + abs(f[1][0, 0]) ** 2)


@pytest.mark.parametrize("size", [3.0, 5.0])
def test_plate_rcs_at_normal_incidence(size):
    assert backscatter(plate(size, size, 0.2)) == pytest.approx(4 * np.pi * size**4, rel=0.01)


def test_plate_rcs_off_normal_follows_the_sinc_pattern():
    a, th = 4.0, np.radians(20)
    x = K * a * np.sin(th)
    want = 4 * np.pi * a**4 * (np.cos(th) * np.sin(x) / x) ** 2
    assert backscatter(plate(a, a, 0.1), th) == pytest.approx(want, rel=0.02)


def test_sphere_is_half_lit_and_scatters_like_its_cross_section():
    ball = sphere(3.0, 0.2)
    po = solve_po(ball, F, PlaneWave.arriving_from(0, 0))
    assert po.lit_fraction[0] == pytest.approx(0.5, abs=0.02)
    assert np.all(po.lit[ball.centroids[:, 2] < -0.2] == 0)
    assert backscatter(ball) == pytest.approx(np.pi * 9, rel=0.05)


def test_front_plate_shadows_the_one_behind():
    front, back = plate(2, 2, 0.2, "front"), plate(1, 1, 0.2, "back").translate((0, 0, -1))
    both = merge(front, back)
    po = solve_po(both, F, PlaneWave.arriving_from(0, 0))
    assert np.all(po.lit[both.region_mask("front")] == 1)
    assert np.all(po.lit[both.region_mask("back")] == 0)
    below = solve_po(both, F, PlaneWave.arriving_from(np.pi, 0))
    assert np.all(below.lit[both.region_mask("back")] == 1)


@pytest.mark.filterwarnings("ignore:closed conductor")
@pytest.mark.parametrize(
    ("platform", "height"),
    [
        (plate(4, 4, 0.14), 1.0),
        (box(3, 2, 1, 0.14), 1.5),
        (cylinder(0.8, 5, 0.14).rotate("y", 90), 1.8),
    ],
    ids=["plate", "box", "fuselage"],
)
def test_installed_pattern_and_reaction_match_full_mom(platform, height):
    array = FiniteArray.from_positions(DIPOLE, [(0, 0, height)])
    bare = array.solve(F, 70.0)
    fast, full = install(bare, platform), solve_installed(array, platform, F, 70.0)
    th = np.radians(np.arange(0, 75, 3.0))
    for phi in (0.0, np.pi / 2):
        a, b = (
            np.sum(np.abs(r.embedded_field(th, 0 * th + phi)) ** 2, axis=(1, 2))
            for r in (fast, full)
        )
        strong = b > 0.1 * b.max()
        assert np.sqrt(np.mean((10 * np.log10(a / b))[strong] ** 2)) < 0.7
    change = full.s - bare.s
    assert abs(fast.platform_reaction - change)[0, 0] < 0.3 * abs(change[0, 0])
    assert fast.power_balance()[0] == pytest.approx(1, abs=0.06)


def test_touching_platform_is_refused_by_po_and_handled_by_mom():
    mono = strip_monopole(0.23, 0.02, 6)
    array = FiniteArray.from_positions(mono, [(0, 0, 0)])
    ground = ground_plane(mono, 0.6, 0.12)
    dipole = FiniteArray.from_positions(DIPOLE, [(0, 0, 0)]).solve(F)
    with pytest.raises(ValueError, match="touches"):
        install(dipole, plate(2, 2, 0.14))
    full = solve_installed(array, ground, F)
    np.testing.assert_allclose(full.power_balance(), 1, atol=0.01)


def test_close_platform_warns():
    bare = FiniteArray.from_positions(DIPOLE, [(0, 0, 0.1)]).solve(F, 70.0)
    with (
        pytest.warns(AccuracyWarning, match="reflects up to"),
        pytest.warns(AccuracyWarning, match="strong coupling"),
    ):
        install(bare, plate(2, 2, 0.2))


def test_array_radome_and_platform_chain():
    array = FiniteArray.rectangular(DIPOLE, 2, 2, 0.6, 0.6).solve(F, 70.0)
    wall = LayerStack([Layer(0.03, 3.0, 0.01)])
    covered = cover(array, Radome.dome(wall, 1.3, 0.2))
    platform = cylinder(0.8, 4, 0.2).rotate("y", 90).translate((0, 0, -2.0))
    whole = install(covered, platform)
    n = [len(s.points) for s in (array.sources(), covered.wall, whole.platform.currents)]
    assert len(whole.sources().points) == sum(n)
    np.testing.assert_array_equal(whole.s, covered.s)
    scan = whole.scan([0, 30], 90)
    assert scan.realized_gain[0] > 5
    text = json.dumps(whole.diagnostics.to_dict())
    for phrase in ("radome wall locally flat", "no edge diffraction", "does not act back"):
        assert phrase in text
    # removing the radome recovers the plain installation
    plain = install(array, platform)
    glass = install(cover(array, Radome.dome(LayerStack([Layer(0.1, 1.0)]), 1.3, 0.2)), platform)
    th = np.radians([0, 50, 100])
    np.testing.assert_allclose(
        plain.embedded_field(th, 0 * th), glass.embedded_field(th, 0 * th), atol=1e-9 * ETA0
    )


def test_origins_are_required_for_antenna_sources():
    bare = FiniteArray.from_positions(DIPOLE, [(0, 0, 1)]).solve(F, 70.0)
    with pytest.raises(ValueError, match="origins"):
        solve_po(plate(1, 1, 0.2), F, bare.sources())
    with pytest.raises(ValueError, match="one origin"):
        solve_po(plate(1, 1, 0.2), F, bare.sources(), np.zeros((3, 3)))


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:closed conductor")
@pytest.mark.parametrize(
    "wall",
    [LayerStack([Layer(0.02, 3.5)]), TwoSheets(4.0, 0.03, 0.21)],
    ids=["thin", "sandwich"],
)
def test_radome_may_sit_close_to_a_jointly_solved_platform(wall):
    """Supports the planner's 0.03 wavelength limit between a wall's face and the platform."""
    ground = plate(1.5, 1.5, 0.13).translate((0, 0, -0.25))
    array = FiniteArray.rectangular(strip_dipole(0.46, 0.02, 8), 2, 2, 0.5, 0.5, [ground])
    body = cylinder(1.0, 4.0, 0.14).rotate("y", 90).translate((0, 0, -1.3))
    half = wall.thickness / 2
    radome = Radome.dome(wall, 1.7, 0.13).translate((0, 0, -0.27 + half))
    assert clearance(radome.mesh, body) - half == pytest.approx(0.03, abs=0.01)
    both = replace(array, mesh=merge(array.mesh, body))
    solve = solve_with_two_sheets if isinstance(wall, TwoSheets) else cover_thin
    exact = solve(both, radome, C0, 70.0)
    with pytest.warns(AccuracyWarning, match="platform solved with it"):
        model = cover(solve_installed(array, body, C0, 70.0), radome)
    theta, phi = (x.ravel() for x in np.radians(np.mgrid[0:91:3.0, 0:360:15.0]))
    e, m = exact.embedded_field(theta, phi), model.embedded_field(theta, phi)
    for scan in (0, 30, 60):
        a = exact.steering_weights(np.radians(scan), 0.0)
        g, h = (np.sum(np.abs(x @ a) ** 2, axis=1) for x in (e, m))
        main = g > 0.5 * g.max()
        assert np.sqrt(np.mean((10 * np.log10(h[main] / g[main])) ** 2)) < 0.25


def test_po_auto_orients_inverted_closed_platform():
    bare = FiniteArray.from_positions(DIPOLE, [(0, 0, 1.5)]).solve(F, 70.0)
    body = cylinder(0.8, 4.0, 0.2).rotate("y", 90)
    a = install(bare, body)
    b = install(bare, body.flipped())
    assert b.platform.lit_fraction.mean() > 0.1
    th = np.radians([0, 30, 60])
    np.testing.assert_allclose(
        a.embedded_field(th, 0 * th), b.embedded_field(th, 0 * th), atol=1e-9
    )


def test_solve_installed_warns_about_closed_platform_resonance():
    array = FiniteArray.from_positions(DIPOLE, [(0, 0, 0)])
    body = box(0.72, 0.72, 0.72, 0.14).translate((0, 0, -0.86))
    with pytest.warns(AccuracyWarning, match="closed conductor"):
        solve_installed(array, body, F, 70.0)


@pytest.mark.filterwarnings("ignore:closed conductor")
def test_vivaldi_on_platform_ledge_lights_top_face_and_matches_full_mom():
    from edgecem.primitives import vivaldi

    elem = vivaldi(0.5, 1.5, 0.45, 0.04, 0.14)
    array = FiniteArray.rectangular(elem, 2, 2, 0.5, 0.5).on_ground(0.15, 0.14)
    ledge = box(3.5, 2.5, 0.6, 0.14).translate((3.0, 0.0, -0.1))  # top at +0.2, above z=0 base
    fast = install(array.solve(F, 150.0), ledge)
    full = solve_installed(array, ledge, F, 150.0)
    assert fast.platform.lit_fraction.mean() > 0.2
    s_fast, s_full = fast.scan([0, 30, 60], 0), full.scan([0, 30, 60], 0)
    assert np.abs(s_fast.realized_gain - s_full.realized_gain).max() < 0.7


def test_ray_origins_stay_with_their_element_whichever_way_the_array_faces():
    from edgecem.installed import _ray_origins
    from edgecem.primitives import vivaldi

    heights = [(0, 0, z) for z in (0.0, 0.6, 1.2)]
    stack = FiniteArray.from_positions(DIPOLE.rotate("y", 90), heights)
    np.testing.assert_allclose(_ray_origins(stack), stack.mesh.port_positions, atol=1e-9)
    element = vivaldi(0.5, 1.5, 0.45, 0.04, 0.14)
    up = FiniteArray.rectangular(element, 2, 2, 0.5, 0.5).on_ground(0.15, 0.14)
    origins = _ray_origins(up)
    assert np.all(origins[:, 2] > up.mesh.port_positions[:, 2] + 0.2)
    np.testing.assert_allclose(origins[:, :2], up.mesh.port_positions[:, :2], atol=0.02)
    sideways = replace(up, mesh=up.mesh.rotate("y", 90))
    turned = np.column_stack([origins[:, 2], origins[:, 1], -origins[:, 0]])
    np.testing.assert_allclose(_ray_origins(sideways), turned, atol=1e-9)


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:closed conductor")
def test_physical_optics_holds_at_steep_scan_until_the_beam_meets_the_platform():
    """Supports the planner's 30 degree clearance between a beam and the platform."""
    ground = plate(2.5, 2.5, 0.13).translate((0, 0, -0.25))
    array = FiniteArray.rectangular(strip_dipole(0.46, 0.02, 8), 4, 4, 0.5, 0.5, [ground])
    bare = array.solve(C0, 70.0)
    theta, phi = (x.ravel() for x in np.radians(np.mgrid[0:181:3.0, 0:360:10.0]))

    def worst(body, scan, plane):
        a = bare.steering_weights(np.radians(scan), np.radians(plane))
        g, h = (np.sum(np.abs(f @ a) ** 2, axis=1) for f in body)
        main = h > 0.5 * h.max()
        return np.abs(10 * np.log10(g[main] / h[main])).max()

    def both(body):
        pair = install(bare, body), solve_installed(array, body, C0, 70.0)
        return [x.embedded_field(theta, phi) for x in pair]

    below = both(cylinder(1.0, 5.0, 0.14).rotate("y", 90).translate((0, 0, -2.0)))
    assert max(worst(below, t, 0) for t in (60, 75, 90)) < 0.5  # 52 to 22 degrees clear
    bulkhead = both(box(3.5, 0.3, 2.2, 0.13).translate((0, 2.2, -0.6)))
    assert worst(bulkhead, 45, 90) < 0.3  # 31 degrees clear
    assert worst(bulkhead, 85, 90) > 1.0  # the beam meets the platform
