"""Apertures on a gimbal, bare and behind radomes, against exact and full-wave answers."""

import tracemalloc
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import jv

from dish_walls import beam_error
from edgecem.apertures import SUM, Aperture
from edgecem.array import FiniteArray
from edgecem.constants import C0, ETA0, wavenumber
from edgecem.fields import field_plane, field_slice
from edgecem.fixed import aperture_antenna, boresight_error, cover_fixed
from edgecem.layers import Layer, LayerStack
from edgecem.primitives import strip_dipole
from edgecem.radome import Radome, compare
from edgecem.sources import PointSources
from exact_shell import in_shell

F = C0  # one metre is one wavelength
K = wavenumber(F)
DISH = Aperture.circular(3.0, edge_taper_db=10)
HALF_WAVE = LayerStack([Layer(0.5 / np.sqrt(3.2), 3.2, 0.01)])
SKIN = LayerStack([Layer(0.03, 3.2, 0.01)])
SANDWICH = LayerStack.a_sandwich(Layer(0.03, 3.3, 0.01), Layer(0.2, 1.1, 0.002))


@pytest.mark.parametrize(("taper", "share"), [(0, 1.0), (10, 0.91747), (20, 0.81757)])
def test_directivity_of_a_tapered_dish(taper, share):
    """Balanis, Antenna Theory, table 12.2: parabola on a pedestal. True for large dishes."""
    source = Aperture.circular(12.0, edge_taper_db=taper).sources(F).combine(SUM)
    f = np.array(source.far_field(K, [0.0], [0.0]))
    gain = 4 * np.pi * np.sum(np.abs(f) ** 2) / ETA0  # half a watt radiated
    assert gain / (np.pi * 12) ** 2 == pytest.approx(share, rel=0.015)


@pytest.mark.parametrize("taper", [0, 10, 20])
@pytest.mark.parametrize("size", [2.0, 3.0])
def test_directivity_of_a_small_dish(size, taper):
    """Integrated from the pattern of Huygens currents on a disc, with Bessel functions."""
    low = 10 ** (-taper / 20)
    t = np.linspace(1e-6, np.pi, 20001)
    u = np.pi * size * np.sin(t)
    f = low * 2 * jv(1, u) / u + (1 - low) * 4 * jv(2, u) / u**2
    power = np.trapezoid((f * (1 + np.cos(t)) / 2) ** 2 * np.sin(t), t) * 2 * np.pi
    want = 4 * np.pi * ((1 + low) / 2) ** 2 / power
    source = Aperture.circular(size, edge_taper_db=taper).sources(F).combine(SUM)
    got = 4 * np.pi * np.sum(np.abs(source.far_field(K, [0.0], [0.0])) ** 2) / ETA0
    assert abs(10 * np.log10(got / want)) < 0.01


def test_a_rectangle_radiates_a_sinc():
    source = Aperture.rectangular(6.0, 3.0).sources(F).combine(SUM)
    th = np.radians([0.0, 5.0, 14.0, 17.0])
    e = np.abs(source.far_field(K, th, np.zeros(4))[0][:, 0])
    want = np.abs(np.sinc(6 * np.sin(th))) * (1 + np.cos(th)) / 2
    np.testing.assert_allclose(e / e[0], want, atol=2e-3)


def test_near_field_does_not_depend_on_the_sampling():
    points = np.array([[0, 0, 0.5], [1, 0.5, 0.5], [1.7, 0, 0.5], [2, 2, 2.0]])
    e, fine = (
        DISH.sources(F, spacing).combine(SUM).fields(K, points)[0] for spacing in (None, 0.05)
    )
    assert np.abs(e - fine).max() < 2e-3 * np.abs(fine).max()


@pytest.mark.parametrize(
    "bad",
    [
        {"size_x": 0.0},
        {"size_y": 2.0},
        {"edge_taper_db": -1.0},
        {"polarization_deg": np.nan},
        {"shape": "oval"},
    ],
)
def test_impossible_apertures_are_refused(bad):
    good = {"shape": "circular", "size_x": 1.0, "size_y": 1.0}
    with pytest.raises(ValueError, match=r"aperture|polarization|taper"):
        Aperture(**(good | bad))


def test_gimbal_turns_the_beam_and_not_its_polarization():
    pointing = [(0.0, 0.0), (0.0, np.pi / 2), (0.5, 0.3), (-0.5, 0.3)]
    a = aperture_antenna(DISH, F, pointing, arm=0.4)
    assert len(a.beams) == 3  # straight ahead is the same in every plane
    gain = [a.scan([np.degrees(t)], np.degrees(p)).realized_gain[0] for t, p in pointing]
    np.testing.assert_allclose(gain, gain[0], atol=1e-9)
    w = a.steering_weights(0.5, 0.3)
    centre = np.array([0.5]), np.array([0.3])
    assert np.argmax(np.abs(a.embedded_field([0.4, 0.5, 0.6], [0.3] * 3) @ w).sum(axis=1)) == 1
    f = (a.embedded_field(*centre) @ w)[0]
    # x polarization turned about an axis in the xy plane is Ludwig's third definition
    assert abs(f[0] * np.sin(0.3) + f[1] * np.cos(0.3)) < 1e-9 * np.abs(f).max()
    with pytest.raises(ValueError, match="turns to theta and phi of"):
        a.steering_weights(0.2, 0.3)
    np.testing.assert_allclose(a.power_balance(), 1.0, atol=1e-6)


def test_reaction_agrees_with_the_moment_method():
    """The reciprocity integral, for an antenna whose reaction is known in full."""
    array = FiniteArray.rectangular(strip_dipole(0.46, 0.02, 8), 2, 1, 0.5, 0.5).solve(F, 70.0)
    rng = np.random.default_rng(1)
    points = rng.normal(size=(5, 3)) + np.array([0, 0, 3.0])
    j, m = rng.normal(size=(2, 5, 3, 2)) + 1j * rng.normal(size=(2, 5, 3, 2))
    outside = PointSources(points, 1e-3 * j, 0.3 * m)
    known = aperture_antenna(DISH, F)
    known = replace(known, own=array.sources())
    known = replace(known, beams=(replace(known.beams[0], ports=slice(0, 2)),))
    np.testing.assert_allclose(known.reaction(outside), array.reaction(outside), rtol=1e-9)


def test_transparent_wall_changes_nothing():
    a = aperture_antenna(DISH, F, [(0.3, 0.0)])
    c = cover_fixed(a, Radome.dome(LayerStack([Layer(0.1, 1.0)]), 3.0, 0.2))
    assert np.abs(c.s).max() < 1e-12
    assert compare(a, c, [np.degrees(0.3)]).insertion_loss[0] == pytest.approx(0, abs=1e-9)
    assert boresight_error(a, c, 0.3, 0.0) == pytest.approx((0, 0), abs=1e-9)


@pytest.mark.parametrize("wall", [SKIN, HALF_WAVE, SANDWICH], ids=["skin", "half-wave", "sandwich"])
def test_dish_in_a_shell_against_the_exact_series(wall):
    """Off-centre and turned, so that no symmetry helps."""
    a = aperture_antenna(DISH, F, [(np.radians(30), 0.0)], arm=1.0)
    exact, got = in_shell(a, wall, 3.0), cover_fixed(a, Radome.dome(wall, 3.0, 0.2, np.pi))
    assert beam_error(a, exact, got, 30) < 0.06
    want, have = (np.degrees(boresight_error(a, x, np.radians(30), 0.0)) for x in (exact, got))
    np.testing.assert_allclose(have, want, atol=0.05)


def test_a_beam_does_not_depend_on_the_others_in_the_scan():
    radome = Radome.ogive(HALF_WAVE, 2.4, 4.0, 0.2).translate((0, 0, -0.8))
    beams = [(0.0, 0.0), (np.radians(20), 0.0), (np.radians(35), np.radians(90))]
    together = cover_fixed(aperture_antenna(DISH, F, beams, 0.2), radome)
    for theta, phi in beams:
        alone = cover_fixed(aperture_antenna(DISH, F, [(theta, phi)], 0.2), radome)
        at = [theta - 0.1, theta, theta + 0.3], [phi] * 3
        a, b = (x.embedded_field(*at) @ x.steering_weights(theta, phi) for x in (together, alone))
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-3 * np.abs(b).max())


def test_checks_see_the_worst_gimbal_position_and_not_the_average():
    """A position that grazes the wall must not hide among others that do not."""
    wall = Radome.flat(HALF_WAVE, 16.0, 6.0, 2.0, 0.2)
    where = [(np.radians(t), 0.0) for t in (0, 5, 65)]
    alone = [cover_fixed(aperture_antenna(DISH, F, [x]), wall).report.details for x in where]
    together = cover_fixed(aperture_antenna(DISH, F, where), wall).report.details
    key = "radome_grazing_fraction"
    worst = max(d[key] for d in alone)
    assert worst > 3 * alone[0][key]
    assert together[key] == pytest.approx(worst, rel=1e-9)
    assert together["radome_last_change"] < 1e-3


def test_one_thread_gives_the_same_field():
    source = DISH.sources(F).combine([0.5, 0.5j, 0.5, -0.5])
    k, at = wavenumber(F), np.array([[0.3, 0.2, 1.0], [2.0, -1.0, 0.5]])
    for a, b in zip(source.fields(k, at), source.fields(k, at, alone=True), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-13)
    a, b = source.radiated_power(k), source.radiated_power(k, alone=True)
    np.testing.assert_allclose(a, b, rtol=1e-13)


def test_a_plane_through_an_antenna_on_a_gimbal_holds_its_one_beam():
    """Every position has its own field, so a plane cannot steer from one to another."""
    a = aperture_antenna(DISH, F, [(0.0, 0.0), (np.radians(40), 0.0)], arm=0.3)
    with pytest.raises(ValueError, match="one_beam"):
        field_plane(a)
    one = a.one_beam(np.radians(40), 0.0)
    window = {"extent": (-3, 3, -1, 3), "spacing": 0.15}
    plane, want = field_plane(one, **window), field_slice(one, [(40, 0)], **window)
    np.testing.assert_allclose(plane.beam(40).e, want.e, rtol=1e-9, atol=1e-9)
    for theta in (0, 12, -40):
        with pytest.raises(ValueError, match="turns to theta"):
            plane.beam(theta)
    behind = field_plane(one, 180, **window)  # the same plane seen from its other side
    np.testing.assert_allclose(
        behind.beam(-40).e, field_slice(one, [(-40, 180)], 180, **window).e, rtol=1e-9, atol=1e-9
    )


def test_a_second_radome_is_refused_and_not_put_in_place_of_the_first():
    once = cover_fixed(aperture_antenna(DISH, F), Radome.dome(SKIN, 2.6, 0.2))
    with pytest.raises(ValueError, match="already has a radome"):
        cover_fixed(once, Radome.dome(SKIN, 3.4, 0.2))


def test_long_apertures_are_sampled_in_pieces():
    """All the nodes of one rule for a long side would fill the memory."""
    tracemalloc.start()
    strip = Aperture.rectangular(1500.0, 2.0)
    xy, area, field = strip.samples(0.125)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(xy) == strip.count(0.125) == 12_000 * 16
    assert peak < 1e8
    assert area.sum() == pytest.approx(3000, rel=1e-12)
    assert area @ (np.cos(0.01 * xy[:, 0]) * field) == pytest.approx(
        2 * 2 * np.sin(0.01 * 750) / 0.01, rel=1e-10
    )
