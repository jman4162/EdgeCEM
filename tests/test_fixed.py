"""Apertures on a gimbal, bare and behind radomes, against exact and full-wave answers."""

from dataclasses import replace

import numpy as np
import pytest

from edgecem.apertures import SUM, Aperture
from edgecem.array import FiniteArray
from edgecem.constants import C0, ETA0, wavenumber
from edgecem.fixed import aperture_antenna, boresight_error, cover_fixed
from edgecem.layers import Layer, LayerStack
from edgecem.mom import solve_mom
from edgecem.primitives import strip_dipole
from edgecem.radome import Radome, compare
from edgecem.sources import PointSources
from exact_shell import in_shell
from two_sheets import TwoSheets

F = C0  # one metre is one wavelength
K = wavenumber(F)
DISH = Aperture.circular(3.0, edge_taper_db=10)
HALF_WAVE = LayerStack([Layer(0.5 / np.sqrt(3.2), 3.2, 0.01)])
SKIN = LayerStack([Layer(0.03, 3.2, 0.01)])
SANDWICH = LayerStack.a_sandwich(Layer(0.03, 3.3, 0.01), Layer(0.2, 1.1, 0.002))


def beam_error(bare, exact, got, theta_deg, phi_deg=0.0):
    """RMS error in decibels over the main beam to -10 dB, in the scan plane."""
    a = np.radians(theta_deg + np.arange(-30, 30.1, 1.0))
    phi = np.radians(phi_deg)
    grid = (np.abs(a), np.where(a >= 0, phi, phi + np.pi))
    w = bare.steering_weights(np.radians(theta_deg), phi)
    power = [np.sum(np.abs(x.embedded_field(*grid) @ w) ** 2, axis=1) for x in (exact, got)]
    lit = power[0] > 0.1 * power[0].max()
    return float(np.sqrt(np.mean((10 * np.log10(power[1] / power[0]))[lit] ** 2)))


def lit_by(antenna, radome, impedance):
    """The antenna's currents with the wall as a sheet in the moment method."""
    system = solve_mom(radome.mesh, F, sheet_impedance=np.full(radome.mesh.n_triangles, impedance))
    return replace(antenna, wall=system.sources(system.illuminate(antenna.own)))


@pytest.mark.parametrize(("taper", "share"), [(0, 1.0), (10, 0.91747), (20, 0.81757)])
def test_directivity_of_a_tapered_dish(taper, share):
    """Balanis, Antenna Theory, table 12.2: parabola on a pedestal. True for large dishes."""
    source = Aperture.circular(12.0, edge_taper_db=taper).sources(F).combine(SUM)
    f = np.array(source.far_field(K, [0.0], [0.0]))
    gain = 4 * np.pi * np.sum(np.abs(f) ** 2) / ETA0  # half a watt radiated
    assert gain / (np.pi * 12) ** 2 == pytest.approx(share, rel=0.015)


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


@pytest.mark.slow
def test_dish_under_an_ogive_against_the_moment_method():
    """Both sides use the flat response of the same sheet, which tests the local wall alone."""
    eps_r, thickness = 4.0, 0.03
    radome = Radome.ogive(TwoSheets(eps_r, thickness / 2, 1e-7), 2.0, 4.0, 0.14)
    a = aperture_antenna(DISH, F, [(np.radians(t), 0.0) for t in (0, 10, 20)], arm=0.4)
    full = lit_by(a, radome, ETA0 / (1j * K * (eps_r - 1) * thickness))
    fast = cover_fixed(a, radome)
    want, have = (compare(a, x, [0, 10, 20]).insertion_loss for x in (full, fast))
    assert want.min() > 0.4
    np.testing.assert_allclose(have, want, atol=0.03)
    shift = [
        [np.degrees(boresight_error(a, x, np.radians(t), 0.0)[0]) for t in (0, 10, 20)]
        for x in (full, fast)
    ]
    assert min(shift[0]) < -0.5
    np.testing.assert_allclose(shift[1], shift[0], atol=0.03)
