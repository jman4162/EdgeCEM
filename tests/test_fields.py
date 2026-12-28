"""Near fields on a plane, and the places where they must not be shown."""

import numpy as np
import pytest

from edgecem.array import FiniteArray
from edgecem.constants import C0
from edgecem.fields import FIELD_MARGIN, field_plane, field_slice
from edgecem.installed import install, solve_installed
from edgecem.layers import Layer, LayerStack
from edgecem.mesh import merge, within
from edgecem.primitives import box, cylinder, plate, sphere, strip_dipole
from edgecem.radome import Radome, cover, cover_thin

F = C0  # one-metre wavelength
K = 2 * np.pi
THIN = LayerStack([Layer(0.02, 2.5)])
SANDWICH = LayerStack.a_sandwich(Layer(0.03, 4.0, 0.015), Layer(0.18, 1.1, 0.002))


@pytest.fixture(scope="module")
def bare():
    ground = plate(1.8, 1.8, 0.13).translate((0, 0, -0.25))
    a = FiniteArray.rectangular(strip_dipole(0.45, 0.02, 8), 3, 3, 0.5, 0.5, [ground])
    return a.solve(F, 70.0)


@pytest.fixture(scope="module")
def dome():
    return Radome.dome(SANDWICH, 2.0, 0.14)


@pytest.fixture(scope="module")
def covered(bare, dome):
    return cover(bare, dome)


def points(s):
    a, b = np.meshgrid(s.a, s.b)
    return s.origin + a[..., None] * s.u + b[..., None] * s.v


def test_slice_is_the_field_of_the_solved_currents(covered):
    s = field_slice(covered, [(0, 90), (30, 90)], phi_deg=90)
    assert s.e.shape == (2, len(s.b), len(s.a), 3)
    p = points(s)
    np.testing.assert_allclose(p[..., 0], 0, atol=1e-12)  # phi = 90 is the yz plane
    w = covered.steering_weights(np.radians(30), np.pi / 2)
    i = np.argwhere(s.valid)[:: s.valid.sum() // 50]
    at = p[i[:, 0], i[:, 1]]
    e, h = covered.sources().combine(w).fields(K, at)
    np.testing.assert_allclose(s.e[1][i[:, 0], i[:, 1]], e[:, :, 0], rtol=1e-10)
    np.testing.assert_allclose(s.h[1][i[:, 0], i[:, 1]], h[:, :, 0], rtol=1e-10)


@pytest.mark.parametrize("phi", [0, 90, 30])
def test_a_plane_adds_up_to_any_beam_in_it(covered, phi):
    """Viewers steer by adding up a few fields instead of asking the solver again."""
    window = {"extent": (-3, 3, -1, 3), "spacing": 0.15}
    plane = field_plane(covered, phi, **window)
    assert len(plane.offsets) == (3 if phi in (0, 90) else 9)  # rows of a 3x3 array
    for theta in (0, 17.5, -40):
        want = field_slice(covered, [(theta, phi)], phi, **window)
        got = plane.beam(theta)
        np.testing.assert_array_equal(got.valid, want.valid)
        np.testing.assert_allclose(got.e, want.e, rtol=1e-9, atol=1e-9)
        assert got.beams_deg == want.beams_deg
        assert got.polarization(0) == want.polarization(0)


def test_a_plane_says_when_it_would_need_too_many_fields(covered):
    with pytest.raises(ValueError, match="9 different offsets"):
        field_plane(covered, 30, limit=8)


def test_far_from_the_antenna_it_becomes_the_far_field(bare):
    """The two are computed by different routines."""
    s = field_slice(bare, [(20, 0)], phi_deg=0, extent=(-0.2, 0.2, 199.8, 200.2))
    w = bare.steering_weights(np.radians(20), 0.0)
    want = np.linalg.norm(bare.embedded_field([0.0], [0.0])[0] @ w) / 200
    middle = s.magnitude(0)[len(s.b) // 2, len(s.a) // 2]
    assert middle == pytest.approx(want, rel=0.01)


def test_nothing_is_given_near_the_wall_or_the_metal(covered, dome, bare):
    s = field_slice(covered, [(0, 90)], phi_deg=90)
    p = points(s).reshape(-1, 3)
    hidden = within(dome.mesh, p, FIELD_MARGIN) | within(bare.array.mesh, p, FIELD_MARGIN)
    assert hidden.any()
    assert not s.valid.ravel()[hidden].any()
    for field in (s.e, s.h, s.wave(0), s.magnitude(0), s.power_flow(0)):
        flat = np.moveaxis(np.atleast_3d(field.squeeze()), -1, 0)
        assert np.isnan(flat[:, ~s.valid]).all()
        assert np.isfinite(flat[:, s.valid]).all()


def test_a_thick_wall_hides_its_whole_thickness(bare):
    thick = Radome.dome(LayerStack([Layer(0.5, 1.2)]), 2.2, 0.14)
    s = field_slice(cover(bare, thick), [(0, 0)])
    r = np.linalg.norm(points(s), axis=-1)
    assert not s.valid[(r > 1.96) & (r < 2.44) & (points(s)[..., 2] > 0.3)].any()


def test_thin_sheet_walls_are_hidden_when_named(bare):
    wall = Radome.dome(THIN, 1.8, 0.14)
    s = field_slice(cover_thin(bare.array, wall, F, 70.0), [(0, 0)], radome=wall)
    r = np.linalg.norm(points(s), axis=-1)
    assert not s.valid[(abs(r - 1.8) < 0.14) & (points(s)[..., 2] > 0.1)].any()
    assert s.valid[(r < 1.5) & (points(s)[..., 2] > 0.4)].all()  # a wall is not a solid body


@pytest.mark.filterwarnings("ignore:closed conductor")
@pytest.mark.parametrize("one_way", [True, False])
def test_the_inside_of_a_solid_platform_is_hidden(bare, one_way):
    body = sphere(0.9, 0.17).translate((0, 0, -1.8))
    result = install(bare, body) if one_way else solve_installed(bare.array, body, F, 70.0)
    s = field_slice(result, [(0, 0)], extent=(-1.5, 1.5, -3, 1))
    depth = np.linalg.norm(points(s) - [0, 0, -1.8], axis=-1)
    assert (depth < 0.7).any()
    assert not s.valid[depth < 0.9].any()


def test_waves_travel_outward_as_time_advances(bare):
    s = field_slice(bare, [(0, 90)], phi_deg=90, extent=(-0.5, 0.5, 2.0, 5.0))
    axis = len(s.a) // 2
    early, late = (s.at(0, phase)[:, axis] for phase in (0.0, np.pi / 2))
    shift = np.angle(np.sum(s.wave(0)[1:, axis] * np.conj(s.wave(0)[:-1, axis])))
    assert shift / (s.b[1] - s.b[0]) == pytest.approx(-K, rel=0.05)
    crest = [s.b[np.argmax(x * (s.b < 3.0))] for x in (early, late)]
    assert (crest[1] - crest[0]) % 1.0 == pytest.approx(0.25, abs=0.08)


def test_power_flows_away_from_the_antenna(covered):
    s = field_slice(covered, [(0, 90)], phi_deg=90)
    beam = s.valid & (abs(points(s)[..., 1]) < 0.3) & (points(s)[..., 2] > 2.5)
    assert (s.power_flow(0)[beam][:, 2] > 0).all()


def test_wave_picks_the_polarization_in_the_plane_or_across_it(bare):
    """The dipoles lie along x: in the xz plane E stays in the plane, in yz it crosses it."""
    assert field_slice(bare, [(0, 0)], phi_deg=0).polarization(0) == "in plane"
    assert field_slice(bare, [(0, 90)], phi_deg=90).polarization(0) == "across plane"


def test_the_margin_leaves_only_values_that_do_not_depend_on_the_mesh(bare):
    window = {"extent": (-2.6, 2.6, 0.4, 2.8), "spacing": 0.05}
    coarse, fine = (
        field_slice(cover(bare, Radome.dome(SANDWICH, 2.0, edge)), [(20, 90)], 90, **window)
        for edge in (0.14, 0.07)
    )
    both = coarse.valid & fine.valid
    change = np.linalg.norm((coarse.e - fine.e)[0][both]) / np.linalg.norm(fine.e[0][both])
    assert change < 0.01


def test_flat_wall_model_agrees_with_the_wall_in_the_matrix(bare):
    wall = Radome.dome(THIN, 1.8, 0.14)
    window = {"extent": (-3, 3, 0.4, 3), "spacing": 0.1}
    fast = field_slice(cover(bare, wall), [(25, 90)], 90, **window)
    full = field_slice(cover_thin(bare.array, wall, F, 70.0), [(25, 90)], 90, radome=wall, **window)
    none = field_slice(bare, [(25, 90)], 90, **window)
    ok = fast.valid & full.valid & none.valid

    def off(x):
        return np.linalg.norm((x.e - full.e)[0][ok]) / np.linalg.norm(full.e[0][ok])

    assert off(fast) < 0.02
    assert off(none) > 0.08


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"beams_deg": []}, "beam"),
        ({"beams_deg": [(100, 0)]}, "theta"),
        ({"beams_deg": [(float("nan"), 0)]}, "theta"),
        ({"beams_deg": [(0, 0)], "spacing": 0.3}, "spacing"),
        ({"beams_deg": [(0, 0)], "extent": (1, 0, 0, 1)}, "extent"),
        ({"beams_deg": [(0, 0)], "extent": (0, 500, 0, 1)}, "extent"),
    ],
)
def test_bad_requests_say_what_is_wrong(bare, options, message):
    with pytest.raises(ValueError, match=message):
        field_slice(bare, **options)


def test_open_platforms_hide_only_their_surroundings(bare):
    tube = cylinder(0.5, 4, 0.17).rotate("y", 90).translate((0, 0, -1.5))
    s = field_slice(install(bare, tube), [(0, 0)], extent=(-3, 3, -3, 1))
    assert s.valid.any()


def test_a_body_with_walls_inside_it_is_refused(bare):
    """Inside and outside cannot be told apart there, so nothing may be drawn."""
    shell = box(2.0, 2.0, 1.0, 0.25)
    middle = plate(2.0, 2.0, 0.25)
    joined = merge(shell, middle).translate((0, 0, -2.0))
    assert joined.is_closed
    with pytest.raises(ValueError, match="walls inside"):
        field_slice(bare, [(0, 0)], platform=joined, extent=(-2, 2, -3, 1))
