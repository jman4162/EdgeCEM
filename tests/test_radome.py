import json

import numpy as np
import pytest

from edgecem.array import FiniteArray
from edgecem.constants import C0
from edgecem.layers import Layer, LayerStack
from edgecem.primitives import plate, strip_dipole
from edgecem.radome import Radome, compare, cover, cover_thin, reflects_too_much, wall_map
from edgecem.results import AccuracyWarning
from edgecem.sources import PlaneWave
from edgecem.verify.shell import centred_dipole_impedance_change, dipole_in_shell
from two_sheets import TwoSheets, solve_with_two_sheets

F = C0  # one-metre wavelength
THIN = LayerStack([Layer(0.02, 2.5)])
WALL = LayerStack([Layer(0.05, 3.0)])
SANDWICH = LayerStack.a_sandwich(Layer(0.03, 4.0), Layer(0.18, 1.1))
SANDWICH_LOSSY = LayerStack.a_sandwich(Layer(0.03, 4.0, 0.02), Layer(0.18, 1.1, 0.004))


@pytest.fixture(scope="module")
def array():
    ground = plate(1.8, 1.8, 0.13).translate((0, 0, -0.25))
    a = FiniteArray.rectangular(strip_dipole(0.45, 0.02, 8), 3, 3, 0.5, 0.5, [ground])
    return a.solve(F, 70.0)


def short_dipole(position):
    e = strip_dipole(0.1, 0.005, 8)
    return FiniteArray.from_positions(e, [position]).solve(F, 50.0)


def shell_error(wall, radius, position, nulls=False, **options):
    """Worst-plane RMS error in decibels of the change a closed shell makes to the pattern.

    Directions count when the exact field is within 10 dB of its peak both without the shell and
    with it. ``nulls`` drops the second condition. Then one direction where the shell cancels the
    field can outweigh all the others.
    """
    th = np.radians(np.arange(0, 181, 3.0))
    bare = short_dipole(position)
    covered = cover(bare, Radome.dome(wall, radius, 0.2, np.pi), **options)
    port = bare.system.incidence.T
    feed = [(port @ c)[0, 0] for c in (covered.currents, bare.system.embedded_currents(50.0))]
    errors = []
    for phi in (0.0, np.pi / 2):
        ph = np.full_like(th, phi)
        exact = [
            sum(
                np.abs(f) ** 2
                for f in dipole_in_shell(
                    F, radius - wall.thickness / 2, w, position, (1, 0, 0), th, ph
                )
            )
            for w in (wall, None)
        ]
        got = [
            np.sum(np.abs(r.embedded_field(th, ph) / i) ** 2, axis=(1, 2))
            for r, i in zip((covered, bare), feed, strict=True)
        ]
        lit = exact[1] > 0.1 * exact[1].max()
        lit &= nulls | (exact[0] > 0.1 * exact[0].max())
        ratio = (got[0] / got[1]) / (exact[0] / exact[1])
        errors.append(np.sqrt(np.mean((10 * np.log10(ratio[lit])) ** 2)))
    return max(errors)


def test_transparent_radome_changes_nothing(array):
    air = Radome.dome(LayerStack([Layer(0.1, 1.0), Layer(0.2, 1.0)]), 1.8, 0.2)
    c = cover(array, air)
    np.testing.assert_allclose(c.s, array.s, atol=1e-12)
    th = np.radians([0, 40, 120])
    np.testing.assert_allclose(
        c.embedded_field(th, 0 * th), array.embedded_field(th, 0 * th), atol=1e-10
    )


@pytest.mark.parametrize(
    ("wall", "limit"), [(WALL, 0.25), (SANDWICH, 0.3), (LayerStack.half_wave(F, 4.0), 0.4)]
)
@pytest.mark.parametrize("position", [(0, 0, 0), (0, 0, 1.5), (0, 1.5, 0)])
def test_pattern_through_a_closed_shell_matches_the_exact_series(wall, limit, position):
    assert shell_error(wall, 3.0, position) < limit


@pytest.mark.parametrize(
    "wall",
    [
        WALL,
        SANDWICH,
        LayerStack.half_wave(F, 4.0),
        LayerStack([Layer(0.04, 4.0)]),
        LayerStack([Layer(0.24, 4.0)]),
    ],
    ids=["thin", "sandwich", "half-wave", "head-on limit", "oblique limit"],
)
def test_planner_error_holds_between_whole_radii(wall):
    """Supports 0.6 dB from radius 2, and 0.8 dB from 1.5, for walls within the limits."""
    assert reflects_too_much(wall, F) is None
    for radius, limit in ((1.5, 0.8), (1.7, 0.8), (2.0, 0.6), (2.3, 0.6), (2.5, 0.6)):
        assert shell_error(wall, radius, (0, 0, radius / 2)) < limit, radius


@pytest.mark.parametrize(
    "wall",
    [
        LayerStack([Layer(0.08, 4.0)]),
        LayerStack([Layer(0.125, 4.0)]),
        LayerStack([Layer(0.29, 4.0)]),
        LayerStack.a_sandwich(Layer(0.03, 4.0), Layer(0.24, 1.1)),
    ],
    ids=["dense", "quarter-wave", "past half-wave", "wide core"],
)
def test_walls_that_reflect_too_much_warn(array, wall):
    """Closed shells of these walls were wrong by 0.8 to 2.5 dB."""
    assert "reflects" in reflects_too_much(wall, F)
    with pytest.warns(AccuracyWarning, match="head-on"):
        cover(array, Radome.dome(wall, 2.2, 0.2))


@pytest.mark.filterwarnings("ignore:the wall reflects")
def test_reflection_limit_is_there_for_a_reason():
    worst = max(
        shell_error(LayerStack([Layer(0.125, 4.0)]), 2.15, p)
        for p in ((0, 0, 0), (0, 0, 1.075), (0, 1.075, 0), (0, 0.86, 0.645))
    )
    assert worst > 1.0


def test_coupling_is_needed_for_an_off_centre_source():
    two_way = shell_error(WALL, 3.0, (0, 1.5, 0))
    one_way = shell_error(WALL, 3.0, (0, 1.5, 0), coupled=False)
    assert two_way < one_way / 4


def test_match_of_a_centred_dipole_follows_the_exact_series():
    bare = short_dipole((0, 0, 0))
    for radius in (3.0, 3.1, 3.25):
        c = cover(bare, Radome.dome(WALL, radius, 0.2, np.pi))
        z = 50 * (1 + c.s[0, 0]) / (1 - c.s[0, 0])
        z_free = bare.system.z_matrix[0, 0]
        exact = centred_dipole_impedance_change(F, radius - 0.025, WALL)
        assert abs((z - z_free) / z_free.real - exact) < 0.06


def test_lossless_wall_conserves_power_and_a_lossy_one_absorbs(array):
    """Nothing in the formulation enforces either statement."""
    clear = cover(array, Radome.dome(SANDWICH, 2.2, 0.14))
    np.testing.assert_allclose(clear.power_balance(), 1, atol=0.02)
    lossy = LayerStack.a_sandwich(Layer(0.03, 4.0, 0.05), Layer(0.18, 1.1, 0.01))
    assert cover(array, Radome.dome(lossy, 2.2, 0.14)).power_balance().max() < 0.97


def test_change_in_s_is_nearly_reciprocal(array):
    c = cover(array, Radome.flat(THIN, 2.6, 2.6, 0.8, 0.14))
    d = c.diagnostics.details
    assert 0 < d["radome_s_asymmetry"] < 0.01
    assert d["radome_s_asymmetry"] < 0.1 * d["radome_s_change"]


@pytest.mark.parametrize("shape", ["flat", "dome"])
def test_thin_wall_agrees_with_the_full_wave_sheet_model(array, shape):
    if shape == "flat":
        radome = Radome.flat(THIN, 2.6, 2.6, 1.0, 0.14)
    else:
        radome = Radome.dome(THIN, 1.6, 0.14).translate((0, 0, -0.25))
    full = cover_thin(array.array, radome, F, 70.0)
    fast = cover(array, radome)
    change = full.s - array.s
    assert np.linalg.norm(fast.s - full.s) < 0.1 * np.linalg.norm(change)
    for phi in (0, 90):
        a, b = compare(array, full, [0, 20, 40], phi), compare(array, fast, [0, 20, 40], phi)
        np.testing.assert_allclose(a.insertion_loss, b.insertion_loss, atol=0.08)
        np.testing.assert_allclose(a.boresight_error, b.boresight_error, atol=0.25)


def test_boresight_error_is_odd_in_scan_under_a_symmetric_ogive(array):
    ogive = Radome.ogive(SANDWICH, 1.8, 4.0, 0.2).translate((0, 0, -0.3))
    r = cover(array, ogive).compare([-25, 0, 25], 90)
    assert abs(r.boresight_error[1]) < 0.05
    assert r.boresight_error[0] == pytest.approx(-r.boresight_error[2], abs=0.1)
    assert abs(r.boresight_error[2]) > 0.1
    assert len(json.loads(json.dumps(r.to_dict()))["scan"]) == 3


@pytest.mark.filterwarnings("ignore:the wall reflects")
def test_layer_order_matters_and_follows_the_normals(array):
    outward = LayerStack([Layer(0.03, 6.0, 0.05), Layer(0.12, 1.2)])
    a = cover(array, Radome.flat(outward, 2.6, 2.6, 0.8, 0.14))
    b = cover(array, Radome.flat(outward.reversed, 2.6, 2.6, 0.8, 0.14))
    flipped = Radome(Radome.flat(outward, 2.6, 2.6, 0.8, 0.14).mesh.flipped(), outward.reversed)
    assert np.abs(a.s - b.s).max() > 1e-3
    np.testing.assert_allclose(cover(array, flipped).s, a.s, atol=1e-10)


def test_geometry_guards(array):
    with pytest.raises(ValueError, match="touches"):
        cover(array, Radome.flat(THIN, 2, 2, 0.005, 0.1))
    with pytest.warns(AccuracyWarning, match="wavelengths of the antenna"):
        cover(array, Radome.flat(THIN, 2, 2, 0.15, 0.1))
    with pytest.warns(AccuracyWarning, match="not converged"):
        cover(array, Radome.flat(WALL, 2, 2, 0.5, 0.14), max_iterations=1, tolerance=1e-9)


def test_diagnostics_say_the_result_is_approximate(array):
    d = cover(array, Radome.flat(THIN, 2, 2, 0.8, 0.2)).diagnostics
    assert d.fidelity == "hybrid"
    assert any("locally flat" in a for a in d.approximations)
    json.dumps(d.to_dict())


@pytest.mark.slow
@pytest.mark.parametrize(
    ("wall", "length", "loss_db", "pointing_deg"),
    [
        (LayerStack([Layer(0.02, 2.5)]), 3.0, 0.08, 0.3),
        (LayerStack([Layer(0.02, 2.5)]), 5.0, 0.15, 1.1),
        (LayerStack([Layer(0.03, 4.0)]), 5.0, 0.6, 4.2),
    ],
)
@pytest.mark.filterwarnings("ignore:the thin-sheet model misses")
def test_ogive_error_stays_within_what_the_docs_state(array, wall, length, loss_db, pointing_deg):
    """Measured limits of the wall model on ogives, against the full-wave sheet."""
    ogive = Radome.ogive(wall, 1.8, length, 0.14).translate((0, 0, -0.3))
    full, fast = cover_thin(array.array, ogive, F, 70.0), cover(array, ogive)
    for phi in (0, 90):
        a, b = (compare(array, r, [0, 15, 30, 45], phi) for r in (full, fast))
        assert np.abs(a.insertion_loss - b.insertion_loss).max() < loss_db
        assert np.abs(a.boresight_error - b.boresight_error).max() < pointing_deg


def test_two_sheet_response_is_lossless_and_reduces_to_air():
    c = np.linspace(0.1, 1, 10)
    w = TwoSheets(4.0, 0.03, 0.21).response(F, c)
    for t, r in ((w.t_te, w.r_te), (w.t_tm, w.r_tm)):
        np.testing.assert_allclose(abs(t) ** 2 + abs(r) ** 2, 1, rtol=1e-12)
    air = TwoSheets(1.0, 0.03, 0.21).response(F, c)
    np.testing.assert_allclose(air.t_te, np.exp(-2j * np.pi * 0.21 * c), rtol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("length", [3.0, 5.0])
def test_sandwich_ogive_matches_two_sheets_solved_in_full(array, length):
    """A resonant, two-skin wall on a pointed shape: the case the planner's 0.8 dB is for."""
    ogive = Radome.ogive(TwoSheets(4.0, 0.03, 0.21), 2.0, length, 0.12).translate((0, 0, -0.3))
    full, fast = solve_with_two_sheets(array.array, ogive, F, 70.0), cover(array, ogive)
    assert np.abs(full.s - fast.s).max() < 0.01
    for phi in (0, 90):
        a, b = (compare(array, r, [0, 15, 30, 45], phi) for r in (full, fast))
        assert np.abs(a.insertion_loss - b.insertion_loss).max() < 0.35
        assert np.abs(a.boresight_error - b.boresight_error).max() < 2.5


def test_only_the_field_of_the_antenna_counts_as_grazing():
    from edgecem.radome import _Wall

    wall = _Wall(WALL, F, np.array([[0.0, 0.0, 1.0]]), np.array([1.0]))
    head_on, steep = (
        PlaneWave.arriving_from(np.pi - np.radians(t), 0.0).fields(2 * np.pi, np.zeros((1, 3)))
        for t in (0, 80)
    )
    assert wall.grazing_fraction == 0.0
    wall.respond(*head_on, None, first=True)
    wall.respond(*steep, None)  # a later pass
    assert wall.grazing_fraction == 0.0
    wall.respond(*steep, None, first=True)
    share = np.cos(np.radians(80)) / (1 + np.cos(np.radians(80)))
    assert wall.grazing_fraction == pytest.approx(share)


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:the wall reflects")
def test_window_choice_matters_little_unless_the_wall_reflects_strongly(array, monkeypatch):
    """Supports the window paragraph in docs/design.md."""

    def shift(wall, shape):
        seen = []
        for window in ((0.1, 0.3), (0.05, 0.15), (0.2, 0.6)):
            monkeypatch.setattr("edgecem.radome._FACING", window)
            cuts = [compare(array, cover(array, shape(wall)), [0, 15, 30, 45], p) for p in (0, 90)]
            seen.append(
                [
                    np.ravel([getattr(c, n) for c in cuts])
                    for n in ("insertion_loss", "boresight_error")
                ]
            )
        return np.abs(np.array(seen[1:]) - seen[0]).max(axis=(0, 2))

    def ogive(wall):
        return Radome.ogive(wall, 2.0, 5.0, 0.15).translate((0, 0, -0.4))

    for permittivity in (2.5, 4.0, 9.0):
        loss, pointing = shift(LayerStack.half_wave(F, permittivity), ogive)
        assert loss < 0.25, permittivity
        assert pointing < 2.0, permittivity
    loss, pointing = shift(LayerStack([Layer(0.125, 4.0)]), ogive)
    assert loss > 1.0
    assert pointing > 10.0


def test_wall_map_of_a_centred_dipole_is_head_on_everywhere():
    """Every ray from the centre of a sphere meets it at a right angle."""
    bare = short_dipole((0, 0, 0))
    c = cover(bare, Radome.dome(SANDWICH_LOSSY, 3.0, 0.2, np.pi))
    m = wall_map(c, [1.0])
    assert m.incidence_deg.max() < 6  # facets are flat and the near field is not quite radial
    lit = m.power_density > 0.1 * m.power_density.max()
    flat = float(SANDWICH_LOSSY.transmission_loss_db(F, [1.0])[0, 0])
    np.testing.assert_allclose(m.loss_db[lit], flat, atol=0.01)


def test_wall_map_angles_follow_the_rays_from_an_off_centre_source():
    where = np.array([0, 0, 1.2])
    dome = Radome.dome(SANDWICH, 3.0, 0.2)
    m = wall_map(cover(short_dipole(where), dome), [1.0])
    ray = dome.mesh.centroids - where
    cos = np.abs(np.einsum("ij,ij->i", ray, dome.mesh.normals)) / np.linalg.norm(ray, axis=1)
    lit = m.power_density > 0.05 * m.power_density.max()
    np.testing.assert_allclose(m.incidence_deg[lit], np.degrees(np.arccos(cos[lit])), atol=1.5)


def test_wall_map_phase_is_what_the_wall_adds_to_an_equal_path_in_air():
    c = cover(short_dipole((0, 0, 0)), Radome.dome(WALL, 3.0, 0.2, np.pi))
    m = wall_map(c, [1.0])
    t = WALL.response(F, [1.0]).t_te[0] * np.exp(1j * 2 * np.pi * WALL.thickness)
    lit = m.power_density > 0.1 * m.power_density.max()
    np.testing.assert_allclose(m.phase_deg[lit], np.degrees(np.angle(t)), atol=0.3)
    assert np.degrees(np.angle(t)) < 0  # denser than air: later


def test_wall_map_is_the_same_whichever_method_solved_the_wall(array):
    dome = Radome.dome(THIN, 1.8, 0.14)
    a = array.steering_weights(np.radians(30), 0.0)
    flat, full = (
        wall_map(cover(array, dome), a),
        wall_map(cover_thin(array.array, dome, F, 70.0), a, radome=dome),
    )
    lit = flat.power_density > 0.1 * flat.power_density.max()
    np.testing.assert_allclose(flat.incidence_deg[lit], full.incidence_deg[lit], atol=2)
    np.testing.assert_allclose(flat.loss_db[lit], full.loss_db[lit], atol=0.02)


def test_wall_map_needs_a_wall(array):
    with pytest.raises(ValueError, match="no radome"):
        wall_map(array, np.ones(9))
