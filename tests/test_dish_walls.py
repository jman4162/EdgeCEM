"""The errors that the planner states for walls in front of dishes, against other methods."""

import re
from pathlib import Path

import numpy as np
import pytest

import dish_walls
import test_fixed
from edgecem import walls
from edgecem.array import FiniteArray
from edgecem.constants import C0
from edgecem.fixed import cover_fixed
from edgecem.planner_fixed import NULL_ERROR, WALL_DOME, WALL_FLAT, WALL_OGIVE
from edgecem.primitives import strip_dipole
from edgecem.radome import Radome, cover, cover_thin
from edgecem.results import AccuracyWarning
from exact_shell import in_shell

STATED = {"ogive": WALL_OGIVE, "dome": WALL_DOME, "flat": WALL_FLAT}
# as the texts of the methods say: loss and main beam in dB, null in degrees for antennas of 3 and of 2
FOUND = {
    "ogive": (0.28, 0.21, 0.13, 0.35),
    "dome": (0.03, 0.03, 0.05, 0.05),
    "flat": (0.09, 0.08, 0.2, None),
}


def test_the_texts_say_what_is_tested():
    for shape, (loss, beam, wide, narrow) in FOUND.items():
        text = STATED[shape].evidence
        assert f"within {loss} dB" in text
        assert loss <= STATED[shape].error_db
        if shape == "ogive":
            assert f"within {beam} dB RMS" in text
            assert f"{narrow} for one of 2" in STATED[shape].pointing
        assert re.search(rf"\b{wide} degrees", STATED[shape].pointing)


def test_the_reference_agrees_with_the_flat_response():
    """The moment method and the formula for its sheets give the same loss for a wide flat panel."""
    wall = Radome.flat(dish_walls.ONE, 6.0, 6.0, 0.7, 0.14)
    a = dish_walls.aperture_antenna(dish_walls.Aperture.circular(2.0, edge_taper_db=10), C0)
    exact = dish_walls.BehindEndlessWall(a, dish_walls.ONE)
    full = dish_walls.by_sheets(a, wall)
    assert dish_walls.beam_error(a, exact, full, 0.0) < 0.03


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:coarse mesh")  # the longest edge is 0.21, not 0.2
@pytest.mark.parametrize("name", dish_walls.SHEETS)
def test_curved_and_flat_walls_against_the_moment_method(name):
    """Both sides use the same flat response, so this tests treating the wall as nearly flat."""
    shape = name.split()[0].strip(",")
    loss, beam, *null = FOUND[shape]
    got = dish_walls.against_sheets(name)
    print(name, got)
    assert got.loss_db < loss
    assert got.beam_db < beam
    assert got.null_deg < null["dish of 2" in name]
    assert got.null_share < NULL_ERROR[shape]


@pytest.mark.slow
@pytest.mark.parametrize("polarization", [0.0, 90.0], ids=["tm", "te"])
def test_an_endless_flat_wall_against_the_exact_answer(polarization):
    near, far = (dish_walls.against_endless_wall(polarization, x) for x in ((0, 15, 30), (45,)))
    assert near.loss_db < 0.1
    assert far.loss_db < 0.16
    assert max(near.null_share, far.null_share) < NULL_ERROR["flat"]


@pytest.mark.parametrize(
    ("name", "loss", "beam"),
    [
        ("ogive 2.5 by 5, half-wave", 0.11, 0.18),
        ("ogive 2.5 by 5, half-wave at the slant", 0.11, 0.2),
        ("ogive 2.5 by 5, thin", 0.11, 0.18),
        ("ogive 2.5 by 3.5, half-wave", 0.11, 0.18),
        pytest.param("sphere, half-wave", 0.03, 0.05, marks=pytest.mark.slow),
        pytest.param("sphere, quarter-wave", 0.03, 0.1, marks=pytest.mark.slow),
    ],
)
@pytest.mark.filterwarnings("ignore::edgecem.results.AccuracyWarning")
def test_solid_walls_against_meep(name, loss, beam):
    """Meep solves the thick wall itself. Two of these walls reflect more than the planner takes."""
    got = dish_walls.against_meep(name)
    assert got.meep_change_db < 0.05  # between its two grids
    assert got.loss_db < loss
    assert got.beam_db < beam


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:coarse mesh")  # the longest edge is 0.21, not 0.2
def test_the_table_that_compares_the_versions_of_the_wall(monkeypatch):
    """Of the page with the equations: built on E, on H, and the average that the library uses."""
    page = (Path(__file__).parent.parent / "docs" / "methods.md").read_text()
    table = page.split("| Error in dB | From E |")[1].split("\n\n")[0]
    said = [[float(x) for x in re.findall(r"\| (\d\.\d+)", row)] for row in table.splitlines()[2:]]

    shells = []
    for wall in (test_fixed.SKIN, test_fixed.HALF_WAVE, test_fixed.SANDWICH):
        a = dish_walls.aperture_antenna(test_fixed.DISH, C0, [(np.radians(30), 0.0)], arm=1.0)
        shells.append((a, in_shell(a, wall, 3.0), Radome.dome(wall, 3.0, 0.2, np.pi)))
    make, antenna, arm, beams = dish_walls.SHEETS["ogive 2.4 by 5, one sheet"]
    nose = make()
    a = dish_walls.aperture_antenna(antenna, C0, [tuple(np.radians(b)) for b in beams], arm)
    solved = dish_walls.by_sheets(a, nose)

    got = []
    for share in (1.0, 0.0, 0.5):
        monkeypatch.setattr(walls, "FROM_E", share)
        ogive = dish_walls.errors(a, solved, cover_fixed(a, nose), beams)
        beam = [dish_walls.beam_error(x, exact, cover_fixed(x, r), 30) for x, exact, r in shells]
        got.append([*beam, ogive.beam_db, ogive.loss_db])
    print(np.transpose(got))
    np.testing.assert_allclose(np.transpose(got), said, atol=0.0055)


def test_all_meep_cases_are_tested():
    assert len(dish_walls.meep_cases()) == 6
    with np.errstate(all="raise"):
        assert all(
            c["resolution_120"]["covered"]["e_plane"] for c in dish_walls.meep_cases().values()
        )


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore::edgecem.results.AccuracyWarning")
def test_the_published_ogive_misses_its_targets_by_as_much_as_we_say():
    """The targets were 0.4 dB and 0.2 degrees. The planner refuses the case; see its own test."""
    got = dish_walls.published_ogive()
    print(got)
    assert 0.4 < got.worst("loss_db", 1) < 0.6
    assert 0.2 < got.worst("shift_deg", 1) < 0.9


def test_what_a_metal_tip_can_and_cannot_do():
    stack = dish_walls.LayerStack([dish_walls.Layer(0.05, 3.0)])
    plain = Radome.ogive(stack, 2.0, 4.0, 0.2)
    tipped = Radome.ogive(stack, 2.0, 4.0, 0.2, metal_tip=0.5)
    assert not plain.metal.any()
    z = tipped.translate((0, 0, 1)).mesh.vertices[tipped.mesh.triangles][..., 2]
    assert z[tipped.metal].min() == pytest.approx(4.5)
    assert z[~tipped.metal].max() == pytest.approx(4.5)
    a = dish_walls.aperture_antenna(dish_walls.Aperture.circular(2.0), C0)
    down = (0, 0, -0.6)
    with pytest.warns(AccuracyWarning, match="metal tip"):
        got = dish_walls.cover_fixed(a, tipped.translate(down))
    assert "metal tip" in " ".join(got.report.warnings)
    lost = [
        dish_walls.compare(a, x, [0.0]).insertion_loss[0]
        for x in (got, dish_walls.cover_fixed(a, plain.translate(down)))
    ]
    assert lost[0] > lost[1]  # it stands in the middle of the beam
    m = got.wall_map(0.0, 0.0)
    assert m.loss_db[tipped.metal].min() > 100 > m.loss_db[~tipped.metal].max()
    assert np.isnan(m.phase_deg[tipped.metal]).all()
    for wrong in (-0.1, 4.0, np.nan):
        with pytest.raises(ValueError, match="metal_tip"):
            Radome.ogive(stack, 2.0, 4.0, 0.2, metal_tip=wrong)


def test_a_metal_tip_casts_a_shadow():
    """Metal alone: a cone that fills the beam's middle leaves little field right behind it."""
    stack = dish_walls.LayerStack([dish_walls.Layer(0.05, 1.0)])  # air
    nose = Radome.ogive(stack, 2.0, 2.4, 0.15, metal_tip=1.2).translate((0, 0, -0.6))
    a = dish_walls.aperture_antenna(dish_walls.Aperture.circular(2.0, edge_taper_db=20), C0)
    with pytest.warns(AccuracyWarning, match="metal tip"):
        got = dish_walls.cover_fixed(a, nose)
    behind = np.array([[0.0, 0.0, 2.6]])
    w = a.steering_weights(0.0, 0.0)
    e = [np.linalg.norm(x.sources().combine(w).fields(dish_walls.K, behind)[0]) for x in (a, got)]
    assert e[1] < 0.5 * e[0]


def test_only_given_antennas_take_a_metal_tip():
    stack = dish_walls.LayerStack([dish_walls.Layer(0.05, 3.0)])
    nose = Radome.ogive(stack, 2.0, 4.0, 0.2, metal_tip=0.5).translate((0, 0, -0.6))
    array = FiniteArray.rectangular(strip_dipole(0.46, 0.02, 6), 1, 1, 0.5, 0.5)
    with pytest.raises(ValueError, match="metal tip"):
        cover(array.solve(C0), nose)
    with pytest.raises(ValueError, match="metal tip"):
        cover_thin(array, nose, C0)
