"""Pictures of a run: what they show, and that their label cannot be left off."""

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from matplotlib.image import AxesImage, imread

from edgecem import planner
from edgecem.bundle import load_view, plane_beam, write_view
from edgecem.cli import main
from edgecem.constants import C0
from edgecem.render import VIEWS, draw, render

LAM = C0 / 10e9
PROBLEM = {
    "frequencies_hz": [10e9],
    "array": {
        "element": {"type": "dipole"},
        "nx": 2,
        "ny": 2,
        "dx_m": LAM / 2,
        "dy_m": LAM / 2,
        "z0_ohm": 70.0,
        "ground_spacing_m": LAM / 4,
    },
    "radome": {
        "shape": "dome",
        "radius_m": 1.7 * LAM,
        "layers": [{"thickness_m": 0.02 * LAM, "eps_r": 3.0, "loss_tangent": 0.01}],
    },
    "scan": {"theta_deg": [0, 25], "phi_deg": [90]},
    "accuracy_db": 1.5,
}


@pytest.fixture(scope="module")
def outcome():
    return planner.run(PROBLEM)


@pytest.fixture(scope="module")
def saved(outcome, tmp_path_factory):
    folder = tmp_path_factory.mktemp("run")
    planner.write_run(folder, outcome, fields=True)
    return folder


def words(figure):
    """All text in a figure, with line breaks removed."""
    texts = [t.get_text() for t in figure.findobj(lambda a: hasattr(a, "get_text"))]
    return " ".join(" ".join(texts).split())


@pytest.mark.parametrize("view", VIEWS)
def test_every_picture_carries_its_label(saved, tmp_path, view):
    label = load_view(saved)["label"]
    assert label in words(draw(load_view(saved), view, theta_deg=25))
    reply = render(saved, view, tmp_path / "x.png", theta_deg=25)
    assert reply["file"] == str(tmp_path / "x.png")
    assert reply["label"] == label
    assert reply["status"] == "ok"
    assert imread(tmp_path / "x.png").shape[1] > 600
    assert label.encode("latin-1") in (tmp_path / "x.png").read_bytes()


@pytest.mark.parametrize("view", VIEWS)
def test_suspect_runs_are_marked_in_the_picture(outcome, tmp_path, view):
    summary = {**outcome.summary, "status": "suspect", "failed_checks": ["10 GHz: made up"]}
    write_view(tmp_path, dataclasses.replace(outcome, summary=summary), fields=True)
    said = words(draw(load_view(tmp_path), view))
    assert "SUSPECT" in said
    assert "made up" in said


@pytest.mark.parametrize("view", ["wave", "magnitude"])
def test_hidden_places_stay_hidden(saved, view):
    data = load_view(saved)
    images = draw(data, view, theta_deg=25).findobj(AxesImage)
    planes = data["frequencies"][0]["planes"]
    assert len(images) == len(planes) == 2
    for image, plane in zip(images, planes, strict=True):
        hidden = np.ma.getmaskarray(image.get_array())
        np.testing.assert_array_equal(hidden, np.isnan(plane["basis"][0, 0]))
        assert hidden.any()
        assert image.get_interpolation() in ("nearest", "none")  # nothing smears into the gap
    assert images[0].get_clim() == images[1].get_clim()  # one scale, so they can be compared


def test_pattern_cut_shows_the_gain_of_the_run(saved, outcome):
    axes = draw(load_view(saved), "pattern", theta_deg=25).axes[0]
    for line, results in zip(axes.lines, (outcome.results, outcome.without_radome), strict=False):
        x, y = line.get_xdata(), line.get_ydata()
        want = results[0].scan([25.0], 90).realized_gain[0]
        assert y[np.argmin(abs(x - 25))] == pytest.approx(want, abs=1e-3)


def test_pattern_can_steer_where_no_beam_was_scanned(saved, outcome):
    axes = draw(load_view(saved), "pattern", theta_deg=-17).axes[0]
    x, y = axes.lines[0].get_xdata(), axes.lines[0].get_ydata()
    want = outcome.results[0].scan([-17.0], 90).realized_gain[0]
    assert y[np.argmin(abs(x + 17))] == pytest.approx(want, abs=1e-3)


@pytest.mark.parametrize("view", ["wave", "magnitude", "pattern"])
def test_a_beam_outside_the_scan_is_marked_as_unchecked(saved, tmp_path, view):
    """The planner looked at the scanned angles only, so its label covers no others."""
    made = render(saved, view, out=tmp_path / "a.png", theta_deg=70)
    assert made["status"] == "suspect"
    assert made["label"].startswith("NOT CHECKED at theta 70: this run scanned 0 to 25 degrees")
    assert "NOT CHECKED" in words(draw(load_view(saved), view, theta_deg=70))
    inside = render(saved, view, out=tmp_path / "b.png", theta_deg=12)
    assert inside["status"] == "ok"
    assert "NOT CHECKED" not in inside["label"]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"view": "wall", "theta_deg": 10}, r"theta 10, phi 90.*theta 0, phi 90"),
        ({"view": "wave", "phi_deg": 0}, "phi 0; have phi 90"),
        ({"view": "wave", "theta_deg": 91}, "theta"),
        ({"view": "wall", "phi_deg": 0}, "phi 0"),
        ({"view": "pattern", "phi_deg": 45}, "phi 45"),
        ({"view": "pattern", "theta_deg": 120}, "theta"),
        ({"view": "wave", "frequency_hz": 9e9}, "9 GHz.*10 GHz"),
        ({"view": "photo"}, "photo"),
        ({"view": "wall", "quantity": "colour"}, "colour"),
    ],
)
def test_asking_for_what_was_not_saved_names_what_was(saved, options, message):
    with pytest.raises(ValueError, match=message):
        draw(load_view(saved), **options)


def test_views_that_need_more_say_how_to_get_it(outcome, tmp_path):
    write_view(tmp_path, outcome)
    with pytest.raises(ValueError, match="--fields"):
        draw(load_view(tmp_path), "wave")
    alone = planner.run({k: v for k, v in PROBLEM.items() if k != "radome"})
    write_view(tmp_path, alone, fields=True)
    with pytest.raises(ValueError, match="no radome"):
        draw(load_view(tmp_path), "wall")
    assert len(draw(load_view(tmp_path), "wave").findobj(AxesImage)) == 1


def test_only_png_files_are_written(saved, tmp_path):
    with pytest.raises(ValueError, match="png"):
        render(saved, "pattern", tmp_path / "problem.json")


@pytest.mark.parametrize("quantity", ["incidence", "loss", "phase"])
def test_wall_quantities(saved, quantity):
    assert quantity in words(draw(load_view(saved), "wall", quantity=quantity)).lower()


def test_a_new_run_removes_the_pictures_of_the_old_one(outcome, tmp_path):
    """Their labels speak of a design that the folder no longer holds."""
    planner.write_run(tmp_path, outcome, fields=True)
    old = [render(tmp_path, view)["file"] for view in VIEWS]
    named = render(tmp_path, "pattern", tmp_path / "mine.png")["file"]
    other = tmp_path / "wave_3GHz_theta0_phi90.png"
    other.write_bytes(b"made by someone else")
    planner.write_run(tmp_path, outcome)
    assert not any(Path(f).exists() for f in old)
    assert Path(named).exists()
    assert other.exists()


def test_without_matplotlib_the_message_says_what_to_install(saved, monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib.figure", None)
    with pytest.raises(ImportError, match=r"edgecem\[plot\]"):
        draw(load_view(saved), "pattern")


def test_from_the_command_line(saved, tmp_path, capsys):
    code = main(["render", str(saved), "--view", "wave", "--theta-deg", "25"])
    reply = json.loads(capsys.readouterr().out)
    assert code == 0
    assert reply["file"].startswith(str(saved))
    assert main(["render", str(saved), "--view", "wall", "--theta-deg", "11"]) == 2
    assert main(["render", str(tmp_path), "--view", "wave"]) == 2


def test_the_first_scanned_beam_is_the_default_in_every_view(outcome, tmp_path):
    scan = dataclasses.replace(outcome.plan.problem.scan, theta_deg=(25.0, 40.0))
    problem = dataclasses.replace(outcome.plan.problem, scan=scan)
    late = dataclasses.replace(outcome, plan=dataclasses.replace(outcome.plan, problem=problem))
    planner.write_run(tmp_path, late, fields=True)
    for view in VIEWS:
        assert render(tmp_path, view, tmp_path / "x.png")["theta_deg"] == 25


def test_both_panels_show_the_same_component_of_the_field(tmp_path):
    """Near phi 45 both components are about as strong, and the wall changes which one wins."""
    phis = list(range(30, 61, 6))
    skew = {**PROBLEM, "scan": {"theta_deg": [0], "phi_deg": phis}}
    wall = {"thickness_m": 0.05 * LAM, "eps_r": 3.0, "loss_tangent": 0.01}
    skew["radome"] = PROBLEM["radome"] | {"layers": [wall]}
    planner.run(skew, tmp_path, fields=True)
    data = load_view(tmp_path)
    alone = set()
    for phi in phis:
        images = draw(data, "wave", phi_deg=phi).findobj(AxesImage)
        pair = [p for p in data["frequencies"][0]["planes"] if p["phi_deg"] == phi]
        covered, bare = (plane_beam(p, 10e9, 0.0) for p in pair)
        alone.add((covered.polarization(0), bare.polarization(0)))
        for image, s in zip(images, (covered, bare), strict=True):
            want = np.real(s.wave(0, bare.polarization(0)))
            np.testing.assert_array_equal(image.get_array().filled(np.nan), want)
    assert ("in plane", "across plane") in alone or ("across plane", "in plane") in alone
