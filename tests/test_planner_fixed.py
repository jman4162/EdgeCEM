"""Dishes and imported antennas from the problem to the run folder, and what must be refused."""

import copy
import json
import re
import time
import tracemalloc
from dataclasses import replace

import numpy as np
import pytest

from edgecem import planner
from edgecem.apertures import SUM, Aperture
from edgecem.bundle import load_view, plane_beam
from edgecem.constants import C0, wavenumber
from edgecem.interop.nearfield import NearField, write_csv
from edgecem.planner_fixed import METHODS, NULL_ERROR, share_on_wall
from edgecem.primitives import box
from edgecem.problem import Problem
from edgecem.render import render
from edgecem.report import payload
from near_field_file import F, L, write_dish

SKIN = [{"thickness_m": 0.02 * L, "eps_r": 3.0, "loss_tangent": 0.01}]
DISH = {"shape": "circular", "size_x_m": 2 * L, "arm_m": 0.2 * L}
NOSE = {
    "shape": "ogive",
    "radius_m": 2.1 * L,
    "length_m": 4 * L,
    "offset_z_m": -0.6 * L,
    "layers": SKIN,
}
DOME = {"shape": "dome", "radius_m": 2.4 * L, "half_angle_deg": 110, "layers": SKIN}
PANEL = {
    "shape": "flat",
    "height_m": 1.6 * L,
    "size_x_m": 9 * L,
    "size_y_m": 9 * L,
    "layers": SKIN,
}


def dish(radome=NOSE, theta=(0, 25), phi=(0,), aperture=None, **extra):
    return {
        "frequencies_hz": [F],
        "aperture": DISH | (aperture or {}),
        "radome": copy.deepcopy(radome),
        "scan": {"theta_deg": list(theta), "phi_deg": list(phi)},
        **extra,
    }


def objections(problem):
    work = planner.plan(problem)
    assert not work.feasible
    return " | ".join(r for c in work.rejected for r in c.objections)


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    folder = tmp_path_factory.mktemp("dish") / "run"
    outcome = planner.run(dish(phi=(0, 90)), folder, fields=True)
    return outcome, folder


@pytest.fixture(scope="module")
def ran_import(tmp_path_factory):
    """The dish from a file, under a dome, solved after the file has gone."""
    place = tmp_path_factory.mktemp("import")
    path = str(write_dish(place / "dish.csv"))
    problem = dish(DOME)
    del problem["aperture"]
    problem["near_field"] = {"path": path, "arm_m": 0.2 * L}
    work = planner.plan(problem)
    (place / "dish.csv").unlink()
    folder = place / "run"
    return planner.run(work, folder, fields=True), folder


def test_a_dish_under_a_nose_cone_is_planned_solved_and_labelled(ran):
    outcome, folder = ran
    assert outcome.status == "ok"
    assert outcome.approximate
    chosen = outcome.summary["plan"]["chosen"]
    assert chosen["solvers"] == {
        "antenna": "given aperture field",
        "radome": "locally flat wall with first-order terms",
    }
    assert chosen["expected_error_db"] == pytest.approx(0.4)
    assert "within 0.4 dB" in outcome.label
    # there is no feed, so nothing that looks like measured S-parameters is written
    assert not list(folder.glob("*.s*p"))
    row = outcome.summary["results"][0]
    assert all(0.9 < p < 1.03 for p in row["power_balance"])


def test_null_shifts_come_with_their_error(ran):
    outcome, _ = ran
    effect = outcome.summary["results"][0]["radome_effect"]
    straight, turned = effect[0]["scan"]
    beamwidth = 32.1  # of a dish 2 wavelengths across with a 10 dB taper
    assert straight["null_shift_error_deg"] == pytest.approx(
        NULL_ERROR["ogive"] * beamwidth, rel=0.02
    )
    assert abs(straight["null_shift_deg"]) < 0.05  # by symmetry
    assert abs(turned["null_shift_deg"]) > 0.1
    assert abs(turned["null_shift_across_deg"]) < 0.1
    assert effect[0]["boresight_error_reliable"] is False
    assert "null_shift_deg" in effect[0]["pointing_note"]
    assert {"null_shift_deg", "null_shift_error_deg"} <= outcome.summary["definitions"].keys()


def test_an_import_gives_what_the_dish_gives(ran_import):
    one, (two, _) = planner.run(dish(DOME)), ran_import
    a, b = (x.summary["results"][0] for x in (one, two))
    for i in range(2):
        p, q = (r["scans"][0]["scan"][i]["realized_gain_dbi"] for r in (a, b))
        assert p == pytest.approx(q, abs=0.1)
        p, q = (r["radome_effect"][0]["scan"][i]["insertion_loss_db"] for r in (a, b))
        assert p == pytest.approx(q, abs=0.05)
    assert "null_shift_deg" not in b["radome_effect"][0]["scan"][0]
    assert any("no null_shift_deg" in n for n in two.summary["plan"]["notes"])
    assert two.summary["plan"]["geometry"]["near_field_check"][0]["field_left_inside"] < 0.05


def test_the_hash_follows_the_content_of_the_near_field(tmp_path):
    problem = dish()
    del problem["aperture"]
    hashes = []
    for scale in (1.0, 2.0):
        path = str(write_dish(tmp_path / "a.csv", change=lambda e, h, s=scale: (s * e, s * h)))
        problem["near_field"] = {"path": path}
        hashes.append(planner.problem_hash(Problem.from_dict(problem)))
    assert hashes[0] != hashes[1]


def test_no_picture_shows_a_field_near_the_antenna_wherever_it_turns(ran):
    """Points on the dish and on the wall are blank, at every position of the gimbal."""
    outcome, folder = ran
    view = load_view(folder)
    solved = outcome.results[0]
    assert len(view["frequencies"][0]["planes"]) == 2 * 2 * 2  # beams, planes, with and without
    for plane in view["frequencies"][0]["planes"]:
        beam = solved.beam(np.radians(plane["theta_deg"]), np.radians(plane["phi_deg"]))
        s = plane_beam(plane, F, plane["theta_deg"])
        a, b = np.meshgrid(s.a, s.b)
        points = a[..., None] * s.u + b[..., None] * s.v
        own = (points @ beam.turn) - [0, 0, 0.2 * L]
        close = (np.hypot(own[..., 0], own[..., 1]) < L) & (np.abs(own[..., 2]) < 0.18 * L)
        assert close.sum() > 20
        assert not s.valid[close].any()
        assert np.isnan(s.magnitude(0)[close]).all()
        # and the places where the antenna is only at another position are shown
        assert s.valid.mean() > 0.8


def test_no_picture_shows_a_field_inside_the_box_of_an_import(ran_import):
    outcome, folder = ran_import
    solved = outcome.results[0]
    for plane in load_view(folder)["frequencies"][0]["planes"]:
        beam = solved.beam(np.radians(plane["theta_deg"]), np.radians(plane["phi_deg"]))
        s = plane_beam(plane, F, plane["theta_deg"])
        a, b = np.meshgrid(s.a, s.b)
        own = ((a[..., None] * s.u + b[..., None] * s.v) @ beam.turn) - [0, 0, 0.2 * L]
        inside = np.all(np.abs(own) < np.array([1.2, 1.2, 0.6]) * L, axis=-1)
        assert inside.sum() > 100
        assert not s.valid[inside].any()


def test_beams_that_were_not_solved_are_not_drawn(ran):
    _, folder = ran
    view = load_view(folder)
    assert [b["port"] for b in view["beams"]] == [0, 1, 0, 2]  # straight ahead is one position
    for kind in ("wave", "magnitude", "pattern", "wall"):
        with pytest.raises(ValueError, match="no beam at theta 12"):
            render(folder, kind, theta_deg=12)
        with pytest.raises(ValueError, match=r"phi 45"):
            render(folder, kind, theta_deg=25, phi_deg=45)
        reply = render(folder, kind, theta_deg=25, phi_deg=90)
        assert reply["label"] == view["label"]
        assert (reply["theta_deg"], reply["phi_deg"]) == (25, 90)
    plane = next(p for p in view["frequencies"][0]["planes"] if p["theta_deg"] == 25)
    with pytest.raises(ValueError, match="theta 25 only"):
        plane_beam(plane, F, 0.0)


def test_the_view_repeats_the_scan(ran):
    """The patterns saved per position are the beams of the summary."""
    outcome, folder = ran
    view = load_view(folder)
    pattern = view["frequencies"][0]["patterns"]["covered"]
    scans = outcome.summary["results"][0]["scans"]
    for beam in view["beams"]:
        scan = next(s["scan"] for s in scans if s["phi_deg"] == beam["phi_deg"])
        want = next(r for r in scan if r["theta_deg"] == beam["theta_deg"])
        cut = next(c for c in pattern["cuts"] if c["phi_deg"] == beam["phi_deg"])
        i = int(np.flatnonzero(cut["theta_deg"] == beam["theta_deg"])[0])
        f = np.array([cut[k][beam["port"], i] for k in ("f_theta", "f_phi")])
        gain = 10 * np.log10(4 * np.pi * np.sum(np.abs(f) ** 2) / (4e-7 * np.pi * C0))
        assert gain == pytest.approx(want["realized_gain_dbi"], abs=1e-3)


def test_a_report_does_not_tell_where_the_file_was(ran_import):
    outcome, folder = ran_import
    where = outcome.plan.problem.near_field.path
    text = json.dumps(payload(folder, explore=False))
    assert where not in text
    assert "dish.csv" in text


OUTSIDE = [
    (dish(NOSE | {"radius_m": 1.7 * L}, aperture={"arm_m": 0.0}), "radius is 1.70"),
    (dish(DOME | {"radius_m": 2.1 * L}), "radius is 2.10"),
    (dish(NOSE | {"length_m": 5.4 * L}), "2.57 times as long"),
    (dish(DOME, aperture={"arm_m": 1.7 * L}), "wavelengths of the antenna at some"),
    (dish(NOSE, aperture={"size_x_m": 1.9 * L}), "1.9 wavelengths across"),
    (dish(None, aperture={"size_x_m": 0.3 * L}), "0.3 wavelengths across"),
    (dish(NOSE, aperture={"edge_taper_db": 40}), "degrees wide at half power"),
    (dish(DOME | {"layers": [{"thickness_m": 0.33 * L, "eps_r": 2.25}]}), "0.33 wavelengths thick"),
    (dish(DOME | {"half_angle_deg": 130}, theta=(0, -61)), "turns to 61 degrees"),
    (dish(PANEL, theta=(0, 46)), "turns to 46 degrees"),
    (dish(NOSE | {"offset_z_m": 0.6 * L}, theta=(0, 50)), "of the beam meets the radome"),
    (dish(PANEL | {"size_x_m": 5 * L}, theta=(0, 40)), "of the beam meets the radome"),
    (
        dish(DOME | {"layers": [{"thickness_m": 0.14 * L, "eps_r": 3.2}]}),
        "the wall reflects",
    ),
    (dish(NOSE, accuracy_db=0.3), "above the goal of 0.3 dB"),
    (dish(NOSE, theta=range(-30, 31), memory_limit_gb=0.05), "gimbal positions need"),
    (dish(NOSE, time_limit_min=0.001), "against a limit of 0.001"),
    (
        dish(None, platform={"shape": "plate", "size_m": [1, 1, 0], "center_m": [0, 0, -1]}),
        "a platform is supported only with an array",
    ),
]


@pytest.mark.parametrize(("problem", "reason"), OUTSIDE, ids=[reason for _, reason in OUTSIDE])
def test_limits_of_the_evidence_are_kept(problem, reason):
    """Each problem lies just outside one range that was checked."""
    assert reason in objections(problem)


@pytest.mark.parametrize("radome", [NOSE, DOME, PANEL], ids=["nose", "dome", "flat"])
def test_the_neighbours_of_those_limits_are_accepted(radome):
    assert planner.plan(dish(radome)).feasible


def test_a_dish_too_large_to_sample_is_refused_early():
    text = objections(dish(None, aperture={"size_x_m": 60 * L}))
    assert "point sources, above the limit" in text


def test_a_long_thin_panel_is_refused_before_it_is_sampled():
    """Its area is small, but its samples lie close together along the whole side."""
    thin = {"shape": "rectangular", "size_x_m": 1e-4, "size_y_m": 1000.0}
    tracemalloc.start()
    text = objections(dish(None, aperture=thin))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert "point sources, above the limit" in text
    assert peak < 1e7


def test_a_long_thin_panel_that_can_be_sampled_is_planned_in_seconds():
    thin = {"shape": "rectangular", "size_x_m": 0.1 * L, "size_y_m": 2000 * L}
    start = time.perf_counter()
    assert "the model was checked down to 2" in objections(dish(None, aperture=thin))
    assert time.perf_counter() - start < 20


def test_a_near_field_that_does_not_tell_its_convention_is_refused(tmp_path):
    """On a sphere far from a small source the check cannot see which way time runs."""
    from edgecem.primitives import sphere
    from edgecem.sources import PointSources

    j = np.zeros((1, 3, 1), complex)
    j[0, 0] = 1
    ball = sphere(12 * L, 1.0 * L)
    k = wavenumber(F)
    e, h = PointSources.electric(np.zeros((1, 3)), j).fields(
        k, np.ascontiguousarray(ball.centroids)
    )
    data = NearField(F, ball.centroids, ball.normals, ball.areas, e[:, :, 0], h[:, :, 0])
    try:
        unclear = data.check()["opposite_convention_leaves_times"] < 2
    except ValueError:
        pytest.skip("samples this far apart fail the check itself")
    assert unclear
    path = write_csv(tmp_path / "far.csv", data)
    text = objections({"frequencies_hz": [F], "near_field": {"path": str(path)}})
    assert "does not tell whether its phases" in text


def test_wrong_near_fields_and_files_are_refused(tmp_path):
    problem = {"frequencies_hz": [F], "near_field": {"path": str(tmp_path / "a.csv")}}
    with pytest.raises(FileNotFoundError):
        planner.plan(problem)
    write_dish(tmp_path / "a.csv", change=lambda e, h: (e.conj(), h.conj()))
    with pytest.raises(ValueError, match=re.escape("exp(-j omega t)")):
        planner.plan(problem)
    write_dish(tmp_path / "a.csv")
    with pytest.raises(ValueError, match="no field at 11 GHz; it has 10 GHz"):
        planner.plan(problem | {"frequencies_hz": [11e9]})
    with pytest.raises(ValueError, match="edgecem nearfield"):
        planner.plan({"frequencies_hz": [F], "near_field": {"path": "dish.and"}})


def test_exactly_one_antenna(tmp_path):
    problem = dish()
    with pytest.raises(ValueError, match="exactly one of array, aperture and near_field"):
        Problem.from_dict(problem | {"near_field": {"path": "a.csv"}})
    del problem["aperture"]
    with pytest.raises(ValueError, match="exactly one of array, aperture and near_field"):
        Problem.from_dict(problem)


def test_rays_past_the_rim_are_counted():
    from edgecem.fixed import aperture_antenna
    from edgecem.layers import Layer, LayerStack
    from edgecem.radome import Radome

    antenna = aperture_antenna(Aperture.circular(2.0), C0, [(0.0, 0.0)])
    stack = LayerStack([Layer(0.02, 3.0)])
    wide, half = (Radome.flat(stack, x, 6.0, 1.5, 0.3) for x in (6.0, 6.0))
    up = np.array([0.0, 0.0, 1.0])

    def share(wall):
        return share_on_wall(antenna.array.mesh, up, wall)

    assert share(wide) == 1.0
    assert share(half.translate((3.0, 0.0, 0.0))) == pytest.approx(0.5, abs=0.12)
    assert share(wide.translate((0.0, 0.0, -3.0))) == 0.0  # behind the antenna


def test_every_method_states_an_error_and_what_it_leaves_out():
    for m in METHODS:
        assert m.error_db > 0
        assert m.evidence
        assert m.approximations


def test_the_published_case_that_the_wall_model_gets_wrong_is_refused():
    """See dish_walls.published_ogive: its pointing errors are what the limits are there for."""
    inch = 0.0254
    text = objections(
        {
            "frequencies_hz": [7e9],
            "aperture": {"shape": "circular", "size_x_m": 9.14 * inch, "arm_m": inch},
            "radome": {
                "shape": "ogive",
                "radius_m": 5.65 * inch,
                "length_m": 22.3 * inch,
                "offset_z_m": -4 * inch,
                "layers": [{"thickness_m": 0.3 * inch, "eps_r": 7.0}],
            },
            "scan": {"theta_deg": [0, 10, 20, 30], "phi_deg": [0, 90]},
        }
    )
    assert "reflects" in text
    assert "wavelengths of the antenna" in text
    assert "length" in text or "slender" in text


def test_a_scan_that_would_fill_the_memory_is_refused_before_it_is_built():
    """The antenna's currents grow with the square of the number of gimbal positions."""
    wide = {"size_x_m": 10 * L}
    tracemalloc.start()
    text = objections(dish(None, aperture=wide, theta=np.linspace(-60, 60, 121), memory_limit_gb=8))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert "121 gimbal positions need" in text
    assert peak < 2e8


def test_the_memory_of_the_antenna_is_about_what_the_plan_counts():
    from edgecem.planner_fixed import build, memory_gb, source_count

    p = Problem.from_dict(dish(None, theta=range(-20, 21, 5)))
    own = build(p, (), F).own
    counted = memory_gb(own.n_cases, 0, 9 * source_count(p, ()))
    assert 1 < counted * 1e9 / (own.jdl.nbytes + own.mdl.nbytes) < 5


@pytest.mark.parametrize("arm", [0.0, 0.2])
def test_gimbal_positions_whose_outlines_lie_on_each_other_can_be_planned(arm):
    square = {"shape": "rectangular", "size_x_m": 3 * L, "size_y_m": 3 * L, "arm_m": arm * L}
    assert planner.plan(dish(None, theta=(-90, 0, 90), aperture=square)).feasible


def near(path, radome=DOME, **extra):
    problem = dish(radome, **extra)
    del problem["aperture"]
    return problem | {"near_field": {"path": str(path)}}


def boxed(source, size, frequency=F):
    """The field of ``source`` on a box ``size`` wavelengths wide."""
    x = C0 / frequency
    mesh = box(size * L, size * L, 1.2 * L, 0.2 * min(x, L))
    e, h = source.fields(wavenumber(frequency), np.ascontiguousarray(mesh.centroids))
    return NearField(frequency, mesh.centroids, mesh.normals, mesh.areas, e[:, :, 0], h[:, :, 0])


def test_an_imported_antenna_is_judged_by_its_beam_and_not_by_the_surface_around_it(tmp_path):
    """A small antenna in a wide box was taken for a wide one."""
    small = Aperture.circular(0.8 * L).sources(F).combine(SUM)
    path = write_csv(tmp_path / "small.csv", boxed(small, 2.6))
    work = planner.plan(near(path))
    assert work.geometry.facts["surface_size_wavelengths"][0] > 2.5
    assert "degrees wide at half power" in objections(near(path))
    assert planner.plan(near(path, radome=None)).feasible


def test_an_imported_beam_that_looks_to_the_side_is_refused_behind_a_radome(tmp_path):
    flat = Aperture.circular(2.4 * L).sources(F).combine(SUM)
    across = np.exp(-1j * wavenumber(F) * np.sin(np.radians(25)) * flat.points[:, 0])
    steered = replace(
        flat, jdl=flat.jdl * across[:, None, None], mdl=flat.mdl * across[:, None, None]
    )
    path = write_csv(tmp_path / "steered.csv", boxed(steered, 2.8))
    text = objections(near(path, DOME | {"radius_m": 3 * L}))
    away = re.search(r"beam points (\d+) degrees away", text)
    assert 20 <= int(away[1]) <= 30


def test_the_radome_must_clear_the_surfaces_of_every_frequency(tmp_path):
    """The larger one belongs to the lower frequency."""
    low = 0.8 * F
    source = Aperture.circular(2 * L, edge_taper_db=10)
    rows = [boxed(source.sources(f).combine(SUM), size, f) for f, size in ((F, 2.4), (low, 3.6))]
    path = write_csv(tmp_path / "two.csv", rows)
    alone = planner.plan(near(path, DOME | {"radius_m": 2.9 * L}))
    both = planner.plan(near(path, DOME | {"radius_m": 2.9 * L}) | {"frequencies_hz": [low, F]})
    gap = [w.geometry.facts["radome_gap_wavelengths"] for w in (alone, both)]
    assert gap[0] > 0.8
    assert gap[1] < 0.5
    assert any("surface with the imported field" in x for c in both.rejected for x in c.objections)


def test_the_error_of_the_null_follows_the_wider_beam():
    """A long narrow panel has a wide beam across its short side."""
    from edgecem.fixed import aperture_antenna
    from edgecem.planner_fixed import null_shifts

    panel, disc = (
        aperture_antenna(a, C0) for a in (Aperture.rectangular(6.0, 2.0), Aperture.circular(6.0))
    )
    stated = [null_shifts("ogive", a, a, 0.0, 0.0)["null_shift_error_deg"] for a in (panel, disc)]
    assert stated[0] > 2 * stated[1]
