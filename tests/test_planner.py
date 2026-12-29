import copy
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from edgecem import planner
from edgecem.planner import (
    JOINT,
    LOCAL_WALL,
    LOCAL_WALL_OGIVE,
    LOCAL_WALL_SMALL,
    PO,
    PO_OPEN,
    SHEET,
    plan,
    problem_hash,
    run,
)
from edgecem.primitives import box
from edgecem.problem import Problem
from edgecem.tools import EXAMPLE
from near_field_file import write_dish

L = 0.0299792458  # wavelength at 10 GHz
F = 10e9
ARRAY = {
    "element": {"type": "dipole"},
    "nx": 3,
    "ny": 3,
    "dx_m": 0.5 * L,
    "dy_m": 0.5 * L,
    "z0_ohm": 70.0,
    "ground_spacing_m": 0.25 * L,
}
THIN = [{"thickness_m": 0.02 * L, "eps_r": 2.5}]
THICK = [
    {"thickness_m": 0.03 * L, "eps_r": 4.0},
    {"thickness_m": 0.18 * L, "eps_r": 1.1},
    {"thickness_m": 0.03 * L, "eps_r": 4.0},
]
FUSELAGE = {
    "shape": "cylinder",
    "radius_m": 0.8 * L,
    "length_m": 5 * L,
    "center_m": [0, 0, -2.0 * L],
}


def problem(**extra):
    return {"frequencies_hz": [F], "array": copy.deepcopy(ARRAY), **extra}


def dome(layers, radius=2.2):
    return {"shape": "dome", "radius_m": radius * L, "layers": layers}


def solvers(p):
    return {} if p.choice is None else p.choice.solvers


def objections(p):
    return " | ".join(r for c in p.rejected for r in c.objections)


def test_array_alone_goes_to_the_method_of_moments():
    p = plan(problem())
    assert list(solvers(p)) == ["array"]
    assert p.choice.error_db == 0.2


def test_accuracy_goal_decides_between_physical_optics_and_full_mom():
    easy = {**FUSELAGE, "length_m": 9 * L, "radius_m": 1.5 * L, "center_m": [0, 0, -2.6 * L]}
    loose, tight = plan(problem(platform=easy)), plan(problem(platform=easy, accuracy_db=0.5))
    assert solvers(loose)["platform"] is PO
    assert solvers(tight)["platform"] is JOINT
    assert "above the goal" in objections(tight)


def test_platform_too_large_for_mom_is_refused_when_accuracy_demands_it():
    big = {**FUSELAGE, "radius_m": 2 * L, "length_m": 12 * L, "center_m": [0, 0, -3 * L]}
    ask = problem(platform=big, accuracy_db=0.5, memory_limit_gb=2.0)
    p = plan(ask)
    assert not p.feasible
    assert "unknowns need" in objections(p)
    with pytest.raises(ValueError, match="no supported method fits"):
        run(p)
    assert solvers(plan({**ask, "accuracy_db": 1.5}))["platform"] is PO


@pytest.mark.parametrize(
    ("platform", "reason"),
    [
        ({"shape": "plate", "size_m": [4 * L, 4 * L, 0], "center_m": [0, 0, -0.25 * L]}, "touches"),
        (
            {"shape": "box", "size_m": [0.2 * L, 4 * L, L], "center_m": [0.25 * L, 0, 0]},
            "cuts through",
        ),
        ({"shape": "box", "size_m": [4 * L, 4 * L, 4 * L]}, "inside the closed platform"),
    ],
    ids=["touching", "crossing", "enclosing"],
)
def test_impossible_mountings_are_refused_with_the_cure(platform, reason):
    """Crossing metal would be solved as if unconnected, with every later check passing."""
    p = plan(problem(platform=platform, accuracy_db=3.0))
    assert not p.feasible
    assert reason in objections(p)


def test_gain_settles_as_a_plate_closes_on_the_ground_plane():
    """The advice to leave a 0.01 wavelength gap for a ground plane lying on a skin."""
    gain = []
    for gap in (0.02, 0.01, 0.003):
        plate = {
            "shape": "plate",
            "size_m": [3 * L, 3 * L, 0],
            "center_m": [0, 0, -(0.25 + gap) * L],
        }
        out = run(problem(platform=plate, scan={"theta_deg": [0, 30], "phi_deg": [0]}))
        assert out.status == "ok"
        gain.append(out.results[0].scan([0, 30]).realized_gain)
    assert np.abs(gain[1] - gain[2]).max() < 0.1


def test_effects_isolate_one_part_each():
    """Both methods for the platform report the radome with the platform there, and back."""
    ask = problem(
        radome=dome(THICK), platform=FUSELAGE | {"center_m": [0, 0, -2.5 * L]}, accuracy_db=1.5
    )
    fast, full = run(ask).summary, run({**ask, "accuracy_db": 0.8}).summary
    assert fast["plan"]["chosen"]["solvers"] != full["plan"]["chosen"]["solvers"]
    for effect, key in (
        ("radome_effect", "insertion_loss_db"),
        ("platform_effect", "gain_change_db"),
    ):
        a, b = (
            [row[key] for plane in s["results"][0][effect] for row in plane["scan"]]
            for s in (fast, full)
        )
        np.testing.assert_allclose(a, b, atol=0.3)
    alone = run(problem(radome=dome(THICK))).summary["results"][0]
    with_both, without = (
        s["scans"][0]["scan"][1]["realized_gain_dbi"] for s in (fast["results"][0], alone)
    )
    change = fast["results"][0]["platform_effect"][0]["scan"][1]["gain_change_db"]
    assert with_both - without == pytest.approx(change, abs=1e-9)
    assert "platform_effect" not in alone
    assert set(fast["definitions"]) >= {"radome_effect", "platform_effect", "insertion_loss_db"}


def test_pointing_caveat_and_blind_angles_reach_the_warnings():
    ogive = {
        "shape": "ogive",
        "radius_m": 2.2 * L,
        "length_m": 4 * L,
        "layers": THICK,
        "offset_z_m": -0.5 * L,
    }
    said = " ".join(run(problem(radome=ogive)).summary["results"][0]["warnings"])
    assert "pointing budget" in said
    bad = problem(scan={"theta_deg": [0], "phi_deg": [0]})
    bad["array"]["z0_ohm"] = 3.0
    said = " ".join(run(bad).summary["results"][0]["warnings"])
    assert "more than half of the power is reflected at theta 0" in said


def test_small_platform_is_not_given_to_physical_optics():
    ball = {"shape": "sphere", "radius_m": 0.5 * L, "center_m": [0, 0, -1.5 * L]}
    p = plan(problem(platform=ball))
    assert solvers(p)["platform"] is JOINT
    assert "checked from 3 by 1.5" in objections(p)


def test_array_without_a_ground_plane_gets_the_larger_physical_optics_error():
    """Half its power strikes the platform, so errors there reach the main beam."""
    big = {**FUSELAGE, "radius_m": 2 * L, "length_m": 12 * L, "center_m": [0, 0, -3 * L]}
    ask = problem(platform=big, accuracy_db=2.0, memory_limit_gb=2.0)
    assert solvers(plan(ask))["platform"] is PO
    del ask["array"]["ground_spacing_m"]
    p = plan(ask)
    assert solvers(p)["platform"] is PO_OPEN
    assert p.choice.error_db == 1.7
    assert not plan({**ask, "accuracy_db": 1.5}).feasible
    # nor is a ground plane that ends at the elements enough
    ask["array"] |= {"ground_spacing_m": 0.25 * L, "ground_margin_m": 0.05 * L}
    assert solvers(plan(ask))["platform"] is PO_OPEN


def test_platform_in_the_beam_is_not_given_to_physical_optics():
    ahead = {"shape": "plate", "size_m": [5 * L, 5 * L, 0], "center_m": [0, 0, 3 * L]}
    p = plan(problem(platform=ahead, accuracy_db=2.0))
    assert solvers(p)["platform"] is JOINT
    assert "forward axis" in objections(p)


def test_wall_decides_the_radome_model():
    thick = plan(problem(radome=dome(THICK)))
    assert solvers(thick)["radome"] is LOCAL_WALL
    assert "misses this wall's transmission" in objections(thick)
    close = plan(problem(radome=dome(THIN, radius=1.6)))
    assert solvers(close)["radome"] is SHEET
    neither = plan(problem(radome=dome(THICK, radius=1.6)))
    assert not neither.feasible


def test_ogive_carries_its_own_larger_error_and_a_pointing_caveat():
    ogive = {
        "shape": "ogive",
        "radius_m": 2.2 * L,
        "length_m": 4 * L,
        "layers": THICK,
        "offset_z_m": -0.5 * L,
    }
    p = plan(problem(radome=ogive))
    assert solvers(p)["radome"] is LOCAL_WALL_OGIVE
    assert p.choice.error_db > plan(problem(radome=dome(THICK))).choice.error_db
    radome = next(d for d in p.to_dict()["domains"] if d["domain"] == "radome")
    assert "pointing budget" in radome["pointing"]
    assert not plan(problem(radome=ogive, accuracy_db=0.8)).feasible


def test_grating_lobes_and_deep_scan_are_flagged():
    wide = problem(scan={"theta_deg": [0, 80], "phi_deg": [0]})
    wide["array"]["dx_m"] = 0.6 * L
    notes = " ".join(plan(wide).notes)
    assert "grating lobe" in notes
    assert "beyond 60 degrees" in notes
    assert plan(problem(scan={"theta_deg": [0, 30], "phi_deg": [0, 90]})).notes == ()
    open_array = problem()
    del open_array["array"]["ground_spacing_m"]
    assert "no ground plane" in " ".join(plan(open_array).notes)


def test_estimated_unknowns_are_the_ones_solved():
    p = plan(problem(platform=FUSELAGE, accuracy_db=0.5))
    out = run(p)
    assert out.results[0].diagnostics.unknowns == p.choice.unknowns
    assert out.status == "ok"


def test_full_chain_runs_checks_itself_and_writes_files(tmp_path):
    ask = problem(
        radome=dome(THICK), platform=FUSELAGE | {"center_m": [0, 0, -2.5 * L]}, accuracy_db=1.5
    )
    out = run(ask, tmp_path / "run")
    assert set(solvers(out.plan)) == {"array", "radome", "platform"}
    assert out.status == "ok"
    row = out.summary["results"][0]
    assert len(row["scans"]) == 2
    assert len(row["radome_effect"]) == 2
    names = {p.name for p in (tmp_path / "run").iterdir()}
    assert names == {
        "array.s9p",
        "farfield_10GHz.csv",
        "problem.json",
        "summary.json",
        "view",
        "view.json",
    }
    saved = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert saved["status"] == "ok"
    again = Problem.from_dict(json.loads((tmp_path / "run" / "problem.json").read_text()))
    assert again == Problem.from_dict(ask)
    cut = np.loadtxt(tmp_path / "run" / "farfield_10GHz.csv", delimiter=",", skiprows=5)
    peak = max(x["peak_realized_gain_dbi"] for x in row["scans"][0]["scan"][:1])
    assert cut[:, 2].max() == pytest.approx(peak, abs=0.1)


def test_failed_check_marks_the_result_suspect(monkeypatch):
    """A platform that reflects strongly is caught after the run, not just predicted."""
    plate = {"shape": "plate", "size_m": [5 * L, 5 * L, 0], "center_m": [0, 0, 0.55 * L]}
    monkeypatch.setattr(planner, "_check_po", lambda f, against: None)
    p = plan(problem(platform=plate, time_limit_min=30))
    forced = planner.Plan(
        p.problem,
        next(c for c in (p.choice, *p.rejected) if c.solvers["platform"] is PO),
        (),
        (),
        p.geometry,
    )
    out = run(forced)
    assert out.status == "suspect"
    assert any("platform would change S" in c for c in out.summary["failed_checks"])


def test_vivaldi_array_over_two_frequencies():
    ask = {
        "frequencies_hz": [6e9, 10e9],
        "array": {
            "element": {"type": "vivaldi"},
            "nx": 2,
            "ny": 2,
            "dx_m": 0.5 * L,
            "dy_m": 0.5 * L,
            "z0_ohm": 150.0,
        },
        "scan": {"theta_deg": [0, 45, 90], "phi_deg": [90]},
    }
    out = run(ask)
    assert out.status == "ok"
    assert [r["frequency_hz"] for r in out.summary["results"]] == [6e9, 10e9]
    assert out.plan.geometry.array.mesh.n_components == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"frequency": 1}, "unknown keys"),
        ({"frequencies_hz": []}, "empty"),
        ({"frequencies_hz": ["10 GHz"]}, "must be float"),
        ({"accuracy_db": 0}, "accuracy_db"),
        ({"radome": {"shape": "dome", "layers": THIN}}, "needs radius_m"),
        ({"radome": {"shape": "cone", "layers": THIN}}, "must be one of"),
        ({"platform": {"shape": "file"}}, "needs path"),
        ({"platform": {"shape": "box", "size_m": [1, 1]}}, "needs 3 values"),
        ({"scan": {"theta_deg": [120]}}, "within 90"),
        ({"frequencies_hz": [F, F]}, "duplicate"),
        ({"frequencies_hz": [float("inf")]}, "positive and finite"),
        ({"memory_limit_gb": 0.0}, "memory_limit_gb"),
        ({"radome": {"shape": "dome", "radius_m": 0.0, "layers": THIN}}, "radius_m"),
        (
            {
                "radome": {
                    "shape": "flat",
                    "height_m": -0.05,
                    "size_x_m": 0.1,
                    "size_y_m": 0.1,
                    "layers": THIN,
                }
            },
            "positive",
        ),
        ({"platform": {"shape": "sphere", "radius_m": 0.0}}, "radius_m"),
        ({"platform": {"shape": "plate", "size_m": [-0.2, 0.2, 0.0]}}, "positive"),
    ],
)
def test_bad_problems_name_the_field(change, message):
    with pytest.raises(ValueError, match=message):
        Problem.from_dict(problem() | change)


def test_negative_or_zero_array_dimensions_are_rejected():
    for patch, msg in (
        ({"ground_spacing_m": 0.0}, "ground_spacing_m"),
        ({"ground_spacing_m": -0.01}, "ground_spacing_m"),
        ({"ground_margin_m": -0.01}, "ground_margin_m"),
        ({"element": {"type": "dipole", "length_m": -0.01}}, "length_m"),
    ):
        ask = problem()
        ask["array"] |= patch
        with pytest.raises(ValueError, match=msg):
            Problem.from_dict(ask)


def test_po_refuses_platform_in_a_commanded_scan_beam():
    bulkhead = {
        "shape": "box",
        "size_m": [3.5 * L, 0.3 * L, 2.2 * L],
        "center_m": [0.0, 2.2 * L, -0.6 * L],
    }
    ask = problem(
        platform=bulkhead,
        scan={"theta_deg": [0, 30, 60, 75, 85], "phi_deg": [90]},
        accuracy_db=1.0,
    )
    p = plan(ask)
    assert p.geometry.facts["platform_angle_from_beam_deg"] >= 75
    assert p.geometry.facts["platform_beam_clearance_deg"] < 30
    assert solvers(p)["platform"] is JOINT
    assert "commanded scan beam" in objections(p)


def test_sheet_radome_checks_up_to_commanded_scan_angle():
    wall = [{"thickness_m": 0.015 * L, "eps_r": 4.0}]
    rad = {
        "shape": "flat",
        "size_x_m": 4 * L,
        "size_y_m": 4 * L,
        "height_m": 0.6 * L,
        "layers": wall,
    }
    mild = plan(
        problem(radome=rad, scan={"theta_deg": [0, 30, 60], "phi_deg": [0]}, accuracy_db=0.6)
    )
    steep = plan(problem(radome=rad, scan={"theta_deg": [0, 85], "phi_deg": [0]}, accuracy_db=0.6))
    assert solvers(mild)["radome"] is SHEET
    assert not steep.feasible
    assert "misses this wall's transmission" in objections(steep)


def test_radome_coverage_guards_for_local_wall():
    tiny_flat = {
        "shape": "flat",
        "size_x_m": 0.8 * L,
        "size_y_m": 0.8 * L,
        "height_m": 0.6 * L,
        "layers": THICK,
    }
    p_flat = plan(problem(radome=tiny_flat))
    assert not p_flat.feasible
    assert "smaller than the array footprint" in objections(p_flat)
    small_cap = dome(THICK) | {"half_angle_deg": 25.0}
    p_cap = plan(problem(radome=small_cap, scan={"theta_deg": [0, 45], "phi_deg": [0]}))
    assert not p_cap.feasible
    assert "open rim" in objections(p_cap)


def test_huge_problem_is_refused_before_building_meshes():
    huge_plate = {"shape": "plate", "size_m": [300 * L, 300 * L, 0.0], "center_m": [0, 0, -2 * L]}
    p = plan(problem(platform=huge_plate, accuracy_db=1.5))
    assert not p.feasible
    assert p.geometry.platform is None
    assert "triangles" in objections(p)
    tight_mid = {"shape": "plate", "size_m": [20 * L, 20 * L, 0.0], "center_m": [0, 0, -2 * L]}
    p2 = plan(problem(platform=tight_mid, accuracy_db=0.5, memory_limit_gb=0.1))
    assert not p2.feasible
    assert p2.geometry.platform is None
    assert "unknowns" in objections(p2)


def test_multifreq_run_releases_lu_and_summary_json_includes_files(tmp_path):
    ask = {
        "frequencies_hz": [9.5e9, 10e9],
        "array": copy.deepcopy(ARRAY) | {"nx": 2, "ny": 2},
        "scan": {"theta_deg": [0], "phi_deg": [0]},
    }
    out = run(ask, tmp_path / "sweep")
    assert out.status == "ok"
    for r in out.results:
        assert r.system._lu is None
        assert r.scan([0], 0).realized_gain.size == 1
    saved = json.loads((tmp_path / "sweep" / "summary.json").read_text())
    assert saved["files"] == out.summary["files"]


def test_only_a_wall_solved_in_full_gives_a_reliable_boresight_error():
    """Under a dome the locally flat model missed by 1 degree where the true error was 0.2."""
    ogive = {
        "shape": "ogive",
        "radius_m": 2.2 * L,
        "length_m": 4 * L,
        "layers": THICK,
        "offset_z_m": -0.5 * L,
    }
    out = run(problem(radome=ogive, scan={"theta_deg": [0, 20], "phi_deg": [90]}))
    eff = out.summary["results"][0]["radome_effect"][0]
    assert eff["boresight_error_reliable"] is False
    assert "pointing budget" in eff["pointing_note"]
    for layers, radius, reliable in ((THICK, 2.2, False), (THIN, 1.6, True)):
        out = run(problem(radome=dome(layers, radius), scan={"theta_deg": [0], "phi_deg": [90]}))
        eff = out.summary["results"][0]["radome_effect"][0]
        assert eff["boresight_error_reliable"] is reliable
        assert ("pointing_note" in eff) is not reliable


def test_post_run_checks_catch_non_passive_and_nan_power_balance(monkeypatch):
    lossy = [{"thickness_m": 0.03 * L, "eps_r": 4.0, "loss_tangent": 0.05}]
    ask = problem(radome=dome(lossy), scan={"theta_deg": [0], "phi_deg": [0]})
    p = plan(ask)
    solved = planner._solve(p, F)
    for bad, needle in (
        (np.array([-2.0, 0.8]), "non-passive"),
        (np.array([np.nan, 0.9]), "non-finite"),
    ):
        monkeypatch.setattr(type(solved.full), "power_balance", lambda self, b=bad: b)
        row = planner._describe(p, solved, [])
        assert any(needle in msg for msg in row["failed_checks"])


def test_problem_round_trips_through_json():
    p = Problem.from_dict(problem(radome=dome(THICK), platform=FUSELAGE))
    assert Problem.from_dict(json.loads(json.dumps(p.to_dict()))) == p


def test_gaps_are_measured_from_the_face_of_a_thick_wall():
    """From its middle surface this wall clears the body by 0.05; its face cuts into it."""
    thick = [{"thickness_m": 0.2 * L, "eps_r": 4.0}]
    body = {
        "shape": "cylinder",
        "radius_m": L,
        "length_m": 4 * L,
        "center_m": [0, 0, -1.35 * L],
    }
    p = plan(
        problem(radome=dome(thick) | {"radius_m": 1.8 * L, "offset_z_m": -0.3 * L}, platform=body)
    )
    assert not p.feasible
    assert p.geometry.facts["radome_to_platform_wavelengths"] == 0
    assert "the radome touches or cuts through the platform" in objections(p)


def test_reflecting_walls_are_refused_and_small_domes_state_more_error():
    quarter_wave = [{"thickness_m": 0.125 * L, "eps_r": 4.0}]
    p = plan(problem(radome=dome(quarter_wave, radius=2.5), accuracy_db=3.0))
    assert not p.feasible
    assert "reflects 0.60 of the field head-on" in objections(p)
    # half-wave at 10 GHz, so it reflects at the bottom of a wide band
    tuned = [{"thickness_m": 0.25 * L, "eps_r": 4.0}]
    wide = problem(radome=dome(tuned, radius=3.5), accuracy_db=3.0)
    wide["array"]["element"] = {"type": "dipole", "length_m": 0.46 * L}  # fits the spacing
    assert plan(wide).feasible
    assert "at 7 GHz the wall reflects" in objections(
        plan({**wide, "frequencies_hz": [7e9, 10e9], "scan": {"theta_deg": [0]}})
    )
    array = copy.deepcopy(ARRAY) | {"nx": 2, "ny": 2}
    small = plan(problem(array=array, radome=dome(THICK, radius=1.9)))
    assert solvers(small)["radome"] is LOCAL_WALL_SMALL
    assert LOCAL_WALL_SMALL.error_db > LOCAL_WALL.error_db


def test_dipoles_that_would_overlap_are_rejected():
    """Crossing strips would be solved as if they did not touch."""
    ask = problem()
    ask["array"]["dx_m"] = 0.3 * L
    with pytest.raises(ValueError, match="overlap at spacings"):
        plan(ask)
    ask["array"]["element"] = {"type": "dipole", "length_m": 0.28 * L}
    assert plan(ask).feasible


def test_planning_while_another_thread_solves_does_not_stop_the_process(tmp_path):
    """An agent may plan while a run is going; Numba aborts if both enter parallel code."""
    file = str(write_dish(tmp_path / "dish.csv"))
    script = f"""
import threading
from edgecem import planner
from edgecem.interop import nearfield
from edgecem.tools import EXAMPLE, EXAMPLE_APERTURE, near_field
imported = {{"frequencies_hz": [10e9], "near_field": {{"path": {file!r}}}}}
imported["radome"] = {{"shape": "dome", "radius_m": 0.08, "layers": [{{"thickness_m": 5e-4, "eps_r": 3}}]}}
"""
    script += """
small = {**EXAMPLE, "array": {**EXAMPLE["array"], "nx": 3, "ny": 3}}
small.pop("platform")
solving = threading.Thread(target=lambda: [planner.run(small) for _ in range(2)])
solving.start()
while solving.is_alive():
    for problem in (EXAMPLE, EXAMPLE_APERTURE, imported):
        planner.plan(problem)
    nearfield._CHECKED.clear()
    near_field(imported["near_field"]["path"])
print("both done")
"""
    env = {**os.environ, "NUMBA_THREADING_LAYER": "workqueue"}
    ended = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert ended.returncode == 0, ended.stderr[-500:]
    assert "both done" in ended.stdout


# 3: the platform file is read before solving, and only if it is used
def test_the_platform_file_may_go_away_after_planning(tmp_path):
    pytest.importorskip("gmsh")
    path = tmp_path / "body.stl"
    corners = box(0.06, 0.06, 0.03, 0.01).translate((0, 0, -0.06)).corners
    facets = [
        "facet normal 0 0 0\nouter loop\n"
        + "".join("vertex {:.9g} {:.9g} {:.9g}\n".format(*p) for p in t)
        + "endloop\nendfacet\n"
        for t in corners
    ]
    path.write_text("solid body\n" + "".join(facets) + "endsolid body\n")
    problem = copy.deepcopy(EXAMPLE) | {"platform": {"shape": "file", "path": str(path)}}
    problem["array"] |= {"nx": 2, "ny": 2}
    del problem["radome"]
    work = plan(problem)
    before = problem_hash(work.problem)
    path.unlink()
    assert run(work).summary["problem_sha256"] == before


def test_a_path_that_the_shape_does_not_use_is_not_read():
    problem = copy.deepcopy(EXAMPLE)
    problem["platform"]["path"] = "/nowhere/body.stl"
    assert len(plan(problem).problem_sha256) == 64
