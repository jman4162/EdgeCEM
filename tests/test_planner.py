import copy
import json

import numpy as np
import pytest

from edgecem import planner
from edgecem.planner import JOINT, LOCAL_WALL, LOCAL_WALL_OGIVE, PO, PO_OPEN, SHEET, plan, run
from edgecem.problem import Problem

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
    assert names == {"array.s9p", "farfield_10GHz.csv", "problem.json", "summary.json"}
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
    ],
)
def test_bad_problems_name_the_field(change, message):
    with pytest.raises(ValueError, match=message):
        Problem.from_dict(problem() | change)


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
