"""What a run saves for viewers: patterns, meshes, wall maps and fields, with their labels."""

import dataclasses
import json
import shutil

import numpy as np
import pytest

from edgecem import planner
from edgecem.bundle import load_view, write_view
from edgecem.constants import C0
from edgecem.results import db10

LAM = C0 / 10e9
WALL = [
    {"thickness_m": 0.03 * LAM, "eps_r": 4.0, "loss_tangent": 0.01},
    {"thickness_m": 0.18 * LAM, "eps_r": 1.1, "loss_tangent": 0.002},
    {"thickness_m": 0.03 * LAM, "eps_r": 4.0, "loss_tangent": 0.01},
]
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
    "radome": {"shape": "dome", "radius_m": 1.7 * LAM, "layers": WALL},
    "scan": {"theta_deg": [0, 25], "phi_deg": [0, 90]},
}


@pytest.fixture(scope="module")
def outcome():
    return planner.run(PROBLEM)


@pytest.fixture(scope="module")
def saved(outcome, tmp_path_factory):
    folder = tmp_path_factory.mktemp("run")
    planner.write_results(folder, outcome)
    write_view(folder, outcome, fields=True)
    return folder


def test_view_carries_its_labels(saved, outcome):
    view = load_view(saved)
    assert view["status"] == "ok"
    assert view["expected_error_db"] == outcome.plan.choice.error_db
    assert view["approximate"] is True
    assert view["convention"]["time"] == "exp(+j omega t)"
    assert f"within {outcome.plan.choice.error_db:g} dB" in view["label"]
    assert "approximate: radome by two-way coupled, locally flat wall" in view["label"]


def test_patterns_recombine_to_the_gain_of_the_run(saved, outcome):
    """A viewer that adds up ports must get the numbers in summary.json."""
    view = load_view(saved)
    at = view["frequencies"][0]
    for case, results in (("covered", outcome.results), ("bare", outcome.without_radome)):
        pattern = at["patterns"][case]
        theta, phi = np.degrees(pattern["theta"]), np.degrees(pattern["phi"])
        a = results[0].steering_weights(np.radians(24), np.pi / 2)
        f = np.stack([np.tensordot(a, pattern[c], 1) for c in ("f_theta", "f_phi")])
        gain = 4 * np.pi * np.sum(np.abs(f) ** 2, axis=0) / 376.730313668
        i, j = int(np.argmin(abs(theta - 24))), int(np.argmin(abs(phi - 90)))
        want = results[0].scan([24.0], 90).realized_gain[0]
        assert theta[i] == pytest.approx(24)
        assert phi[j] == pytest.approx(90)
        assert db10(gain[i, j]) == pytest.approx(want, abs=1e-3)


def test_wall_maps_and_fields_cover_every_beam(saved):
    view = load_view(saved)
    at = view["frequencies"][0]
    beams = {(0, 0), (25, 0), (0, 90), (25, 90)}
    assert {(w["theta_deg"], w["phi_deg"]) for w in at["wall_maps"]} == beams
    assert all(
        len(w["loss_db"]) == view["meshes"]["radome"]["triangles"].shape[0] for w in at["wall_maps"]
    )
    assert {(s["theta_deg"], s["phi_deg"], s["case"]) for s in at["slices"]} == {
        (*b, case) for b in beams for case in ("covered", "bare")
    }
    s = at["slices"][0]
    assert np.isnan(s["wave"]).any()
    np.testing.assert_array_equal(np.isnan(s["wave"]), np.isnan(s["magnitude"]))


def test_rerun_without_fields_leaves_no_old_ones(outcome, tmp_path):
    write_view(tmp_path, outcome, fields=True)
    before = {p.name for p in (tmp_path / "view").iterdir()}
    keep = tmp_path / "view" / "notes.txt"
    keep.write_text("mine")
    write_view(tmp_path, outcome)
    after = {p.name for p in (tmp_path / "view").iterdir()}
    assert any("slice" in n for n in before)
    assert not any("slice" in n for n in after)
    assert keep.read_text() == "mine"  # only files this package wrote are replaced
    assert load_view(tmp_path)["frequencies"][0]["slices"] == []


def test_write_results_drops_the_view_of_an_older_run(outcome, tmp_path):
    write_view(tmp_path, outcome)
    planner.write_results(tmp_path, outcome)
    with pytest.raises(FileNotFoundError):
        load_view(tmp_path)


def test_a_view_of_another_problem_is_refused(saved, tmp_path):
    shutil.copytree(saved, tmp_path / "x")
    summary = json.loads((tmp_path / "x" / "summary.json").read_text())
    summary["problem_sha256"] = "0" * 64
    (tmp_path / "x" / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="different run"):
        load_view(tmp_path / "x")


@pytest.mark.parametrize("name", ["../secret.bin", "/etc/hosts", "view/../../secret.bin"])
def test_a_view_cannot_read_outside_its_folder(saved, tmp_path, name):
    shutil.copytree(saved, tmp_path / "x")
    (tmp_path / "secret.bin").write_bytes(b"\0" * 64)
    path = tmp_path / "x" / "view.json"
    view = json.loads(path.read_text())
    view["meshes"]["array"]["vertices"]["file"] = name
    path.write_text(json.dumps(view))
    with pytest.raises(ValueError, match="outside"):
        load_view(tmp_path / "x")


@pytest.mark.parametrize("missing", ["status", "label", "expected_error_db", "approximate"])
def test_a_view_without_its_label_is_refused(saved, tmp_path, missing):
    shutil.copytree(saved, tmp_path / "x")
    path = tmp_path / "x" / "view.json"
    view = json.loads(path.read_text())
    del view[missing]
    path.write_text(json.dumps(view))
    with pytest.raises(ValueError, match=missing):
        load_view(tmp_path / "x")


def test_short_or_unknown_files_are_refused(saved, tmp_path):
    shutil.copytree(saved, tmp_path / "x")
    path = tmp_path / "x" / "view.json"
    view = json.loads(path.read_text())
    (tmp_path / "x" / view["meshes"]["array"]["vertices"]["file"]).write_bytes(b"\0" * 8)
    with pytest.raises(ValueError, match="size"):
        load_view(tmp_path / "x")
    view["version"] = 99
    path.write_text(json.dumps(view))
    with pytest.raises(ValueError, match="version"):
        load_view(tmp_path / "x")


def test_suspect_runs_say_so(outcome, tmp_path):
    summary = {**outcome.summary, "status": "suspect", "failed_checks": ["10 GHz: made up"]}
    bad = planner.Outcome(outcome.plan, outcome.results, summary, outcome.without_radome)
    write_view(tmp_path, bad)
    view = load_view(tmp_path)
    assert view["label"].startswith("SUSPECT")
    assert view["failed_checks"] == ["10 GHz: made up"]


def test_an_array_alone_has_no_radome_parts(tmp_path):
    alone = planner.run({k: v for k, v in PROBLEM.items() if k != "radome"})
    write_view(tmp_path, alone, fields=True)
    view = load_view(tmp_path)
    assert set(view["meshes"]) == {"array"}
    assert set(view["frequencies"][0]["patterns"]) == {"bare"}
    assert view["frequencies"][0]["wall_maps"] == []
    assert view["approximate"] is False
    assert "approximate" not in view["label"]


def test_summary_records_the_software_and_the_problem(outcome):
    assert outcome.summary["software"]["edgecem"]
    assert outcome.summary["software"]["numpy"] == np.__version__
    assert len(outcome.summary["problem_sha256"]) == 64
    again = planner.plan(PROBLEM)
    assert planner.problem_hash(again.problem) == outcome.summary["problem_sha256"]


def test_with_and_without_the_radome_share_their_samples(saved):
    slices = load_view(saved)["frequencies"][0]["slices"]
    covered, bare = (s for s in slices if (s["theta_deg"], s["phi_deg"]) == (25, 90))
    for axis in ("a", "b"):
        np.testing.assert_allclose(covered[axis], bare[axis], atol=1e-12)
    # nothing is hidden where the radome was once it is taken away
    assert np.isfinite(bare["magnitude"]).sum() > np.isfinite(covered["magnitude"]).sum()


def test_fields_for_too_many_beams_are_refused_before_solving():
    wide = {**PROBLEM, "scan": {"theta_deg": list(range(65)), "phi_deg": [0]}}
    said = []
    with pytest.raises(ValueError, match="at most 64 beams"):
        planner.run(wide, progress=said.append, fields=True)
    assert said == []


def test_a_long_scan_says_it_has_no_wall_maps(outcome, tmp_path):
    problem = outcome.plan.problem
    scan = dataclasses.replace(problem.scan, theta_deg=tuple(range(65)))
    work = dataclasses.replace(outcome.plan, problem=dataclasses.replace(problem, scan=scan))
    write_view(tmp_path, dataclasses.replace(outcome, plan=work))
    view = load_view(tmp_path)
    assert view["frequencies"][0]["wall_maps"] == []
    assert any("No wall maps" in n for n in view["notes"])


def test_run_writes_the_view_and_lists_it(tmp_path):
    alone = {k: v for k, v in PROBLEM.items() if k != "radome"}
    out = planner.run(alone, tmp_path)
    assert str(tmp_path / "view.json") in out.summary["files"]
    assert json.loads((tmp_path / "summary.json").read_text())["files"] == out.summary["files"]
    assert load_view(tmp_path)["problem_sha256"] == out.summary["problem_sha256"]


def test_a_linked_view_folder_is_refused(outcome, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "meshes.bin").write_bytes(b"mine")
    run = tmp_path / "run"
    run.mkdir()
    (run / "view").symlink_to(elsewhere)
    with pytest.raises(ValueError, match="link"):
        write_view(run, outcome)
    assert (elsewhere / "meshes.bin").read_bytes() == b"mine"


def test_fields_too_wide_to_show_are_refused_before_solving():
    array = PROBLEM["array"] | {"nx": 72, "ny": 1}
    row = {**PROBLEM, "array": array, "scan": {"theta_deg": [0], "phi_deg": [0]}}
    del row["radome"]
    said = []
    with pytest.raises(ValueError, match=r"wavelengths across.*near fields"):
        planner.run(row, progress=said.append, fields=True)
    assert said == []


def test_with_and_without_the_radome_show_the_same_component(tmp_path):
    """Near phi 45 both components are about as strong, and the wall changes which one wins."""
    both = {}
    for phi in range(30, 61, 6):
        skew = {**PROBLEM, "scan": {"theta_deg": [0], "phi_deg": [phi]}}
        skew["radome"] = PROBLEM["radome"] | {
            "layers": [{"thickness_m": 0.05 * LAM, "eps_r": 3.0, "loss_tangent": 0.01}]
        }
        planner.run(skew, tmp_path, fields=True)
        pair = load_view(tmp_path)["frequencies"][0]["slices"]
        both[phi] = [s["polarization"] for s in pair]
    assert {tuple(x) for x in both.values()} == {("across plane",) * 2, ("in plane",) * 2}


def test_a_label_stays_short_enough_to_draw(outcome):
    many = [f"{f} GHz: the power balance is off by a good deal" for f in range(60)]
    bad = dataclasses.replace(
        outcome, summary=outcome.summary | {"status": "suspect", "failed_checks": many}
    )
    assert bad.label.startswith("SUSPECT")
    assert "57 more" in bad.label
    assert "expected within" in bad.label
    assert len(bad.label) < 500
