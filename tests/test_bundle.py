"""What a run saves for viewers: patterns, meshes, wall maps and fields, with their labels."""

import dataclasses
import json
import shutil

import numpy as np
import pytest

from edgecem import planner
from edgecem.bundle import load_view, plane_beam, write_view
from edgecem.constants import C0
from edgecem.fields import field_slice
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
    assert [(p["phi_deg"], p["case"]) for p in at["planes"]] == [
        (0, "covered"),
        (0, "bare"),
        (90, "covered"),
        (90, "bare"),
    ]


def test_planes_add_up_to_the_field_of_a_beam_nobody_scanned(saved, outcome):
    at = load_view(saved)["frequencies"][0]
    results = {"covered": outcome.results[0], "bare": outcome.without_radome[0]}
    for plane in at["planes"]:
        got = plane_beam(plane, at["frequency_hz"], -13.0)
        want = field_slice(
            results[plane["case"]],
            [(-13.0, plane["phi_deg"])],
            plane["phi_deg"],
            extent=got.extent,
            spacing=got.spacing,
        )
        np.testing.assert_array_equal(got.valid, want.valid)
        top = np.nanmax(np.abs(want.e))
        np.testing.assert_allclose(got.e, want.e, atol=2e-6 * top, rtol=0)


def test_the_wall_is_mapped_over_angle_and_frequency(saved, outcome):
    wall = load_view(saved)["wall"]
    stack = outcome.plan.geometry.radome.stack
    i = int(np.argmin(abs(wall["frequency_hz"] - 10e9)))
    f = wall["frequency_hz"][i]
    want = stack.transmission_loss_db(f, np.cos(np.radians([0.0, 60.0])))
    got = np.array([[wall[k][i, a] for a in (0, 60)] for k in ("loss_te_db", "loss_tm_db")])
    np.testing.assert_allclose(got, np.reshape(want, got.shape), atol=1e-5)
    assert wall["frequency_hz"][0] == pytest.approx(6e9)
    layers = load_view(saved)["meshes"]["radome"]["layers"]
    assert [x["eps_r"] for x in layers] == [4.0, 1.1, 4.0]


def test_rerun_without_fields_leaves_no_old_ones(outcome, tmp_path):
    write_view(tmp_path, outcome, fields=True)
    before = {p.name for p in (tmp_path / "view").iterdir()}
    keep = tmp_path / "view" / "notes.txt"
    keep.write_text("mine")
    write_view(tmp_path, outcome)
    after = {p.name for p in (tmp_path / "view").iterdir()}
    assert any("planes" in n for n in before)
    assert not any("planes" in n for n in after)
    assert keep.read_text() == "mine"  # only files this package wrote are replaced
    assert load_view(tmp_path)["frequencies"][0]["planes"] == []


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
    covered, bare = load_view(saved)["frequencies"][0]["planes"][:2]
    for axis in ("a", "b"):
        np.testing.assert_allclose(covered[axis], bare[axis], atol=1e-12)
    # nothing is hidden where the radome was once it is taken away
    shown = [int(np.isfinite(p["basis"][0, 0]).sum()) for p in (covered, bare)]
    assert shown[1] > shown[0]


def test_planes_that_need_too_many_fields_are_refused_before_solving():
    array = PROBLEM["array"] | {"nx": 9, "ny": 9}
    skew = {**PROBLEM, "array": array, "scan": {"theta_deg": [0], "phi_deg": [30]}}
    del skew["radome"]
    said = []
    with pytest.raises(ValueError, match="81 different offsets"):
        planner.run(skew, progress=said.append, fields=True)
    assert said == []


def test_the_limit_on_near_fields_covers_all_planes_together():
    array = PROBLEM["array"] | {"nx": 6, "ny": 6}
    turns = {**PROBLEM, "array": array, "scan": {"theta_deg": [0], "phi_deg": [*range(0, 90, 5)]}}
    del turns["radome"]
    said = []
    with pytest.raises(ValueError, match="the limit is 512; scan fewer phi planes"):
        planner.run(turns, progress=said.append, fields=True)
    assert said == []


def test_a_new_run_removes_the_report_of_the_old_one(outcome, tmp_path):
    (tmp_path / "report.html").write_text('<script>{"kind":"edgecem-payload"}</script>')
    planner.write_run(tmp_path, outcome)
    assert not (tmp_path / "report.html").exists()
    (tmp_path / "report.html").write_text("written by someone else")
    planner.write_run(tmp_path, outcome)
    assert (tmp_path / "report.html").exists()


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


def test_a_label_stays_short_enough_to_draw(outcome):
    many = [f"{f} GHz: the power balance is off by a good deal" for f in range(60)]
    bad = dataclasses.replace(
        outcome, summary=outcome.summary | {"status": "suspect", "failed_checks": many}
    )
    assert bad.label.startswith("SUSPECT")
    assert "57 more" in bad.label
    assert "expected within" in bad.label
    assert len(bad.label) < 500
