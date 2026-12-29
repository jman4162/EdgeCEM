"""The ``edgecem`` command: what it prints where, and its exit codes."""

import json
import subprocess
import sys

import pytest

from edgecem import planner, tools
from edgecem.bundle import load_view
from edgecem.cli import main
from edgecem.interop import nearfield
from edgecem.tools import EXAMPLE, EXAMPLE_APERTURE
from near_field_file import write_dish

SMALL = {
    "frequencies_hz": [10e9],
    "array": EXAMPLE["array"] | {"nx": 2, "ny": 2},
    "scan": {"theta_deg": [0, 30], "phi_deg": [90]},
}


@pytest.fixture
def problem(tmp_path):
    def write(data):
        path = tmp_path / "problem.json"
        path.write_text(data if isinstance(data, str) else json.dumps(data))
        return str(path)

    return write


def run(capsys, *args):
    """Exit code, the JSON printed on stdout, and stderr."""
    code = main([str(a) for a in args])
    out, err = capsys.readouterr()

    def no_constants(name):
        raise AssertionError(f"{name} is not JSON")

    return code, json.loads(out, parse_constant=no_constants), err


def test_example_can_be_planned(capsys, problem):
    code, example, _ = run(capsys, "example")
    assert code == 0
    assert example == EXAMPLE
    code, plan, _ = run(capsys, "plan", problem(example))
    assert code == 0
    assert plan["feasible"]


def test_run_writes_a_folder_and_reports(capsys, problem, tmp_path):
    folder = tmp_path / "out"
    code, summary, err = run(capsys, "run", problem(SMALL), "--out", folder)
    assert code == 0
    assert summary["status"] == "ok"
    assert "solving 10 GHz" in err
    assert str(folder) in err
    assert load_view(folder)["frequencies"][0]["planes"] == []
    code, _, _ = run(capsys, "run", problem(SMALL), "--out", folder, "--fields")
    assert code == 0
    assert len(load_view(folder)["frequencies"][0]["planes"]) == 1


def test_refusals_have_their_own_code_and_leave_nothing_behind(capsys, problem, tmp_path):
    ask = problem(EXAMPLE | {"accuracy_db": 0.1})
    folder = tmp_path / "out"
    for command in (["plan", ask], ["run", ask, "--out", folder]):
        code, reply, err = run(capsys, *command)
        assert code == 3
        assert reply["feasible"] is False
        assert all(a["why_not"] for a in reply["alternatives"])
        assert "refused" in err
    assert not folder.exists()


def test_suspect_results_have_their_own_code(capsys, problem, tmp_path, monkeypatch):
    real = planner._describe

    def failing(*args):
        return {**real(*args), "failed_checks": ["made up"]}

    monkeypatch.setattr(planner, "_describe", failing)
    code, summary, err = run(capsys, "run", problem(SMALL), "--out", tmp_path / "out")
    assert code == 4
    assert summary["status"] == "suspect"
    assert "SUSPECT" in err
    assert "made up" in err


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{", "JSON"),
        ("[1, 2]", "problem"),
        (json.dumps(SMALL | {"antenna": 1}), "antenna"),
        (json.dumps({"array": SMALL["array"]}), "frequencies_hz"),
        (json.dumps(SMALL | {"frequencies_hz": [-1]}), "frequenc"),
    ],
)
def test_bad_input_is_code_2_with_the_reason(capsys, problem, text, message):
    code, reply, err = run(capsys, "plan", problem(text))
    assert code == 2
    assert reply["status"] == "failed"
    assert message in reply["error"]
    assert message in err


def test_missing_files_are_bad_input(capsys, tmp_path):
    code, reply, _ = run(capsys, "plan", tmp_path / "none.json")
    assert code == 2
    assert "none.json" in reply["error"]


def test_too_many_field_planes_is_bad_input(capsys, problem, tmp_path):
    array = SMALL["array"] | {"nx": 9, "ny": 9}
    ask = SMALL | {"array": array, "scan": {"theta_deg": [0], "phi_deg": [30]}}
    code, reply, _ = run(capsys, "run", problem(ask), "--out", tmp_path / "out", "--fields")
    assert code == 2
    assert "81 different offsets" in reply["error"]


def test_a_crash_is_not_called_bad_input(capsys, problem, monkeypatch, tmp_path):
    def broken(*_args, **_options):
        raise RuntimeError("the matrix is singular")

    monkeypatch.setattr(planner, "run", broken)
    code, reply, _ = run(capsys, "run", problem(SMALL), "--out", tmp_path / "out")
    assert code == 1
    assert reply["error"] == "the matrix is singular"


def test_a_missing_extra_says_what_to_install_without_a_trace(
    capsys, problem, tmp_path, monkeypatch
):
    run(capsys, "run", problem(SMALL), "--out", tmp_path / "out")
    monkeypatch.setitem(sys.modules, "matplotlib.figure", None)
    code, reply, err = run(capsys, "render", tmp_path / "out")
    assert code == 1
    assert "edgecem[plot]" in reply["error"]
    assert "Traceback" not in err


def test_wall_from_layers_and_from_a_problem(capsys, problem):
    layers = [
        f"{x['thickness_m']},{x['eps_r']},{x['loss_tangent']}" for x in EXAMPLE["radome"]["layers"]
    ]
    options = [a for x in layers for a in ("--layer", x)]
    grid = ["--frequencies-hz", "9e9,10e9", "--incidence-deg", "0,60"]
    code, by_layer, _ = run(capsys, "wall", *options, *grid)
    assert code == 0
    assert len(by_layer["response"]) == 4
    assert by_layer["thickness_m"] == pytest.approx(0.0072)
    code, by_problem, _ = run(capsys, "wall", problem(EXAMPLE), *grid)
    assert by_problem == by_layer
    code, default, _ = run(capsys, "wall", problem(EXAMPLE))
    assert {r["frequency_hz"] for r in default["response"]} == {10e9}


def test_wall_stays_finite_when_opaque(capsys):
    code, reply, _ = run(capsys, "wall", "--layer", "5,10,1", "--frequencies-hz", "1e10")
    assert code == 0
    assert reply["response"][0]["loss_te_db"] == pytest.approx(300)


@pytest.mark.parametrize(
    "args",
    [
        ["wall"],
        ["wall", "--layer", "0.001,4"],
        ["wall", "--layer", "thin", "--frequencies-hz", "1e10"],
        ["wall", "--layer", "0.001,4,0,9", "--frequencies-hz", "1e10"],
        ["wall", "--layer", "0.001,4", "--frequencies-hz", "1e10", "--incidence-deg", "90"],
        ["wall", "--layer", "0.001,nan", "--frequencies-hz", "1e10"],
    ],
)
def test_bad_walls_are_code_2(capsys, args):
    code, reply, _ = run(capsys, *args)
    assert code == 2
    assert reply["error"]


def test_a_problem_without_a_radome_has_no_wall(capsys, problem):
    code, reply, _ = run(capsys, "wall", problem(SMALL))
    assert code == 2
    assert "no radome" in reply["error"]


def test_capabilities_lists_methods_with_errors(capsys):
    code, reply, _ = run(capsys, "capabilities")
    assert code == 0
    assert all(m["main_beam_error_db"] >= 0 for m in reply["methods"])


def test_as_a_program_with_a_problem_on_stdin():
    done = subprocess.run(
        [sys.executable, "-m", "edgecem", "plan", "-"],
        input=json.dumps(SMALL),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["feasible"]
    usage = subprocess.run(
        [sys.executable, "-m", "edgecem", "nonsense"], capture_output=True, text=True, check=False
    )
    assert usage.returncode == 2


def test_the_dish_example_can_be_planned(capsys, problem):
    code, example, _ = run(capsys, "example", "--antenna", "aperture")
    assert (code, example) == (0, EXAMPLE_APERTURE)
    code, plan, _ = run(capsys, "plan", problem(example))
    assert code == 0
    assert plan["chosen"]["solvers"]["antenna"] == "given aperture field"


def test_a_near_field_is_checked_and_converted(capsys, problem, tmp_path):
    source = write_dish(tmp_path / "dish.csv")
    code, reply, _ = run(capsys, "nearfield", source, "--out", tmp_path / "copy.csv")
    assert (code, reply["status"]) == (0, "ok")
    assert reply["frequencies"][0]["field_left_inside"] < 0.05
    ask = {"frequencies_hz": [10e9], "near_field": {"path": reply["file"]}}
    code, plan, _ = run(capsys, "plan", problem(ask))
    assert code == 0
    assert plan["chosen"]["solvers"]["antenna"] == "imported near field"


def test_converting_a_near_field_does_not_replace_a_file_unasked(capsys, tmp_path):
    source = write_dish(tmp_path / "dish.csv")
    before = source.read_bytes()
    code, reply, _ = run(capsys, "nearfield", source, "--out", source)
    assert code == 2
    assert "exists" in json.dumps(reply)
    assert source.read_bytes() == before
    assert run(capsys, "nearfield", source, "--out", source, "--replace")[0] == 0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda e, h: (e.conj(), h.conj()), "exp(-j omega t)"),
        (lambda e, h: (e, -h), "wrong sign"),
        (lambda e, h: (e, 377 * h), "377"),
    ],
    ids=["conjugate", "inward", "scaled"],
)
def test_a_wrong_near_field_is_bad_input_and_writes_nothing(capsys, tmp_path, change, message):
    source = write_dish(tmp_path / "dish.csv", change)
    code, reply, _ = run(capsys, "nearfield", source, "--out", tmp_path / "copy.csv")
    assert code == 2
    assert message in reply["error"], reply
    assert not (tmp_path / "copy.csv").exists()


def test_a_near_field_too_large_to_read_back_is_not_written(capsys, tmp_path, monkeypatch):
    source = write_dish(tmp_path / "dish.csv")
    fields = nearfield.read_csv(source)
    monkeypatch.setattr(tools, "read_csv", lambda _: fields)
    monkeypatch.setattr(nearfield, "MAX_ROWS", len(fields[0].points) - 1)
    code, reply, _ = run(capsys, "nearfield", source, "--out", tmp_path / "copy.csv")
    assert code == 2
    assert "rows" in reply["error"]
    assert not (tmp_path / "copy.csv").exists()


def test_a_near_field_with_more_samples_than_a_plan_takes_says_so(capsys, tmp_path, monkeypatch):
    source = write_dish(tmp_path / "dish.csv")
    monkeypatch.setattr(planner, "MAX_MESH_TRIANGLES", 100)
    code, reply, _ = run(capsys, "nearfield", source)
    assert (code, reply["status"]) == (4, "suspect")
    assert "samples at one frequency" in reply["warnings"][0]


def test_near_fields_of_other_kinds_or_none_are_bad_input(capsys, tmp_path):
    assert run(capsys, "nearfield", tmp_path / "none.csv")[0] == 2
    source = write_dish(tmp_path / "dish.csv")
    assert run(capsys, "nearfield", source, "--out", tmp_path / "dish.txt")[0] == 2
    source.rename(tmp_path / "dish.ffs")
    code, reply, _ = run(capsys, "nearfield", tmp_path / "dish.ffs")
    assert code == 2
    assert "HFSS" in reply["error"]
