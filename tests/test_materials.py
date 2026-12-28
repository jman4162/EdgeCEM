"""Materials that follow frequency, where their numbers come from, and limits on a wall."""

import copy
import json
import math
import warnings

import numpy as np
import pytest

from edgecem import cli, planner
from edgecem.bundle import wall_loss
from edgecem.layers import Layer, LayerStack
from edgecem.materials import LIBRARY, Material, MaterialLayer, material, wall_of
from edgecem.problem import LayerSpec, Problem
from edgecem.results import AccuracyWarning
from edgecem.tolerance import Tolerance, wall_spread
from edgecem.tools import EXAMPLE, brief, capabilities, wall_response
from edgecem.workspace import Runs, Workspace

COS = np.cos(np.radians([0.0, 30.0, 60.0]))
SLOPE = Material("slope", [1e9, 4e9, 16e9], [4.0, 3.0, 2.0], [0.0, 0.01, 0.04])


def test_values_between_rows_follow_the_logarithm_of_frequency():
    assert SLOPE.at(4e9) == (3.0, 0.01)
    assert SLOPE.at(2e9) == pytest.approx((3.5, 0.005))  # half way from 1 to 4 GHz in octaves
    assert SLOPE.at(1e9) == (4.0, 0.0)


def test_outside_its_range_a_material_warns_and_holds_the_last_value():
    for f, want in ((0.5e9, (4.0, 0.0)), (20e9, (2.0, 0.04))):
        with pytest.warns(AccuracyWarning, match="known from 1 to 16 GHz"):
            assert SLOPE.at(f) == want
    assert SLOPE.covers(1e9)
    assert not SLOPE.covers(0.99e9)


@pytest.mark.parametrize(
    "bad",
    [
        {"frequency_hz": [2e9, 1e9]},
        {"frequency_hz": [1e9, 1e9]},
        {"frequency_hz": [0, 1e9]},
        {"eps_r": [0.9, 2]},
        {"eps_r": [2]},
        {"eps_r": [math.nan, 2]},
        {"loss_tangent": [-0.1, 0]},
        {"low_hz": 1.5e9},
        {"high_hz": 1.5e9},
        {"high_hz": math.inf},
        {"eps_r_error": -1},
    ],
)
def test_tables_that_cannot_be_right_are_refused(bad):
    good = {"frequency_hz": [1e9, 2e9], "eps_r": [2, 2], "loss_tangent": [0, 0]}
    Material("x", **good)
    with pytest.raises(ValueError, match="material 'x'"):
        Material("x", **(good | bad))


def test_one_point_is_carried_over_its_range_as_causality_demands():
    m = Material("fr4", [10e9], [4.4], [0.02], 1e9, 40e9)
    assert m.at(10e9) == pytest.approx((4.4, 0.02), rel=1e-12)
    f = np.geomspace(1e9, 40e9, 9)
    eps, loss = np.transpose([m.at(x) for x in f])
    assert np.all(np.diff(eps) < 0)
    assert np.ptp(loss) < 0.1 * 0.02  # loss hardly changes, as in glass-epoxy
    # Kramers-Kronig for constant loss: eps_r falls by 2/pi times the loss for each factor e
    slope = np.diff(eps) / np.diff(np.log(f))
    assert slope == pytest.approx(-2 / np.pi * 4.4 * 0.02, rel=0.02)


def test_a_layer_of_a_material_equals_a_layer_of_its_constants_at_each_frequency():
    stack = LayerStack([MaterialLayer(2e-3, SLOPE), Layer(5e-3, 1.1, 0.002)])
    for f in (1e9, 3e9, 16e9):
        want = LayerStack([Layer(2e-3, *SLOPE.at(f)), Layer(5e-3, 1.1, 0.002)])
        got = stack.response(f, COS)
        assert np.array_equal(got.t_te, want.response(f, COS).t_te)
        assert np.array_equal(got.r_tm, want.response(f, COS).r_tm)
        assert np.array_equal(
            stack.reversed.response(f, COS).r_te, want.reversed.response(f, COS).r_te
        )
    assert not hasattr(stack.layers[0], "permittivity")  # nothing can use one by mistake


def test_library_entries_state_source_range_and_uncertainty():
    for name, m in LIBRARY.items():
        assert name == m.name
        assert len(m.source) > 20
        assert m.note
        assert m.eps_r_error
        assert m.loss_tangent_error
        assert m.low_hz < 10e9 <= m.high_hz, "every entry should serve X band"
    listed = {m["name"]: m for m in capabilities()["materials"]}
    assert set(listed) == set(LIBRARY)
    assert "rows" not in listed["ptfe"]


def test_library_errors_cover_the_second_method_or_laboratory():
    # focused-beam values in the X, Ku/K and Ka bands, from the maker's table; None is below 0.012
    beam = {
        "eglass_epoxy": ([4.52, 4.48, 4.45], [0.019, 0.018, 0.017]),
        "quartz_epoxy": ([3.35, 3.31, 3.31], [0.011, 0.011, None]),
        "quartz_cyanate": ([3.23, 3.18, 3.19], [0.013, None, None]),
    }
    for name, (eps, loss) in beam.items():
        m = LIBRARY[name]
        for i, (e, t) in enumerate(zip(eps, loss, strict=True), 1):
            assert abs(e / m.eps_r[i] - 1) <= m.eps_r_error
            assert t is None or abs(t - m.loss_tangent[i]) <= m.loss_tangent_error + 1e-12
    darmstadt = {"31": (1.04, 0.0017), "51": (1.08, 0.0021), "71": (1.10, 0.0026)}
    for grade, (e, t) in darmstadt.items():
        m = LIBRARY[f"rohacell_{grade}_hf"]
        eps, loss = m.at(10e9)
        assert abs(e / eps - 1) <= m.eps_r_error
        assert abs(t - loss) <= m.loss_tangent_error + 1e-12


def test_a_file_of_measured_values(tmp_path):
    path = tmp_path / "panel 7.csv"
    path.write_text(
        "# source: our lab, 2026-11-03\n# eps_r_error: 0.01\n# anything else is a remark\n"
        "frequency_hz, eps_r, loss_tangent\n8e9,3.30,0.004\n\n12e9,3.28,0.005\n"
    )
    m = material(str(path))
    assert (m.name, m.source, m.eps_r_error) == ("panel 7", "our lab, 2026-11-03", 0.01)
    assert m.at(12e9) == (3.28, 0.005)
    path.write_text(
        "# low_hz: 8e9\n# high_hz: 12e9\nfrequency_hz,eps_r,loss_tangent\n10e9,3,0.01\n"
    )
    assert material(str(path)).at(8e9)[0] > 3
    for text, why in (
        ("", "must start with the columns"),
        ("f,e,t\n1,2,3\n", "must start with the columns"),
        ("frequency_hz,eps_r,loss_tangent\n", "no rows"),
        ("frequency_hz,eps_r,loss_tangent\n1e9,2\n", "line 2 needs three numbers"),
        ("frequency_hz,eps_r,loss_tangent\n1e9,2,x\n", "line 2 needs three numbers"),
        ("# low_hz: soon\nfrequency_hz,eps_r,loss_tangent\n1e9,2,0\n", "low_hz must be a number"),
    ):
        path.write_text(text)
        with pytest.raises(ValueError, match=why):
            material(str(path))
    with pytest.raises(ValueError, match="no material 'unobtainium'"):
        material("unobtainium")


def with_layers(*layers, **more):
    problem = copy.deepcopy(EXAMPLE)
    problem["platform"] = None
    problem["radome"]["layers"] = list(layers)
    return problem | more


SANDWICH = (
    {"thickness_m": 0.0009, "material": "quartz_cyanate"},
    {"thickness_m": 0.0054, "material": "rohacell_51_hf"},
    {"thickness_m": 0.0009, "material": "quartz_cyanate"},
)


@pytest.mark.parametrize(
    ("layer", "why"),
    [
        ({}, "either eps_r or a material"),
        ({"eps_r": 3.0, "material": "ptfe"}, "either eps_r or a material"),
        ({"material": "ptfe", "loss_tangent": 0.0}, "brings its own loss_tangent"),
    ],
)
def test_a_layer_has_constants_or_a_material(layer, why):
    with pytest.raises(ValueError, match=why):
        Problem.from_dict(with_layers({"thickness_m": 1e-3} | layer))
    with pytest.raises(ValueError, match="material"):
        wall_of([LayerSpec(1e-3, **layer)])


def test_the_planner_refuses_frequencies_the_material_has_no_values_for():
    problem = with_layers(*SANDWICH)
    good = planner.plan(problem)
    assert good.feasible
    (note,) = [n for n in good.notes if "leaves out the uncertainty" in n]
    assert "quartz_cyanate (1.6%), rohacell_51_hf (1%)" in note
    problem["frequencies_hz"] = [3e9]
    bad = planner.plan(problem)
    assert not bad.feasible
    assert "quartz_cyanate is known from 4 to 40 GHz" in str(bad.to_dict())


def test_a_run_uses_the_values_at_each_frequency_and_records_them(tmp_path):
    f = [9.5e9, 10e9]
    names = {"quartz_cyanate": SANDWICH[0], "rohacell_51_hf": SANDWICH[1]}
    small = {"array": EXAMPLE["array"] | {"nx": 2, "ny": 2}, "scan": {"theta_deg": [0, 30]}}
    out = planner.run(with_layers(*SANDWICH, frequencies_hz=f, **small), out_dir=tmp_path / "a")
    for i, at in enumerate(f):
        layers = []
        for layer in SANDWICH:
            eps, loss = LIBRARY[layer["material"]].at(at)
            layers.append({"thickness_m": layer["thickness_m"], "eps_r": eps, "loss_tangent": loss})
        # both frequencies again, because the mesh follows from the whole band
        same = planner.run(with_layers(*layers, frequencies_hz=f, **small))
        assert np.allclose(out.results[i].s, same.results[i].s, rtol=1e-12, atol=1e-15)
        assert not np.allclose(out.results[1 - i].s, same.results[1 - i].s, rtol=1e-12, atol=1e-15)
    summary = json.loads((tmp_path / "a" / "summary.json").read_text())
    assert {m["name"] for m in summary["materials"]} == set(names)
    assert summary["materials"][0]["rows"]
    view = json.loads((tmp_path / "a" / "view.json").read_text())
    assert view["meshes"]["radome"]["layers"][1]["material"] == "rohacell_51_hf"


def test_the_hash_changes_with_the_contents_of_a_material_file(tmp_path):
    path = tmp_path / "m.csv"
    head = "frequency_hz,eps_r,loss_tangent\n"
    path.write_text(head + "8e9,3.3,0.004\n12e9,3.3,0.004\n")
    problem = Problem.from_dict(with_layers({"thickness_m": 1e-3, "material": str(path)}))
    before = planner.problem_hash(problem)
    assert before == planner.problem_hash(problem)
    path.write_text(head + "8e9,3.3,0.004\n12e9,3.2,0.004\n")
    assert before != planner.problem_hash(problem)


def test_a_server_reads_material_files_only_from_its_workspace(tmp_path):
    (tmp_path / "in").mkdir()
    (tmp_path / "secret.csv").write_text("frequency_hz,eps_r,loss_tangent\n1e9,2,0\n")
    (tmp_path / "in" / "mine.csv").write_text("frequency_hz,eps_r,loss_tangent\n10e9,3,0\n")
    space = Workspace(tmp_path / "in")
    runs = Runs(space.existing, space.inside)
    for name in ("../secret.csv", str(tmp_path / "secret.csv"), "../SECRET.CSV"):
        problem = Problem.from_dict(with_layers({"thickness_m": 1e-3, "material": name}))
        with pytest.raises(ValueError, match="outside the workspace"):
            runs.localize(problem)
    problem = Problem.from_dict(with_layers({"thickness_m": 1e-3, "material": "mine.csv"}))
    assert runs.localize(problem).radome.layers[0].material == str(space.root / "mine.csv")


def test_the_wall_map_stops_where_the_data_stops():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = wall_loss(LayerStack([MaterialLayer(3e-3, LIBRARY["ptfe"])]), [10e9])
        assert table["frequency_hz"][0] == pytest.approx(6e9)
        assert table["frequency_hz"][-1] == pytest.approx(12.727e9)
        point = Material("point", [10e9], [3.0], [0.01])
        table = wall_loss(LayerStack([MaterialLayer(3e-3, point)]), [10e9])
        assert np.isfinite(table["loss_te_db"]).all()


def test_a_wall_beyond_the_data_is_marked():
    layers = [LayerSpec(3e-3, material="ptfe")]
    assert "status" not in wall_response(layers, [10e9], [0])
    with pytest.warns(AccuracyWarning):
        reply = wall_response(layers, [10e9, 30e9], [0])
    assert reply["status"] == "suspect"
    assert len(reply["warnings"]) == 1


# limits on a wall


def test_small_limits_give_the_slope_of_the_exact_response():
    wall = LayerStack([Layer(5e-3, 3.0, 0.01)])
    step = 1e-7

    def phase(d):
        w = LayerStack([Layer(d, 3.0, 0.01)]).response(10e9, COS)
        k = 2 * np.pi * 10e9 / 299792458.0
        return np.angle(np.stack([w.t_te, w.t_tm]) * np.exp(1j * k * COS * d))

    slope = (phase(5e-3 + step) - phase(5e-3 - step)) / (2 * step)
    s = wall_spread(wall, 10e9, COS, Tolerance(1e-6))
    assert s.phase_high == pytest.approx(np.abs(slope) * 1e-6, rel=1e-3)
    assert s.phase_low == pytest.approx(-np.abs(slope) * 1e-6, rel=1e-3)


def test_the_best_wall_between_two_bad_limits_is_found():
    best = LayerStack.half_wave(10e9, 4.0).thickness
    wall = LayerStack([Layer(best * 1.05, 4.0)])
    s = wall_spread(wall, 10e9, [1.0], Tolerance(best * 0.1))
    assert s.loss_db[0, 0] > 0.01
    assert s.loss_low_db[0, 0] < 1e-3  # a half-wave wall, which is at neither limit
    far = LayerStack([Layer(best * 1.15, 4.0)]).transmission_loss_db(10e9, [1.0])[0, 0]
    assert s.loss_high_db[0, 0] == pytest.approx(far, rel=1e-9)


def test_no_limits_give_no_spread_and_a_material_brings_its_own():
    s = wall_spread(LayerStack([Layer(3e-3, 4.0)]), 10e9, COS, Tolerance())
    assert s.walls == 1
    assert np.array_equal(s.loss_low_db, s.loss_high_db)
    m = LIBRARY["eglass_epoxy"]
    own = wall_spread(LayerStack([MaterialLayer(3e-3, m)]), 10e9, COS, Tolerance())
    same = wall_spread(
        LayerStack([Layer(3e-3, *m.at(10e9))]),
        10e9,
        COS,
        Tolerance(0.0, m.eps_r_error, m.loss_tangent_error),
    )
    assert np.array_equal(own.loss_high_db, same.loss_high_db)
    none = wall_spread(LayerStack([MaterialLayer(3e-3, m)]), 10e9, COS, Tolerance(0.0, 0.0, 0.0))
    assert none.walls == 1


def test_limits_hold_the_nominal_wall_and_can_be_repeated():
    wall = wall_of([LayerSpec(**x) for x in SANDWICH])
    limits = [Tolerance(5e-5), Tolerance(2e-4), Tolerance(5e-5)]
    a, b = (wall_spread(wall, 10e9, COS, limits) for _ in range(2))
    assert np.array_equal(a.loss_high_db, b.loss_high_db)
    assert np.all(a.loss_low_db <= a.loss_db)
    assert np.all(a.loss_db <= a.loss_high_db)
    assert np.all(a.phase_low <= 0)
    assert np.all(a.phase_high >= 0)
    assert a.walls == 1 + 2**9 + 1000


@pytest.mark.parametrize(
    ("limits", "why"),
    [
        (Tolerance(3e-3), "smaller than the layer"),
        ([Tolerance(1e-5)] * 2, "2 tolerances for 1 layers"),
    ],
)
def test_limits_that_make_no_wall_are_refused(limits, why):
    with pytest.raises(ValueError, match=why):
        wall_spread(LayerStack([Layer(3e-3, 4.0)]), 10e9, COS, limits)
    for bad in ((-1.0,), (0.0, 1.0), (0.0, 0.1, math.nan)):
        with pytest.raises(ValueError, match="tolerance"):
            Tolerance(*bad)


def test_more_than_a_few_uncertain_values_still_reach_their_limits_together():
    # a graded wall whose loss grows with every thickness and loss tangent at once
    wall = LayerStack([Layer(0.4e-3, 1.0 + 0.01 * i, 0.02) for i in range(8)])
    limits = Tolerance(1e-4, 0.0, 0.005)
    s = wall_spread(wall, 10e9, [1.0], limits)
    assert not s.every_corner
    worst = LayerStack([Layer(0.5e-3, 1.0 + 0.01 * i, 0.025) for i in range(8)])
    want = worst.transmission_loss_db(10e9, [1.0])[0, 0]
    assert s.loss_high_db[0, 0] == pytest.approx(want, rel=1e-6)
    layers = [LayerSpec(x.thickness, x.eps_r, x.loss_tangent) for x in wall.layers]
    assert "only part" in wall_response(layers, [10e9], [0], limits)["tolerance"]["search"]
    assert "all combi" in wall_response(layers[:2], [10e9], [0], limits)["tolerance"]["search"]


def test_a_change_of_phase_beyond_half_a_turn_is_not_wrapped():
    d, k = 12e-3, 2 * np.pi * 94e9 / 299792458.0
    s = wall_spread(LayerStack([Layer(d, 3.3)]), 94e9, [1.0], Tolerance(1e-3, 0.1))

    def delay(d, eps):  # the path through the wall, without the echoes inside it
        return -k * d * (math.sqrt(eps) - 1)

    most = delay(d + 1e-3, 3.63) - delay(d, 3.3)
    assert most < -np.pi
    assert s.phase_low[0, 0] == pytest.approx(most, abs=2 * math.asin(0.31**2))
    assert s.phase_high[0, 0] > np.pi


def test_many_walls_together_match_one_at_a_time():
    wall = wall_of([LayerSpec(**x) for x in SANDWICH])
    s = wall_spread(wall, 10e9, COS, Tolerance(0.0, 0.0, 0.0))
    w = wall.response(10e9, COS)
    want = -20 * np.log10(np.abs(np.stack([w.t_te, w.t_tm])))
    assert np.abs(s.loss_db - want).max() < 1e-12


def test_a_search_nobody_would_wait_for_is_refused():
    layers = [LayerSpec(1e-3, 3.0, 0.01)] * 3
    with pytest.raises(ValueError, match="fewer frequencies or angles"):
        wall_response(layers, [1e9 * (1 + i / 100) for i in range(1000)], range(10), Tolerance())
    assert len(wall_response(layers, [1e9, 2e9], [0], Tolerance(1e-5))["response"]) == 2


def test_a_misspelled_limit_is_not_taken_for_none():
    pydantic = pytest.importorskip("pydantic")
    read = pydantic.TypeAdapter(Tolerance).validate_python
    assert read({"thickness_m": 1e-4}) == Tolerance(1e-4)
    with pytest.raises(pydantic.ValidationError, match="thickness"):
        read({"thickness": 1e-4})


def test_materials_that_share_a_name_are_both_checked(tmp_path):
    head = "# name: skin\nfrequency_hz,eps_r,loss_tangent\n"
    layers = []
    for folder, low, high in (("a", 8e9, 12e9), ("b", 2e9, 40e9)):
        (tmp_path / folder).mkdir()
        path = tmp_path / folder / "skin.csv"
        path.write_text(f"{head}{low},3.3,0.004\n{high},3.3,0.004\n")
        layers.append(LayerSpec(1e-3, material=str(path)))
    with pytest.warns(AccuracyWarning):
        reply = wall_response(layers, [20e9], [0])
    assert reply["status"] == "suspect"
    assert len(reply["materials"]) == 2


def test_a_run_keeps_the_material_it_was_planned_with(tmp_path):
    path = tmp_path / "m.csv"
    head = "frequency_hz,eps_r,loss_tangent\n"
    path.write_text(head + "8e9,3.3,0.004\n12e9,3.3,0.004\n")
    small = {"array": EXAMPLE["array"] | {"nx": 2, "ny": 2}, "scan": {"theta_deg": [0]}}
    work = planner.plan(with_layers({"thickness_m": 1e-3, "material": str(path)}, **small))
    path.unlink()  # or changed, while the run waits its turn
    summary = planner.run(work, tmp_path / "run").summary
    assert summary["materials"][0]["rows"] == [[8e9, 3.3, 0.004], [12e9, 3.3, 0.004]]
    assert summary["problem_sha256"] == work.problem_sha256
    assert "rows" not in brief(summary)["materials"][0]
    assert "rows" in summary["materials"][0]


def test_a_file_saved_by_a_spreadsheet_reads_the_same(tmp_path):
    plain, saved = tmp_path / "plain.csv", tmp_path / "saved.csv"
    plain.write_text(
        "# name: skin\n# source: Smith, 2010, table 3\n# eps_r_error: 0.01\n"
        "frequency_hz,eps_r,loss_tangent\n8e9,3.3,0.004\n"
    )
    saved.write_text(
        '# name: skin,,\n"# source: Smith, 2010, table 3",,\n# eps_r_error: 0.01,,\n'
        "frequency_hz,eps_r,loss_tangent\n8.00E+09,3.3,0.004\n,,\n"
    )
    a, b = Material.from_csv(plain), Material.from_csv(saved)
    assert a == b
    assert b.source == "Smith, 2010, table 3"


def test_a_row_carried_to_where_it_would_be_lighter_than_air_is_refused():
    Material("foam", [2e9], [1.05], [0.04], high_hz=6e9)
    with pytest.raises(ValueError, match="'foam' would have an eps_r below 1 at 18 GHz"):
        Material("foam", [2e9], [1.05], [0.04], high_hz=18e9)


def test_a_missing_material_file_is_wrong_input_and_no_crash(capsys):
    code = cli.main(["wall", "--layer", "0.001,none.csv", "--frequencies-hz", "10e9"])
    assert code == cli.BAD_INPUT
    assert "none.csv" in capsys.readouterr().err
