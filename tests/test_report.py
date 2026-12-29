"""The one-file report: complete, labelled, offline, and safe to open."""

import base64
import gzip
import json
import re
import shutil

import numpy as np
import pytest

from edgecem import planner, report
from edgecem.bundle import load_view
from edgecem.cli import main
from edgecem.report import Pack, embed, payload, write_explore, write_report
from edgecem.tools import EXAMPLE

PAGE = """<!doctype html><html><head><title>x</title></head><body>
<script type="module">start()</script>
<script type="application/json" id="edgecem-payload">
null</script></body></html>"""
SMALL = {
    "frequencies_hz": [10e9],
    "array": EXAMPLE["array"] | {"nx": 2, "ny": 2},
    "radome": EXAMPLE["radome"],
    "scan": {"theta_deg": [0, 30], "phi_deg": [90]},
}


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    out = tmp_path_factory.mktemp("report") / "my run"
    planner.run(SMALL, out_dir=out, fields=True)
    return out


@pytest.fixture
def page(monkeypatch):
    monkeypatch.setattr(report, "viewer", lambda: PAGE)


def read(html):
    """The payload of a page, as a browser would find it."""
    found = re.findall(r'id="edgecem-payload">(.*?)</script>', html, re.DOTALL)
    assert len(found) == 1
    return json.loads(found[0])


def array(entry, blob):
    """One array of a payload, decoded here without the code under test."""
    raw = gzip.decompress(base64.b64decode(blob))
    n = int(np.prod(entry["shape"]))
    kind = entry["dtype"]
    if kind.startswith("<ci"):
        codes = np.frombuffer(raw, f"<i{kind[3]}", 2 * n, entry["offset"]).astype(float)
        codes[codes == -(2 ** (8 * int(kind[3]) - 1))] = np.nan
        return (codes * entry["scale"]).view(complex).reshape(entry["shape"])
    return np.frombuffer(raw, kind, n, entry["offset"]).reshape(entry["shape"])


def test_the_page_holds_the_whole_run_with_its_label(page, folder):
    made = write_report(folder)
    assert made["file"] == str(folder / "report.html")
    data = read((folder / "report.html").read_text())
    view = load_view(folder)
    for key in ("status", "label", "expected_error_db", "approximate", "failed_checks"):
        assert data["run"]["view"][key] == view[key]
    assert made["label"] == view["label"]
    assert data["run"]["name"] == "my run"
    assert data["run"]["summary"]["results"]
    assert (
        data["run"]["problem"]["radome"]
        == json.loads((folder / "problem.json").read_text())["radome"]
    )


def test_the_page_does_not_say_where_files_are_kept(page, folder, tmp_path):
    copy = shutil.copytree(folder, tmp_path / "copy")
    body = {"shape": "file", "path": "/Users/someone/client/part.step"}
    problem = json.loads((copy / "problem.json").read_text()) | {"platform": body}
    problem["radome"]["layers"][0] = {
        "thickness_m": 1e-3,
        "material": "/Users/someone/client/a.csv",
    }
    (copy / "problem.json").write_text(json.dumps(problem))
    summary = json.loads((copy / "summary.json").read_text())
    summary["results"][0]["warnings"] = [f"{body['path']} has holes"]
    (copy / "summary.json").write_text(json.dumps(summary))
    write_report(copy)
    html = (copy / "report.html").read_text()
    data = read(html)["run"]
    assert data["problem"]["platform"]["path"] == "part.step"
    assert data["problem"]["radome"]["layers"][0]["material"] == "a.csv"
    assert data["summary"]["results"][0]["warnings"] == ["part.step has holes"]
    assert "/Users/someone" not in html
    assert str(folder.parent) not in html


def test_patterns_are_exact_and_fields_keep_their_blanks(folder):
    data = payload(folder, explore=False)
    want, got = load_view(folder)["frequencies"][0], data["run"]["view"]["frequencies"][0]
    blob = data["blobs"]["run"]
    for case in ("covered", "bare"):
        a, b = want["patterns"][case], got["patterns"][case]
        for cut, shown in zip(a["cuts"], b["cuts"], strict=True):
            for part in ("f_theta", "f_phi"):
                assert np.array_equal(array(shown[part], blob), cut[part])
        for part in ("f_theta", "f_phi"):
            off = np.abs(array(b[part], blob) - a[part])
            assert off.max() < 3e-5 * np.abs(a[part]).max()
    for a, b in zip(want["planes"], got["planes"], strict=True):
        basis, shown = a["basis"], array(b["basis"], blob)
        assert np.array_equal(np.isnan(basis), np.isnan(shown))
        top = np.nanmax(np.abs(basis))
        assert np.nanmax(np.abs(shown - basis)) < 3e-5 * top


def test_data_cannot_break_out_of_the_page():
    nasty = {"name": '</script><script>alert("x")</script><!--'}
    html = embed(PAGE, nasty)
    assert html.count("<script") == 2
    assert "<!--" not in html
    assert read(html) == nasty


def test_the_page_may_load_and_run_nothing_else():
    html = embed(PAGE, {})
    policy = re.search(r'Content-Security-Policy" content="([^"]*)"', html)[1]
    assert "default-src 'none'" in policy
    assert "connect-src" not in policy  # so it falls back to none
    assert re.search(r"script-src 'sha256-[^']+=*';", policy)
    assert "unsafe-inline" not in policy.split("script-src")[1].split(";")[0]
    assert html.index("Content-Security-Policy") < html.index("<script")


def test_a_page_without_its_slot_is_refused():
    with pytest.raises(ValueError, match="no single place"):
        embed(PAGE.replace("null", "{}"), {})


def test_an_unlabelled_run_gets_no_report(page, folder, tmp_path):
    view = json.loads((folder / "view.json").read_text())
    del view["expected_error_db"]
    for name in ("problem.json", "summary.json"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    (tmp_path / "view.json").write_text(json.dumps(view))
    with pytest.raises(ValueError, match="expected_error_db"):
        write_report(tmp_path)
    assert not (tmp_path / "report.html").exists()


def test_a_suspect_run_says_so(page, folder, tmp_path, capsys):
    outcome = planner.run(SMALL | {"radome": None})
    outcome.summary.update(status="suspect", failed_checks=["made up for this test"])
    planner.write_run(tmp_path, outcome)
    assert main(["report", str(tmp_path), "--no-explore"]) == 4
    reply = json.loads(capsys.readouterr().out)
    assert reply["status"] == "suspect"
    assert "made up for this test" in reply["label"]
    assert (
        "made up for this test"
        in read((tmp_path / "report.html").read_text())["run"]["view"]["label"]
    )


def test_rounding_marks_blanks_and_bounds_the_error():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(5, 7)) + 1j * rng.normal(size=(5, 7))
    x[2, 3] = np.nan
    for bits in (8, 16):
        pack = Pack()
        pack.add(np.arange(3, dtype="f4"))  # so that the offset is not zero
        entry = pack.add(x, bits=bits)
        back = array(entry, pack.text())
        assert np.isnan(back[2, 3])
        parts = np.nanmax(np.abs((back - x).view(float)))
        assert parts <= 0.5001 * np.nanmax(np.abs(x.view(float))) / (2 ** (bits - 1) - 1)


def test_reports_are_html_files(page, folder, tmp_path, capsys):
    assert main(["report", str(folder), "--out", str(tmp_path / "x.png")]) == 2
    assert "html" in json.loads(capsys.readouterr().out)["error"]
    assert main(["explore", "--out", str(tmp_path / "x.exe")]) == 2


def test_every_radome_in_the_gallery_is_labelled(page, tmp_path):
    made = write_explore(tmp_path / "explore.html")
    data = read((tmp_path / "explore.html").read_text())
    designs = data["explore"]["designs"]
    assert data["run"] is None
    assert made["designs"] == len(designs) == 48
    for d in designs:
        wanted = "outside the range" if d["status"] == "suspect" else "approximate"
        assert wanted in d["label"]
        assert (d["status"] == "suspect") == bool(d["failed_checks"])
        assert d["expected_error_db"] >= 0.6
        assert len(d["loss_db"]) == len(data["explore"]["steer_deg"])
    assert 0 < made["outside_checked_range"] < 48


def test_the_gallery_marks_what_the_planner_refuses():
    explore = report._gallery()["explore"]
    for d in explore["designs"][::5]:
        problem = {
            "frequencies_hz": [explore["frequency_hz"]],
            "array": EXAMPLE["array"],
            "radome": {
                "shape": "dome",
                "radius_m": explore["shapes"]["dome"]["radius_m"],
                "layers": d["layers"],
            },
        }
        if d["shape"] == "dome":
            plan = planner.plan(problem | {"accuracy_db": 1.5})
            reasons = " ".join(w for c in plan.rejected for w in c.objections)
            assert ("reflect" in reasons and not plan.feasible) == (d["status"] == "suspect")
