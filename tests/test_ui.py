"""The local app: who it answers, what it may touch, and that it says what the planner says."""

import base64
import copy
import gzip
import json
import platform
import subprocess
import sys
import threading
import time
import urllib.request

import numpy as np
import pytest

from edgecem import planner, report
from edgecem.problem import LayerSpec
from edgecem.tolerance import Tolerance
from edgecem.tools import EXAMPLE, EXAMPLE_APERTURE, wall_response
from near_field_file import write_dish

starlette = pytest.importorskip("starlette.testclient")
from edgecem.ui import server
from edgecem.ui.server import MAX_BODY, TOKEN_HEADER, _doorway, _Turns, create_app

PORT = 8123
TOKEN = "the token of this session"
SMALL = {
    "frequencies_hz": [10e9],
    "array": EXAMPLE["array"] | {"nx": 2, "ny": 2},
    "scan": {"theta_deg": [0, 30], "phi_deg": [90]},
}
PAGE = """<!doctype html><html><head></head><body><script type="module">go()</script>
<script type="application/json" id="edgecem-payload">null</script></body></html>"""


@pytest.fixture
def client(tmp_path, monkeypatch):
    for module in (server, report):
        monkeypatch.setattr(module, "viewer", lambda: PAGE)
    app = create_app(tmp_path, TOKEN, PORT)
    with starlette.TestClient(app, base_url=f"http://127.0.0.1:{PORT}") as c:
        c.headers[TOKEN_HEADER] = TOKEN
        yield c


def wait(client, run_id, limit=120):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        status = client.get(f"/api/runs/{run_id}").json()
        if status["state"] != "running":
            return status
        time.sleep(0.2)
    raise AssertionError("the run did not end")


@pytest.mark.parametrize("host", ["evil.example", f"evil.example:{PORT}", "127.0.0.1:1", ""])
def test_another_host_name_is_refused(client, host):
    # a page elsewhere can make its own name resolve to 127.0.0.1; the Host header gives it away
    for path in ("/", "/api/start"):
        reply = client.get(path, headers={"Host": host})
        assert reply.status_code == 403
        assert "error" in reply.json()


@pytest.mark.parametrize("token", ["", "wrong", TOKEN + "x", TOKEN[:-1]])
def test_every_call_needs_the_token(client, token):
    calls = [r for r in client.app.routes if r.path.startswith("/api")]
    assert len(calls) == 10
    for route in calls:
        path = route.path.replace("{run_id}", "x")
        for method in route.methods - {"HEAD"}:
            reply = client.request(method, path, headers={TOKEN_HEADER: token})
            assert reply.status_code == 401, path


def test_the_page_does_not_contain_the_token_and_cannot_be_framed(client):
    del client.headers[TOKEN_HEADER]
    reply = client.get("/")
    assert reply.status_code == 200
    assert TOKEN not in reply.text
    assert reply.headers["X-Frame-Options"] == "DENY"
    assert "connect-src 'self'" in reply.text
    assert "access-control-allow-origin" not in reply.headers


def test_the_server_listens_on_this_computer_only(tmp_path):
    command = [sys.executable, "-m", "edgecem", "ui", "--no-browser", "--workspace", str(tmp_path)]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as p:
        try:
            line = p.stdout.readline()
            if not line:
                assert "has not been built" in p.stderr.read()  # a checkout without web/dist
                return
            url = json.loads(line)["url"]
            address, token = url.split("/#")
            assert address.startswith("http://127.0.0.1:")
            ask = urllib.request.Request(f"{address}/api/start", headers={TOKEN_HEADER: token})
            # the first try must do: the address is printed once somebody listens there
            with urllib.request.urlopen(ask, timeout=30) as reply:
                assert json.load(reply)["workspace"] == str(tmp_path.resolve())
        finally:
            p.terminate()


def test_a_plan_says_what_the_planner_says(client):
    for change in ({}, {"accuracy_db": 0.1}):
        problem = copy.deepcopy(EXAMPLE) | change
        reply = client.post("/api/plan", json={"problem": problem}).json()
        want = planner.plan(problem).to_dict()
        assert reply["plan"]["feasible"] == want["feasible"] == (not change)
        assert reply["plan"].get("chosen", {}).get("solvers") == want.get("chosen", {}).get(
            "solvers"
        )
        reasons = [a["why_not"] for a in reply["plan"]["alternatives"]]
        assert reasons == [a["why_not"] for a in want["alternatives"]]


def test_the_preview_is_the_mesh_that_would_be_solved(client):
    reply = client.post("/api/plan", json={"problem": EXAMPLE}).json()
    raw = gzip.decompress(base64.b64decode(reply["blob"]))
    geometry = planner.plan(EXAMPLE).geometry
    for name, mesh in (("array", geometry.array.mesh), ("radome", geometry.radome.mesh)):
        entry = reply["meshes"][name]["vertices"]
        n = int(np.prod(entry["shape"]))
        got = np.frombuffer(raw, "<f4", n, entry["offset"]).reshape(entry["shape"])
        assert np.allclose(got, mesh.vertices, atol=1e-7)
    assert len(reply["meshes"]["radome"]["layers"]) == 3


@pytest.mark.parametrize(
    ("problem", "why"),
    [
        ({}, "needs frequencies_hz"),
        (EXAMPLE | {"typo": 1}, "unknown keys"),
        (
            EXAMPLE | {"platform": {"shape": "file", "path": "../../etc/passwd"}},
            "outside the workspace",
        ),
        (EXAMPLE | {"platform": {"shape": "file", "path": "none.step"}}, "no file"),
        (
            {"frequencies_hz": [10e9], "near_field": {"path": "../dish.csv"}},
            "outside the workspace",
        ),
        ({"frequencies_hz": [10e9], "near_field": {"path": "none.csv"}}, "no file"),
    ],
)
def test_problems_that_cannot_be_planned_say_why(client, problem, why):
    for path in ("/api/plan", "/api/runs"):
        reply = client.post(path, json={"problem": problem, "run_id": "x"})
        assert reply.status_code == 400
        assert why in reply.json()["error"]


def test_bad_requests_are_refused(client):
    assert client.post("/api/plan", content=b"{").status_code == 400
    assert client.post("/api/plan", content=b"[1]").status_code == 400
    assert client.post("/api/plan", content=b" " * (MAX_BODY + 1)).status_code == 413
    for run_id in ("..", "a/b", "", "x" * 65, "a b"):
        reply = client.post("/api/runs", json={"problem": SMALL, "run_id": run_id})
        assert reply.status_code == 400
        assert "run_id" in reply.json()["error"]
    layer = [{"thickness_m": 0.003, "eps_r": 3}]
    for more in (
        {"tolerance": 3},
        {"tolerance": {"thickness_m": "x"}},
        {"tolerance": {"width": 1}},
        {"tolerance": {"thickness_m": 1.0}},
        {"tolerance": {"thickness_m": 1e-4}, "frequencies_hz": [1e10] * 100, "layers": layer * 3},
        {"frequencies_hz": ["x"]},
        {"frequencies_hz": [-1]},
        {"layers": [{"thickness_m": 0.003, "material": "../x.csv"}]},
        {"layers": [{"thickness_m": 0.003, "material": "ptfe"}], "frequencies_hz": [30e9]},
    ):
        reply = client.post("/api/wall", json={"layers": layer, "frequencies_hz": [1e10]} | more)
        assert reply.status_code == 400, more
    bad_layers = (
        [],
        [{"eps_r": 2}],
        [{"thickness_m": -1, "eps_r": 2}],
        [3],
        [{"thickness_m": None}],
        "x",
    )
    for layers in bad_layers:
        reply = client.post("/api/wall", json={"layers": layers, "frequencies_hz": [1e10]})
        assert reply.status_code == 400, layers


def test_a_run_from_start_to_report(client, tmp_path):
    ask = {"problem": SMALL, "run_id": "first", "fields": True}
    assert client.post("/api/runs", json=ask).json()["state"] == "running"
    assert client.get("/api/runs").json()["jobs"][0]["job"] == "first"
    early = client.get("/api/runs/first/view")
    if early.status_code != 200:  # it may already have ended
        assert "still running" in early.json()["error"]
    assert wait(client, "first")["state"] == "finished"
    (listed,) = client.get("/api/runs").json()["runs"]
    assert listed["run_id"] == "first"
    assert listed["status"] == "ok"
    assert listed["fields"]
    data = client.get("/api/runs/first/view").json()
    assert data["run"]["view"]["label"] == listed["label"]
    page = client.get("/api/runs/first/report")
    assert page.headers["content-type"].startswith("text/html")
    assert "connect-src" not in page.text  # the copy to give away calls nobody

    again = client.post("/api/runs", json=ask)
    assert again.status_code == 409  # never replaced without asking
    assert "already" in again.json()["error"]
    assert client.post("/api/runs", json=ask | {"replace": True}).status_code == 200
    client.post("/api/runs/first/cancel")
    state = wait(client, "first")["state"]
    if state == "cancelled":
        (listed,) = client.get("/api/runs").json()["runs"]
        assert listed["state"] == "cancelled"
        assert "earlier problem" in client.get("/api/runs/first/view").json()["error"]


def test_runs_made_elsewhere_are_listed_and_unlabelled_ones_are_not(client, tmp_path):
    planner.run(SMALL, out_dir=tmp_path / "by_agent")
    planner.run(SMALL, out_dir=tmp_path / "bare")
    view = json.loads((tmp_path / "bare" / "view.json").read_text())
    del view["label"]
    (tmp_path / "bare" / "view.json").write_text(json.dumps(view))
    (tmp_path / "notes").mkdir()
    assert [r["run_id"] for r in client.get("/api/start").json()["runs"]] == ["by_agent"]
    assert "label" in client.get("/api/runs/bare/view").json()["error"]


def test_a_copy_of_a_design_still_finds_its_cad_file(client, tmp_path):
    planner.run(SMALL, out_dir=tmp_path / "run")
    (tmp_path / "cad").mkdir()
    (tmp_path / "cad" / "plane.step").write_text("")
    source = tmp_path / "run" / "problem.json"
    problem = json.loads(source.read_text())
    for path, shown in (
        (tmp_path / "cad" / "plane.step", "cad/plane.step"),
        ("cad/plane.step", "cad/plane.step"),
        ("/elsewhere/secret/plane.step", "plane.step"),
        ("../plane.step", "plane.step"),
    ):
        source.write_text(json.dumps(problem | {"platform": {"shape": "file", "path": str(path)}}))
        run = client.get("/api/runs/run/view").json()["run"]
        assert run["problem"]["platform"]["path"] == shown
        page = client.get("/api/runs/run/report").text
        assert '"path":"plane.step"' in page  # a page to give away holds the name alone


def test_a_newer_design_of_the_same_page_replaces_the_ones_that_wait():
    turns, order = _Turns(), []
    started, go = threading.Event(), threading.Event()

    def plan(page, name, hold=False):
        try:
            with turns.take(page):
                order.append(name)
                if hold:
                    started.set()
                    assert go.wait(10)
        except ValueError:
            order.append(f"{name} replaced")

    threads = [threading.Thread(target=plan, args=("a", "first", True))]
    threads[0].start()
    assert started.wait(10)
    for page, name in (("a", "old"), ("b", "other page"), ("a", "new")):
        threads.append(threading.Thread(target=plan, args=(page, name)))
        threads[-1].start()
        time.sleep(0.05)
    threads[1].join(10)  # it leaves at once and does not hold a thread until the first one ends
    assert order == ["first", "old replaced"]
    go.set()
    for t in threads:
        t.join(10)
    assert sorted(order[2:]) == ["new", "other page"]


def test_other_files_called_view_json_do_not_stop_the_list(client, tmp_path):
    for i, text in enumerate(("[]", '"x"', "3", "{}", '{"kind": "edgecem-view"}', "{")):
        folder = tmp_path / f"other-{i}"
        folder.mkdir()
        (folder / "view.json").write_text(text)
    reply = client.get("/api/start")
    assert reply.status_code == 200
    assert not any(r["run_id"].startswith("other") for r in reply.json()["runs"])


def test_a_missing_extra_says_what_to_install(client, monkeypatch):
    def missing(*_):
        raise ImportError("reading CAD files needs gmsh: pip install 'edgecem[cad]'")

    monkeypatch.setattr(planner, "plan", missing)
    reply = client.post("/api/plan", json={"problem": SMALL})
    assert reply.status_code == 400
    assert "edgecem[cad]" in reply.json()["error"]


@pytest.mark.skipif(sys.platform == "win32", reason="files have no such rights there")
def test_on_linux_the_command_line_of_the_browser_does_not_hold_the_token(tmp_path, monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    with _doorway("http://127.0.0.1:1/#secret", tmp_path) as address:
        assert "secret" not in address
        (page,) = tmp_path.iterdir()
        assert address == page.resolve().as_uri()
        assert page.stat().st_mode & 0o077 == 0
        assert 'location.replace("http://127.0.0.1:1/#secret")' in page.read_text()
    assert not list(tmp_path.iterdir())


def test_plans_at_the_same_time_all_answer(client):
    replies = []

    def ask(n):
        problem = EXAMPLE | {"array": EXAMPLE["array"] | {"nx": n}}
        replies.append(
            client.post("/api/plan", json={"problem": problem}).json()["plan"]["feasible"]
        )

    threads = [threading.Thread(target=ask, args=(n,)) for n in (2, 3, 4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert replies == [True] * 3


def test_the_wall_is_the_one_the_library_computes(client):
    layers = [{"thickness_m": 0.0068, "material": "quartz_cyanate"}]
    ask = {"layers": layers, "frequencies_hz": [9e9, 10e9], "tolerance": {"thickness_m": 1e-4}}
    reply = client.post("/api/wall", json=ask).json()
    want = wall_response([LayerSpec(**x) for x in layers], [9e9, 10e9], [0, 60], Tolerance(1e-4))[
        "response"
    ]
    for n, i, row in ((0, 0, want[0]), (0, 60, want[1]), (1, 60, want[3])):
        got = reply["rows"][n]
        assert got["loss"]["te"][i] == pytest.approx(row["loss_te_db"], abs=1e-12)
        assert got["low"]["tm"][i] == pytest.approx(row["loss_tm_low_db"], abs=1e-12)
        assert got["high"]["te"][i] == pytest.approx(row["loss_te_high_db"], abs=1e-12)
    assert reply["rows"][1]["layers"][0]["loss_tangent"] == 0.004


def test_a_newer_wall_chart_ends_an_older_one_of_the_same_page(client, monkeypatch):
    started, newer = threading.Event(), threading.Event()
    real, asked = server.wall_spread, []

    def slow(stack, f, *rest):
        asked.append(f)
        if f == 9e9:
            started.set()
            assert newer.wait(10)
            time.sleep(0.2)  # until the newer request has said that it is there
        return real(stack, f, *rest)

    monkeypatch.setattr(server, "wall_spread", slow)
    ask = {"layers": [{"thickness_m": 0.003, "eps_r": 3}], "page": "one"}
    old = []
    thread = threading.Thread(
        target=lambda: old.append(
            client.post("/api/wall", json=ask | {"frequencies_hz": [9e9, 9.5e9]})
        )
    )
    thread.start()
    assert started.wait(10)
    newer.set()
    new = client.post("/api/wall", json=ask | {"frequencies_hz": [10e9]})
    thread.join()
    assert new.status_code == 200
    assert old[0].status_code == 400
    assert "newer design" in old[0].json()["error"]
    assert asked == [9e9, 10e9]  # the old one's second frequency was never computed


def test_a_run_shown_again_names_its_material_file(client, tmp_path):
    folder = tmp_path / "materials"
    folder.mkdir()
    (folder / "mine.csv").write_text(
        "frequency_hz,eps_r,loss_tangent\n8e9,3.3,0.004\n12e9,3.3,0.004\n"
    )
    radome = EXAMPLE["radome"] | {
        "layers": [{"thickness_m": 0.0009, "material": "materials/mine.csv"}]
    }
    problem = SMALL | {"radome": radome}
    client.post("/api/runs", json={"problem": problem, "run_id": "own"})
    assert wait(client, "own")["state"] == "finished"
    shown = client.get("/api/runs/own/view").json()["run"]["problem"]["radome"]["layers"][0]
    assert shown["material"] == "materials/mine.csv"
    assert str(tmp_path) not in client.get("/api/runs/own/report").text


def test_a_dish_is_previewed_at_each_position_of_its_gimbal(client):
    reply = client.post("/api/plan", json={"problem": EXAMPLE_APERTURE}).json()
    assert reply["plan"]["feasible"]
    regions = reply["meshes"]["array"]["regions"]
    assert len(regions) == 5  # straight ahead, and two angles in two planes
    assert all(r.startswith("beam ") for r in regions)


def test_a_near_field_from_plan_to_report(client, tmp_path):
    write_dish(tmp_path / "dish.csv")
    problem = {"frequencies_hz": [10e9], "near_field": {"path": "dish.csv"}}
    assert client.post("/api/plan", json={"problem": problem}).json()["plan"]["feasible"]
    client.post("/api/runs", json={"problem": problem, "run_id": "dish"})
    assert wait(client, "dish")["state"] == "finished"
    run = client.get("/api/runs/dish/view").json()["run"]
    assert run["problem"]["near_field"]["path"] == "dish.csv"
    assert str(tmp_path) not in client.get("/api/runs/dish/report").text
