"""The local app: who it answers, what it may touch, and that it says what the planner says."""

import base64
import copy
import gzip
import json
import subprocess
import sys
import threading
import time
import urllib.request

import numpy as np
import pytest

from edgecem import planner, report
from edgecem.tools import EXAMPLE

starlette = pytest.importorskip("starlette.testclient")
from edgecem.ui import server
from edgecem.ui.server import MAX_BODY, TOKEN_HEADER, create_app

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
            for _ in range(50):
                try:
                    with urllib.request.urlopen(ask, timeout=5) as reply:
                        assert json.load(reply)["workspace"] == str(tmp_path.resolve())
                    break
                except ConnectionError:
                    time.sleep(0.1)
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
