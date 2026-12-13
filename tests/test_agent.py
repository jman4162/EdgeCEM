"""The interfaces agents use: the MCP server and the APAB adapter."""

import asyncio
import copy
import importlib.metadata
import json
import sys

import pytest

pytest.importorskip("mcp")

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from edgecem.mcp import EXAMPLE, create_server

SMALL = {
    "frequencies_hz": [10e9],
    "array": EXAMPLE["array"] | {"nx": 2, "ny": 2},
    "scan": {"theta_deg": [0, 30], "phi_deg": [90]},
}


def call(server, tool, **arguments):
    content = asyncio.run(server.call_tool(tool, arguments))
    if isinstance(content, tuple):
        return content[1]
    return json.loads(content[0].text)


@pytest.fixture
def server(tmp_path):
    return create_server(tmp_path)


def test_a_client_plans_and_runs_over_stdio(tmp_path):
    """What an agent does: list tools, read the example, plan it, run a small case."""

    async def session():
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "edgecem.mcp", "--workspace", str(tmp_path)]
        )
        async with stdio_client(params) as (read, write), ClientSession(read, write) as client:
            await client.initialize()
            tools = {t.name: t for t in (await client.list_tools()).tools}
            facts = json.loads((await client.call_tool("edgecem_capabilities", {})).content[0].text)
            ask = {"problem": facts["example_problem"]}
            planned = json.loads((await client.call_tool("edgecem_plan", ask)).content[0].text)
            reply = await client.call_tool("edgecem_run", {"problem": SMALL, "run_id": "demo"})
            return tools, planned, json.loads(reply.content[0].text)

    tools, planned, result = asyncio.run(asyncio.wait_for(session(), 120))
    assert set(tools) == {
        "edgecem_capabilities",
        "edgecem_plan",
        "edgecem_run",
        "edgecem_wall_response",
    }
    assert planned["feasible"]
    assert set(planned["chosen"]["solvers"]) == {"array", "radome", "platform"}
    assert result["status"] == "ok"
    assert (tmp_path / "demo" / "array.s4p").is_file()


def test_schema_explains_itself(server):
    tools = {t.name: t for t in asyncio.run(server.list_tools())}
    defs = tools["edgecem_plan"].inputSchema["$defs"]
    assert defs["Problem"]["additionalProperties"] is False
    assert "full-wave" in defs["Problem"]["properties"]["accuracy_db"]["description"]


def test_refusal_reaches_the_agent_with_reasons(server):
    ask = copy.deepcopy(EXAMPLE) | {"accuracy_db": 0.1}
    reply = call(server, "edgecem_plan", problem=ask)
    assert reply["feasible"] is False
    assert all(a["why_not"] for a in reply["alternatives"])
    ran = call(server, "edgecem_run", problem=ask)
    assert ran["status"] == "failed"
    assert "above the goal" in ran["error"]


def test_files_stay_inside_the_workspace(server, tmp_path):
    for bad in ("../escape", "a/b", "/tmp/x", ""):
        reply = call(server, "edgecem_run", problem=SMALL, run_id=bad)
        assert reply["status"] == "failed"
        assert "run_id" in reply["error"]
    for path in ("../../etc/hosts", "/etc/hosts"):
        ask = SMALL | {"platform": {"shape": "file", "path": path}}
        assert "outside the workspace" in call(server, "edgecem_plan", problem=ask)["error"]
    ask = SMALL | {"platform": {"shape": "file", "path": "missing.step"}}
    assert "no file" in call(server, "edgecem_plan", problem=ask)["error"]
    assert list(tmp_path.iterdir()) == []


def test_wall_response(server):
    half_wave = [{"thickness_m": 0.0299792458 / 4, "eps_r": 4.0}]
    reply = call(
        server,
        "edgecem_wall_response",
        layers=half_wave,
        frequencies_hz=[10e9],
        incidence_deg=[0, 45],
    )
    assert reply["response"][0]["loss_te_db"] == pytest.approx(0, abs=1e-9)
    assert reply["response"][1]["loss_te_db"] > 0.1
    bad = call(
        server,
        "edgecem_wall_response",
        layers=half_wave,
        frequencies_hz=[10e9],
        incidence_deg=[90],
    )
    assert bad["status"] == "failed"
    neg_f = call(
        server,
        "edgecem_wall_response",
        layers=half_wave,
        frequencies_hz=[-10e9],
        incidence_deg=[0],
    )
    assert neg_f["status"] == "failed"
    opaque = call(
        server,
        "edgecem_wall_response",
        layers=[{"thickness_m": 5.0, "eps_r": 10.0, "loss_tangent": 1.0}],
        frequencies_hz=[10e9],
        incidence_deg=[0],
    )
    assert opaque["response"][0]["loss_te_db"] == pytest.approx(300.0)
    json.dumps(opaque, allow_nan=False)


def test_zero_radius_returns_clean_error_not_assertion_error(server):
    bad = SMALL | {
        "radome": {
            "shape": "dome",
            "radius_m": 0.0,
            "layers": [{"thickness_m": 0.001, "eps_r": 2.0}],
        }
    }
    with pytest.raises(Exception, match="radius_m"):
        call(server, "edgecem_plan", problem=bad)


def test_apab_entry_point_resolves_and_exports(tmp_path):
    (entry,) = importlib.metadata.entry_points(group="apab.em_adapters", name="edgecem")
    adapter = entry.load()()
    assert adapter.name == "edgecem"
    project = tmp_path / "problem.json"
    project.write_text(json.dumps(SMALL))
    adapter.open_project(str(project))
    handle = adapter.run_sweep({"scan": {"theta_deg": [0], "phi_deg": [0]}})
    out = adapter.export_results(handle, str(tmp_path / "out"))
    assert out["status"] == "ok"
    assert any(f.endswith(".s4p") for f in out["files"])
    with pytest.raises(KeyError, match="no run"):
        adapter.export_results("nope", str(tmp_path))


def test_coarse_cad_platforms_are_remeshed(tmp_path):
    """gmsh overshoots its target; the planner refines until the mesh suits the solver."""
    gmsh = pytest.importorskip("gmsh")
    gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.occ.addCylinder(-60, 0, 0, 120, 0, 0, 22)
    gmsh.model.occ.synchronize()
    gmsh.write(str(tmp_path / "body.step"))
    gmsh.finalize()
    ask = SMALL | {
        "platform": {"shape": "file", "path": "body.step", "center_m": [0, 0, -0.045]},
        "accuracy_db": 0.5,
    }
    reply = call(create_server(tmp_path), "edgecem_run", problem=ask)
    assert reply["status"] == "ok"
    assert not any("coarse" in w for w in reply["results"][0]["warnings"])
    low, high = reply["plan"]["geometry"]["platform_bounds_m"]
    assert (low[0], high[0]) == (-0.06, 0.06)
