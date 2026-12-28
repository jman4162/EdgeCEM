"""APAB's own agent loop using EdgeCEM, with a scripted model in place of a language model."""

import asyncio
import json

import pytest

pytest.importorskip("apab")

from apab.agent.orchestrator import AgentOrchestrator
from apab.core.schemas import ProjectConfig
from apab.emtool.base import ExternalEMToolAdapter
from apab.emtool.registry import discover_em_adapters
from apab.mcp.server import get_mcp

from edgecem.interop.apab import add_tools
from edgecem.mcp import EXAMPLE


class ScriptedModel:
    """Stands in for a language model: asks for fixed tool calls and records what it saw."""

    name = "scripted"

    def __init__(self, calls):
        self.calls = list(calls)
        self.offered = set()
        self.results = []

    def supports_tool_calling(self):
        return True

    def supports_streaming(self):
        return False

    def chat(self, messages, tools=None, **kwargs):
        self.offered = {t["name"] for t in tools}
        if messages[-1]["role"] == "tool":
            self.results.append(json.loads(messages[-1]["content"]))
        if not self.calls:
            return {"role": "assistant", "content": "done", "tool_calls": None}
        call = self.calls.pop(0)
        name, arguments = call(self.results) if callable(call) else call
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"name": name, "arguments": arguments}],
        }


def drive(tmp_path, *calls):
    add_tools()
    config = ProjectConfig.model_validate(
        {
            "project": {"name": "t", "workspace": str(tmp_path / "ws")},
            "llm": {"provider": "ollama", "model": "none"},
        }
    )
    model = ScriptedModel(calls)
    agent = AgentOrchestrator(config, provider=model)
    agent.run_to_completion("Mount this array on the aircraft.")
    return model


def test_apab_agent_plans_runs_and_reads_the_result_back(tmp_path):
    small = EXAMPLE | {"array": EXAMPLE["array"] | {"nx": 2, "ny": 2}}

    def import_network(results):
        (path,) = [f for f in results[1]["files"] if f.endswith(".s4p")]
        return "emtool_import_results", {"filepath": path, "file_type": "touchstone"}

    model = drive(
        tmp_path,
        ("edgecem_plan", {"problem": small}),
        ("edgecem_run", {"problem": small, "run_id": "installed"}),
        import_network,
    )
    assert {"edgecem_plan", "edgecem_run", "emtool_import_results"} <= model.offered
    planned, ran, imported = model.results
    assert set(planned["chosen"]["solvers"]) == {"array", "radome", "platform"}
    assert ran["status"] == "ok"
    assert "error" not in imported
    assert all(str(tmp_path / "ws") in f for f in ran["files"])


def test_apab_file_rules_apply(tmp_path):
    outside = EXAMPLE | {"platform": {"shape": "file", "path": "../../etc/hosts"}}
    model = drive(
        tmp_path,
        ("edgecem_plan", {"problem": outside}),
        ("edgecem_run", {"problem": EXAMPLE, "run_id": "../../x"}),
    )
    assert all(r["status"] == "failed" for r in model.results)


def test_adding_twice_is_harmless_and_the_adapter_is_listed():
    add_tools()
    add_tools()
    names = [t.name for t in asyncio.run(get_mcp().list_tools())]
    ours = [n for n in names if n.startswith("edgecem_")]
    assert len(ours) == len(set(ours))
    assert {"edgecem_plan", "edgecem_run", "edgecem_report"} <= set(ours)
    assert isinstance(discover_em_adapters()["edgecem"](), ExternalEMToolAdapter)
