"""EdgeCEM for the Agentic Phased Array Builder (``apab``).

Two routes. ``edgecem-apab`` is the ``apab`` command with EdgeCEM's tools added, so its agent
can plan and run installed-array simulations: ``edgecem-apab design "..."``. Separately,
installing EdgeCEM registers :class:`EdgeCEMAdapter` under the ``apab.em_adapters`` entry
point, where ``apab`` lists external tools. Either way the Touchstone and far-field files a run
writes are in the formats ``apab`` imports.
"""

from __future__ import annotations

import json
import uuid
import weakref
from pathlib import Path
from typing import Any

from edgecem import planner
from edgecem.problem import Problem


class EdgeCEMAdapter:
    """Implements ``apab.emtool.base.ExternalEMToolAdapter``."""

    name = "edgecem"

    def __init__(self) -> None:
        """Start with no project open."""
        self._problem: dict[str, Any] | None = None
        self._runs: dict[str, planner.Outcome] = {}

    def capabilities(self) -> dict[str, Any]:
        """What the tool solves and which files it exports."""
        return {
            "solver": "method of moments, physical optics and coupled radome",
            "supported_formats": ["touchstone", "farfield_csv"],
            "supports_remote": False,
            "domains": ["finite array", "radome", "platform"],
            "elements": ["dipole", "vivaldi"],
        }

    def open_project(self, project_ref: str) -> None:
        """Load a problem from a JSON file (see ``edgecem.problem.Problem``)."""
        data = json.loads(Path(project_ref).read_text())
        Problem.from_dict(data)
        self._problem = data

    def run_sweep(self, request: Any = None) -> str:
        """Plan and solve, and return a handle for :meth:`export_results`.

        ``request`` is a mapping of top-level problem keys, such as ``frequencies_hz`` or
        ``scan``, that replace those of the open project. With no project open it must be a
        complete problem.
        """
        data = {**(self._problem or {}), **dict(request or {})}
        outcome = planner.run(Problem.from_dict(data))
        handle = uuid.uuid4().hex[:12]
        self._runs[handle] = outcome
        return handle

    def export_results(self, run_handle: str, out_dir: str) -> dict[str, Any]:
        """Write the files of a finished run and list them."""
        if run_handle not in self._runs:
            raise KeyError(f"no run {run_handle!r} in this session")
        outcome = self._runs[run_handle]
        files = planner.write_results(Path(out_dir), outcome)
        return {
            "files": files,
            "format": "touchstone, farfield_csv and json",
            "status": outcome.status,
            "failed_checks": outcome.summary["failed_checks"],
        }

    def close(self) -> None:
        """Drop stored run results and project state."""
        self._runs.clear()
        self._problem = None


_registered: weakref.WeakSet[Any] = weakref.WeakSet()


def add_tools() -> None:
    """Add EdgeCEM's tools to ``apab``'s server, under ``apab``'s own file rules.

    Every agent and server started later in this process offers them. Calling it again on the
    same server changes nothing.
    """
    from apab.core.workspace import resolve_input_path, resolve_output_path
    from apab.mcp.server import get_mcp

    from edgecem.mcp import register_tools

    server = get_mcp()
    if server not in _registered:
        register_tools(server, resolve_input_path, resolve_output_path)
        _registered.add(server)


def main() -> None:
    """Run the ``apab`` command line with EdgeCEM's tools available to its agent."""
    try:
        from apab.cli import main as apab_main

        add_tools()
    except ImportError as error:
        raise SystemExit("edgecem-apab needs: pip install apab 'edgecem[mcp]'") from error
    apab_main()
