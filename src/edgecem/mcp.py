"""MCP server that lets an agent plan and run installed-array simulations.

Start it with ``edgecem-mcp --workspace DIR``. The agent describes the problem; the planner
decides how to split it and which solver each part gets. Files are read and written only
inside the workspace.
"""

from __future__ import annotations

import argparse
import atexit
import os
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from edgecem import planner
from edgecem.bundle import check_fields
from edgecem.jobs import JobManager, solver_slot
from edgecem.problem import LayerSpec, Problem
from edgecem.render import render
from edgecem.report import write_report
from edgecem.tools import EXAMPLE, capabilities, wall_response  # noqa: F401 - as in 0.1

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

try:
    from pydantic import Field
except ImportError:
    Field = None  # type: ignore[assignment]


def _mcp_deps() -> tuple[Any, Any]:
    try:
        import anyio
        from mcp.server.fastmcp import FastMCP
    except ImportError as error:
        raise ImportError("the agent server needs: pip install 'edgecem[mcp]'") from error
    if Field is None:
        raise ImportError("the agent server needs: pip install 'edgecem[mcp]'")
    return anyio, FastMCP


_planner_lock = threading.Lock()  # serialize meshing / CAD imports in edgecem_plan


def create_server(workspace: str | Path) -> FastMCP:
    """Build the server; every file path is resolved inside ``workspace``."""
    _, fast_mcp = _mcp_deps()
    root = Path(workspace).expanduser().resolve()
    server: FastMCP = fast_mcp(
        "edgecem",
        instructions=(
            "Finite and installed phased arrays by method of moments, physical optics and a "
            "coupled radome model. Call edgecem_capabilities first, then edgecem_plan to see "
            "how a problem would be split and what it costs, then edgecem_run. The planner "
            "refuses problems it cannot solve to the stated accuracy_db. Report expected_error_db "
            "and any failed_checks with the numbers; a status of 'suspect' means do not rely "
            "on them. For runs of more than a minute use edgecem_start_run and then "
            "edgecem_run_status. edgecem_render draws a finished run; "
            "edgecem_report writes a page that a person can explore."
        ),
    )

    def inside(name: str) -> Path:
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"{name!r} is outside the workspace {root}")
        return path

    def existing(name: str) -> Path:
        path = inside(name)
        if not path.is_file():
            raise ValueError(f"no file {name!r} in the workspace")
        return path

    register_tools(server, existing, inside)
    return server


def register_tools(
    server: FastMCP, read_path: Callable[[str], Path], write_path: Callable[[str], Path]
) -> None:
    """Add the EdgeCEM tools to any FastMCP server.

    ``read_path`` and ``write_path`` turn a name given by the agent into a path and must raise
    ``ValueError`` for anything outside the folder the agent may use.
    """
    _mcp_deps()
    jobs = JobManager()
    atexit.register(jobs.close)

    def run_folder(run_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", run_id):
            raise ValueError("run_id may hold only letters, digits, - and _, up to 64")
        return write_path(run_id)

    def finished(run_id: str) -> Path:
        """Folder of a run whose results belong to its latest problem."""
        folder = run_folder(run_id)
        if jobs.busy(folder):
            raise ValueError(f"run {run_id!r} is still running")
        if (state := jobs.unfinished(folder)) is not None:
            raise ValueError(
                f"the latest run {run_id!r} was {state}, so any results in its folder belong "
                "to an earlier problem and are not drawn; run it again, or draw another run_id"
            )
        return folder

    def localize(problem: Problem) -> Problem:
        data = problem.to_dict()
        platform = data.get("platform") or {}
        if platform.get("path"):
            platform["path"] = str(read_path(platform["path"]))
        return Problem.from_dict(data)

    @server.tool()
    async def edgecem_capabilities() -> dict[str, Any]:
        """List solvers with their measured errors, supported shapes, limits and an example."""
        return capabilities()

    @server.tool()
    async def edgecem_plan(problem: Problem) -> dict[str, Any]:
        """Split an array, radome and platform problem into domains and choose solvers.

        Nothing is solved. edgecem_capabilities has a complete example of ``problem``.
        Returns the chosen split with expected error, unknowns, memory and time, and every
        alternative with the reason it was not chosen. ``feasible`` is false when no supported
        split meets accuracy_db within the limits.
        """

        def work() -> dict[str, Any]:
            with _planner_lock:
                return planner.plan(localize(problem)).to_dict()

        return await _guard(work)

    @server.tool()
    async def edgecem_run(
        problem: Problem,
        run_id: Annotated[
            str, Field(description="Folder name for the result files; letters, digits, - and _")
        ] = "run",
    ) -> dict[str, Any]:
        """Plan and solve a problem, check the result, and write its files.

        Returns scan results per frequency and plane, the radome's effect if there is one, and
        ``status``: "ok", or "suspect" with ``failed_checks``, in which case do not rely on the
        numbers. Quote expected_error_db with any result. Files: summary.json,
        problem.json, Touchstone S-parameters and a far-field table per frequency. Runs take
        seconds to minutes; edgecem_plan gives an estimate.
        """

        def work() -> dict[str, Any]:
            folder = run_folder(run_id)
            # one solve at a time: each may use half the machine's memory
            with jobs.hold(run_id, folder), solver_slot():
                return planner.run(localize(problem), folder).summary

        return await _guard(work)

    @server.tool()
    async def edgecem_start_run(
        problem: Problem,
        run_id: Annotated[
            str, Field(description="Folder name for the result files; letters, digits, - and _")
        ] = "run",
        fields: Annotated[
            bool,
            Field(
                description="Also save near fields in every scan plane, which the wave and "
                "magnitude pictures need. It can take longer than the solution itself."
            ),
        ] = False,
    ) -> dict[str, Any]:
        """Start edgecem_run in the background and return at once.

        Refuses at once, with the plan, when no supported split fits. Otherwise returns
        ``state`` "running" with the expected error and the estimated minutes; follow it with
        edgecem_run_status. One solution runs at a time, and others wait their turn. Runs stop
        when this server stops.
        """

        def work() -> dict[str, Any]:
            folder = run_folder(run_id)
            local = localize(problem)
            with _planner_lock:
                plan = planner.plan(local)
            if plan.choice is None:
                if not jobs.busy(folder):
                    jobs.mark(folder, "refused")
                return {"job": run_id, "state": "refused", "plan": plan.to_dict()}
            if fields:
                check_fields(plan)
            return {**jobs.start(run_id, local, folder, fields), **plan.choice.to_dict()}

        return await _guard(work)

    @server.tool()
    async def edgecem_run_status(run_id: str) -> dict[str, Any]:
        """Report a run started with edgecem_start_run.

        ``state`` is running, finished, refused, failed or cancelled. A finished run has the
        same content as edgecem_run under ``result``: read its ``status`` before using any
        number, since "suspect" means do not rely on them.
        """
        return await _guard(lambda: jobs.status(run_id))

    @server.tool()
    async def edgecem_cancel_run(run_id: str) -> dict[str, Any]:
        """Stop a run started with edgecem_start_run. One that has ended keeps its result."""
        return await _guard(lambda: jobs.cancel(run_id))

    @server.tool()
    async def edgecem_render(
        run_id: str,
        view: Annotated[
            Literal["pattern", "wall", "wave", "magnitude"],
            Field(
                description="pattern: cut of the realized gain. wall: the radome coloured by "
                "quantity. wave and magnitude: near field with and without the radome, for runs "
                "started with fields=true."
            ),
        ] = "pattern",
        theta_deg: Annotated[
            float | None, Field(description="Beam; default the first one scanned")
        ] = None,
        phi_deg: float | None = None,
        frequency_hz: float | None = None,
        quantity: Annotated[
            Literal["incidence", "loss", "phase"], Field(description="wall only")
        ] = "incidence",
    ) -> dict[str, Any]:
        """Draw a finished run as a PNG in its folder and return the path.

        The picture carries the run's ``label``: whether its checks passed, the expected error
        and which parts are approximate. Repeat the label when you describe the picture.
        """

        def work() -> dict[str, Any]:
            return render(
                finished(run_id),
                view,
                theta_deg=theta_deg,
                phi_deg=phi_deg,
                frequency_hz=frequency_hz,
                quantity=quantity,
            )

        return await _guard(work)

    @server.tool()
    async def edgecem_report(run_id: str) -> dict[str, Any]:
        """Write ``report.html`` in a finished run's folder and return the path.

        The page is for people: it opens from disk, needs no network, and shows the wave, the
        pattern, the wall, the scan and the evidence. Give the path together with the ``label``.
        """
        return await _guard(lambda: write_report(finished(run_id)))

    @server.tool()
    async def edgecem_wall_response(
        layers: list[LayerSpec],
        frequencies_hz: list[float],
        incidence_deg: Annotated[
            list[float], Field(description="Angles from the wall normal, 0 to 89")
        ],
    ) -> dict[str, Any]:
        """Exact transmission loss and phase of a flat layered wall, to size a radome quickly."""
        return await _guard(lambda: wall_response(layers, frequencies_hz, incidence_deg))


async def _guard(work: Any) -> dict[str, Any]:
    """Run in a worker thread and turn errors into a message the agent can act on."""
    anyio, _ = _mcp_deps()
    try:
        result: dict[str, Any] = await anyio.to_thread.run_sync(work)
    except FileNotFoundError as error:
        return {"status": "failed", "error": f"file not found: {error}"}
    except (
        ValueError,
        TypeError,
        MemoryError,
        RuntimeError,
        OSError,
        ImportError,
        ZeroDivisionError,
    ) as error:
        return {"status": "failed", "error": str(error)}
    return result


def serve(workspace: str | None = None) -> None:
    """Serve over standard input and output, with files in ``workspace``.

    Without a name it is ``$EDGECEM_WORKSPACE``, or else ``./edgecem_workspace``.
    """
    folder = Path(workspace or os.environ.get("EDGECEM_WORKSPACE", "edgecem_workspace"))
    try:
        server = create_server(folder)
    except ImportError as error:
        raise SystemExit(str(error)) from error
    folder.mkdir(parents=True, exist_ok=True)
    server.run()


def main() -> None:
    """Run the server as its own command."""
    parser = argparse.ArgumentParser(prog="edgecem-mcp", description=__doc__)
    parser.add_argument(
        "--workspace",
        help="folder for input and result files (default: $EDGECEM_WORKSPACE, "
        "else ./edgecem_workspace)",
    )
    serve(parser.parse_args().workspace)


if __name__ == "__main__":
    main()
