"""MCP server that lets an agent plan and run installed-array simulations.

Start it with ``edgecem-mcp --workspace DIR``. The agent describes the problem; the planner
decides how to split it and which solver each part gets. Files are read and written only
inside the workspace.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import numpy as np

from edgecem import planner
from edgecem.layers import Layer, LayerStack
from edgecem.problem import LayerSpec, Problem

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP

try:
    from pydantic import Field
except ImportError:
    Field = None  # type: ignore[assignment]

_MAX_WALL_LAYERS = 100
_MAX_WALL_POINTS = 1000
_WALL_LOSS_FLOOR = 1e-15  # 300 dB cap so opaque walls stay finite in JSON


def _mcp_deps() -> tuple[Any, Any]:
    try:
        import anyio
        from mcp.server.fastmcp import FastMCP
    except ImportError as error:
        raise ImportError("the agent server needs: pip install 'edgecem[mcp]'") from error
    if Field is None:
        raise ImportError("the agent server needs: pip install 'edgecem[mcp]'")
    return anyio, FastMCP


EXAMPLE: dict[str, Any] = {
    "frequencies_hz": [10e9],
    "array": {
        "element": {"type": "dipole"},
        "nx": 4,
        "ny": 4,
        "dx_m": 0.015,
        "dy_m": 0.015,
        "z0_ohm": 70.0,
        "ground_spacing_m": 0.0075,
    },
    "radome": {
        "shape": "dome",
        "radius_m": 0.075,
        "layers": [
            {"thickness_m": 0.0009, "eps_r": 4.0, "loss_tangent": 0.01},
            {"thickness_m": 0.0054, "eps_r": 1.1, "loss_tangent": 0.002},
            {"thickness_m": 0.0009, "eps_r": 4.0, "loss_tangent": 0.01},
        ],
    },
    "platform": {
        "shape": "cylinder",
        "radius_m": 0.045,
        "length_m": 0.24,
        "axis": "x",
        "center_m": [0.0, 0.0, -0.075],
    },
    "scan": {"theta_deg": [0, 20, 40], "phi_deg": [0, 90]},
    "accuracy_db": 1.5,
}

_solver = threading.Lock()  # one solve at a time: each may use half the machine's memory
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
            "on them."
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

    def localize(problem: Problem) -> Problem:
        data = problem.to_dict()
        platform = data.get("platform") or {}
        if platform.get("path"):
            platform["path"] = str(read_path(platform["path"]))
        return Problem.from_dict(data)

    @server.tool()
    async def edgecem_capabilities() -> dict[str, Any]:
        """List solvers with their measured errors, supported shapes, limits and an example."""
        methods = (
            planner.MOM,
            planner.LOCAL_WALL,
            planner.LOCAL_WALL_SMALL,
            planner.LOCAL_WALL_OGIVE,
            planner.SHEET,
            planner.PO,
            planner.PO_OPEN,
        )
        return {
            "methods": [
                {
                    "name": m.name,
                    "main_beam_error_db": m.error_db,
                    "evidence": m.evidence,
                    "approximations": list(m.approximations),
                    "pointing": m.pointing,
                }
                for m in methods
            ],
            "elements": ["dipole", "vivaldi"],
            "radomes": ["flat", "dome", "ogive"],
            "platforms": ["plate", "box", "cylinder", "sphere", "file"],
            "not_supported": [
                "antennas printed on dielectric substrates",
                "frequency-selective radomes",
                "radome walls that reflect strongly, unless they suit the thin-sheet model",
                "edge diffraction and creeping waves in physical optics",
                "a platform reflecting back into the array, unless it is solved in full",
            ],
            "example_problem": EXAMPLE,
        }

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
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", run_id):
                raise ValueError("run_id may hold only letters, digits, - and _, up to 64")
            with _solver:
                return planner.run(localize(problem), write_path(run_id)).summary

        return await _guard(work)

    @server.tool()
    async def edgecem_wall_response(
        layers: list[LayerSpec],
        frequencies_hz: list[float],
        incidence_deg: Annotated[
            list[float], Field(description="Angles from the wall normal, 0 to 89")
        ],
    ) -> dict[str, Any]:
        """Exact transmission loss and phase of a flat layered wall, to size a radome quickly."""

        def work() -> dict[str, Any]:
            if not layers or len(layers) > _MAX_WALL_LAYERS:
                raise ValueError(f"layers must hold 1 to {_MAX_WALL_LAYERS} entries")
            if not frequencies_hz or len(frequencies_hz) > _MAX_WALL_POINTS:
                raise ValueError(f"frequencies_hz must hold 1 to {_MAX_WALL_POINTS} entries")
            if not all(math.isfinite(f) and f > 0 for f in frequencies_hz):
                raise ValueError("frequencies_hz must be positive and finite")
            if not incidence_deg or len(incidence_deg) > _MAX_WALL_POINTS:
                raise ValueError(f"incidence_deg must hold 1 to {_MAX_WALL_POINTS} entries")
            if not all(math.isfinite(a) and 0 <= a <= 89 for a in incidence_deg):
                raise ValueError("incidence_deg must lie between 0 and 89")
            stack = LayerStack([Layer(x.thickness_m, x.eps_r, x.loss_tangent) for x in layers])
            cosines = np.cos(np.radians(incidence_deg))
            rows = []
            for f in frequencies_hz:
                w = stack.response(f, cosines)
                rows += [
                    {
                        "frequency_hz": f,
                        "incidence_deg": float(a),
                        "loss_te_db": float(
                            -20 * np.log10(max(float(abs(w.t_te[i])), _WALL_LOSS_FLOOR))
                        ),
                        "loss_tm_db": float(
                            -20 * np.log10(max(float(abs(w.t_tm[i])), _WALL_LOSS_FLOOR))
                        ),
                        "reflection_te": float(abs(w.r_te[i])),
                        "reflection_tm": float(abs(w.r_tm[i])),
                        "insertion_phase_te_deg": float(np.degrees(np.angle(w.t_te[i]))),
                        "insertion_phase_tm_deg": float(np.degrees(np.angle(w.t_tm[i]))),
                    }
                    for i, a in enumerate(incidence_deg)
                ]
            return {"thickness_m": stack.thickness, "response": rows}

        return await _guard(work)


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


def main() -> None:
    """Serve over standard input and output."""
    parser = argparse.ArgumentParser(prog="edgecem-mcp", description=__doc__)
    parser.add_argument(
        "--workspace",
        default=os.environ.get("EDGECEM_WORKSPACE", "edgecem_workspace"),
        help="folder for input and result files (default: $EDGECEM_WORKSPACE, "
        "else ./edgecem_workspace)",
    )
    folder = Path(parser.parse_args().workspace)
    try:
        server = create_server(folder)
    except ImportError as error:
        raise SystemExit(str(error)) from error
    folder.mkdir(parents=True, exist_ok=True)
    server.run()


if __name__ == "__main__":
    main()
