"""The server behind ``edgecem ui``. It answers this computer only.

Three things keep other people and other web pages out. The socket listens on 127.0.0.1. Requests
whose Host header names anything else are refused, so a page elsewhere cannot point its own name
at this address. Every call under ``/api`` needs the token of the session, which the browser gets
in the part of the address after ``#`` that is never sent over a connection.
"""

from __future__ import annotations

import contextlib
import json
import secrets
import socket
import sys
import threading
import webbrowser
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from edgecem import planner
from edgecem.bundle import check_fields, geometry_meshes, wall_loss
from edgecem.layers import Layer, LayerStack
from edgecem.problem import Problem
from edgecem.report import Pack, embed, explore_payload, payload, viewer
from edgecem.results import plain
from edgecem.tools import capabilities
from edgecem.workspace import Runs, Workspace

if TYPE_CHECKING:
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import Response

TOKEN_HEADER = "X-EdgeCEM-Token"
MAX_BODY = 1_000_000  # bytes; a problem file is a few thousand
_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
}


class _Exists(ValueError):
    """The name of a new run belongs to one that is already there."""


def create_app(workspace: str | Path, token: str, port: int) -> Starlette:
    """Build the app for one session. ``port`` is the one that browsers will name."""
    try:
        from starlette.applications import Starlette
        from starlette.concurrency import run_in_threadpool
        from starlette.responses import HTMLResponse, JSONResponse
        from starlette.routing import Route
    except ImportError as error:
        raise ImportError("the local app needs: pip install 'edgecem[ui]'") from error

    space = Workspace(workspace)
    runs = Runs(space.existing, space.inside)
    planning = threading.Lock()  # meshing and CAD import, one at a time
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    def allowed(request: Request) -> bool:
        return request.headers.get("host", "") in hosts

    async def page(request: Request) -> Response:
        if not allowed(request):
            return _refuse(403, "this address is not the one EdgeCEM was started for")
        html = embed(viewer(), {"kind": "edgecem-app", "version": 1}, connect=True)
        return HTMLResponse(html, headers=_HEADERS)

    def _refuse(code: int, why: str) -> Response:
        return JSONResponse({"error": why}, status_code=code, headers=_HEADERS)

    def api(work: Callable[..., Any]) -> Callable[[Request], Awaitable[Response]]:
        """Check who asks, run ``work`` off the event loop, and turn errors into JSON."""

        async def answer(request: Request) -> Response:
            if not allowed(request):
                return _refuse(403, "this address is not the one EdgeCEM was started for")
            given = request.headers.get(TOKEN_HEADER, "")
            if not secrets.compare_digest(given.encode(), token.encode()):
                return _refuse(401, "open the address that 'edgecem ui' printed when it started")
            arguments: dict[str, Any] = dict(request.path_params)
            if request.method == "POST":
                body = b""
                async for part in request.stream():
                    body += part
                    if len(body) > MAX_BODY:
                        return _refuse(413, "the request is too large")
                try:
                    data = json.loads(body or b"{}")
                except ValueError:
                    return _refuse(400, "the request is not JSON")
                if not isinstance(data, dict):
                    return _refuse(400, "the request must be a JSON object")
                arguments["data"] = data
            try:
                reply = await run_in_threadpool(work, **arguments)
            except _Exists as error:
                return _refuse(409, str(error))
            except (ValueError, OSError) as error:
                return _refuse(400, str(error))
            if isinstance(reply, str):
                return HTMLResponse(reply, headers=_HEADERS)
            return JSONResponse(plain(reply), headers=_HEADERS)

        return answer

    def start() -> dict[str, Any]:
        return {
            "workspace": str(space.root),
            "capabilities": capabilities(),
            "runs": runs.listing(space.root),
        }

    def make_plan(data: dict[str, Any]) -> dict[str, Any]:
        problem = runs.localize(Problem.from_dict(data.get("problem", {})))
        with planning:
            work = planner.plan(problem)
        reply: dict[str, Any] = {"plan": work.to_dict(), "fields_refused": None}
        if work.feasible:
            try:
                check_fields(work)
            except ValueError as error:
                reply["fields_refused"] = str(error)
        pack = Pack()
        reply["meshes"] = pack.walk(geometry_meshes(work.geometry), {})
        reply["blob"] = pack.text()
        return reply

    def wall(data: dict[str, Any]) -> dict[str, Any]:
        try:
            layers = [
                Layer(float(x["thickness_m"]), float(x["eps_r"]), float(x.get("loss_tangent", 0)))
                for x in _list(data, "layers")
            ]
            frequencies = [float(f) for f in _list(data, "frequencies_hz")]
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError(
                "each layer needs numbers for thickness_m and eps_r, and frequencies_hz must be numbers"
            ) from error
        if not all(np.isfinite(f) and f > 0 for f in frequencies):
            raise ValueError("frequencies_hz must be positive and finite")
        pack = Pack()
        table = pack.walk(wall_loss(LayerStack(layers), frequencies), {})
        return {"wall": table, "blob": pack.text()}

    def begin(data: dict[str, Any]) -> dict[str, Any]:
        run_id = str(data.get("run_id", ""))
        folder = runs.folder(run_id)
        problem = runs.localize(Problem.from_dict(data.get("problem", {})))
        if folder.exists() and any(folder.iterdir()) and data.get("replace") is not True:
            raise _Exists(f"there is already something named {run_id!r} in the workspace")
        return runs.jobs.start(run_id, problem, folder, fields=data.get("fields") is True)

    def listing() -> dict[str, Any]:
        return {"runs": runs.listing(space.root), "jobs": runs.jobs.all()}

    def view(run_id: str) -> dict[str, Any]:
        return payload(runs.finished(run_id), explore=False)

    def report(run_id: str) -> str:
        return embed(viewer(), payload(runs.finished(run_id)))

    @contextlib.asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncIterator[None]:
        yield
        runs.jobs.close()

    routes = [
        Route("/", page),
        Route("/api/start", api(start)),
        Route("/api/explore", api(explore_payload)),
        Route("/api/plan", api(make_plan), methods=["POST"]),
        Route("/api/wall", api(wall), methods=["POST"]),
        Route("/api/runs", api(listing)),
        Route("/api/runs", api(begin), methods=["POST"]),
        Route("/api/runs/{run_id}", api(lambda run_id: runs.jobs.status(run_id))),
        Route("/api/runs/{run_id}/view", api(view)),
        Route("/api/runs/{run_id}/report", api(report)),
        Route(
            "/api/runs/{run_id}/cancel",
            api(lambda run_id, data: runs.jobs.cancel(run_id)),
            methods=["POST"],
        ),
    ]
    return Starlette(routes=routes, lifespan=lifespan)


def _list(data: dict[str, Any], name: str) -> list[Any]:
    value = data.get(name)
    if not isinstance(value, list) or not 0 < len(value) <= 100:
        raise ValueError(f"{name} must be a list of 1 to 100 entries")
    return value


def serve(workspace: str | Path, port: int = 0, open_browser: bool = True) -> None:
    """Run the app until it is interrupted. ``port`` 0 takes any free one."""
    try:
        import uvicorn
    except ImportError as error:
        raise ImportError("the local app needs: pip install 'edgecem[ui]'") from error
    viewer()  # a missing page should fail here and not in the browser
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", port))
        port = listener.getsockname()[1]
        token = secrets.token_urlsafe(32)
        app = create_app(workspace, token, port)
        url = f"http://127.0.0.1:{port}/#{token}"
        print(json.dumps({"url": url, "workspace": str(Path(workspace).resolve())}), flush=True)
        print(f"EdgeCEM is at {url}\nPress Ctrl-C to stop it.", file=sys.stderr, flush=True)
        if open_browser:
            threading.Timer(0.5, webbrowser.open, [url]).start()
        config = uvicorn.Config(app, log_level="warning", access_log=False)
        uvicorn.Server(config).run(sockets=[listener])
