"""The server behind ``edgecem ui``. It answers this computer only.

Three things keep other people and other web pages out. The socket listens on 127.0.0.1. Requests
whose Host header names anything else are refused, so a page elsewhere cannot point its own name
at this address. Every call under ``/api`` needs the token of the session, which the browser gets
in the part of the address after ``#`` that is never sent over a connection.
"""

from __future__ import annotations

import contextlib
import json
import os
import platform
import secrets
import socket
import sys
import tempfile
import threading
import webbrowser
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from edgecem import planner
from edgecem.bundle import check_fields, geometry_meshes
from edgecem.materials import MaterialLayer, wall_of
from edgecem.problem import LayerSpec, Problem
from edgecem.report import Pack, embed, explore_payload, file_names, payload, viewer
from edgecem.results import plain
from edgecem.tolerance import Tolerance, wall_spread
from edgecem.tools import capabilities, check_spread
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


# what a design can run into, with a text that says what to do; the MCP server passes on the same
_FAILURES = (
    ValueError,
    TypeError,
    OSError,
    ImportError,
    RuntimeError,
    MemoryError,
    ZeroDivisionError,
)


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
    planning = _Turns()  # meshing and CAD import, one at a time
    charting = _Turns()  # thousands of walls for each frequency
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
            except _FAILURES as error:
                return _refuse(400, str(error) or type(error).__name__)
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
        with planning.take(str(data.get("page", ""))):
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
        specs = [LayerSpec.from_dict(x) for x in _list(data, "layers")]
        stack = wall_of(runs.localize_layers(specs))
        frequencies = _list(data, "frequencies_hz")
        if not all(isinstance(f, (int, float)) and np.isfinite(f) and f > 0 for f in frequencies):
            raise ValueError("frequencies_hz must be positive and finite")
        for x in stack.layers:
            for f in frequencies:
                if isinstance(x, MaterialLayer) and not x.material.covers(f):
                    raise ValueError(x.material.gap(f))
        limits = data.get("tolerance")
        if limits is not None and not isinstance(limits, dict):
            raise ValueError("tolerance must be an object")
        try:
            tolerance = Tolerance(**limits) if limits else Tolerance(0.0, 0.0, 0.0)
        except TypeError as error:
            raise ValueError(
                "tolerance takes thickness_m, eps_r and loss_tangent, all numbers"
            ) from error
        angles = np.arange(0, 86, 1.0)
        if limits:
            check_spread(stack, len(frequencies), len(angles))
        rows = []
        with charting.take(str(data.get("page", ""))) as go_on:
            spreads = []
            for f in frequencies:
                go_on()
                spreads.append(wall_spread(stack, f, np.cos(np.radians(angles)), tolerance))
        for f, s in zip(frequencies, spreads, strict=True):
            parts = {"loss": s.loss_db, "low": s.loss_low_db, "high": s.loss_high_db}
            row = {
                name: dict(zip(("te", "tm"), v.tolist(), strict=True)) for name, v in parts.items()
            }
            layers = [{"eps_r": x.eps_r, "loss_tangent": x.loss_tangent} for x in stack.at(f)]
            rows.append({"frequency_hz": f, "layers": layers, "walls": s.walls, **row})
        return {"incidence_deg": angles.tolist(), "rows": rows}

    def begin(data: dict[str, Any]) -> dict[str, Any]:
        run_id = str(data.get("run_id", ""))
        folder = runs.folder(run_id)
        problem = runs.localize(Problem.from_dict(data.get("problem", {})))
        if folder.exists() and any(folder.iterdir()) and data.get("replace") is not True:
            raise _Exists(f"there is already something named {run_id!r} in the workspace")
        return runs.jobs.start(run_id, problem, folder, fields=data.get("fields") is True)

    def listing() -> dict[str, Any]:
        jobs = runs.jobs.all()  # first, so that a job that ends now is still asked about again
        return {"runs": runs.listing(space.root), "jobs": jobs}

    def view(run_id: str) -> dict[str, Any]:
        folder = runs.finished(run_id)
        data = payload(folder, explore=False)
        problem = data["run"]["problem"]
        if problem:
            # a page for others holds only file names; here a copy of the design needs the rest
            given = json.loads((folder / "problem.json").read_text(encoding="utf-8"))
            for (shown, key), (kept, _) in zip(file_names(problem), file_names(given), strict=True):
                path = (space.root / kept[key]).resolve()
                if path.is_file() and path.is_relative_to(space.root):
                    shown[key] = path.relative_to(space.root).as_posix()
        return data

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
            api(lambda run_id, **_: runs.jobs.cancel(run_id)),
            methods=["POST"],
        ),
    ]
    return Starlette(routes=routes, lifespan=lifespan)


class _Turns:
    """Lets one piece of work be done at a time, and drops what a newer request has replaced.

    A browser that no longer wants an answer cannot stop the thread that works on it.
    """

    def __init__(self) -> None:
        self._change = threading.Condition()
        self._busy = False
        self._count = 0
        self._newest: dict[str, int] = {}

    @contextlib.contextmanager
    def take(self, page: str) -> Iterator[Callable[[], None]]:
        """Wait for the turn of ``page``, which names an open page; without a name, just wait.

        Long work calls what it is given now and then, which raises once it has been replaced.
        """
        with self._change:
            self._count += 1
            mine = self._count
            if page:
                self._newest[page] = mine
                self._change.notify_all()

            def replaced() -> bool:
                return bool(page) and self._newest[page] != mine

            def go_on() -> None:
                if replaced():
                    raise ValueError("a newer design has replaced this one")

            self._change.wait_for(lambda: replaced() or not self._busy)
            go_on()
            self._busy = True
        try:
            yield go_on
        finally:
            with self._change:
                self._busy = False
                self._change.notify_all()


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
        if os.name == "posix":  # else a restart on the same port fails for a minute
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", port))
        listener.listen()  # so that whoever reads the address below can connect at once
        port = listener.getsockname()[1]
        token = secrets.token_urlsafe(32)
        app = create_app(workspace, token, port)
        url = f"http://127.0.0.1:{port}/#{token}"
        print(json.dumps({"url": url, "workspace": str(Path(workspace).resolve())}), flush=True)
        print(f"EdgeCEM is at {url}\nPress Ctrl-C to stop it.", file=sys.stderr, flush=True)
        config = uvicorn.Config(app, log_level="warning", access_log=False)
        server = uvicorn.Server(config)
        if not open_browser:
            server.run(sockets=[listener])
            return
        with _doorway(url, Path(workspace)) as address:
            threading.Timer(0.5, webbrowser.open, [address]).start()
            server.run(sockets=[listener])


@contextlib.contextmanager
def _doorway(url: str, workspace: Path) -> Iterator[str]:
    """An address to open that does not show the token to other people on this computer.

    On Linux a browser is started with the address on its command line, which every user can read.
    There it gets the name of a file that only this user can read, and that leads on. The file is
    in the workspace because browsers in a sandbox often see the home folder but not ``/tmp``.
    """
    if platform.system() != "Linux":
        yield url
        return
    # mkstemp makes files that only their owner can read
    handle, name = tempfile.mkstemp(
        ".html", "open-edgecem-", workspace if workspace.is_dir() else None
    )
    try:
        with os.fdopen(handle, "w") as out:
            out.write(f"<!doctype html><script>location.replace({json.dumps(url)})</script>")
        yield Path(name).resolve().as_uri()
    finally:
        Path(name).unlink(missing_ok=True)
