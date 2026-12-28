"""Runs in the background, so that a server can answer while a problem is being solved.

A job is ``edgecem run`` in a process of its own: it can be stopped at any moment and its memory
is freed when it ends. A lock file shared by all of a user's processes lets one solution run at a
time, because each may use most of the machine's memory. The system drops the lock when its
holder ends, however that happens.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from edgecem.problem import Problem

MAX_ACTIVE = 8  # running and waiting together; a waiting job already holds some memory
_GRACE = 5.0  # seconds between asking a process to stop and killing it


@contextlib.contextmanager
def solver_slot(say: Callable[[str], None] | None = None) -> Iterator[None]:
    """Hold the one place for a solution, after waiting for it if it is taken.

    Where no lock file can be made, as in a read-only container, nothing is locked.
    """
    try:
        base = os.environ.get("XDG_CACHE_HOME")
        folder = (Path(base) if base else Path.home() / ".cache") / "edgecem"
        folder.mkdir(parents=True, exist_ok=True)
        handle = (folder / "solver.lock").open("a+b")
    except (OSError, RuntimeError):
        yield
        return
    with handle:
        if not _lock(handle, wait=False):
            if say:
                say("waiting for another EdgeCEM run to finish")
            _lock(handle, wait=True)
        yield  # closing the file releases the lock


if sys.platform == "win32":
    import msvcrt

    def _lock(handle: IO[bytes], wait: bool) -> bool:
        while True:
            try:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                if not wait:
                    return False
                time.sleep(0.2)
            else:
                return True

else:
    import fcntl

    def _lock(handle: IO[bytes], wait: bool) -> bool:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True


@dataclass
class _Job:
    name: str
    out: Path
    folder: Path  # the job's own files, apart from its results
    process: subprocess.Popen[bytes]
    started: float
    ended: float | None = None
    cancelled: bool = False
    outcome: dict[str, Any] = field(default_factory=dict)  # filled once, when it has ended


class JobManager:
    """Starts, watches and stops runs, each under a name the caller chooses.

    Jobs belong to the manager: :meth:`close` stops those still running.
    """

    def __init__(self) -> None:
        """Start with no jobs."""
        self._jobs: dict[str, _Job] = {}
        self._guard = threading.RLock()

    def start(self, name: str, problem: Problem, out: Path, fields: bool = False) -> dict[str, Any]:
        """Begin solving ``problem`` into the folder ``out`` and return the first status.

        A finished job of the same name is forgotten. Its result files are replaced only when
        the new run succeeds.
        """
        out = out.resolve()
        with self._guard:
            active = [j for j in self._jobs.values() if self._running(j)]
            for job in active:
                if job.name == name or job.out == out:
                    raise ValueError(f"job {job.name!r} is still running; cancel it or wait")
            if len(active) >= MAX_ACTIVE:
                raise ValueError(f"{MAX_ACTIVE} jobs are running or waiting; cancel one or wait")
            self._forget(name)
            folder = Path(tempfile.mkdtemp(prefix="edgecem-job-"))
            source = folder / "problem.json"
            source.write_text(json.dumps(problem.to_dict()))
            # -P and the job's own folder: files where the server happens to run, which an agent
            # may be able to write, must not be imported in place of Python's modules
            command = [sys.executable, "-P", "-m", "edgecem"]
            command += ["run", str(source), "--out", str(out)]
            with (folder / "out.json").open("wb") as said, (folder / "log.txt").open("wb") as log:
                process = subprocess.Popen(
                    [*command, "--fields"] if fields else command,
                    stdin=subprocess.DEVNULL,
                    stdout=said,
                    stderr=log,
                    cwd=folder,
                    start_new_session=True,  # so that stopping it also stops its own children
                )
            self._jobs[name] = _Job(name, out, folder, process, time.monotonic())
            return self.status(name)

    def status(self, name: str) -> dict[str, Any]:
        """``state`` with progress while running, and the result or the reason once ended.

        States are running, finished, refused, failed and cancelled. A finished job still needs
        its ``result["status"]`` read: ``"suspect"`` means do not rely on the numbers.
        """
        with self._guard:
            job = self._get(name)
            running = self._running(job)
            end = time.monotonic() if job.ended is None else job.ended
            return {
                "job": name,
                "state": "running" if running else job.outcome["state"],
                "elapsed_s": round(end - job.started, 1),
                "progress": self._last_line(job),
                **job.outcome,
            }

    def busy(self, out: Path) -> bool:
        """Whether a job that has not ended writes to the folder ``out``."""
        with self._guard:
            return any(j.out == out.resolve() and self._running(j) for j in self._jobs.values())

    def cancel(self, name: str) -> dict[str, Any]:
        """Stop a job that is running or waiting. One that has ended keeps its result."""
        with self._guard:
            job = self._get(name)
            if self._running(job):
                job.cancelled = True
                self._stop(job.process)
            return self.status(name)

    def close(self) -> None:
        """Stop every job and remove the files that are not results."""
        with self._guard:
            for name in list(self._jobs):
                self._stop(self._jobs[name].process)
                self._forget(name)

    def _get(self, name: str) -> _Job:
        if name not in self._jobs:
            raise ValueError(f"no job {name!r}; have {sorted(self._jobs)}")
        return self._jobs[name]

    def _forget(self, name: str) -> None:
        job = self._jobs.pop(name, None)
        if job is not None:
            shutil.rmtree(job.folder, ignore_errors=True)

    def _running(self, job: _Job) -> bool:
        code = job.process.poll()
        if code is None:
            return True
        if not job.outcome:
            job.ended = time.monotonic()
            job.outcome = _outcome(job, code)
        return False

    @staticmethod
    def _last_line(job: _Job) -> str:
        with (job.folder / "log.txt").open("rb") as log:
            log.seek(0, os.SEEK_END)
            log.seek(max(0, log.tell() - 4096))
            lines = log.read().decode(errors="replace").split("\n")
        return next((x.strip()[:500] for x in reversed(lines) if x.strip()), "starting")

    @staticmethod
    def _stop(process: subprocess.Popen[bytes]) -> None:
        if process.poll() is not None:
            return
        _signal(process, hard=False)
        try:
            process.wait(_GRACE)
        except subprocess.TimeoutExpired:
            _signal(process, hard=True)
            process.wait()


def _signal(process: subprocess.Popen[bytes], hard: bool) -> None:
    if sys.platform == "win32":
        process.kill()
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL if hard else signal.SIGTERM)


def _outcome(job: _Job, code: int) -> dict[str, Any]:
    """What an ended process means, from its exit code and what it printed."""
    from edgecem.cli import OK, REFUSED, SUSPECT

    if job.cancelled and code not in (OK, SUSPECT):  # it may have finished just before
        return {"state": "cancelled"}
    if code < 0:
        why = f"the solver was stopped by signal {-code}, most likely for lack of memory"
        return {"state": "failed", "error": why}
    try:
        reply = json.loads((job.folder / "out.json").read_text())
    except (OSError, ValueError):
        return {"state": "failed", "error": f"the solver stopped with exit code {code}"}
    if code in (OK, SUSPECT):
        return {"state": "finished", "result": reply}
    if code == REFUSED:
        reasons = dict.fromkeys(r for a in reply["alternatives"] for r in a["why_not"])
        return {"state": "refused", "error": "; ".join(reasons), "plan": reply}
    return {"state": "failed", "error": str(reply.get("error", f"exit code {code}"))}
