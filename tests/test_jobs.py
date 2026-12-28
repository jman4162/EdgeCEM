"""Runs in the background: progress, cancelling, and one solution at a time."""

import os
import signal
import time

import pytest

from edgecem.bundle import load_view
from edgecem.jobs import MAX_ACTIVE, JobManager, solver_slot
from edgecem.problem import Problem
from edgecem.tools import EXAMPLE

SMALL = Problem.from_dict(
    {
        "frequencies_hz": [10e9],
        "array": EXAMPLE["array"] | {"nx": 2, "ny": 2},
        "scan": {"theta_deg": [0], "phi_deg": [90]},
    }
)
SLOW = Problem.from_dict(EXAMPLE | {"frequencies_hz": [9e9, 9.5e9, 10e9]})


@pytest.fixture
def jobs():
    manager = JobManager()
    yield manager
    manager.close()


def wait(jobs, name, until, limit=90):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        status = jobs.status(name)
        if until(status):
            return status
        time.sleep(0.05)
    raise AssertionError(f"still {status}")


def ended(status):
    return status["state"] != "running"


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_job_finishes_with_its_summary_and_files(jobs, tmp_path):
    first = jobs.start("a", SMALL, tmp_path / "a", fields=True)
    assert first["state"] == "running"
    done = wait(jobs, "a", ended)
    assert done["state"] == "finished"
    assert done["result"]["status"] == "ok"
    assert done["elapsed_s"] > 0
    assert load_view(tmp_path / "a")["frequencies"][0]["slices"]


def test_only_one_solves_at_a_time_and_a_waiting_job_says_so(jobs, tmp_path):
    with solver_slot():
        jobs.start("a", SMALL, tmp_path / "a")
        waiting = wait(jobs, "a", lambda s: "waiting" in s["progress"])
        assert waiting["state"] == "running"
    assert wait(jobs, "a", ended)["state"] == "finished"


def test_cancelling_a_waiting_job(jobs, tmp_path):
    with solver_slot():
        jobs.start("a", SMALL, tmp_path / "a")
        wait(jobs, "a", lambda s: "waiting" in s["progress"])
        assert jobs.cancel("a")["state"] == "cancelled"
    assert jobs.status("a")["state"] == "cancelled"
    assert not (tmp_path / "a").exists()


def test_cancelling_in_the_middle_frees_the_solver(jobs, tmp_path):
    jobs.start("a", SLOW, tmp_path / "a")
    wait(jobs, "a", lambda s: "solving" in s["progress"])
    pid = jobs._jobs["a"].process.pid
    start = time.monotonic()
    assert jobs.cancel("a")["state"] == "cancelled"
    assert time.monotonic() - start < 10
    assert not alive(pid)
    assert not (tmp_path / "a" / "summary.json").exists()
    said = []
    with solver_slot(said.append):
        assert said == []


def test_cancelling_after_the_end_keeps_the_result(jobs, tmp_path):
    jobs.start("a", SMALL, tmp_path / "a")
    wait(jobs, "a", ended)
    late = jobs.cancel("a")
    assert late["state"] == "finished"
    assert late["result"]["status"] == "ok"


def test_refusals_and_failures_give_reasons(jobs, tmp_path):
    jobs.start("a", Problem.from_dict(EXAMPLE | {"accuracy_db": 0.1}), tmp_path / "a")
    refused = wait(jobs, "a", ended)
    assert refused["state"] == "refused"
    assert "above the goal" in refused["error"]
    missing = SMALL.to_dict() | {"platform": {"shape": "file", "path": str(tmp_path / "x.stl")}}
    jobs.start("b", Problem.from_dict(missing), tmp_path / "b")
    failed = wait(jobs, "b", ended)
    assert failed["state"] == "failed"
    assert "x.stl" in failed["error"]


def test_a_killed_solver_is_a_failure_not_a_result(jobs, tmp_path):
    jobs.start("a", SLOW, tmp_path / "a")
    wait(jobs, "a", lambda s: "solving" in s["progress"])
    os.kill(jobs._jobs["a"].process.pid, signal.SIGKILL)
    status = wait(jobs, "a", ended)
    assert status["state"] == "failed"
    assert "memory" in status["error"]


def test_two_jobs_may_not_share_a_name_or_a_folder(jobs, tmp_path):
    with solver_slot():
        jobs.start("a", SMALL, tmp_path / "a")
        with pytest.raises(ValueError, match="still running"):
            jobs.start("a", SMALL, tmp_path / "other")
        with pytest.raises(ValueError, match="still running"):
            jobs.start("b", SMALL, tmp_path / "x" / ".." / "a")


def test_the_number_of_jobs_is_limited(jobs, tmp_path):
    with solver_slot():
        for i in range(MAX_ACTIVE):
            jobs.start(f"j{i}", SMALL, tmp_path / f"j{i}")
        with pytest.raises(ValueError, match="cancel one"):
            jobs.start("more", SMALL, tmp_path / "more")


def test_files_in_the_working_folder_are_not_imported(jobs, tmp_path, monkeypatch):
    """An agent may be able to write where the server runs; that must not let it run code."""
    (tmp_path / "json.py").write_text("raise SystemExit('planted')")
    monkeypatch.chdir(tmp_path)
    jobs.start("a", SMALL, tmp_path / "a")
    assert wait(jobs, "a", ended)["state"] == "finished"


def test_unknown_jobs_are_named(jobs):
    for act in (jobs.status, jobs.cancel):
        with pytest.raises(ValueError, match="no job 'x'"):
            act("x")


def test_closing_stops_what_is_running(tmp_path):
    manager = JobManager()
    manager.start("a", SLOW, tmp_path / "a")
    pid, folder = manager._jobs["a"].process.pid, manager._jobs["a"].folder
    manager.close()
    assert not alive(pid)
    assert not folder.exists()


def test_without_a_place_for_the_lock_solving_still_works(monkeypatch, tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("")
    monkeypatch.setenv("XDG_CACHE_HOME", str(blocked))
    with solver_slot():
        pass
