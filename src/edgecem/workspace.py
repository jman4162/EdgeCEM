"""A folder that a server may use, and the runs in it.

The agent server and the local app share these rules, so that neither can read or write
anything else and a run made by one can be opened by the other.
"""

from __future__ import annotations

import atexit
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from edgecem.bundle import check_labels
from edgecem.jobs import JobManager
from edgecem.problem import LayerSpec, Problem

_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
_MAX_LISTED = 500


def _given(layer: LayerSpec) -> dict[str, Any]:
    return {k: v for k, v in asdict(layer).items() if v is not None}


class Workspace:
    """Turns names into paths and refuses any that lead out of ``root``."""

    def __init__(self, root: str | Path) -> None:
        """Use the folder ``root``, which need not exist yet."""
        self.root = Path(root).expanduser().resolve()

    def inside(self, name: str) -> Path:
        """Path of a file that may be written."""
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"{name!r} is outside the workspace {self.root}")
        return path

    def existing(self, name: str) -> Path:
        """Path of a file to read."""
        path = self.inside(name)
        if not path.is_file():
            raise ValueError(f"no file {name!r} in the workspace")
        return path


class Runs:
    """Runs by name, each in a folder of its own, and the jobs that fill those folders."""

    def __init__(self, read_path: Callable[[str], Path], write_path: Callable[[str], Path]) -> None:
        """``read_path`` and ``write_path`` must raise ``ValueError`` outside the workspace."""
        self._read, self._write = read_path, write_path
        self.jobs = JobManager()
        atexit.register(self.jobs.close)

    def folder(self, run_id: str) -> Path:
        """Folder of a run, which may not exist yet."""
        if not _NAME.fullmatch(run_id):
            raise ValueError("run_id may hold only letters, digits, - and _, up to 64")
        return self._write(run_id)

    def finished(self, run_id: str) -> Path:
        """Folder of a run whose results belong to its latest problem."""
        folder = self.folder(run_id)
        if self.jobs.busy(folder):
            raise ValueError(f"run {run_id!r} is still running")
        if (state := self.jobs.unfinished(folder)) is not None:
            raise ValueError(
                f"the latest run {run_id!r} was {state}, so any results in its folder belong "
                "to an earlier problem and are not drawn; run it again, or draw another run_id"
            )
        return folder

    def localize(self, problem: Problem) -> Problem:
        """The problem with its files as paths inside the workspace."""
        data = problem.to_dict()
        if problem.radome is not None:
            layers = self.localize_layers(problem.radome.layers)
            data["radome"]["layers"] = [_given(x) for x in layers]
        for part in (data.get("platform") or {}, data.get("near_field") or {}):
            if part.get("path"):
                part["path"] = str(self._read(part["path"]))
        return Problem.from_dict(data)

    def localize_layers(self, layers: Sequence[LayerSpec]) -> list[LayerSpec]:
        """The layers, with material files as paths inside the workspace."""
        return [
            replace(x, material=str(self._read(x.material)))
            if x.material and x.material.lower().endswith(".csv")
            else x
            for x in layers
        ]

    def listing(self, root: Path) -> list[dict[str, Any]]:
        """Runs in the workspace, newest first, whoever made them.

        A folder counts as a run when it holds a view that states its limits.
        """
        out = []
        for path in root.iterdir() if root.is_dir() else ():
            if not _NAME.fullmatch(path.name) or not path.is_dir() or path.is_symlink():
                continue
            try:
                source = path / "view.json"
                view = json.loads(source.read_text(encoding="utf-8"))
                if not isinstance(view, dict) or view.get("kind") != "edgecem-view":
                    continue
                check_labels(view)
                made = source.stat().st_mtime
                fields = any(f["planes"] for f in view["frequencies"])
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
            busy = self.jobs.busy(path)
            state = "running" if busy else self.jobs.unfinished(path) or "finished"
            out.append(
                {
                    "run_id": path.name,
                    "state": state,
                    "status": view["status"],
                    "label": view["label"],
                    "fields": fields,
                    "finished_at": made,
                }
            )
        return sorted(out, key=lambda r: -r["finished_at"])[:_MAX_LISTED]
