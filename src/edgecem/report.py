"""One HTML file with everything about a run: it opens from disk, with no network and no install.

The page is the viewer built from ``web/`` with the run's data placed inside it. A content
security policy forbids it to load or send anything, and to run any script but its own.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import re
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from edgecem.bundle import check_labels, load_view
from edgecem.results import plain

_SLOT = re.compile(r'(<script type="application/json" id="edgecem-payload">)\s*null\s*(</script>)')
_SCRIPT = re.compile(r"<script type=\"module\"[^>]*>(.*?)</script>", re.DOTALL)
_KINDS = {"f4": "<f4", "f8": "<f8", "u4": "<u4", "c8": "<c8"}


class Pack:
    """Collects arrays into one compressed block and describes where each one is."""

    def __init__(self) -> None:
        """Start empty."""
        self._parts: list[bytes] = []
        self._size = 0

    def add(self, values: NDArray[Any], bits: int | None = None) -> dict[str, Any]:
        """Store an array, exactly or, for pictures only, rounded to ``bits`` per number."""
        extra: dict[str, Any] = {}
        if bits is None:
            dtype = _KINDS[values.dtype.str[1:]]
            data = np.ascontiguousarray(values, dtype=dtype).tobytes()
        else:
            pairs = np.stack([values.real, values.imag], axis=-1)
            top = float(np.nanmax(np.abs(pairs), initial=0.0)) or 1.0
            most = 2 ** (bits - 1) - 1  # the code below -most means "no field here"
            codes = np.where(np.isfinite(pairs), np.round(pairs / top * most), -most - 1)
            data = codes.astype(f"<i{bits // 8}").tobytes()
            dtype, extra = f"<ci{bits // 8}", {"scale": top / most}
        entry = {"offset": self._size, "dtype": dtype, "shape": list(values.shape), **extra}
        padded = data + b"\0" * (-len(data) % 8)
        self._parts.append(padded)
        self._size += len(padded)
        return entry

    def walk(self, node: Any, rounded: dict[str, int]) -> Any:
        """Copy nested data with each array stored; ``rounded`` gives bits for some keys.

        Nothing under ``cuts`` is rounded: those are the numbers that people read off.
        """
        if isinstance(node, dict):
            return {
                k: self.add(v, rounded.get(k))
                if isinstance(v, np.ndarray)
                else self.walk(v, {} if k == "cuts" else rounded)
                for k, v in node.items()
            }
        if isinstance(node, (list, tuple)):
            return [
                self.add(v) if isinstance(v, np.ndarray) else self.walk(v, rounded) for v in node
            ]
        return node

    def text(self) -> str:
        """The block, compressed and in base64."""
        return base64.b64encode(gzip.compress(b"".join(self._parts), 9, mtime=0)).decode("ascii")


def payload(folder: str | Path, explore: bool = True) -> dict[str, Any]:
    """What the viewer needs to show the run in ``folder``, as JSON-compatible data.

    Near fields and the patterns over the whole sphere are rounded to 16 bits, which moves them
    by at most 1/65000 of their peak. All else is exact, the cuts of the patterns included. ``explore`` adds the radomes solved in advance for the viewer's Explore mode.
    """
    folder = Path(folder)
    view = load_view(folder)
    problem, summary = (_json(folder / f"{name}.json") for name in ("problem", "summary"))
    if summary is not None:
        summary.pop("files", None)
    run = {"name": folder.resolve().name, "view": view, "summary": summary, "problem": problem}
    # a page is sent to others, who need not know where files are kept; the longest path first,
    # because one can be the start of another
    kept = {place[key] for place, key in file_names(problem or {})}
    for path in sorted(kept, key=len, reverse=True):
        run = _renamed(run, path, Path(path).name)
    pack = Pack()
    out = {
        "kind": "edgecem-payload",
        "version": 1,
        "run": plain(pack.walk(run, {"basis": 16, "f_theta": 16, "f_phi": 16})),
        "explore": None,
        "blobs": {"run": pack.text()},
    }
    if explore:
        gallery = _gallery()
        out["explore"] = gallery["explore"]
        out["blobs"]["explore"] = gallery["blob"]
    return out


def write_report(
    folder: str | Path, out: str | Path | None = None, explore: bool = True
) -> dict[str, Any]:
    """Write the report of a run and return its path, size and label.

    ``out`` defaults to ``report.html`` in the run folder.
    """
    folder = Path(folder)
    path = _html(folder / "report.html" if out is None else out)
    data = payload(folder, explore)
    page = embed(viewer(), data)
    path.write_text(page, encoding="utf-8")
    view = data["run"]["view"]
    return {
        "file": str(path),
        "megabytes": round(len(page.encode()) / 1e6, 2),
        **{k: view[k] for k in ("status", "label", "expected_error_db", "failed_checks", "notes")},
    }


def explore_payload() -> dict[str, Any]:
    """What the viewer needs to show the radomes solved in advance, without a run."""
    gallery = _gallery()
    return {
        "kind": "edgecem-payload",
        "version": 1,
        "run": None,
        "explore": gallery["explore"],
        "blobs": {"explore": gallery["blob"]},
    }


def write_explore(out: str | Path = "explore.html") -> dict[str, Any]:
    """Write a page with only the radomes solved in advance, to learn from and play with."""
    path = _html(out)
    data = explore_payload()
    page = embed(viewer(), data)
    path.write_text(page, encoding="utf-8")
    designs = data["explore"]["designs"]
    return {
        "file": str(path),
        "megabytes": round(len(page.encode()) / 1e6, 2),
        "designs": len(designs),
        "outside_checked_range": sum(d["status"] != "ok" for d in designs),
    }


def viewer() -> str:
    """The built viewer page, without data."""
    page = files("edgecem") / "web" / "viewer.html"
    if not page.is_file():
        raise FileNotFoundError(
            "the viewer has not been built; run 'pnpm install && pnpm build' in web/, or install "
            "a released wheel, which contains it"
        )
    return page.read_text(encoding="utf-8")


def embed(page: str, data: dict[str, Any] | None, connect: bool = False) -> str:
    """Place data in the viewer page, together with a policy that allows nothing else to run.

    ``connect`` lets the page call the server it came from, for the local app.
    """
    if len(_SLOT.findall(page)) != 1:
        raise ValueError("the viewer page has no single place for its data")
    scripts = _SCRIPT.findall(page)
    hashes = " ".join(
        f"'sha256-{base64.b64encode(hashlib.sha256(s.encode()).digest()).decode()}'"
        for s in scripts
    )
    policy = ("connect-src 'self'; " if connect else "") + (
        f"default-src 'none'; script-src {hashes}; style-src 'unsafe-inline'; "
        "img-src data: blob:; font-src data:; base-uri 'none'; form-action 'none'"
    )
    # "<" cannot appear, so nothing in the data can end the script element or start another
    text = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    meta = f'<meta http-equiv="Content-Security-Policy" content="{policy}">'
    page = page.replace("<head>", f"<head>\n{meta}", 1)
    return _SLOT.sub(lambda slot: slot[1] + text + slot[2], page)


def file_names(problem: dict[str, Any]) -> list[tuple[dict[str, Any], str]]:
    """Where a problem names files: each as the object that holds the name, and its key."""
    named = [problem.get(k) or {} for k in ("platform", "near_field")]
    layers = (problem.get("radome") or {}).get("layers") or []
    return [(x, "path") for x in named if x.get("path")] + [
        (x, "material") for x in layers if (x.get("material") or "").lower().endswith(".csv")
    ]


def _renamed(node: Any, old: str, new: str) -> Any:
    """Copy of nested data with ``old`` replaced in every string."""
    if isinstance(node, dict):
        return {k: _renamed(v, old, new) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return [_renamed(v, old, new) for v in node]
    return node.replace(old, new) if isinstance(node, str) else node


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _html(path: str | Path) -> Path:
    path = Path(path)
    if path.suffix.lower() not in (".html", ".htm"):
        raise ValueError(f"pages are HTML files; {path.name!r} does not end in .html")
    return path


def _gallery() -> dict[str, Any]:
    source = files("edgecem") / "web" / "gallery.json"
    data: dict[str, Any] = json.loads(source.read_text(encoding="utf-8"))
    for design in data["explore"]["designs"]:
        check_labels(design)
    return data
