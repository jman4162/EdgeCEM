"""Platform geometry from CAD and mesh files, through the optional gmsh package.

Each import runs in its own Python process. Reading a STEP file in metres changes the length
unit of gmsh's CAD kernel for the rest of the process, and every STEP file written there
afterwards comes out 1000 times too large. A separate process keeps that away from the caller.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from edgecem.mesh import Mesh
from edgecem.results import AccuracyWarning

_UNITS = {"m": 1.0, "cm": 1e-2, "mm": 1e-3, "in": 0.0254, "ft": 0.3048}
_STATES_UNIT = {".step", ".stp", ".iges", ".igs"}
_CAD = _STATES_UNIT | {".brep"}


def load_mesh(
    path: str | Path,
    max_edge: float,
    unit: str = "m",
    name: str | None = None,
    *,
    timeout: float = 120.0,
) -> Mesh:
    """Read a surface from STEP, IGES, BREP, STL or MSH and return it in metres.

    Parameters
    ----------
    path : path
        File to read. STEP, IGES, BREP and STL surfaces are meshed here; a MSH file is
        used as it is.
    max_edge : float
        Target element size in metres. gmsh overshoots it on a few edges, by up to 1.6
        times; beyond that a warning is given.
    unit : {"m", "cm", "mm", "in", "ft"}
        Length unit of files that do not state one (BREP, STL and MSH). STEP and IGES
        files carry their own unit and ignore this.
    name : str, optional
        Region name. Physical groups in the file, if any, keep their own names.
    timeout : float
        Seconds before aborting the gmsh subprocess.
    """
    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(file)
    if unit not in _UNITS:
        raise ValueError(f"unit must be one of {sorted(_UNITS)}, got {unit!r}")
    if not (np.isfinite(max_edge) and max_edge > 0):
        raise ValueError("max_edge must be positive")
    if not (np.isfinite(timeout) and timeout > 0):
        raise ValueError("timeout must be positive")
    kind = file.suffix.lower()
    if kind not in _CAD | {".stl", ".msh"}:
        raise ValueError(f"cannot read {kind!r} files; use STEP, IGES, BREP, STL or MSH")
    if importlib.util.find_spec("gmsh") is None:
        raise ImportError("reading CAD files needs gmsh: pip install 'edgecem[cad]'")

    scale = 1.0 if kind in _STATES_UNIT else _UNITS[unit]
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "mesh.npz"
        # -P: files in the working folder must not be imported in place of gmsh or Python's modules
        command = [sys.executable, "-P", "-m", "edgecem.cad", str(file.resolve()), str(out)]
        try:
            run = subprocess.run(
                [*command, repr(max_edge / scale)],
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as error:
            raise TimeoutError(
                f"timed out reading {file.name} after {timeout:g} s; the file may be too "
                "large or detailed for this mesh size"
            ) from error
        if run.returncode != 0 or not out.is_file():
            reason = run.stderr.strip().splitlines()[-1:] or ["gmsh stopped without a message"]
            raise ValueError(f"could not read {file.name}: {reason[0]}")
        with np.load(out) as data:
            raw_regions = [str(r) or name or file.stem for r in data["regions"]]
            unique_regions: list[str] = []
            remap = []
            for label in raw_regions:
                if label not in unique_regions:
                    unique_regions.append(label)
                remap.append(unique_regions.index(label))
            tags = np.asarray(remap, dtype=np.int64)[data["tags"]]
            mesh = Mesh(
                data["vertices"],
                data["triangles"],
                tags=tags,
                regions=tuple(unique_regions),
            )
    mesh = mesh.scale(scale).oriented_outward()
    if mesh.max_edge > 1.6 * max_edge:
        warnings.warn(
            f"{file.name}: the longest edge is {mesh.max_edge:.3g} m against a target of "
            f"{max_edge:.3g} m",
            AccuracyWarning,
            stacklevel=2,
        )
    return mesh


def _read(gmsh: Any, file: Path, kind: str, size: float) -> None:
    if kind == ".msh":
        gmsh.merge(str(file))
        return
    if kind in _CAD:
        gmsh.option.setString("Geometry.OCCTargetUnit", "M" if kind in _STATES_UNIT else "")
        gmsh.model.occ.importShapes(str(file))
        gmsh.model.occ.synchronize()
    else:
        gmsh.merge(str(file))
        gmsh.model.mesh.removeDuplicateNodes()
        # split the facets into smooth patches at sharp edges, then mesh the patches afresh
        gmsh.model.mesh.classifySurfaces(np.radians(35), True, True, np.pi)
        gmsh.model.mesh.createGeometry()
        gmsh.model.geo.synchronize()
    for option, value in (
        ("Mesh.MeshSizeMax", size),
        ("Mesh.MeshSizeMin", 0.2 * size),
        ("Mesh.MeshSizeExtendFromBoundary", 0),
        ("Mesh.MeshSizeFromPoints", 0),
        ("Mesh.MeshSizeFromCurvature", 0),
        ("Mesh.Algorithm", 6),
    ):
        gmsh.option.setNumber(option, value)
    gmsh.model.mesh.generate(2)


def _collect(gmsh: Any) -> dict[str, np.ndarray]:
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    node_tags = tags.astype(np.int64)
    order = np.argsort(node_tags)
    sorted_tags = node_tags[order]
    groups = {}
    for dim, group in gmsh.model.getPhysicalGroups(2):
        label = gmsh.model.getPhysicalName(dim, group) or f"group {group}"
        for surface in gmsh.model.getEntitiesForPhysicalGroup(dim, group):
            groups[int(surface)] = label
    regions: list[str] = []
    tris, region = [], []
    for _, surface in gmsh.model.getEntities(2):
        label = groups.get(int(surface), "")
        types, _, nodes = gmsh.model.mesh.getElements(2, surface)
        for element, node in zip(types, nodes, strict=True):
            if element != 2:
                raise ValueError("only three-node triangles are supported; remesh the file")
            if label not in regions:
                regions.append(label)
            elem_nodes = node.astype(np.int64)
            pos = np.searchsorted(sorted_tags, elem_nodes)
            if (
                len(sorted_tags) == 0
                or np.any(pos >= len(sorted_tags))
                or np.any(sorted_tags[pos] != elem_nodes)
            ):
                raise ValueError("mesh elements refer to missing node tags")
            t = order[pos].reshape(-1, 3)
            tris.append(t)
            region.append(np.full(len(t), regions.index(label)))
    if not tris:
        raise ValueError("the file contains no surface triangles")
    triangles = np.concatenate(tris)
    used, compact = np.unique(triangles, return_inverse=True)
    return {
        "vertices": xyz.reshape(-1, 3)[used],
        "triangles": compact.reshape(-1, 3),
        "tags": np.concatenate(region),
        "regions": np.array(regions),
    }


def _main(source: str, target: str, size: str) -> None:
    import gmsh

    file = Path(source)
    gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("import")
    _read(gmsh, file, file.suffix.lower(), float(size))
    parts: dict[str, Any] = dict(_collect(gmsh))
    np.savez(target, **parts)
    gmsh.finalize()


if __name__ == "__main__":
    _main(*sys.argv[1:])
