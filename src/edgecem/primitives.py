"""Parametric meshes: plates, solids, radiating elements and surfaces of revolution."""

from __future__ import annotations

import itertools
import math

import numpy as np
from numpy.typing import ArrayLike
from scipy.spatial import cKDTree

from edgecem.mesh import FloatArray, Mesh, Port, grid_triangles, merge, stitch


def _positive(**values: float) -> None:
    for name, val in values.items():
        if not (math.isfinite(val) and val > 0):
            raise ValueError(f"{name} must be positive and finite, got {val!r}")


def _divisions(length: float, max_edge: float) -> int:
    return max(1, math.ceil(length / max_edge - 1e-9))


def _grid(xs: FloatArray, ys: FloatArray) -> tuple[FloatArray, np.ndarray]:
    x, y = np.meshgrid(xs, ys)
    v = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    return v, grid_triangles(len(ys) - 1, len(xs) - 1)


def _edges(triangles: np.ndarray) -> np.ndarray:
    pairs = np.concatenate([triangles[:, [1, 2]], triangles[:, [2, 0]], triangles[:, [0, 1]]])
    return np.unique(np.sort(pairs, axis=1), axis=0)


def plate(lx: float, ly: float, max_edge: float, name: str = "plate") -> Mesh:
    """Flat rectangle centred on the origin in the xy plane, normal along +z.

    ``max_edge`` bounds the sides of the underlying squares; diagonals are longer by up
    to a factor of sqrt(2).
    """
    _positive(lx=lx, ly=ly, max_edge=max_edge)
    nx, ny = _divisions(lx, max_edge), _divisions(ly, max_edge)
    v, t = _grid(np.linspace(-lx / 2, lx / 2, nx + 1), np.linspace(-ly / 2, ly / 2, ny + 1))
    return Mesh(v, t, regions=(name,))


def ground_plane(
    structure: Mesh, margin: float, max_edge: float, z: float | None = None, name: str = "ground"
) -> Mesh:
    """Rectangular plate under ``structure`` that connects to everything standing on it.

    Grid lines pass through every vertex of ``structure`` at height ``z`` (by default its
    lowest point), so merging the two joins them along their shared edges.

    Parameters
    ----------
    structure : Mesh
        Elements that stand on the plate, for example ``FiniteArray(...).mesh``.
    margin : float
        Distance the plate extends beyond the structure on every side.
    max_edge : float
        Largest grid spacing.
    z : float, optional
        Height of the plate.
    name : str
        Region name.
    """
    v = structure.vertices
    height = float(v[:, 2].min()) if z is None else z
    tol = 1e-6 * structure.max_edge
    foot = np.abs(v[:, 2] - height) < tol
    standing = _edges(structure.triangles)
    standing = standing[foot[standing].all(axis=1)]
    spans = v[standing]  # element edges lying on the plate, (n, 2, 3)

    def lines(axis: int) -> FloatArray:
        along = spans[np.abs(np.diff(spans[:, :, 1 - axis], axis=1))[:, 0] < tol][:, :, axis]
        lo, hi = v[:, axis].min() - margin, v[:, axis].max() + margin
        marks = np.sort(np.concatenate([[lo, hi], v[foot, axis]]))
        marks = marks[np.concatenate([[True], np.diff(marks) > tol])]
        out = [marks[:1]]
        for a, b in itertools.pairwise(marks):
            # splitting an interval an element edge spans would leave that edge unconnected
            held = np.any(np.all(np.abs(np.sort(along, axis=1) - [a, b]) < 2 * tol, axis=1))
            out.append(np.linspace(a, b, (1 if held else _divisions(b - a, max_edge)) + 1)[1:])
        return np.concatenate(out)

    points, triangles = _grid(lines(0), lines(1))
    points[:, 2] = height
    ground = Mesh(points, triangles, regions=(name,))
    gap, index = cKDTree(points).query(v[standing])
    available = {tuple(e) for e in _edges(triangles).tolist()}
    if np.any(gap > 4 * tol) or not all(tuple(sorted(e)) in available for e in index.tolist()):
        raise ValueError(
            "an element edge on the ground plane does not line up with its grid; elements "
            "must stand on the plate along x or y with matching spacing"
        )
    return ground


def box(lx: float, ly: float, lz: float, max_edge: float, name: str = "box") -> Mesh:
    """Closed box centred on the origin with outward normals."""
    _positive(lx=lx, ly=ly, lz=lz, max_edge=max_edge)
    top = plate(lx, ly, max_edge).translate((0, 0, lz / 2))
    side_x = plate(lz, ly, max_edge).rotate("y", 90).translate((lx / 2, 0, 0))
    side_y = plate(lx, lz, max_edge).rotate("x", -90).translate((0, ly / 2, 0))
    faces = [
        top,
        top.rotate("y", 180),
        side_x,
        side_x.rotate("z", 180),
        side_y,
        side_y.rotate("z", 180),
    ]
    return merge(*faces).with_region(name)


def sphere(radius: float, max_edge: float, name: str = "sphere") -> Mesh:
    """Geodesic sphere centred on the origin with outward normals."""
    _positive(radius=radius, max_edge=max_edge)
    g = (1 + 5**0.5) / 2
    v = np.array(
        [
            *[(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g)],
            *[(0, -1, -g), (0, 1, -g), (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)],
        ],
        dtype=float,
    )
    faces = (
        "0 11 5 0 5 1 0 1 7 0 7 10 0 10 11 1 5 9 5 11 4 11 10 2 10 7 6 7 1 8 "
        "3 9 4 3 4 2 3 2 6 3 6 8 3 8 9 4 9 5 2 4 11 6 2 10 8 6 7 9 8 1"
    )
    f = np.array(faces.split(), dtype=int).reshape(-1, 3)
    side = radius * float(np.linalg.norm(v[0] - v[1]) / np.linalg.norm(v[0]))
    n = _divisions(1.18 * side, max_edge)  # projection stretches central edges by up to 18%
    pieces_v, pieces_t, off = [], [], 0
    for a, b, c in v[f]:
        index = {}
        pts: list[FloatArray] = []
        for i in range(n + 1):
            for j in range(n + 1 - i):
                index[i, j] = off + len(pts)
                pts.append(a + (b - a) * i / n + (c - a) * j / n)
        for i in range(n):
            for j in range(n - i):
                pieces_t.append((index[i, j], index[i + 1, j], index[i, j + 1]))
                if i + j < n - 1:
                    pieces_t.append((index[i + 1, j], index[i + 1, j + 1], index[i, j + 1]))
        pieces_v.append(np.asarray(pts))
        off += len(pts)
    p = np.concatenate(pieces_v)
    p *= radius / np.linalg.norm(p, axis=1)[:, None]
    m = merge(Mesh(p, np.asarray(pieces_t)))
    if np.sum(m.normals[0] * m.centroids[0]) < 0:
        m = m.flipped()
    return m.with_region(name)


def revolve(profile: ArrayLike, max_edge: float, name: str = "surface") -> Mesh:
    """Surface of revolution about z from an (r, z) polyline.

    Rings get as many points as their circumference needs, so triangles stay well shaped
    up to the poles. A profile point at ``r = 0`` closes the surface there. Normals point
    to the left of the direction of travel along the profile in the (r, z) half-plane.
    """
    pts = np.asarray(profile, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or np.any(pts[:, 0] < 0):
        raise ValueError("profile must be (r, z) pairs with r >= 0")
    fine = [pts[0]]
    for a, b in itertools.pairwise(pts):
        n = _divisions(float(np.hypot(*(b - a))), max_edge)
        fine += [a + (b - a) * (i + 1) / n for i in range(n)]
    verts: list[tuple[float, float, float]] = []
    tris: list[tuple[int, int, int]] = []
    previous: tuple[list[int], FloatArray] | None = None
    for ring, (r, z) in enumerate(fine):
        n = 1 if r < 1e-9 * max_edge else max(6, _divisions(2 * np.pi * r, max_edge))
        phase = 0.5 * (ring % 2) / n
        ang = 2 * np.pi * (np.arange(n) + phase) / n
        ids = list(range(len(verts), len(verts) + n))
        verts += [(r * np.cos(a), r * np.sin(a), z) for a in ang]
        row = ([*ids, ids[0]], np.append(ang, ang[0] + 2 * np.pi))
        if previous is not None:
            tris += [t for t in stitch(previous[0], row[0], previous[1], row[1]) if len({*t}) == 3]
        previous = row
    return Mesh(np.asarray(verts), np.asarray(tris), regions=(name,))


def cylinder(radius: float, length: float, max_edge: float, name: str = "cylinder") -> Mesh:
    """Closed circular cylinder along z, centred on the origin, outward normals."""
    _positive(radius=radius, length=length, max_edge=max_edge)
    h = length / 2
    return revolve([(0, -h), (radius, -h), (radius, h), (0, h)], max_edge, name)


def strip_dipole(length: float, width: float, segments: int = 20, name: str = "element") -> Mesh:
    """Centre-fed flat dipole along x in the xy plane.

    A strip of width ``w`` behaves like a round wire of radius ``w / 4``.
    """
    _positive(length=length, width=width)
    if segments < 2 or segments % 2:
        raise ValueError("segments must be a positive even integer so an edge falls at the feed")
    xs = np.linspace(-length / 2, length / 2, segments + 1)
    v, t = _grid(xs, np.array([-width / 2, width / 2]))
    mid = segments // 2
    port = Port(np.array([[mid, mid + segments + 1]]), np.array([1.0, 0.0, 0.0]), "feed")
    return Mesh(v, t, regions=(name,), ports=(port,))


def strip_monopole(height: float, width: float, segments: int = 10, name: str = "element") -> Mesh:
    """Flat monopole along +z in the xz plane, fed at its base ``z = 0``.

    Merge it with a ground plane that has a mesh edge along the base; the port then
    drives the junction between them.
    """
    _positive(height=height, width=width)
    if segments < 1:
        raise ValueError("segments must be at least 1")
    zs = np.linspace(0, height, segments + 1)
    v, t = _grid(np.array([-width / 2, width / 2]), zs)
    v = v[:, [0, 2, 1]]
    port = Port(np.array([[0, 1]]), np.array([0.0, 0.0, 1.0]), "feed")
    return Mesh(v, t, regions=(name,), ports=(port,))


def loaded_patch(lx: float, ly: float, max_edge: float, name: str = "patch") -> Mesh:
    """Flat patch split along ``x = 0`` by a port spanning its full width.

    This is the air-spaced RIS cell: the port holds the tunable load (a varactor or
    switch) that bridges the two halves.
    """
    _positive(lx=lx, ly=ly, max_edge=max_edge)
    nx, ny = 2 * _divisions(lx / 2, max_edge), _divisions(ly, max_edge)
    v, t = _grid(np.linspace(-lx / 2, lx / 2, nx + 1), np.linspace(-ly / 2, ly / 2, ny + 1))
    col = nx // 2 + np.arange(ny + 1) * (nx + 1)
    port = Port(np.column_stack([col[:-1], col[1:]]), np.array([1.0, 0.0, 0.0]), "load")
    return Mesh(v, t, regions=(name,), ports=(port,))


def vivaldi(
    pitch: float,
    length: float,
    mouth: float,
    slot: float,
    max_edge: float,
    *,
    cavity: tuple[float, float] | None = None,
    backshort: float | None = None,
    bridge: float | None = None,
    taper_start: float | None = None,
    opening_rate: float = 3.0,
    fin_width: float | None = None,
    name: str = "element",
) -> Mesh:
    """All-metal tapered-slot (Vivaldi) element in the xz plane, radiating toward +z.

    The slot opens exponentially from ``slot`` to ``mouth`` and a thin bridge across it
    carries the port. By default the fins reach ``x = +-pitch / 2``, so neighbours placed
    one pitch apart share edges and connect electrically.

    Parameters
    ----------
    pitch : float
        Element spacing along x.
    length : float
        Overall height along z.
    mouth, slot : float
        Slot width at the aperture and at the feed.
    max_edge : float
        Target edge length; use a tenth of the shortest wavelength.
    cavity : (float, float), optional
        Width and height of the rectangular cavity behind the feed. Default
        ``(0.6 pitch, 0.5 pitch)``.
    backshort : float, optional
        Height of the solid metal below the cavity. Default ``0.1 pitch``.
    bridge : float, optional
        Height of the feed strip across the slot. Default equals ``slot``. It sets the feed
        inductance, so keep it fixed when refining the mesh.
    taper_start : float, optional
        Height at which the taper begins. Default is just above the feed bridge.
    opening_rate : float
        Dimensionless exponent of the taper over its length; larger opens later.
    fin_width : float, optional
        Overall element width. Smaller than ``pitch`` leaves neighbours unconnected.
    name : str
        Region name.
    """
    _positive(pitch=pitch, length=length, mouth=mouth, slot=slot, max_edge=max_edge)
    half = 0.5 * (pitch if fin_width is None else fin_width)
    cw, ch = cavity if cavity is not None else (0.6 * pitch, 0.5 * pitch)
    hb = 0.1 * pitch if backshort is None else backshort
    zc = hb + ch
    bridge = slot if bridge is None else bridge
    _positive(half=half, cavity_width=cw, cavity_height=ch, backshort=hb, bridge=bridge)
    z0 = zc + bridge
    z1 = z0 + bridge
    zt = z1 if taper_start is None else taper_start
    if not (slot < cw < 2 * half and slot < mouth < 2 * half and z1 <= zt < length):
        raise ValueError(
            "vivaldi dimensions must satisfy slot < cavity, mouth < element width and "
            f"feed top ({z1:.4g} m) <= taper_start < length"
        )

    def opening(z: float) -> float:
        if z <= zt:
            return slot / 2
        t = (z - zt) / (length - zt)
        if abs(opening_rate) < 1e-9:
            f = t
        else:
            f = (math.exp(opening_rate * t) - 1) / (math.exp(opening_rate) - 1)
        return slot / 2 + (mouth - slot) / 2 * f

    def row_points(inner: float, outer: float) -> list[float]:
        """Positions from the slot edge outward, spacing growing away from the slot."""
        span = outer - inner
        steps: list[float] = []
        h = min(max_edge, max(slot, 0.35 * max_edge))
        while sum(steps) < span:
            steps.append(h)
            h = min(max_edge, 1.5 * h)
        if len(steps) > 1 and span - sum(steps[:-1]) < 0.5 * steps[-1]:
            steps.pop()
        x = np.concatenate([[0.0], np.cumsum(steps)]) * span / sum(steps)
        return [inner + float(s) for s in x]

    verts: list[tuple[float, float]] = []
    tris: list[tuple[int, int, int]] = []

    def add(xs: list[float], z: float) -> tuple[list[int], list[float]]:
        ids = list(range(len(verts), len(verts) + len(xs)))
        verts.extend((x, z) for x in xs)
        return ids, xs

    def levels(a: float, b: float) -> list[float]:
        return [float(z) for z in np.linspace(a, b, _divisions(b - a, max_edge) + 1)]

    # right half, x >= 0; the left half is its mirror image
    inner = row_points(cw / 2, half)
    nc = _divisions(cw / 2, max_edge)
    solid = [cw / 2 * i / nc for i in range(nc)] + inner
    row = add(solid, 0.0)
    for z in levels(0.0, hb)[1:]:
        nxt = add(solid, z)
        tris += stitch(row[0], nxt[0], row[1], nxt[1])
        row = nxt
    row = (row[0][nc:], row[1][nc:])
    for z in levels(hb, zc)[1:-1]:
        nxt = add(inner, z)
        tris += stitch(row[0], nxt[0], row[1], nxt[1])
        row = nxt
    lip = [x for x in row_points(slot / 2, cw / 2) if x < cw / 2 * (1 - 1e-9)]
    full = add(lip + inner, zc)
    tris += stitch(row[0], full[0][len(lip) :], row[1], full[1][len(lip) :])
    row = full
    above = [z0, z1]
    if zt > z1 * (1 + 1e-9):
        above += levels(z1, zt)[1:]
    above += levels(zt, length)[1:]
    feed: list[int] = []
    for z in above:
        nxt = add(row_points(opening(z), half), z)
        tris += stitch(row[0], nxt[0], row[1], nxt[1])
        if z in (z0, z1):
            feed.append(nxt[0][0])
        row = nxt
    centre = add([0.0], z0)[0] + add([0.0], z1)[0]
    tris += [(centre[0], feed[0], feed[1]), (centre[0], feed[1], centre[1])]

    p = np.array([(x, 0.0, z) for x, z in verts])
    t = np.asarray(tris)
    right = Mesh(p, t, regions=(name,))
    left = Mesh(p * np.array([-1.0, 1.0, 1.0]), t[:, ::-1], regions=(name,))
    body = merge(right, left)
    ends = [int(np.argmin(np.linalg.norm(body.vertices - p[c], axis=1))) for c in centre]
    port = Port(np.array([ends]), np.array([1.0, 0.0, 0.0]), "feed")
    return Mesh(body.vertices, body.triangles, body.tags, body.regions, (port,))
