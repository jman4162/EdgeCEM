"""Triangle surface meshes that carry their own ports and region names."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_AXES = {"x": 0, "y": 1, "z": 2}


@dataclass(frozen=True)
class Port:
    """A delta gap along one or more mesh edges.

    Positive port current crosses the edges in ``direction``. ``edges`` holds pairs of
    vertex indices into the mesh that owns the port.
    """

    edges: IntArray
    direction: FloatArray
    name: str = "port"


@dataclass(frozen=True)
class Mesh:
    """A triangle mesh with ports and named regions.

    Parameters
    ----------
    vertices : array, shape (n_vertices, 3)
        Coordinates in metres.
    triangles : array, shape (n_triangles, 3)
        Vertex indices, counter-clockwise seen from the side the normal points to.
    tags : array, shape (n_triangles,), optional
        Index into ``regions`` for each triangle.
    regions : tuple of str
        Region names.
    ports : tuple of Port
        Delta-gap ports.
    """

    vertices: FloatArray
    triangles: IntArray
    tags: IntArray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    regions: tuple[str, ...] = ("surface",)
    ports: tuple[Port, ...] = ()

    def __post_init__(self) -> None:
        v = np.ascontiguousarray(self.vertices, dtype=np.float64)
        t = np.ascontiguousarray(self.triangles, dtype=np.int64)
        if v.ndim != 2 or v.shape[1] != 3 or t.ndim != 2 or t.shape[1] != 3:
            raise ValueError("vertices and triangles must both have shape (n, 3)")
        if not np.all(np.isfinite(v)):
            raise ValueError("vertices contain NaN or infinity")
        if t.size and (t.min() < 0 or t.max() >= len(v)):
            raise ValueError("triangles refer to vertices that do not exist")
        tags = np.asarray(self.tags, dtype=np.int64)
        if tags.size == 0:
            tags = np.zeros(len(t), dtype=np.int64)
        if tags.shape != (len(t),):
            raise ValueError("tags must have one entry per triangle")
        object.__setattr__(self, "vertices", v)
        object.__setattr__(self, "triangles", t)
        object.__setattr__(self, "tags", tags)
        if len(t) and np.any(self.areas <= 1e-10 * self.edge_lengths.max(axis=1) ** 2):
            raise ValueError("mesh contains degenerate (zero-area) triangles")

    # ------------------------------------------------------------------ geometry
    @property
    def n_vertices(self) -> int:
        """Number of vertices."""
        return len(self.vertices)

    @property
    def n_triangles(self) -> int:
        """Number of triangles."""
        return len(self.triangles)

    @cached_property
    def corners(self) -> FloatArray:
        """Triangle corner coordinates, shape (n_triangles, 3, 3)."""
        return self.vertices[self.triangles]

    @cached_property
    def _cross(self) -> FloatArray:
        c = self.corners
        out: FloatArray = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
        return out

    @cached_property
    def areas(self) -> FloatArray:
        """Triangle areas in square metres."""
        out: FloatArray = 0.5 * np.linalg.norm(self._cross, axis=1)
        return out

    @cached_property
    def normals(self) -> FloatArray:
        """Unit normals."""
        return self._cross / (2.0 * self.areas[:, None])

    @cached_property
    def centroids(self) -> FloatArray:
        """Triangle centroids."""
        out: FloatArray = self.corners.mean(axis=1)
        return out

    @cached_property
    def edge_lengths(self) -> FloatArray:
        """Edge lengths; column ``a`` is the edge opposite corner ``a``."""
        c = self.corners
        out: FloatArray = np.linalg.norm(c[:, [2, 0, 1]] - c[:, [1, 2, 0]], axis=2)
        return out

    @property
    def max_edge(self) -> float:
        """Longest edge in the mesh."""
        return float(self.edge_lengths.max())

    @property
    def min_angle_deg(self) -> float:
        """Smallest interior angle of any triangle, in degrees."""
        a, b, c = np.sort(self.edge_lengths, axis=1).T
        cos = np.clip((b**2 + c**2 - a**2) / (2 * b * c), -1, 1)
        return float(np.degrees(np.arccos(cos)).min())

    @cached_property
    def _edge_counts(self) -> IntArray:
        t = self.triangles
        e = np.sort(np.concatenate([t[:, [1, 2]], t[:, [2, 0]], t[:, [0, 1]]]), axis=1)
        counts: IntArray = np.unique(e, axis=0, return_counts=True)[1]
        return counts

    @property
    def is_closed(self) -> bool:
        """True when no edge is free, so the surface encloses a volume."""
        return bool(np.all(self._edge_counts >= 2))

    @cached_property
    def n_components(self) -> int:
        """Number of electrically separate pieces (pieces sharing an edge count as one)."""
        t = self.triangles
        e = np.sort(np.concatenate([t[:, [1, 2]], t[:, [2, 0]], t[:, [0, 1]]]), axis=1)
        _, inv = np.unique(e, axis=0, return_inverse=True)
        tri = np.tile(np.arange(len(t)), 3)
        inc = coo_matrix((np.ones(len(tri)), (tri, inv.ravel()))).tocsr()
        return int(connected_components(inc @ inc.T, directed=False)[0])

    @property
    def port_positions(self) -> FloatArray:
        """Mean position of each port's edges, shape (n_ports, 3)."""
        return np.array([self.vertices[p.edges].mean(axis=(0, 1)) for p in self.ports]).reshape(
            -1, 3
        )

    def region_mask(self, name: str) -> NDArray[np.bool_]:
        """Boolean mask of the triangles in region ``name``."""
        if name not in self.regions:
            raise KeyError(f"no region {name!r}; have {list(self.regions)}")
        out: NDArray[np.bool_] = self.tags == self.regions.index(name)
        return out

    # ---------------------------------------------------------------- transforms
    def translate(self, offset: ArrayLike) -> Mesh:
        """Return a copy moved by ``offset`` metres."""
        return replace(self, vertices=self.vertices + np.asarray(offset, dtype=float))

    def rotate(self, axis: str, angle_deg: float) -> Mesh:
        """Return a copy rotated about a coordinate axis through the origin."""
        i = _AXES[axis]
        j, k = (i + 1) % 3, (i + 2) % 3
        c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
        rot = np.eye(3)
        rot[j, j] = rot[k, k] = c
        rot[j, k], rot[k, j] = -s, s
        ports = tuple(replace(p, direction=rot @ p.direction) for p in self.ports)
        return replace(self, vertices=self.vertices @ rot.T, ports=ports)

    def scale(self, factor: float) -> Mesh:
        """Return a copy scaled about the origin."""
        if factor <= 0:
            raise ValueError("scale factor must be positive")
        return replace(self, vertices=self.vertices * factor)

    def with_region(self, name: str) -> Mesh:
        """Return a copy whose triangles all belong to region ``name``."""
        return replace(self, tags=np.zeros(self.n_triangles, dtype=np.int64), regions=(name,))

    def flipped(self) -> Mesh:
        """Return a copy with reversed normals."""
        return replace(self, triangles=self.triangles[:, ::-1])


def merge(*meshes: Mesh, tol: float | None = None) -> Mesh:
    """Join meshes, welding coincident vertices so touching conductors connect.

    Parameters
    ----------
    *meshes : Mesh
        Meshes to join. Ports are kept in order.
    tol : float, optional
        Welding distance in metres; by default 1e-6 of the longest edge.
    """
    if not meshes:
        raise ValueError("nothing to merge")
    regions: list[str] = []
    tags: list[np.ndarray] = []
    verts: list[np.ndarray] = []
    tris: list[np.ndarray] = []
    ports: list[Port] = []
    offset = 0
    for m in meshes:
        lookup = []
        for name in m.regions:
            if name not in regions:
                regions.append(name)
            lookup.append(regions.index(name))
        tags.append(np.asarray(lookup, dtype=np.int64)[m.tags])
        verts.append(m.vertices)
        tris.append(m.triangles + offset)
        ports.extend(replace(p, edges=p.edges + offset) for p in m.ports)
        offset += m.n_vertices
    v = np.concatenate(verts)
    if tol is None:
        tol = 1e-6 * max(m.max_edge for m in meshes)
    remap, keep = _weld(v, tol)
    t = remap[np.concatenate(tris)]
    order = np.sort(t, axis=1)
    if len(np.unique(order, axis=0)) != len(order):
        raise ValueError("merged meshes overlap: the same triangle appears twice")
    return Mesh(
        v[keep],
        t,
        np.concatenate(tags),
        tuple(regions),
        tuple(replace(p, edges=remap[p.edges]) for p in ports),
    )


def _weld(v: FloatArray, tol: float) -> tuple[IntArray, IntArray]:
    """Map each vertex to a representative within ``tol``; return (map, kept indices)."""
    pairs = cKDTree(v).query_pairs(tol, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(v),) * 2)
    _, label = connected_components(graph, directed=False)
    _, keep = np.unique(label, return_index=True)
    return label.astype(np.int64), keep.astype(np.int64)


def grid_triangles(n_rows: int, n_cols: int) -> IntArray:
    """Triangles of an (n_rows + 1) x (n_cols + 1) vertex grid with alternating diagonals."""
    out = []
    w = n_cols + 1
    for i in range(n_rows):
        for j in range(n_cols):
            a, b, c, d = i * w + j, i * w + j + 1, (i + 1) * w + j + 1, (i + 1) * w + j
            out += [(a, b, c), (a, c, d)] if (i + j) % 2 == 0 else [(a, b, d), (b, c, d)]
    return np.asarray(out, dtype=np.int64)


def stitch(
    lower: Sequence[int], upper: Sequence[int], s_lower: ArrayLike, s_upper: ArrayLike
) -> list[tuple[int, int, int]]:
    """Triangulate between two vertex rows that may have different point counts.

    ``s_lower`` and ``s_upper`` are increasing positions along each row. The shorter of
    the two candidate diagonals, measured in those positions, is taken at every step.
    """
    a, b = np.asarray(s_lower, float), np.asarray(s_upper, float)
    i = j = 0
    out: list[tuple[int, int, int]] = []
    while i < len(lower) - 1 or j < len(upper) - 1:
        step_lower = j == len(upper) - 1 or (
            i < len(lower) - 1 and abs(a[i + 1] - b[j]) <= abs(b[j + 1] - a[i])
        )
        if step_lower:
            out.append((lower[i], lower[i + 1], upper[j]))
            i += 1
        else:
            out.append((lower[i], upper[j + 1], upper[j]))
            j += 1
    return out


def encloses(surface: Mesh, points: ArrayLike) -> NDArray[np.bool_]:
    """Which points lie inside a closed surface, from the solid angle it fills around them."""
    out = []
    for p in np.atleast_2d(np.asarray(points, dtype=float)):
        a, b, c = np.moveaxis(surface.vertices[surface.triangles] - p, 1, 0)
        la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
        top = np.einsum("ij,ij->i", a, np.cross(b, c))
        dot = [np.einsum("ij,ij->i", x, y) for x, y in ((a, b), (b, c), (c, a))]
        angle = 2 * np.arctan2(top, la * lb * lc + dot[0] * lc + dot[1] * la + dot[2] * lb)
        out.append(abs(angle.sum()) > 2 * np.pi)
    return np.array(out)


def clearance(a: Mesh, b: Mesh) -> float:
    """Smallest distance between two surfaces; zero when they touch or cross.

    Far-apart surfaces are measured between sample points, which can read high by up to
    half an edge. Close ones are measured exactly from points to triangles.
    """
    points = [np.concatenate([m.vertices, m.centroids]) for m in (a, b)]
    rough = float(cKDTree(points[0]).query(points[1])[0].min())
    reach = a.max_edge + b.max_edge
    if rough > 2 * reach:
        return rough
    near = cKDTree(a.centroids).query_ball_tree(cKDTree(b.centroids), rough + reach)
    ia = np.repeat(np.arange(len(near)), [len(x) for x in near])
    ib = np.array([j for x in near for j in x], dtype=np.int64)
    if len(ia) == 0:
        return rough
    ta, tb = a.corners[ia], b.corners[ib]
    best = rough
    for points_of, triangle in ((ta, tb), (tb, ta)):
        for i in range(3):
            best = min(best, float(_point_triangle(points_of[:, i], triangle).min()))
            if np.any(_segment_hits(points_of[:, i], points_of[:, (i + 1) % 3], triangle)):
                return 0.0
    return best


def _point_triangle(p: FloatArray, t: FloatArray) -> FloatArray:
    """Distance from each point to its triangle."""
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    height = np.einsum("ij,ij->i", p - t[:, 0], n)
    foot = p - height[:, None] * n
    inside = np.ones(len(p), dtype=bool)
    edge = np.full(len(p), np.inf)
    for i in range(3):
        o, d = t[:, i], t[:, (i + 1) % 3] - t[:, i]
        inside &= np.einsum("ij,ij->i", np.cross(d, foot - o), n) >= 0
        s = np.einsum("ij,ij->i", p - o, d) / np.einsum("ij,ij->i", d, d)
        nearest = o + np.clip(s, 0, 1)[:, None] * d
        edge = np.minimum(edge, np.linalg.norm(p - nearest, axis=1))
    return np.where(inside, np.abs(height), edge)


def _segment_hits(p: FloatArray, q: FloatArray, t: FloatArray) -> NDArray[np.bool_]:
    """Whether each segment crosses its triangle."""
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    hp = np.einsum("ij,ij->i", p - t[:, 0], n)
    hq = np.einsum("ij,ij->i", q - t[:, 0], n)
    crosses = hp * hq < 0
    s = np.where(crosses, hp / np.where(crosses, hp - hq, 1.0), 0.0)
    x = p + s[:, None] * (q - p)
    for i in range(3):
        d = t[:, (i + 1) % 3] - t[:, i]
        crosses &= np.einsum("ij,ij->i", np.cross(d, x - t[:, i]), n) >= 0
    out: NDArray[np.bool_] = crosses
    return out
