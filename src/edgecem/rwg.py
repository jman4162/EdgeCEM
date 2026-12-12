"""Rao-Wilton-Glisson basis functions, including edges shared by three or more triangles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from edgecem.mesh import FloatArray, IntArray, Mesh


@dataclass(frozen=True)
class RWGBasis:
    """Edge basis functions on a mesh.

    Basis ``n`` carries current from triangle ``tri[n, 0]`` to ``tri[n, 1]``. Its corner
    opposite the edge is ``free[n, 0]`` in the first triangle and ``free[n, 1]`` in the
    second, both as local corner numbers 0-2. The normal current density across the edge
    is one, so the total current through it is ``length[n]`` times the coefficient.
    """

    tri: IntArray
    free: IntArray
    length: FloatArray
    edge: IntArray
    n_triangles: int

    @property
    def n(self) -> int:
        """Number of basis functions (unknowns)."""
        return len(self.length)

    def port_incidence(self, mesh: Mesh) -> FloatArray:
        """Signed edge lengths linking basis functions to ports, shape (n, n_ports).

        Column ``p`` is both the excitation vector of port ``p`` driven by one volt and
        the row that sums basis coefficients into the port current.
        """
        out = np.zeros((self.n, len(mesh.ports)))
        key = {tuple(e): [] for e in self.edge.tolist()}  # type: dict[tuple[int, ...], list[int]]
        for n, e in enumerate(self.edge.tolist()):
            key[tuple(e)].append(n)
        for p, port in enumerate(mesh.ports):
            for e in np.sort(port.edges, axis=1).tolist():
                if tuple(e) not in key:
                    raise ValueError(f"{port.name!r} lies on a free edge; no current can cross it")
                mid = mesh.vertices[list(e)].mean(axis=0)
                for n in key[tuple(e)]:
                    off = (mesh.centroids[self.tri[n]] - mid) @ port.direction
                    side = off > 1e-6 * self.length[n]
                    out[n, p] = (int(side[1]) - int(side[0])) * self.length[n]
            if not np.any(out[:, p]):
                raise ValueError(f"{port.name!r}: no current crosses its edges along direction")
        return out


def build_rwg(mesh: Mesh) -> RWGBasis:
    """Build the basis: an edge shared by ``t`` triangles gets ``t - 1`` functions.

    Pairing one triangle with each of the others spans every current that satisfies
    Kirchhoff's law at the edge, so plates can meet at T and X junctions.
    """
    t = mesh.triangles
    nt = len(t)
    edges = np.sort(np.concatenate([t[:, [1, 2]], t[:, [2, 0]], t[:, [0, 1]]]), axis=1)
    tri = np.tile(np.arange(nt), 3)
    corner = np.repeat(np.arange(3), nt)
    unique, inverse = np.unique(edges, axis=0, return_inverse=True)
    order = np.argsort(inverse.ravel(), kind="stable")
    start = np.searchsorted(inverse.ravel()[order], np.arange(len(unique) + 1))
    pairs, corners, owner = [], [], []
    for e in range(len(unique)):
        members = order[start[e] : start[e + 1]]
        root = members[0]
        for other in members[1:]:
            pairs.append((tri[root], tri[other]))
            corners.append((corner[root], corner[other]))
            owner.append(e)
    edge = unique[np.asarray(owner, dtype=np.int64)].reshape(-1, 2)
    length = np.linalg.norm(mesh.vertices[edge[:, 1]] - mesh.vertices[edge[:, 0]], axis=1)
    return RWGBasis(
        np.asarray(pairs, dtype=np.int64).reshape(-1, 2),
        np.asarray(corners, dtype=np.int64).reshape(-1, 2),
        length,
        edge,
        nt,
    )
