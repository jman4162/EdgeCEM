from dataclasses import replace

import numpy as np

from edgecem.mesh import Port
from edgecem.primitives import revolve

HEXAGON_EQUIVALENT_RADIUS = 0.9203  # circular radius with the capacitance of a unit hexagon


def round_wire(length, radius, rings):
    """Capped round wire along z with a centre gap: the geometry NEC2 models."""
    r = radius / HEXAGON_EQUIVALENT_RADIUS
    z = np.linspace(-length / 2, length / 2, rings + 1)
    mesh = revolve([(0, z[0]), *[(r, h) for h in z], (0, z[-1])], max_edge=10.0)
    ring = np.where(np.abs(mesh.vertices[:, 2]) < 1e-12)[0]
    ring = ring[np.argsort(np.arctan2(mesh.vertices[ring, 1], mesh.vertices[ring, 0]))]
    port = Port(np.column_stack([ring, np.roll(ring, -1)]), np.array([0.0, 0.0, 1.0]))
    return replace(mesh, ports=(port,))
