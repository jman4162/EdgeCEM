"""A sandwich-like wall with a full-wave reference: two impedance sheets with air between.

The moment method solves both curved sheets directly. The radome model sees the exact response
of the same two sheets when flat, so any difference comes from treating the wall as locally flat.
"""

from dataclasses import replace

import numpy as np

from edgecem.array import ArrayResult
from edgecem.constants import ETA0, wavenumber
from edgecem.layers import Layer, LayerStack, WallResponse
from edgecem.mesh import merge
from edgecem.mom import solve_mom
from edgecem.radome import Radome


class TwoSheets(LayerStack):
    """Two skins of thickness ``skin`` and permittivity ``eps_r``, as sheets ``gap`` apart."""

    def __init__(self, eps_r, skin, gap):
        super().__init__([Layer(gap, 1.0)])
        self.contrast = (eps_r - 1) * skin

    @property
    def reversed(self):
        return self

    def response(self, frequency, cos_theta):
        c = np.asarray(cos_theta, dtype=float)
        k = wavenumber(frequency)
        y, phase = 1j * k * self.contrast, k * self.thickness * c
        out = []
        for z in (1 / c, c):  # tangential wave impedance over eta, TE then TM
            a = np.cos(phase) + 1j * z * np.sin(phase) * y
            b = 1j * np.sin(phase)
            d = 2 * y * z * np.cos(phase) + 1j * np.sin(phase) * (1 + (z * y) ** 2)
            q = 2 * a + b + d
            out += [2 / q, (b - d) / q]
        return WallResponse(*out)


def solve_with_two_sheets(array, radome: Radome, frequency, z0):
    """Array and both curved sheets in one matrix."""
    m, wall = radome.mesh, radome.stack
    normal = np.zeros_like(m.vertices)
    for corner in range(3):
        np.add.at(normal, m.triangles[:, corner], m.normals * m.areas[:, None])
    normal *= wall.thickness / 2 / np.linalg.norm(normal, axis=1, keepdims=True)
    sheets = [
        replace(m, vertices=m.vertices + side * normal, regions=(name,))
        for side, name in ((-1, "inner"), (1, "outer"))
    ]
    zs = ETA0 / (1j * wavenumber(frequency) * wall.contrast)
    whole = merge(array.mesh, *sheets)
    system = solve_mom(whole, frequency, sheet_impedance={"inner": zs, "outer": zs})
    return ArrayResult(replace(array, mesh=whole), system, z0)
