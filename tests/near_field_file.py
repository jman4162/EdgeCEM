"""A small dish as its near field on a box around it, in the CSV format that problems name."""

import numpy as np

from edgecem.apertures import SUM, Aperture
from edgecem.constants import C0, wavenumber
from edgecem.interop.nearfield import NearField, write_csv
from edgecem.primitives import box

F = 10e9
L = C0 / F


def write_dish(path, change=lambda e, h: (e, h)):
    """Two wavelengths across at 10 GHz, facing +z, with the box half a wavelength away."""
    source = Aperture.circular(2 * L, edge_taper_db=10).sources(F).combine(SUM)
    mesh = box(2.4 * L, 2.4 * L, 1.2 * L, 0.2 * L)
    e, h = source.fields(wavenumber(F), np.ascontiguousarray(mesh.centroids))
    e, h = change(e[:, :, 0], h[:, :, 0])
    return write_csv(path, NearField(F, mesh.centroids, mesh.normals, mesh.areas, e, h))
