"""A generic aircraft drawn with gmsh and written as a STEP file. Needs ``edgecem[cad]``."""

from pathlib import Path

import gmsh


def write_aircraft(path: Path, length: float) -> None:
    """Fuselage along x with its top at z = 0, straight wings and a fin; ``length`` in metres."""
    u = 1000 * length  # millimetres, the STEP default
    r = 0.09 * u
    gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        parts = [
            occ.addCylinder(-0.35 * u, 0, -r, 0.7 * u, 0, 0, r),
            occ.addSphere(0.35 * u, 0, -r, r),
            occ.addSphere(-0.35 * u, 0, -r, r),
            occ.addBox(-0.1 * u, -0.45 * u, -1.3 * r, 0.16 * u, 0.9 * u, 0.22 * r),
            occ.addBox(-0.43 * u, -0.18 * u, -1.1 * r, 0.1 * u, 0.36 * u, 0.22 * r),
            occ.addBox(-0.43 * u, -0.11 * r, -r, 0.1 * u, 0.22 * r, 0.14 * u + r),
        ]
        occ.fuse([(3, parts[0])], [(3, p) for p in parts[1:]])
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
