"""Compare surface currents on a Vivaldi element with Bempp-cl, an independent solver.

Bempp-cl pins old NumPy and Numba versions, so it runs in its own environment:

    uv venv /tmp/bempp --python 3.12
    uv pip install --python /tmp/bempp/bin/python bempp-cl "numpy<2.3" "numba<0.62"
    uv run python scripts/crosscheck_bempp.py export /tmp/vivaldi.npz
    /tmp/bempp/bin/python -W ignore scripts/crosscheck_bempp.py compare /tmp/vivaldi.npz

Both codes solve the same mesh for three plane waves. Bempp uses exp(-j omega t) and a
current scaled by -eta0, so its solution is compared with the conjugate of ours after one
complex scale factor is fitted; the fitted magnitude should come out as 376.73 ohms.
"""

# ruff: noqa: ARG001, B023 - Bempp fixes the callback's signature, and it is compiled as soon as it is defined
import sys

import numpy as np

CASES = [(0.0, 0.0), (0.6, 0.0), (0.6, np.pi / 2)]


def export(path, max_edge=0.06):
    from edgecem.constants import C0
    from edgecem.mesh import Mesh
    from edgecem.mom import solve_mom
    from edgecem.primitives import vivaldi
    from edgecem.sources import PlaneWave

    m = vivaldi(pitch=0.5, length=1.5, mouth=0.45, slot=0.04, max_edge=max_edge)
    t = m.triangles.copy()
    back = m.normals[:, 1] < 0  # Bempp needs consistently oriented triangles
    t[back] = t[back][:, ::-1]
    m = Mesh(m.vertices, t, ports=m.ports)
    s = solve_mom(m, C0)
    out = {"v": m.vertices, "t": t, "centroid": m.centroids, "area": m.areas}
    for n, (th, ph) in enumerate(CASES):
        wave = PlaneWave.arriving_from(th, ph, *((1, 0) if ph == 0 else (0, 1)))
        src = s.sources(s.illuminate(wave))
        moments = src.jdl[:, :, 0].reshape(-1, 3, 3).sum(axis=1)
        out |= {f"j{n}": moments / m.areas[:, None], f"d{n}": wave.direction, f"e{n}": wave.e0}
    np.savez(path, **out)
    print(f"EdgeCEM: {s.basis.n} unknowns, wrote {path}")


def compare(path):
    import bempp_cl.api as bempp

    bempp.DEFAULT_DEVICE_INTERFACE = "numba"
    d = np.load(path)
    k = 2 * np.pi
    grid = bempp.Grid(d["v"].T, d["t"].T.astype(np.uint32))
    rwg = bempp.function_space(grid, "RWG", 0)
    snc = bempp.function_space(grid, "SNC", 0)
    matrix = bempp.as_matrix(
        bempp.operators.boundary.maxwell.electric_field(rwg, rwg, snc, k).weak_form()
    )
    area = d["area"][:, None]
    for n in range(len(CASES)):
        direction, e0 = d[f"d{n}"], d[f"e{n}"].astype(np.complex128)

        @bempp.complex_callable
        def trace(x, normal, index, result):  # compiled on the next line, so late binding is safe
            phase = k * (x[0] * direction[0] + x[1] * direction[1] + x[2] * direction[2])
            result[:] = np.cross(np.exp(1j * phase) * e0, normal.astype(np.complex128))

        rhs = bempp.GridFunction(rwg, fun=trace, dual_space=snc).projections(snc)
        sol = bempp.GridFunction(rwg, coefficients=np.linalg.solve(matrix, rhs))
        theirs = sol.evaluate_on_element_centers().T
        ours = np.conj(d[f"j{n}"])
        scale = np.sum(area * np.conj(ours) * theirs) / np.sum(area * np.abs(ours) ** 2)
        err = np.sum(area * np.abs(theirs / scale - ours) ** 2) / np.sum(area * np.abs(ours) ** 2)
        print(f"wave {n}: scale {abs(scale):.2f} ohm, current difference {100 * err**0.5:.2f}%")


if __name__ == "__main__":
    {"export": export, "compare": compare}[sys.argv[1]](sys.argv[2])
