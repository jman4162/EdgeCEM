"""Solve apertures behind thick curved walls with Meep, an independent finite-difference solver.

Radome and aperture are symmetric about the axis, so one two-dimensional run in cylindrical
coordinates holds the complete three-dimensional field. Meep is GPL software and runs in its own
environment; only its numbers are kept, in tests/data/meep_radomes.json:

    uv venv /tmp/meep --python 3.12
    uv pip install --python /tmp/meep/bin/python pymeep==1.36.0
    FI_PROVIDER=tcp /tmp/meep/bin/python scripts/crosscheck_meep.py tests/data/meep_radomes.json

Without FI_PROVIDER its MPI library can search for network hardware forever on a Mac.

Lengths are in wavelengths and the speed of light is 1. Closed spherical shells, for which there
is an exact answer, measure the error of the Meep runs themselves.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import meep as mp
import numpy as np

INCH = 0.0254 * 7e9 / 299792458  # in wavelengths at 7 GHz
PUBLISHED = {
    "shape": "ogive", "radius": 5.65 * INCH, "length": 22.3 * INCH, "eps_r": 7.0, "tan": 0.0,
    "at": 5 * INCH, "diameter": 9.1445 * INCH, "taper_db": 0.0, "thickness": 0.3 * INCH,
}  # fmt: skip
PML = 1.0
SPACE = 0.6  # from the radome to the surface where the far field is taken
CASES = {
    "sphere, half-wave": {"shape": "sphere", "radius": 3.0, "eps_r": 3.2, "tan": 0.0},
    "sphere, quarter-wave": {
        "shape": "sphere",
        "radius": 3.0,
        "eps_r": 3.2,
        "tan": 0.0,
        "thickness": 0.25 / math.sqrt(3.2),
    },
    "ogive 2.5 by 5, half-wave": {
        "shape": "ogive", "radius": 2.5, "length": 5.0, "eps_r": 3.2, "tan": 0.0, "at": 0.6,
    },
    "ogive 2.5 by 5, half-wave at the slant": {
        "shape": "ogive", "radius": 2.5, "length": 5.0, "eps_r": 3.2, "tan": 0.0, "at": 0.6,
        "thickness": 0.5 / math.sqrt(3.2 - math.sin(math.radians(60)) ** 2),
    },
    "ogive 2.5 by 5, thin": {
        "shape": "ogive", "radius": 2.5, "length": 5.0, "eps_r": 3.2, "tan": 0.0, "at": 0.6,
        "thickness": 0.05,
    },
    "ogive 2.5 by 3.5, half-wave": {
        "shape": "ogive", "radius": 2.5, "length": 3.5, "eps_r": 3.2, "tan": 0.0, "at": 0.3,
    },
    # as described in tests/data/cannon_jordan_2016.json; two hours for each
    "published ogive without its tip": PUBLISHED,
    "published ogive": PUBLISHED | {"metal": 1.0 * INCH},
}  # fmt: skip


def arc(centre: tuple[float, float], radius: float, start: float, stop: float) -> list[mp.Vector3]:
    """Points on a circle in the (r, z) half-plane."""
    t = np.linspace(start, stop, max(60, int(abs(stop - start) * radius * 60)))
    r = np.maximum(centre[0] + radius * np.cos(t), 0.0)
    return [
        mp.Vector3(float(a), 0, float(b))
        for a, b in zip(r, centre[1] + radius * np.sin(t), strict=True)
    ]


def wall(case: dict) -> tuple[list[mp.Vector3], float, float, float]:
    """Outline of the wall, and its lowest z, highest z and largest r."""
    r, d = case["radius"], case["thickness"]
    if case["shape"] == "sphere":
        out, back = (arc((0, 0), r + s * d / 2, -math.pi / 2, math.pi / 2) for s in (1, -1))
        return out + back[::-1], -r - d / 2, r + d / 2, r + d / 2
    length = case["length"]
    bend = (r**2 + length**2) / (2 * r)  # tangent ogive with this middle surface
    centre = (r - bend, 0.0)
    out, back = (
        arc(centre, bend + s * d / 2, 0, math.acos((bend - r) / (bend + s * d / 2)))
        for s in (1, -1)
    )
    return out + back[::-1], 0.0, out[-1].z, r + d / 2


def pattern(case: dict, covered: bool, resolution: int, theta: np.ndarray) -> np.ndarray:
    """Complex far field in the E plane and the H plane, shape (2, angles)."""
    outline, low, high, wide = wall(case)
    at = case.get("at", 0.0)
    low = min(low, at - 0.5)
    r_box, z_low, z_high = wide + SPACE, low - SPACE, high + SPACE
    size_r, size_z = r_box + SPACE + PML, z_high - z_low + 2 * (SPACE + PML)
    middle = (z_high + z_low) / 2
    up = mp.Vector3(0, 0, middle)
    glass = mp.Medium(epsilon=case["eps_r"], D_conductivity=2 * math.pi * case["tan"])
    geometry = [
        mp.Prism([v - up for v in outline], height=mp.inf, axis=mp.Vector3(0, 1, 0), material=glass)
    ]
    if case.get("metal"):
        start = high - case["metal"]
        cone = [v - up for v in outline[: len(outline) // 2] if v.z >= start]
        cone.append(mp.Vector3(0, 0, cone[0].z))
        geometry.append(mp.Prism(cone, height=mp.inf, axis=mp.Vector3(0, 1, 0), material=mp.metal))
    edge, radius = 10 ** (-case["taper_db"] / 20), case["diameter"] / 2

    def share(p: mp.Vector3) -> float:
        return edge + (1 - edge) * (1 - (p.x / radius) ** 2)

    # E along x across the aperture: J = -E and M = -z x E, here as their parts that turn with
    # exp(i phi); the parts with exp(-i phi) are their mirror image
    pulse = mp.GaussianSource(1.0, fwidth=0.3)
    where = {"center": mp.Vector3(radius / 2, 0, at) - up, "size": mp.Vector3(radius)}
    sources = [
        mp.Source(
            pulse,
            component=c,
            amplitude=a,
            amp_func=lambda p, r0=radius / 2: share(p + mp.Vector3(r0)),
            **where,
        )
        for c, a in ((mp.Er, -0.5), (mp.Ep, -0.5j), (mp.Hr, 0.5j), (mp.Hp, -0.5))
    ]
    sim = mp.Simulation(
        cell_size=mp.Vector3(size_r, 0, size_z),
        dimensions=mp.CYLINDRICAL,
        m=1,
        resolution=resolution,
        boundary_layers=[mp.PML(PML)],
        geometry=geometry if covered else [],
        sources=sources,
        force_complex_fields=True,
    )
    far = sim.add_near2far(
        1.0, 0, 1,
        mp.Near2FarRegion(center=mp.Vector3(r_box / 2, 0, z_high) - up, size=mp.Vector3(r_box)),
        mp.Near2FarRegion(center=mp.Vector3(r_box / 2, 0, z_low) - up, size=mp.Vector3(r_box), weight=-1),
        mp.Near2FarRegion(center=mp.Vector3(r_box, 0, middle) - up, size=mp.Vector3(0, 0, z_high - z_low)),
    )  # fmt: skip
    sim.run(until_after_sources=mp.stop_when_dft_decayed(tol=1e-6))
    distance, out = 1e4, []
    for t in theta:
        p = mp.Vector3(distance * math.sin(t), 0, distance * math.cos(t)) - up
        er, ep, ez = sim.get_farfield(far, p)[:3]
        out.append([er * math.cos(t) - ez * math.sin(t), ep])
    return 2 * distance * np.array(out).T


def main() -> None:
    """Run every case with and without the wall, at two resolutions."""
    path = Path(sys.argv[1])
    only = sys.argv[2] if len(sys.argv) > 2 else ""
    theta = np.arange(0, 61, 1.0)
    done = json.loads(path.read_text()) if path.exists() else {"cases": {}}
    done["about"] = {
        "solver": f"Meep {mp.__version__}, cylindrical coordinates, m = 1",
        "made_by": "scripts/crosscheck_meep.py",
        "units": "lengths in wavelengths; power relative to the peak without the radome",
        "theta_deg": theta.tolist(),
    }
    for name, given in CASES.items():
        if only not in name:
            continue
        case = {
            "diameter": 3.0,
            "taper_db": 10.0,
            "thickness": 0.5 / math.sqrt(given["eps_r"]),
        } | given
        row: dict = {"case": case}
        for resolution in case.pop("resolutions", (60, 120)):
            bare, covered = (
                np.abs(pattern(case, c, resolution, np.radians(theta))) ** 2 for c in (False, True)
            )
            top = bare.max()
            row[f"resolution_{resolution}"] = {
                k: {
                    "e_plane": [float(f"{x:.6g}") for x in p[0] / top],
                    "h_plane": [float(f"{x:.6g}") for x in p[1] / top],
                }
                for k, p in (("bare", bare), ("covered", covered))
            }
            if mp.am_master():
                print(
                    name,
                    resolution,
                    f"loss {10 * math.log10(top / covered.max()):.3f} dB",
                    flush=True,
                )
        done["cases"][name] = row
        if mp.am_master():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(done, indent=1) + "\n")


if __name__ == "__main__":
    main()
