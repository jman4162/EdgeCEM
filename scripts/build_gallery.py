"""Solve the radomes that the viewer's Explore mode shows, and save them for the package.

    uv run python scripts/build_gallery.py            # writes src/edgecem/web/gallery.json
    uv run python scripts/build_gallery.py --check    # solves two of them again and compares

One array is solved once and then put under every radome with ``edgecem.radome.cover``. Some of
these walls reflect so much that the planner refuses them. They are here because they show what a
bad wall does, and each carries its reason and a wider error.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

import edgecem
from edgecem import planner
from edgecem.constants import C0
from edgecem.fields import field_plane
from edgecem.radome import cover, reflects_too_much
from edgecem.report import Pack
from edgecem.results import AccuracyWarning, plain

TARGET = Path(__file__).resolve().parent.parent / "src" / "edgecem" / "web" / "gallery.json"
F = 10e9
LAM = C0 / F
PHI = 90.0  # the dipoles lie along x, so E points straight across this plane
STEER = list(range(51))
# Error of a quarter-wave shell against the exact series, which docs/validation.md gives as at
# most 1.41 dB. Walls refused for their reflection have no other measurement.
REFUSED_ERROR_DB = 1.5
GLASS = {"eps_r": 4.4, "loss_tangent": 0.015}
FOAM = {"eps_r": 1.1, "loss_tangent": 0.002}
SKIN = 0.75e-3
ARRAY = {
    "element": {"type": "dipole"},
    "nx": 4,
    "ny": 6,
    "dx_m": LAM / 2,
    "dy_m": LAM / 2,
    "z0_ohm": 70.0,
    "ground_spacing_m": LAM / 4,
}
SHAPES: dict[str, dict[str, Any]] = {
    "dome": {"shape": "dome", "radius_m": 2.75 * LAM},
    "nose": {"shape": "ogive", "radius_m": 2.75 * LAM, "length_m": 7.0 * LAM},
}
WINDOWS = {"dome": (-3.9, 3.9, -0.7, 6.1), "nose": (-3.9, 3.9, -0.7, 8.7)}
WALLS = [("solid", 0.75e-3 * i) for i in range(1, 16)] + [
    ("sandwich", 1.5e-3 * i) for i in range(1, 10)
]


def layers(construction: str, thickness: float) -> list[dict[str, float]]:
    """The wall from the antenna side outward."""
    if construction == "solid":
        return [{"thickness_m": thickness, **GLASS}]
    skin = {"thickness_m": SKIN, **GLASS}
    return [skin, {"thickness_m": thickness, **FOAM}, skin]


def problem(shape: str, construction: str, thickness: float) -> dict[str, Any]:
    """What a person would give to ``edgecem run`` for this radome."""
    return {
        "frequencies_hz": [F],
        "array": ARRAY,
        "radome": {**SHAPES[shape], "layers": layers(construction, thickness)},
        "scan": {"theta_deg": [0, STEER[-1]], "phi_deg": [PHI]},
        "accuracy_db": 1.5,
    }


class Bench:
    """The bare array, and the radomes put over it."""

    def __init__(self) -> None:
        """Solve the array."""
        self.pack = Pack()
        self.array = planner.plan(problem("dome", "sandwich", 6e-3)).geometry.array
        assert self.array is not None
        self.bare = self.array.solve(F, ARRAY["z0_ohm"])

    def design(self, shape: str, construction: str, thickness: float) -> dict[str, Any]:
        """Solve one radome and describe it, with what limits the result."""
        plan = planner.plan(problem(shape, construction, thickness))
        radome = plan.geometry.radome
        assert radome is not None
        reason = reflects_too_much(radome.stack, F)
        if (reason is None) != plan.feasible:
            why = [w for c in plan.rejected for w in c.objections]
            raise RuntimeError(f"{shape} {construction} {thickness}: refused for {why}")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", AccuracyWarning)
            result = cover(self.bare, radome)
        said = [str(w.message) for w in caught]
        if plan.choice is not None and said:
            raise RuntimeError(f"a radome the planner accepts gave warnings: {said}")
        report = result.compare(STEER, PHI)
        error = plan.choice.error_db if plan.choice else REFUSED_ERROR_DB
        label = (
            f"approximate: two-way coupled, locally flat wall; expected error {error:g} dB"
            if plan.choice
            else "outside the range where this solver was checked: treat as a sketch, "
            f"possibly wrong by {error:g} dB or more"
        )
        return {
            "shape": shape,
            "construction": construction,
            "thickness_m": thickness,
            "layers": layers(construction, thickness),
            "status": "ok" if plan.choice else "suspect",
            "label": label,
            "expected_error_db": error,
            "approximate": True,
            "failed_checks": [] if reason is None else [reason],
            "plane": self.plane(result, shape, radome),
            "loss_db": np.round(report.insertion_loss, 4).tolist(),
        }

    def plane(self, result: Any, shape: str, radome: Any = None) -> dict[str, Any]:
        """Near fields of one half of the array; the other half is their mirror image."""
        window = [x * LAM for x in WINDOWS[shape]]
        p = field_plane(result, PHI, radome=radome, extent=tuple(window), spacing=LAM / 10)
        across = p.basis @ np.cross(p.v, p.u)
        along = np.linalg.norm(p.basis - across[..., None] * np.cross(p.v, p.u), axis=-1)
        top = np.nanmax(np.abs(across))
        half = len(p.offsets) // 2
        mirrored = across[::-1, :, ::-1]
        if np.nanmax(along) > 0.02 * top or np.nanmax(np.abs(mirrored - across)) > 0.02 * top:
            raise RuntimeError("the field is not symmetric, or does not point across the plane")
        return {
            "phi_deg": PHI,
            "case": "covered" if radome is not None else "bare",
            "a": self.pack.add(p.a),
            "b": self.pack.add(p.b),
            "offsets": self.pack.add(p.offsets),
            "n_ports": p.n_ports,
            "margin_m": p.margin,
            "components": ["across"],
            "mirrored": True,
            "basis": self.pack.add(across[:half, None].astype(np.complex64), bits=8),
        }


def outline(shape: str) -> tuple[Any, Any]:
    """Middle of the wall in the plane, from the rim to the tip, and its outward normals."""
    r = SHAPES[shape]["radius_m"]
    if shape == "dome":
        t = np.linspace(0, np.pi / 2, 61)
        normal = np.column_stack([np.cos(t), np.sin(t)])
        return r * normal, normal
    length = SHAPES[shape]["length_m"]
    rho = (r**2 + length**2) / (2 * r)
    t = np.linspace(0, np.arcsin(length / rho), 61)
    normal = np.column_stack([np.cos(t), np.sin(t)])
    return rho * normal + [r - rho, 0], normal


def build(walls: list[tuple[str, float]], shapes: list[str]) -> tuple[dict[str, Any], Pack]:
    """Solve the given walls on the given shapes."""
    bench = Bench()
    print(f"array solved, {bench.array.mesh.n_triangles} triangles", file=sys.stderr)
    drawn = {}
    for shape in shapes:
        points, normals = outline(shape)
        drawn[shape] = {
            **{k: v for k, v in SHAPES[shape].items() if k != "shape"},
            "outline": bench.pack.add(points),
            "normals": bench.pack.add(normals),
            "bare": bench.plane(bench.bare, shape),
        }
    designs = []
    for shape in shapes:
        for construction, thickness in walls:
            start = time.perf_counter()
            d = bench.design(shape, construction, thickness)
            designs.append(d)
            print(
                f"{shape} {construction} {thickness * 1e3:.2f} mm: {d['status']}, loss "
                f"{d['loss_db'][0]:.2f} dB at 0 and {d['loss_db'][-1]:.2f} dB at {STEER[-1]} "
                f"degrees, {time.perf_counter() - start:.0f} s",
                file=sys.stderr,
            )
    low, high = bench.array.mesh.vertices.min(axis=0), bench.array.mesh.vertices.max(axis=0)
    explore = {
        "frequency_hz": F,
        "software": {
            "edgecem": edgecem.__version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "source": "scripts/build_gallery.py",
        "array": {
            "nx": ARRAY["nx"],
            "ny": ARRAY["ny"],
            "spacing_m": ARRAY["dx_m"],
            "ground_spacing_m": ARRAY["ground_spacing_m"],
            "bounds_m": [low.tolist(), high.tolist()],
        },
        "materials": {"glass": GLASS, "foam": FOAM, "skin_m": SKIN},
        "steer_deg": STEER,
        "shapes": drawn,
        "designs": designs,
    }
    return plain(explore), bench.pack


def check() -> None:
    """Solve two designs again and compare their losses with the saved ones."""
    saved = json.loads(TARGET.read_text())["explore"]["designs"]
    again, _ = build([("solid", 3.75e-3), ("sandwich", 6e-3)], ["dome"])
    for new in again["designs"]:
        key = ("shape", "construction", "thickness_m", "status")
        (old,) = [d for d in saved if all(d[k] == new[k] for k in key)]
        worst = float(np.max(np.abs(np.subtract(old["loss_db"], new["loss_db"]))))
        print(f"{new['construction']} {new['thickness_m'] * 1e3:g} mm: {worst:.1e} dB apart")
        if worst > 1e-3:
            sys.exit("the saved gallery does not match this version of the solver")


def main() -> None:
    """Build or check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        check()
        return
    explore, pack = build(WALLS, ["dome", "nose"])
    text = json.dumps({"explore": explore, "blob": pack.text()}, separators=(",", ":"))
    TARGET.write_text(text + "\n")
    print(f"wrote {TARGET} ({len(text) / 1e6:.2f} MB)", file=sys.stderr)


if __name__ == "__main__":
    main()
