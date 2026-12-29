"""What both the command line and the agent server offer besides planning and running."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from edgecem import planner
from edgecem.layers import LayerStack
from edgecem.materials import LIBRARY, Material, materials_in, wall_of
from edgecem.problem import LayerSpec
from edgecem.tolerance import Tolerance, wall_spread

_MAX_WALL_LAYERS = 100
_MAX_WALL_POINTS = 1000
_MAX_SPREAD = 20_000  # layers x frequencies x angles, each of about 1500 walls: some seconds
_WALL_LOSS_FLOOR = 1e-15  # 300 dB cap so opaque walls stay finite in JSON

EXAMPLE: dict[str, Any] = {
    "frequencies_hz": [10e9],
    "array": {
        "element": {"type": "dipole"},
        "nx": 4,
        "ny": 4,
        "dx_m": 0.015,
        "dy_m": 0.015,
        "z0_ohm": 70.0,
        "ground_spacing_m": 0.0075,
    },
    "radome": {
        "shape": "dome",
        "radius_m": 0.075,
        "layers": [
            {"thickness_m": 0.0009, "eps_r": 4.0, "loss_tangent": 0.01},
            {"thickness_m": 0.0054, "eps_r": 1.1, "loss_tangent": 0.002},
            {"thickness_m": 0.0009, "eps_r": 4.0, "loss_tangent": 0.01},
        ],
    },
    "platform": {
        "shape": "cylinder",
        "radius_m": 0.045,
        "length_m": 0.24,
        "axis": "x",
        "center_m": [0.0, 0.0, -0.075],
    },
    "scan": {"theta_deg": [0, 20, 40], "phi_deg": [0, 90]},
    "accuracy_db": 1.5,
}


def capabilities() -> dict[str, Any]:
    """Solvers with their measured errors, supported shapes, limits and an example."""
    methods = (
        planner.MOM,
        planner.LOCAL_WALL,
        planner.LOCAL_WALL_SMALL,
        planner.LOCAL_WALL_OGIVE,
        planner.SHEET,
        planner.PO,
        planner.PO_OPEN,
    )
    return {
        "methods": [
            {
                "name": m.name,
                "main_beam_error_db": m.error_db,
                "evidence": m.evidence,
                "approximations": list(m.approximations),
                "pointing": m.pointing,
            }
            for m in methods
        ],
        "elements": ["dipole", "vivaldi"],
        "radomes": ["flat", "dome", "ogive"],
        "platforms": ["plate", "box", "cylinder", "sphere", "file"],
        "not_supported": [
            "antennas printed on dielectric substrates",
            "frequency-selective radomes",
            "radome walls that reflect strongly, unless they suit the thin-sheet model",
            "edge diffraction and creeping waves in physical optics",
            "a platform reflecting back into the array, unless it is solved in full",
        ],
        "materials": [
            _facts(m)
            | {"at_middle": dict(zip(("eps_r", "loss_tangent"), m.at(_middle(m)), strict=True))}
            for m in LIBRARY.values()
        ],
        "example_problem": EXAMPLE,
    }


def _facts(m: Material) -> dict[str, Any]:
    """A material without its table, which can be 10,000 rows long."""
    return {k: v for k, v in m.to_dict().items() if k != "rows"}


def brief(summary: dict[str, Any]) -> dict[str, Any]:
    """A run's summary as a reply. The tables of its materials stay in summary.json."""
    materials = [{k: v for k, v in m.items() if k != "rows"} for m in summary["materials"]]
    return {**summary, "materials": materials}


def check_spread(stack: LayerStack, frequencies: int, angles: int) -> None:
    """Refuse to vary a wall so often that nobody would wait for it."""
    if len(stack.layers) * frequencies * angles > _MAX_SPREAD:
        raise ValueError(
            "with a tolerance, layers times frequencies times angles must not exceed "
            f"{_MAX_SPREAD:,}; ask for fewer frequencies or angles"
        )


def _middle(m: Material) -> float:
    return math.sqrt(m.low_hz * m.high_hz)


def wall_response(
    layers: Sequence[LayerSpec],
    frequencies_hz: Sequence[float],
    incidence_deg: Sequence[float],
    tolerance: Tolerance | None = None,
) -> dict[str, Any]:
    """Exact transmission and reflection of a flat layered wall, one row per case.

    With a ``tolerance``, each row also holds the extremes found over walls within it, as the
    ``low`` and ``high`` loss and the lowest and highest change of phase.
    """
    if not layers or len(layers) > _MAX_WALL_LAYERS:
        raise ValueError(f"layers must hold 1 to {_MAX_WALL_LAYERS} entries")
    if not frequencies_hz or len(frequencies_hz) > _MAX_WALL_POINTS:
        raise ValueError(f"frequencies_hz must hold 1 to {_MAX_WALL_POINTS} entries")
    if not all(math.isfinite(f) and f > 0 for f in frequencies_hz):
        raise ValueError("frequencies_hz must be positive and finite")
    if not incidence_deg or len(incidence_deg) > _MAX_WALL_POINTS:
        raise ValueError(f"incidence_deg must hold 1 to {_MAX_WALL_POINTS} entries")
    if not all(math.isfinite(a) and 0 <= a <= 89 for a in incidence_deg):
        raise ValueError("incidence_deg must lie between 0 and 89")
    stack = wall_of(layers)
    if tolerance is not None:
        check_spread(stack, len(frequencies_hz), len(incidence_deg))
    cosines = np.cos(np.radians(incidence_deg))
    rows = []
    for f in frequencies_hz:
        w = stack.response(f, cosines)
        rows += [
            {
                "frequency_hz": f,
                "incidence_deg": float(a),
                "loss_te_db": float(-20 * np.log10(max(float(abs(w.t_te[i])), _WALL_LOSS_FLOOR))),
                "loss_tm_db": float(-20 * np.log10(max(float(abs(w.t_tm[i])), _WALL_LOSS_FLOOR))),
                "reflection_te": float(abs(w.r_te[i])),
                "reflection_tm": float(abs(w.r_tm[i])),
                "insertion_phase_te_deg": float(np.degrees(np.angle(w.t_te[i]))),
                "insertion_phase_tm_deg": float(np.degrees(np.angle(w.t_tm[i]))),
            }
            for i, a in enumerate(incidence_deg)
        ]
    out: dict[str, Any] = {"thickness_m": stack.thickness, "response": rows}
    used = materials_in(stack)
    if used:
        out["materials"] = [_facts(m) for m in used]
        beyond = [m.gap(f) for m in used for f in frequencies_hz if not m.covers(f)]
        if beyond:
            out["status"] = "suspect"
            out["warnings"] = [f"{text}; the nearest value is used" for text in beyond]
    if tolerance is not None:
        for n, f in enumerate(frequencies_hz):
            s = wall_spread(stack, f, cosines, tolerance)
            for i in range(len(incidence_deg)):
                row = rows[n * len(incidence_deg) + i]
                for p, name in enumerate(("te", "tm")):
                    row[f"loss_{name}_low_db"] = float(s.loss_low_db[p, i])
                    row[f"loss_{name}_high_db"] = float(s.loss_high_db[p, i])
                    row[f"phase_change_{name}_low_deg"] = float(np.degrees(s.phase_low[p, i]))
                    row[f"phase_change_{name}_high_deg"] = float(np.degrees(s.phase_high[p, i]))
        out["tolerance"] = {
            "limits": dataclasses.asdict(tolerance),
            "walls_computed": s.walls,
            "meaning": "extremes found when every layer lies anywhere within its limits, "
            "independently of the others; limits left out are those of the material",
            "search": f"{'all' if s.every_corner else 'only part of the'} combinations of the limits, "
            "and walls drawn at random between them",
        }
    return out
