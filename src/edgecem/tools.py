"""What both the command line and the agent server offer besides planning and running."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from edgecem import planner
from edgecem.layers import Layer, LayerStack
from edgecem.problem import LayerSpec

_MAX_WALL_LAYERS = 100
_MAX_WALL_POINTS = 1000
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
        "example_problem": EXAMPLE,
    }


def wall_response(
    layers: Sequence[LayerSpec], frequencies_hz: Sequence[float], incidence_deg: Sequence[float]
) -> dict[str, Any]:
    """Exact transmission and reflection of a flat layered wall, one row per case."""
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
    stack = LayerStack([Layer(x.thickness_m, x.eps_r, x.loss_tangent) for x in layers])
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
    return {"thickness_m": stack.thickness, "response": rows}
