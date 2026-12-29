"""Write two small runs, and what Python makes of them, for the viewer's tests.

``web/test/fixture.json`` has an array, and ``web/test/gimbal.json`` a dish on a gimbal.

    uv run python scripts/web_fixture.py

The viewer adds up saved fields in TypeScript. Its tests compare that with the numbers here.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from edgecem import planner
from edgecem.bundle import load_view, plane_beam
from edgecem.constants import C0, ETA0
from edgecem.render import beam_weights, cut_gain
from edgecem.report import Pack
from edgecem.results import ComplexArray, db10, plain

LAM = C0 / 10e9
FOLDER = Path(__file__).resolve().parent.parent / "web" / "test"
STEER = (0.0, 17.0, -42.5)
PROBLEM = {
    "frequencies_hz": [10e9],
    "array": {
        "element": {"type": "dipole"},
        "nx": 3,
        "ny": 2,
        "dx_m": LAM / 2,
        "dy_m": LAM / 2,
        "z0_ohm": 70.0,
        "ground_spacing_m": LAM / 4,
    },
    "radome": {
        "shape": "dome",
        "radius_m": 1.7 * LAM,
        "layers": [{"thickness_m": 0.02 * LAM, "eps_r": 3.0, "loss_tangent": 0.01}],
    },
    "scan": {"theta_deg": [0, 25], "phi_deg": [0, 90]},
    "accuracy_db": 1.5,
}
GIMBAL = {
    "frequencies_hz": [10e9],
    "aperture": {"shape": "circular", "size_x_m": 2 * LAM, "arm_m": 0.2 * LAM},
    "radome": {
        "shape": "ogive",
        "radius_m": 2.1 * LAM,
        "length_m": 4 * LAM,
        "offset_z_m": -0.6 * LAM,
        "layers": [{"thickness_m": 0.02 * LAM, "eps_r": 3.0, "loss_tangent": 0.01}],
    },
    "scan": {"theta_deg": [0, 25], "phi_deg": [0, 90]},
}


def build(problem: dict[str, Any], steer: tuple[float, ...]) -> dict[str, Any]:
    """The payload of a run, thinned out to stay small, and the expected numbers."""
    with tempfile.TemporaryDirectory() as name:
        planner.run(problem, name, fields=True)
        view = load_view(name)
        summary = json.loads((Path(name) / "summary.json").read_text())
    summary.pop("files")
    at = view["frequencies"][0]
    for p in at["patterns"].values():
        p["theta"], p["phi"] = p["theta"][::15], p["phi"][::9]
        p["f_theta"], p["f_phi"] = p["f_theta"][:, ::15, ::9], p["f_phi"][:, ::15, ::9]
        for cut in p["cuts"]:
            cut["theta_deg"] = cut["theta_deg"][::20]
            cut["f_theta"], cut["f_phi"] = cut["f_theta"][:, ::20], cut["f_phi"][:, ::20]
    for plane in at["planes"]:
        plane["a"], plane["b"] = plane["a"][::7], plane["b"][::7]
        plane["basis"] = plane["basis"][:, :, ::7, ::7]
    f = at["frequency_hz"]
    want: dict[str, Any] = {"cuts": [], "patterns": [], "planes": []}
    whole_phi = 90.0 if "beams" in view else 35.0  # an array can be steered between its planes
    for theta in steer:
        for case, p in at["patterns"].items():
            for i, cut in enumerate(p["cuts"]):
                gain = cut_gain(cut, beam_weights(view, p["positions"], f, theta, cut["phi_deg"]))
                want["cuts"].append(
                    {"case": case, "cut": i, "theta": theta, "gain_dbi": gain.tolist()}
                )
            weights = beam_weights(view, p["positions"], f, theta, whole_phi)
            want["patterns"].append(
                {"case": case, "theta": theta, "phi": whole_phi, "gain_dbi": _whole(p, weights)}
            )
        for i, plane in enumerate(at["planes"]):
            if plane.get("theta_deg", theta) != theta:
                continue
            s = plane_beam(plane, f, theta)
            wave = s.wave(0)
            want["planes"].append(
                {
                    "plane": i,
                    "theta": theta,
                    "polarization": s.polarization(0),
                    "wave_re": plain(wave.real.ravel().tolist()),
                    "wave_im": plain(wave.imag.ravel().tolist()),
                    "magnitude": plain(s.magnitude(0).ravel().tolist()),
                }
            )
    pack = Pack()
    run = pack.walk(
        {"name": "fixture", "view": view, "summary": summary, "problem": problem}, {}
    )  # not rounded, so that the comparison tests the arithmetic alone
    data = {
        "kind": "edgecem-payload",
        "version": 1,
        "run": plain(run),
        "explore": None,
        "blobs": {"run": pack.text()},
    }
    return {"payload": data, "expected": want}


def _whole(p: dict[str, Any], a: ComplexArray) -> list[float]:
    power = sum(np.abs(np.tensordot(a, p[k], 1)) ** 2 for k in ("f_theta", "f_phi"))
    out: list[float] = db10(4 * np.pi * power / ETA0).ravel().tolist()
    return out


if __name__ == "__main__":
    for target, problem, steer in (
        (FOLDER / "fixture.json", PROBLEM, STEER),
        (FOLDER / "gimbal.json", GIMBAL, (0.0, 25.0)),
    ):
        target.write_text(json.dumps(build(problem, steer), allow_nan=False) + "\n")
        print(f"wrote {target} ({target.stat().st_size / 1e3:.0f} kB)")
