"""The full chain from one problem description: array, radome and aircraft.

This is what an agent does through the MCP server. The problem says what is wanted and how
accurate it must be; the planner splits it and picks a solver for each part.
"""

import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _aircraft import write_aircraft
from _picture import draw
from _style import AQUA, BLUE, ORANGE, save

from edgecem.planner import plan, run

lam = 0.0299792458  # 10 GHz
folder = Path(tempfile.mkdtemp())
write_aircraft(folder / "aircraft.step", 12 * lam)
skin = {"thickness_m": 0.03 * lam, "eps_r": 4.0, "loss_tangent": 0.015}
core = {"thickness_m": 0.18 * lam, "eps_r": 1.1, "loss_tangent": 0.002}
problem = {
    "frequencies_hz": [10e9],
    "array": {
        "element": {"type": "dipole"},
        "nx": 4,
        "ny": 4,
        "dx_m": lam / 2,
        "dy_m": lam / 2,
        "z0_ohm": 70.0,
        "ground_spacing_m": lam / 4,
    },
    "radome": {"shape": "dome", "radius_m": 2.4 * lam, "layers": [skin, core, skin]},
    "platform": {
        "shape": "file",
        "path": str(folder / "aircraft.step"),
        "center_m": [0, 0, -0.75 * lam],
    },
    "scan": {"theta_deg": [0, 15, 30, 45, 60], "phi_deg": [0, 90]},
    "accuracy_db": 1.5,
}

chosen = plan(problem)
for choice in (chosen.choice, *chosen.rejected):
    split = {part: method.name for part, method in choice.solvers.items()}
    verdict = "; ".join(choice.objections) or "CHOSEN"
    print(f"{json.dumps(split)}\n    {choice.error_db:.1f} dB, N = {choice.unknowns}: {verdict}")
outcome = run(chosen, folder / "result")
print(f"status {outcome.status}; files {sorted(p.name for p in (folder / 'result').iterdir())}")

installed = outcome.results[0]
covered = installed.antenna
theta = np.radians(np.linspace(-180, 180, 361))
stages = (
    ("array alone", covered.bare, BLUE),
    ("with radome", covered, ORANGE),
    ("on the aircraft", installed, AQUA),
)
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5), sharey=True)
for ax, scan in zip(axes, (0, 45), strict=True):
    weights = covered.bare.steering_weights(np.radians(scan), 0.0)
    for name, stage, colour in stages:
        gain = stage.far_field(weights, theta, [0.0]).realized_gain[:, 0]
        level = 10 * np.log10(np.maximum(gain, 1e-5))
        ax.plot(np.degrees(theta), level, color=colour, label=name)
    ax.axvspan(-180, -90, color="#f3f3f3")
    ax.axvspan(90, 180, color="#f3f3f3")
    ax.set(title=f"Steered to {scan}°", xlabel="angle from the array normal (degrees)")
    ax.set(xlim=(-180, 180), ylim=(-30, 20))
    ax.set_xticks(range(-180, 181, 60))
axes[0].set_ylabel("realized gain (dBi)")
axes[0].legend(loc="upper left", fontsize=8)
axes[1].text(176, 18, "grey: physical optics\nis unreliable here", ha="right", va="top", fontsize=8)
save(fig, "07_installed_array")

weights = installed.steering_weights(np.radians(45), 0.0)
save(
    draw(installed, weights, "4 x 4 array under a radome on an aircraft, beam at 45°"),
    "07_currents",
)
