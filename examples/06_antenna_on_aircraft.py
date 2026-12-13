"""A dipole above a generic aircraft: one-way physical optics against full method of moments."""

import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from _aircraft import write_aircraft
from _style import BLUE, ORANGE, save

from edgecem.array import FiniteArray
from edgecem.cad import load_mesh
from edgecem.constants import C0
from edgecem.installed import install, solve_installed
from edgecem.primitives import strip_dipole

with tempfile.TemporaryDirectory() as folder:
    step = Path(folder) / "aircraft.step"
    write_aircraft(step, 8.0)  # eight wavelengths long at 300 MHz
    aircraft = load_mesh(step, max_edge=0.12)

dipole = FiniteArray.from_positions(strip_dipole(0.46, 0.02, 10), [(0.6, 0, 0.5)])
start = time.perf_counter()
fast = install(dipole.solve(C0, z0=70.0), aircraft)
between = time.perf_counter()
full = solve_installed(dipole, aircraft, C0, z0=70.0)
end = time.perf_counter()
print(f"aircraft: {len(aircraft.triangles)} triangles, closed {aircraft.is_closed}")
print(f"PO {between - start:.1f} s; MoM {end - between:.1f} s with N = {full.system.basis.n}")
print(
    f"S11: alone {fast.antenna.s[0, 0]:.3f}, installed (MoM) {full.s[0, 0]:.3f}, "
    f"PO estimate of the change {fast.platform_reaction[0, 0]:.3f}"
)

theta = np.radians(np.linspace(-180, 180, 361))
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for ax, phi, name in zip(
    axes, (0.0, 90.0), ("Along the fuselage", "Across the wings"), strict=True
):
    gain = [r.patterns(theta, [np.radians(phi)]).port(0).realized_gain[:, 0] for r in (full, fast)]
    for g, colour, label in zip(gain, (BLUE, ORANGE), ("full MoM", "one-way PO"), strict=True):
        ax.plot(np.degrees(theta), 10 * np.log10(np.maximum(g, 1e-5)), color=colour, label=label)
    up = (np.abs(theta) < np.radians(75)) & (gain[0] > 0.01 * gain[0].max())
    off = 10 * np.log10(gain[1][up] / gain[0][up])
    below = np.abs(theta) > np.radians(105)
    dark = np.median(np.abs(10 * np.log10(gain[1][below] / gain[0][below])))
    print(
        f"{name}: RMS {np.sqrt(np.mean(off**2)):.2f} dB within 75 degrees of up, "
        f"median {dark:.1f} dB below the aircraft"
    )
    ax.set(title=name, xlabel="angle from straight up (degrees)", xlim=(-180, 180), ylim=(-35, 12))
    ax.set_xticks(range(-180, 181, 60))
axes[0].set_ylabel("realized gain (dBi)")
axes[1].legend(loc="lower right")
save(fig, "06_antenna_on_aircraft")
