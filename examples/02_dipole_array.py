"""A 5 x 5 dipole array over a finite ground plane: not every element behaves alike."""

import matplotlib.pyplot as plt
import numpy as np
from _style import AQUA, BLUE, MUTED, ORANGE, save

from edgecem.array import FiniteArray
from edgecem.constants import C0
from edgecem.primitives import plate, strip_dipole

ground = plate(3.0, 3.0, 0.13).translate((0, 0, -0.25))  # lengths in wavelengths
array = FiniteArray.rectangular(strip_dipole(0.46, 0.02, 10), 5, 5, 0.5, 0.5, [ground])
result = array.solve(C0, z0=70.0)
print(f"N = {result.system.basis.n}, power balance {result.power_balance().min():.4f}")

order = np.lexsort(array.positions.T)
place = np.round(array.positions[:, :2] / 0.5).astype(int) + 2
index = {(x, y): i for i, (x, y) in enumerate(map(tuple, place))}
picks = {
    "centre": (index[2, 2], BLUE),
    "edge": (index[4, 2], ORANGE),
    "corner": (index[4, 4], AQUA),
}

theta = np.radians(np.linspace(-90, 90, 181))
patterns = result.patterns(theta, [0.0])
reflection = np.abs(result.active_reflection(result.steering_weights(0, 0)))

fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 3.4), width_ratios=(1.5, 1))
for name, (i, colour) in picks.items():
    gain = patterns.port(i).realized_gain[:, 0]
    left.plot(np.degrees(theta), 10 * np.log10(np.maximum(gain, 1e-4)), color=colour, label=name)
left.set(
    title="Embedded element gain, E plane", xlabel="theta (degrees)", ylabel="realized gain (dBi)"
)
left.set(xlim=(-90, 90), ylim=(-20, 10))
left.set_xticks(range(-90, 91, 30))
left.legend(loc="lower center")
grid = np.empty((5, 5))
for (x, y), i in index.items():
    grid[y, x] = reflection[i]
    right.text(x, y, f"{reflection[i]:.2f}", ha="center", va="center", fontsize=8)
right.imshow(grid, origin="lower", cmap="Blues", vmin=0, vmax=2 * grid.max())
right.set(title="Active |reflection| at broadside", xlabel="x (E plane)", ylabel="y")
right.set_xticks([])
right.set_yticks([])
right.grid(False)
right.xaxis.label.set_color(MUTED)
save(fig, "02_dipole_array")
