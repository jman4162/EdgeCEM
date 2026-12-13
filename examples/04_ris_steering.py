"""A 10 x 10 reconfigurable surface steers a normally incident wave off normal.

Two ways to choose the load states: the textbook phase ramp, which treats each cell on its
own, and a search that uses the computed coupling between cells.
"""

import matplotlib.pyplot as plt
import numpy as np
from _style import BLUE, INK, ORANGE, save

from edgecem.constants import C0, ETA0
from edgecem.primitives import loaded_patch
from edgecem.ris import FiniteRIS
from edgecem.sources import PlaneWave

cell = loaded_patch(0.34, 0.3, 0.1)  # lengths in wavelengths
surface = FiniteRIS.rectangular(cell, 10, 10, 0.4, 0.4, ground_spacing=0.08, ground_edge=0.11)
lit = surface.solve(C0).illuminate(PlaneWave.arriving_from(0, 0))

reactance = np.concatenate([-np.geomspace(3000, 5, 60), [0], np.geomspace(5, 3000, 60)])
curve = lit.phase_curve(1j * reactance)
phase = np.unwrap(np.angle(curve))
targets = phase.max() - 0.05 - np.arange(4) * np.pi / 2
pick = [int(np.argmin(np.abs(phase - t))) for t in targets]
loads, gamma = 1j * reactance[pick], curve[pick]


def choose(target_deg: float, use: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Loads from the ideal phase ramp, and after the search, for one steering angle."""
    theta = np.radians(target_deg)
    start = lit.nearest_states(lit.ideal_phases(theta, 0.0), loads[use], gamma[use])
    return loads[use][start], lit.optimize_states(loads[use], theta, 0.0, start).loads


two_bit, one_bit = [0, 1, 2, 3], [0, 2]
targets = np.arange(10, 71, 5.0)
gain = {}
for name, use in (("1-bit", one_bit), ("2-bit", two_bit)):
    pairs = [choose(t, use) for t in targets]
    directed = [
        [lit.efficiency(z, np.radians(t), 0.0) for z in p]
        for t, p in zip(targets, pairs, strict=True)
    ]
    gain[name] = 10 * np.log10(np.array(directed))
    won = np.diff(gain[name], axis=1)[:, 0]
    print(f"{name}: search gains {won.min():.2f} to {won.max():.2f} dB, mean {won.mean():.2f}")
print(f"phase span {np.degrees(np.ptp(phase)):.0f} degrees")

fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), width_ratios=(1, 1.3, 1.1))
axes[0].plot(reactance, np.degrees(phase), color=BLUE)
axes[0].plot(
    reactance[pick], np.degrees(phase[pick]), "o", color=ORANGE, label="the four 2-bit states"
)
axes[0].set_xscale("symlog", linthresh=50)
axes[0].set(
    title="Reflection phase of the surface", xlabel="load reactance (ohm)", ylabel="phase (degrees)"
)
axes[0].set_xticks([-1000, -100, 0, 100, 1000])
axes[0].legend(loc="lower left")

cut = np.radians(np.linspace(-90, 90, 361))
styles = (("ideal phase ramp", BLUE), ("coupling-aware search", ORANGE))
for z, (name, colour) in zip(choose(40, one_bit), styles, strict=True):
    far = lit.far_field(z, cut, [0.0])
    rcs = 8 * np.pi * ETA0 * far.intensity[:, 0]  # the incident wave is 1 V/m
    axes[1].plot(np.degrees(cut), 10 * np.log10(rcs), color=colour, label=name)
axes[1].axvline(40, color=INK, linewidth=1, linestyle=":")
axes[1].set(title="1-bit surface, target 40° (dotted)", xlabel="theta (degrees)")
axes[1].set(ylabel="RCS (dB re wavelength²)", xlim=(-90, 90), ylim=(0, 42))
axes[1].set_xticks(range(-90, 91, 30))
axes[1].legend(loc="upper left")

for name, line in (("1-bit", "--"), ("2-bit", "-")):
    for column, (how, colour) in enumerate(styles):
        axes[2].plot(targets, gain[name][:, column], line, color=colour, label=f"{name}, {how}")
axes[2].set(title="Field sent to the target", xlabel="target angle (degrees)")
axes[2].set_ylabel("power re a perfect phase ramp (dB)")
axes[2].legend(fontsize=7.5, loc="lower left")
save(fig, "04_ris_steering")
