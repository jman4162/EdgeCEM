"""A 5 x 5 connected Vivaldi array over frequency, scanned from broadside to endfire."""

import matplotlib.pyplot as plt
import numpy as np
from _style import AQUA, BLUE, INK, ORANGE, save

from edgecem.array import FiniteArray
from edgecem.constants import C0
from edgecem.primitives import vivaldi

lam = C0 / 10e9
pitch = lam / 2
element = vivaldi(pitch, 2 * lam, 0.9 * pitch, 0.08 * pitch, 0.14 * lam)
array = FiniteArray.rectangular(element, 5, 5, pitch, pitch).on_ground(0.1 * lam, 0.14 * lam)
angles = np.arange(0, 91, 5.0)
frequencies = np.arange(3e9, 10.1e9, 1e9)
shown = {3e9: BLUE, 6e9: ORANGE, 10e9: AQUA}

fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
matched = {0.0: [], 45.0: [], 60.0: []}
for f in frequencies:
    result = array.solve(f, z0=150.0)
    report = result.scan(angles, 90.0)
    for a, row in matched.items():
        row.append(float(report.accepted_fraction[list(angles).index(a)]))
    print(
        f"{f / 1e9:4.1f} GHz: N {result.diagnostics.unknowns}, broadside "
        f"{report.realized_gain[0]:.1f} dBi (aperture {report.aperture_limit[0]:.1f}), at 60 deg "
        f"{report.realized_gain[12]:.1f} dBi, at 90 deg {report.realized_gain[18]:.1f} dBi"
    )
    if f in shown:
        label, colour = f"{f / 1e9:.0f} GHz", shown[f]
        axes[1].plot(angles, report.realized_gain, color=colour, label=label)
        axes[2].plot(angles, report.beam_theta, color=colour, label=label)
for (a, row), colour in zip(matched.items(), (BLUE, ORANGE, AQUA), strict=True):
    axes[0].plot(frequencies / 1e9, row, "o-", color=colour, label=f"{a:.0f}° scan")
axes[0].set(
    title="Power accepted, H plane scan",
    xlabel="frequency (GHz)",
    ylabel="fraction of incident power",
)
axes[0].set(ylim=(0, 1))
axes[1].set(title="Gain in the commanded direction", xlabel="commanded angle (degrees)")
axes[1].set_ylabel("realized gain (dBi)")
axes[2].plot([0, 90], [0, 90], ":", color=INK, linewidth=1, label="ideal")
axes[2].set(title="Where the beam peaks", xlabel="commanded angle (degrees)")
axes[2].set(ylabel="gain peak (degrees)", ylim=(0, 92))
for ax in axes[1:]:
    ax.set_xticks(range(0, 91, 15))
for ax in axes:
    ax.legend()
save(fig, "03_vivaldi_array")
