"""A scanned 4 x 4 array behind an A-sandwich ogive radome, with the two-way coupling solved."""

import matplotlib.pyplot as plt
import numpy as np
from _style import BLUE, MUTED, ORANGE, save

from edgecem.array import FiniteArray
from edgecem.constants import C0
from edgecem.layers import Layer, LayerStack
from edgecem.primitives import plate, strip_dipole
from edgecem.radome import Radome, cover

ground = plate(2.2, 2.2, 0.13).translate((0, 0, -0.25))  # lengths in wavelengths
array = FiniteArray.rectangular(strip_dipole(0.46, 0.02, 8), 4, 4, 0.5, 0.5, [ground])
skin, core = Layer(0.03, 4.0, 0.015, "skin"), Layer(0.18, 1.1, 0.002, "core")
wall = LayerStack.a_sandwich(skin, core)
radome = Radome.ogive(wall, base_radius=2.4, length=5.0, max_edge=0.15).translate((0, 0, -0.4))

bare = array.solve(C0, z0=70.0)
covered = cover(bare, radome)
angles = np.arange(0, 61, 5.0)
details = covered.diagnostics.details
print(
    f"array N = {bare.system.basis.n}, wall points {details['radome_points']}, "
    f"passes {details['radome_passes']}, S changed by up to {details['radome_s_change']:.3f}"
)

fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), width_ratios=(0.8, 1, 1, 1))
v = radome.mesh.vertices
order = np.argsort(v[:, 2])
axes[0].plot(np.hypot(v[order, 0], v[order, 1]), v[order, 2], color=MUTED)
axes[0].plot(-np.hypot(v[order, 0], v[order, 1]), v[order, 2], color=MUTED)
axes[0].plot([-1.1, 1.1], [-0.25, -0.25], color=BLUE, linewidth=3)
axes[0].set(title="Section (wavelengths)", aspect="equal")
for phi, name, colour in ((0, "E plane", BLUE), (90, "H plane", ORANGE)):
    report = covered.compare(angles, phi)
    print(
        f"{name}: insertion loss {report.insertion_loss.min():.2f} to "
        f"{report.insertion_loss.max():.2f} dB, boresight error up to "
        f"{np.nanmax(np.abs(report.boresight_error)):.2f} degrees"
    )
    axes[1].plot(angles, report.insertion_loss, color=colour, label=name)
    axes[2].plot(angles, report.boresight_error, color=colour, label=name)
    axes[3].plot(angles, report.worst_vswr_covered, color=colour, label=f"{name}, radome")
    axes[3].plot(angles, report.worst_vswr_bare, ":", color=colour, label=f"{name}, bare")
axes[1].set(title="Insertion loss", ylabel="dB")
axes[2].set(title="Boresight error (trend only)", ylabel="degrees")
axes[3].set(title="Worst active VSWR", ylim=(1, None))
for ax in axes[1:]:
    ax.set_xlabel("scan angle (degrees)")
    ax.set_xticks(range(0, 61, 15))
    ax.legend(fontsize=8)
save(fig, "05_radome_scan")
