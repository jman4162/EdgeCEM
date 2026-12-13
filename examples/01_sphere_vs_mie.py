"""Bistatic scattering of a metal sphere against the exact Mie series."""

import matplotlib.pyplot as plt
import numpy as np
from _style import BLUE, ORANGE, save

from edgecem.constants import C0, ETA0
from edgecem.mom import solve_mom
from edgecem.primitives import sphere
from edgecem.sources import PlaneWave
from edgecem.verify.sphere import sphere_rcs

ka = 2.0
radius = ka / (2 * np.pi)  # wavelength 1 m
system = solve_mom(sphere(radius, 0.08), C0)
# the wave travels towards -z, so the scattering angle is measured from -z
current = system.illuminate(PlaneWave.arriving_from(0, 0))
angle = np.linspace(0, np.pi, 181)
exact = sphere_rcs(ka, angle)

fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
for ax, phi, reference, name in zip(
    axes, (0, np.pi / 2), exact, ("E plane", "H plane"), strict=True
):
    far = system.far_field(current, np.pi - angle, [phi])
    rcs = 8 * np.pi * ETA0 * far.intensity[:, 0]  # the incident wave is 1 V/m
    error = 10 * np.log10(rcs / reference)
    keep = reference > reference.max() * 1e-3
    print(f"{name}: RMS error {np.sqrt(np.mean(error[keep] ** 2)):.3f} dB, N = {system.basis.n}")
    ax.plot(np.degrees(angle), 10 * np.log10(reference), color=BLUE, label="Mie series")
    ax.plot(np.degrees(angle[::9]), 10 * np.log10(rcs[::9]), "o", color=ORANGE, label="EdgeCEM")
    ax.set(title=name, xlabel="angle from forward (degrees)", xlim=(0, 180))
    ax.set_xticks(range(0, 181, 45))
axes[0].set_ylabel("RCS / wavelength² (dB)")
axes[0].legend()
save(fig, "01_sphere_vs_mie")
