"""Antennas, with or without a radome, mounted near a conducting platform."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from edgecem.array import ArrayBehaviour, ArrayResult, FiniteArray
from edgecem.constants import wavelength
from edgecem.mesh import Mesh, clearance, merge
from edgecem.mom import solve_mom
from edgecem.po import POResult, solve_po
from edgecem.results import AccuracyWarning, ComplexArray, Diagnostics, FloatArray
from edgecem.sources import PointSources


@dataclass(frozen=True)
class InstalledResult(ArrayBehaviour):
    """An antenna together with the physical-optics currents it excites on a platform.

    ``s`` is that of the antenna alone: the platform does not act back on it here.
    ``platform_reaction`` estimates the change in S this leaves out, from the field the platform
    currents send back to the antenna.
    """

    antenna: ArrayBehaviour
    platform: POResult
    platform_reaction: ComplexArray
    report: Diagnostics

    @property
    def array(self) -> FiniteArray:  # type: ignore[override]
        """The installed array."""
        return self.antenna.array

    @property
    def z0(self) -> float:  # type: ignore[override]
        """Reference impedance of the ports."""
        return self.antenna.z0

    @property
    def frequency(self) -> float:
        """Frequency in hertz."""
        return self.antenna.frequency

    @property
    def s(self) -> ComplexArray:
        """Scattering matrix of the antenna without the platform."""
        return self.antenna.s

    @property
    def diagnostics(self) -> Diagnostics:
        """What was solved, how, and what to be careful about."""
        return self.report

    def reaction(self, source: PointSources) -> ComplexArray:
        """Change in S caused by external sources, ignoring the platform between them."""
        return self.antenna.reaction(source)

    def sources(self) -> PointSources:
        """Antenna, radome and platform currents together."""
        return self.antenna.sources() + self.platform.currents


def install(antenna: ArrayBehaviour, platform: Mesh) -> InstalledResult:
    """Add a platform to a solved antenna by one-way physical optics.

    The antenna's exact near field lights the platform, with shadows found by tracing rays
    from each element. Use :func:`solve_installed` instead when the platform touches the
    antenna or is small enough to solve in full.
    """
    lam = wavelength(antenna.frequency)
    notes = []
    gap = clearance(antenna.array.mesh, platform)
    if gap <= 1e-9 * lam:
        raise ValueError(
            "the platform touches the antenna, so current flows between them and physical "
            "optics does not apply; use solve_installed, or leave a gap"
        )
    if gap < 0.25 * lam:
        notes.append(
            f"the platform comes within {gap / lam:.2f} wavelengths of the antenna; physical "
            "optics ignores the strong coupling there"
        )
        warnings.warn(notes[-1], AccuracyWarning, stacklevel=2)
    po = solve_po(platform, antenna.frequency, antenna.sources(), _ray_origins(antenna.array))
    reaction = antenna.reaction(po.currents)
    worst = float(np.abs(reaction).max())
    if worst > 0.1:
        notes.append(
            f"the platform reflects up to |dS| = {worst:.2f} back into the ports, which this "
            "one-way solution leaves out of S"
        )
        warnings.warn(notes[-1], AccuracyWarning, stacklevel=2)
    base = antenna.diagnostics
    report = replace(
        base,
        method=f"{base.method} + one-way PO platform",
        fidelity="hybrid",
        approximations=(
            *base.approximations,
            *po.diagnostics.approximations,
            "the platform does not act back on the antenna, so S is that of the antenna alone",
        ),
        warnings=(*base.warnings, *po.diagnostics.warnings, *notes),
        details={
            **base.details,
            **po.diagnostics.details,
            "platform_lit_fraction": float(po.lit_fraction.mean()),
            "platform_reaction": worst,
        },
    )
    return InstalledResult(antenna, po, reaction, report)


def _ray_origins(array: FiniteArray) -> FloatArray:
    """Where each element's shadow rays start: the middle of the metal around its port.

    This is the port itself for a dipole. A Vivaldi radiates from above its feed, so rays from
    the port would put surfaces near its base in shadow. Every triangle belongs to the nearest
    port, which works for connected elements and for arrays facing any way.
    """
    mesh = array.mesh
    ports = mesh.port_positions
    if len(ports) == 0:
        return ports.copy()
    at_port = np.unique(np.concatenate([p.edges.ravel() for p in mesh.ports]))
    regions = np.unique(mesh.tags[np.any(np.isin(mesh.triangles, at_port), axis=1)])
    element = np.isin(mesh.tags, regions)
    centres, areas = mesh.centroids[element], mesh.areas[element]
    owner = cKDTree(ports).query(centres)[1]
    total = np.bincount(owner, areas, len(ports))
    out: FloatArray = np.column_stack(
        [np.bincount(owner, areas * centres[:, i], len(ports)) / total for i in range(3)]
    )
    return out


def solve_installed(
    array: FiniteArray, platform: Mesh, frequency: float, z0: float = 50.0, **options: Any
) -> ArrayResult:
    """Solve array and platform together by the method of moments.

    This keeps every interaction and is the reference for :func:`install`, at a memory cost
    that grows with the square of the platform's area. The result can be passed to
    ``radome.cover`` for a radome that interacts with both.
    """
    whole = replace(array, mesh=merge(array.mesh, platform))
    return ArrayResult(whole, solve_mom(whole.mesh, frequency, **options), z0)
