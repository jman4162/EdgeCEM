"""Coupling files for OpenSatCom's ``CouplingAwareAntenna``."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from edgecem.constants import ETA0
from edgecem.results import EmbeddedPatterns


def write_npz(path: str | Path, patterns: EmbeddedPatterns, polarization: str = "x") -> Path:
    """Write embedded patterns and S-parameters for ``opensatcom``'s ``load_npz_artifact``.

    OpenSatCom works with one scalar pattern per element, so only the Ludwig-3 co-polar part
    for a reference ``polarization`` of ``"x"`` or ``"y"`` is written. Its patterns are gains
    on accepted power and it multiplies by ``sqrt(1 - |Snn|^2)`` itself; that factor is
    divided out here so that mismatch is counted once.
    """
    if polarization not in ("x", "y"):
        raise ValueError("polarization must be 'x' or 'y'")
    f_theta, f_phi = patterns.local_phase()
    c, s = np.cos(patterns.phi), np.sin(patterns.phi)
    co = f_theta * c - f_phi * s if polarization == "x" else f_theta * s + f_phi * c
    diag = np.abs(np.diagonal(patterns.s))
    if np.any(diag >= 1.0) or not np.all(np.isfinite(diag)):
        raise ValueError("cannot export non-passive or fully reflected ports (|S_nn| >= 1)")
    match = np.sqrt(1 - diag**2)
    out = Path(path)
    out = out if out.suffix == ".npz" else out.with_name(out.name + ".npz")
    np.savez(
        out,
        coupling_matrix=patterns.s,
        element_patterns=np.sqrt(4 * np.pi / ETA0) * co / match[:, None, None],
        theta_grid_deg=np.degrees(patterns.theta),
        phi_grid_deg=np.degrees(patterns.phi),
        freq_hz=np.array(patterns.frequency),
        array_positions_m=patterns.positions,
        metadata_keys=np.array(["source", "pattern_kind", "z0", "polarization"]),
        metadata_values=np.array(["edgecem", "embedded", repr(patterns.z0), polarization]),
    )
    return out
