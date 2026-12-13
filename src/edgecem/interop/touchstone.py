"""Touchstone 1.1 export of S-parameters."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike


def write_touchstone(
    path: str | Path, frequencies: ArrayLike, s: ArrayLike, z0: float = 50.0, comment: str = ""
) -> Path:
    """Write ``s`` with shape (n_frequencies, n_ports, n_ports) as real-imaginary pairs.

    The ``.sNp`` extension is added when missing and must match the port count when given.
    Returns the path written.
    """
    f = np.atleast_1d(np.asarray(frequencies, dtype=float))
    data = np.asarray(s, dtype=complex)
    data = data[None] if data.ndim == 2 else data
    if data.ndim != 3 or data.shape[0] != len(f) or data.shape[1] != data.shape[2]:
        raise ValueError(f"s must have shape (n_frequencies, n, n), got {data.shape}")
    if data.shape[1] < 1:
        raise ValueError("s must have at least one port")
    if not (math.isfinite(z0) and z0 > 0):
        raise ValueError("z0 must be positive and finite")
    if not np.all(np.isfinite(f)) or np.any(f <= 0) or np.any(np.diff(f) <= 0):
        raise ValueError("frequencies must be positive, finite and strictly increasing")
    n = data.shape[1]
    out = Path(path)
    suffix = f".s{n}p"
    if out.suffix.lower() != suffix:
        if re.fullmatch(r"\.s\d+p", out.suffix.lower()):
            raise ValueError(f"{out.name} does not match a {n}-port network ({suffix})")
        out = out.with_name(out.name + suffix)
    lines = [f"! {line}" for line in comment.splitlines()]
    lines.append(f"# Hz S RI R {z0!r}")
    for freq, matrix in zip(f, data, strict=True):
        if n == 2:  # the two-port format alone lists S11 S21 S12 S22
            rows = [matrix.T.ravel()]
        else:
            rows = [row[i : i + 4] for row in matrix for i in range(0, n, 4)]
        for i, row in enumerate(rows):
            pairs = " ".join(f"{float(v.real)!r} {float(v.imag)!r}" for v in row)
            lines.append(f"{float(freq)!r} {pairs}" if i == 0 else f"  {pairs}")
    out.write_text("\n".join(lines) + "\n", encoding="ascii", errors="replace")
    return out
