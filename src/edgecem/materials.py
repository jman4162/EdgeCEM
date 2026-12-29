"""Dielectrics whose permittivity depends on frequency, with where the numbers come from.

A material is a table of measured values, or one measured point carried over a stated range by a
causal model. Outside its range it still answers, with the value at the nearest end and an
:class:`~edgecem.results.AccuracyWarning`; the planner refuses to go there.

The built-in entries in :data:`LIBRARY` are published measurements of particular specimens. They
are starting points. A radome is designed with measurements of its own laminate, which
:meth:`Material.from_csv` reads.
"""

from __future__ import annotations

import csv
import itertools
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from edgecem.layers import Layer, LayerStack
from edgecem.problem import LayerSpec
from edgecem.results import AccuracyWarning

_COLUMNS = ["frequency_hz", "eps_r", "loss_tangent"]
_KEYS = ("name", "source", "note", "low_hz", "high_hz", "eps_r_error", "loss_tangent_error")
_MAX_ROWS = 10_000


@dataclass(frozen=True)
class Material:
    """Relative permittivity and loss tangent against frequency.

    Between rows both are interpolated over the logarithm of frequency. With a single row and a
    range wider than that row, the wideband Debye model of Djordjevic and Sarkar carries the row
    over the range: losses that hardly change with frequency then come with the slow fall in
    permittivity that causality demands.

    Parameters
    ----------
    name : str
    frequency_hz, eps_r, loss_tangent : sequence of float
        One row per frequency, in rising order.
    low_hz, high_hz : float, optional
        Range in which to trust it. Default: the ends of the table.
    eps_r_error : float, optional
        Uncertainty of ``eps_r`` as a fraction of it.
    loss_tangent_error : float, optional
        Uncertainty of ``loss_tangent``, as a difference and not a fraction.
    source, note : str
        Where the numbers come from, and what to know before using them.
    """

    name: str
    frequency_hz: tuple[float, ...]
    eps_r: tuple[float, ...]
    loss_tangent: tuple[float, ...]
    low_hz: float
    high_hz: float
    eps_r_error: float | None = None
    loss_tangent_error: float | None = None
    source: str = ""
    note: str = ""

    def __init__(
        self,
        name: str,
        frequency_hz: Sequence[float],
        eps_r: Sequence[float],
        loss_tangent: Sequence[float],
        low_hz: float | None = None,
        high_hz: float | None = None,
        eps_r_error: float | None = None,
        loss_tangent_error: float | None = None,
        source: str = "",
        note: str = "",
    ) -> None:
        """Check the table and store it."""
        f, e, t = (tuple(float(x) for x in c) for c in (frequency_hz, eps_r, loss_tangent))
        if not f or not len(f) == len(e) == len(t):
            raise ValueError(f"material {name!r} needs one eps_r and loss_tangent per frequency")
        if not all(math.isfinite(x) and x > 0 for x in f) or any(
            b <= a for a, b in itertools.pairwise(f)
        ):
            raise ValueError(f"material {name!r} needs positive frequencies in rising order")
        if not all(math.isfinite(x) and x >= 1 for x in e):
            raise ValueError(f"material {name!r} has an eps_r that is not a number of at least 1")
        if not all(math.isfinite(x) and x >= 0 for x in t):
            raise ValueError(f"material {name!r} has a loss_tangent that is not zero or more")
        low, high = f[0] if low_hz is None else low_hz, f[-1] if high_hz is None else high_hz
        if not 0 < low <= f[0] or not f[-1] <= high < math.inf:
            raise ValueError(f"the range of material {name!r} must contain its table")
        for error in (eps_r_error, loss_tangent_error):
            if error is not None and not (math.isfinite(error) and error >= 0):
                raise ValueError(f"material {name!r} has an uncertainty that is not zero or more")
        values = (name, f, e, t, low, high, eps_r_error, loss_tangent_error, source, note)
        for key, value in zip(self.__dataclass_fields__, values, strict=True):
            object.__setattr__(self, key, value)
        if len(f) == 1 and low < high and self._wideband(high)[0] < 1:
            raise ValueError(
                f"material {name!r} would have an eps_r below 1 at {high / 1e9:g} GHz, carried there "
                f"from its one row at {f[0] / 1e9:g} GHz; give more rows, or a lower high_hz"
            )

    def covers(self, frequency: float) -> bool:
        """Whether ``frequency`` lies in the range the numbers were given for."""
        return self.low_hz * (1 - 1e-9) <= frequency <= self.high_hz * (1 + 1e-9)

    def at(self, frequency: float) -> tuple[float, float]:
        """``eps_r`` and ``loss_tangent`` at one frequency in hertz."""
        if not (math.isfinite(frequency) and frequency > 0):
            raise ValueError(f"frequency must be positive and finite, got {frequency!r}")
        if not self.covers(frequency):
            warnings.warn(f"{self.gap(frequency)}; the nearest value is used", AccuracyWarning, 2)
        f = min(max(frequency, self.low_hz), self.high_hz)
        if len(self.frequency_hz) == 1 and self.low_hz < self.high_hz:
            return self._wideband(f)
        x = np.log(self.frequency_hz)
        eps, loss = (np.interp(math.log(f), x, y) for y in (self.eps_r, self.loss_tangent))
        return float(eps), float(loss)

    def gap(self, frequency: float) -> str:
        """Why the material cannot be trusted at ``frequency``."""
        return (
            f"{self.name} is known from {self.low_hz / 1e9:g} to {self.high_hz / 1e9:g} GHz, "
            f"which leaves out {frequency / 1e9:g} GHz"
        )

    def _wideband(self, f: float) -> tuple[float, float]:
        # poles spread evenly over the decades from well below the range to well above it
        low, high = 2 * np.pi * self.low_hz / 1e3, 2 * np.pi * self.high_hz * 1e3

        def shape(at: float) -> complex:
            w = 2j * np.pi * at
            return complex(np.log((high + w) / (low + w)) / np.log(high / low))

        f0, eps0, loss0 = self.frequency_hz[0], self.eps_r[0], self.loss_tangent[0]
        step = eps0 * loss0 / -shape(f0).imag
        eps = eps0 + step * (shape(f) - shape(f0).real)
        return eps.real, -eps.imag / eps.real

    @classmethod
    def from_csv(cls, path: str | Path) -> Material:
        """Read ``frequency_hz,eps_r,loss_tangent`` rows.

        Lines that start with ``#`` may state ``key: value`` for any of name, source, note,
        low_hz, high_hz, eps_r_error (a fraction) and loss_tangent_error (a difference).
        """
        path = Path(path)
        facts: dict[str, Any] = {"name": path.stem}
        rows = []
        with path.open(encoding="utf-8-sig", newline="") as file:
            for number, line in enumerate(file, 1):
                # spreadsheets put quotes around a comment and commas after every short row
                cells = next(csv.reader([line.strip()]), [])
                while cells and not cells[-1].strip():
                    cells.pop()
                if cells and cells[0].startswith("#"):
                    key, colon, value = ",".join(cells)[1:].partition(":")
                    if colon and key.strip() in _KEYS:
                        facts[key.strip()] = value.strip()
                elif cells:
                    rows.append((number, cells))
                if len(rows) > _MAX_ROWS:
                    raise ValueError(f"{path.name} has more than {_MAX_ROWS} rows")
        if not rows or [c.strip() for c in rows[0][1]] != _COLUMNS:
            raise ValueError(f"{path.name} must start with the columns {','.join(_COLUMNS)}")
        table = []
        for number, cells in rows[1:]:
            try:
                one, two, three = (float(c) for c in cells)
            except ValueError as error:
                raise ValueError(f"{path.name} line {number} needs three numbers") from error
            table.append((one, two, three))
        if not table:
            raise ValueError(f"{path.name} has no rows")
        for key in ("low_hz", "high_hz", "eps_r_error", "loss_tangent_error"):
            if key in facts:
                try:
                    facts[key] = float(facts[key])
                except ValueError as error:
                    raise ValueError(f"{path.name}: {key} must be a number") from error
        f, e, t = zip(*table, strict=True)
        return cls(frequency_hz=f, eps_r=e, loss_tangent=t, **facts)

    def to_dict(self) -> dict[str, Any]:
        """Everything about the material, for a report or a results file."""
        return {
            "name": self.name,
            "low_hz": self.low_hz,
            "high_hz": self.high_hz,
            "eps_r_error": self.eps_r_error,
            "loss_tangent_error": self.loss_tangent_error,
            "source": self.source,
            "note": self.note,
            "rows": [
                list(row)
                for row in zip(self.frequency_hz, self.eps_r, self.loss_tangent, strict=True)
            ],
        }


@dataclass(frozen=True)
class MaterialLayer:
    """One layer of a material. It has no permittivity until a frequency is given.

    That is on purpose: code that forgets to ask for one fails, and does not use a wrong value.
    """

    thickness: float
    material: Material
    name: str = ""

    def __post_init__(self) -> None:
        """Reject a thickness that is not a length."""
        if not (math.isfinite(self.thickness) and self.thickness > 0):
            raise ValueError(f"a layer needs finite thickness > 0, got {self.thickness}")

    def at(self, frequency: float) -> Layer:
        """The layer with its constants at one frequency."""
        return Layer(self.thickness, *self.material.at(frequency), self.name or self.material.name)


def material(name: str) -> Material:
    """A material by its name in the library, or from a file whose name ends in ``.csv``."""
    if name.lower().endswith(".csv"):
        return Material.from_csv(name)
    if name not in LIBRARY:
        raise ValueError(
            f"no material {name!r}; have {sorted(LIBRARY)}, or name a .csv file with the columns "
            f"{','.join(_COLUMNS)}"
        )
    return LIBRARY[name]


def wall_of(layers: Sequence[LayerSpec]) -> LayerStack:
    """The wall that a problem's layers describe."""
    out: list[Layer | MaterialLayer] = []
    for x in layers:
        if x.material is not None:
            if x.eps_r is not None or x.loss_tangent is not None:
                raise ValueError(
                    "a layer has either a material or eps_r and loss_tangent, not both"
                )
            out.append(MaterialLayer(x.thickness_m, material(x.material)))
        elif x.eps_r is None:
            raise ValueError("a layer needs eps_r or a material")
        else:
            out.append(Layer(x.thickness_m, x.eps_r, x.loss_tangent or 0.0))
    return LayerStack(out)


def materials_in(stack: LayerStack) -> list[Material]:
    """The materials of a wall, each once. Two that share a name stay apart."""
    return list(dict.fromkeys(x.material for x in stack.layers if isinstance(x, MaterialLayer)))


_NIST = "NIST Technical Note 1520 (Baker-Jarvis et al., 2001), "
_SPECIMEN = "One specimen at room temperature."
_TORAY = (
    "Toray Advanced Composites, 'Low Dielectric Composites for Radomes and Antennas', table of "
    "laminates by band, open resonator (ASTM D2520 method C), azom.com article 7984"
)
_BANDS = (
    "The maker gives one value for each band; it is placed at the band's middle. The errors here are "
    "the largest difference from the maker's focused-beam values in the same bands, not limits the "
    "maker guarantees. Resin content is not given and changes both numbers."
)
_FOAM = (
    "Evonik, 'ROHACELL Dielectric Properties', November 2018; values by Seavey Engineering, report "
    "8867-700"
)
_FOAM_NOTE = (
    "The maker calls these representative values, not a specification. The errors are the largest "
    "difference from TU Darmstadt's values at 10 GHz for the three HF grades. The loss at 2.5 GHz is "
    "an upper limit."
)
_MIDDLE = tuple(
    math.sqrt(a * b) for a, b in ((4e9, 8e9), (8e9, 12e9), (12e9, 26.5e9), (26.5e9, 40e9))
)


def _laminate(
    name: str, eps_r: Sequence[float], loss: Sequence[float], errors: tuple[float, float], what: str
) -> Material:
    note = f"{what}. {_BANDS}"
    return Material(name, _MIDDLE, eps_r, loss, 4e9, 40e9, *errors, source=_TORAY, note=note)


def _foam(name: str, f: Sequence[float], eps_r: Sequence[float], loss: Sequence[float]) -> Material:
    return Material(name, f, eps_r, loss, None, None, 0.01, 0.002, source=_FOAM, note=_FOAM_NOTE)


LIBRARY: dict[str, Material] = {
    m.name: m
    for m in (
        Material(
            "fused_silica",
            (2.03e9, 5.07e9, 8.85e9, 9.64e9, 10e9),
            (3.84, 3.84, 3.827, 3.84, 3.828),
            (4.40e-5, 6.85e-5, 11.9e-5, 1.40e-4, 1.03e-4),
            eps_r_error=0.01,
            loss_tangent_error=1e-4,
            source=_NIST
            + "tables 26 (Corning 7980, specimen 34604) and 32 (Corning 7940, at 10 GHz)",
            note=f"{_SPECIMEN} Dense glass; slip-cast fused silica radomes are porous and lower.",
        ),
        Material(
            "ptfe",
            (1.082e9, 9.816e9, 9.93e9, 10.304e9, 12.727e9),
            (2.06, 2.055, 2.05, 2.05, 2.03),
            (3.0e-4, 2.1e-4, 2.0e-4, 1.61e-4, 1.94e-4),
            eps_r_error=0.025,
            loss_tangent_error=2e-4,
            source=_NIST + "tables 22 and 27",
            note="Specimens of more than one origin. Solid PTFE without glass.",
        ),
        Material(
            "cross_linked_polystyrene",
            (1.032e9, 5.7e9, 9.982e9, 10.214e9),
            (2.56, 2.542, 2.533, 2.53),
            (7e-4, 5.1e-4, 4.2e-4, 4.16e-4),
            eps_r_error=0.02,
            loss_tangent_error=2e-4,
            source=_NIST + "tables 22 (Rexolite) and 27",
            note="Used for lenses and as a reference material.",
        ),
        _laminate(
            "eglass_epoxy",
            (4.61, 4.57, 4.47, 4.50),
            (0.014, 0.015, 0.016, 0.020),
            (0.012, 0.004),
            "BT250E-1 epoxy on 7781 E-glass cloth",
        ),
        _laminate(
            "quartz_epoxy",
            (3.35, 3.34, 3.32, 3.32),
            (0.005, 0.005, 0.005, 0.005),
            (0.004, 0.007),
            "EX-1522 epoxy on 4581 quartz cloth",
        ),
        _laminate(
            "quartz_cyanate",
            (3.26, 3.27, 3.23, 3.24),
            (0.004, 0.004, 0.004, 0.004),
            (0.016, 0.009),
            "BTCy-1A cyanate ester on 4581 quartz cloth",
        ),
        _foam(
            "rohacell_31_hf",
            (2.5e9, 5e9, 10e9, 26.5e9),
            (1.05, 1.04, 1.04, 1.04),
            (0.0002, 0.0016, 0.0017, 0.0106),
        ),
        _foam(
            "rohacell_51_hf",
            (2.5e9, 5e9, 10e9, 26.5e9),
            (1.06, 1.06, 1.07, 1.05),
            (0.0002, 0.0008, 0.0041, 0.0135),
        ),
        # the sheet prints a loss tangent of 1.0155 at 26.5 GHz, which cannot be right, so this stops
        _foam("rohacell_71_hf", (2.5e9, 5e9, 10e9), (1.07, 1.106, 1.09), (0.0002, 0.0016, 0.0038)),
    )
}
