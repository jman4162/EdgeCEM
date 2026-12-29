"""Still pictures of a finished run, drawn from its ``view.json``.

Every picture carries the run's label: whether its checks passed, the expected error and which
parts are approximate. The label is drawn in the image and stored in the file's metadata.
"""

from __future__ import annotations

import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from edgecem.array import steering_weights
from edgecem.bundle import load_view, plane_beam
from edgecem.constants import ETA0, wavelength
from edgecem.fields import FieldSlice
from edgecem.results import ComplexArray, FloatArray, db10, directions

VIEWS = ("wave", "magnitude", "pattern", "wall")
QUANTITIES = ("incidence", "loss", "phase")
_INK, _MUTED, _GRID = "#191919", "#666666", "#e7e7e7"
_SERIES = {"covered": "#257de0", "bare": "#f47230"}
_NAMES = {"covered": "with radome", "bare": "without radome"}
_CRITICAL = "#dc3c3d"
_HIDDEN = "#c4c4c4"
_RAMP = ("#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e")
_POLES = ("#0e3d7e", "#338ced", "#efefef", "#ec4647", "#8c1d1e")
_FAINT = 0.01  # share of the peak power density below which a wall triangle is left grey


def render(
    folder: str | Path,
    view: str = "wave",
    out: str | Path | None = None,
    *,
    theta_deg: float | None = None,
    phi_deg: float | None = None,
    frequency_hz: float | None = None,
    quantity: str = "incidence",
) -> dict[str, Any]:
    """Draw one view of the run in ``folder`` as a PNG and return its path and label.

    ``out`` defaults to a file in the run folder named after the view, the frequency and the beam.
    The other options are those of :func:`draw`.
    """
    folder = Path(folder)
    data = load_view(folder)
    figure, (theta, phi, frequency) = _draw(data, view, theta_deg, phi_deg, frequency_hz, quantity)
    name = f"{view}_{quantity}" if view == "wall" else view
    path = folder / f"{name}_{frequency / 1e9:g}GHz_theta{theta:g}_phi{phi:g}.png"
    path = path if out is None else Path(out)
    if path.suffix.lower() != ".png":
        raise ValueError(f"pictures are PNG files; {path.name!r} does not end in .png")
    label, checked = _label(data, theta)
    figure.savefig(path, dpi=150, metadata={"Description": label, "Software": "EdgeCEM"})
    return {
        "file": str(path),
        "view": view,
        "theta_deg": theta,
        "phi_deg": phi,
        "frequency_hz": frequency,
        "status": data["status"] if checked else "suspect",
        "label": label,
        "expected_error_db": data["expected_error_db"],
        "failed_checks": data["failed_checks"],
        "notes": data["notes"],
    }


def draw(
    data: dict[str, Any],
    view: str = "wave",
    *,
    theta_deg: float | None = None,
    phi_deg: float | None = None,
    frequency_hz: float | None = None,
    quantity: str = "incidence",
) -> Any:
    """Draw one view of a loaded run as a matplotlib figure.

    Parameters
    ----------
    data : dict
        What :func:`edgecem.bundle.load_view` returned.
    view : {"wave", "magnitude", "pattern", "wall"}
        The wave at one instant, its strength, a cut of the gain, or the radome wall.
    theta_deg, phi_deg : float, optional
        The beam, by default the first one scanned. Any theta will do for an array in a scanned
        phi plane, because its elements are added up. ``"wall"``, and an antenna on a gimbal, need
        a beam that was scanned.
    frequency_hz : float, optional
        By default the first frequency of the run.
    quantity : {"incidence", "loss", "phase"}
        What colours the wall.
    """
    return _draw(data, view, theta_deg, phi_deg, frequency_hz, quantity)[0]


def _draw(
    data: dict[str, Any],
    view: str,
    theta_deg: float | None,
    phi_deg: float | None,
    frequency_hz: float | None,
    quantity: str,
) -> tuple[Any, tuple[float, float, float]]:
    """The figure, and the theta, phi and frequency it shows."""
    try:
        from matplotlib.figure import Figure
    except ImportError as error:
        raise ImportError("pictures need: pip install 'edgecem[plot]'") from error
    if view not in VIEWS:
        raise ValueError(f"no view {view!r}; have {', '.join(VIEWS)}")
    if quantity not in QUANTITIES:
        raise ValueError(f"no wall quantity {quantity!r}; have {', '.join(QUANTITIES)}")
    at = _frequency(data, frequency_hz)
    size = (8, 6) if view == "wall" else (10, 6)
    figure = Figure(figsize=size, layout="constrained", facecolor="white")
    if view == "pattern":
        beam = _draw_pattern(figure, data, at, theta_deg, phi_deg)
    elif view == "wall":
        beam = _draw_wall(figure, data, at, theta_deg, phi_deg, quantity)
    else:
        beam = _draw_plane(figure, data, at, theta_deg, phi_deg, view)
    label, good = _label(data, beam[0])
    aimed = "turned" if "beams" in data else "steered"
    title = f"{at['frequency_hz'] / 1e9:g} GHz, {aimed} to theta {beam[0]:g}, phi {beam[1]:g} deg"
    label = textwrap.fill(label, 12 * size[0], break_long_words=False, break_on_hyphens=False)
    figure.suptitle(title, x=0.01, ha="left", color=_INK, fontsize=12, fontweight="bold")
    figure.supxlabel(
        label,
        x=0.01,
        ha="left",
        fontsize=8.5,
        color=_INK if good else "white",
        bbox=None if good else {"facecolor": _CRITICAL, "edgecolor": "none", "pad": 5},
    )
    return figure, (*beam, float(at["frequency_hz"]))


def _label(data: dict[str, Any], theta: float) -> tuple[str, bool]:
    """What to say next to a beam at ``theta``, and whether it can be relied on."""
    scanned = data["scan"]["theta_deg"]
    low, high = min(scanned), max(scanned)
    if low - 1e-9 <= theta <= high + 1e-9:
        return data["label"], data["status"] == "ok"
    span = f"only {low:g}" if low == high else f"{low:g} to {high:g}"
    beyond = f"NOT CHECKED at theta {theta:g}: this run scanned {span} degrees"
    return f"{beyond}. For the beams it scanned: {data['label']}", False


def _frequency(data: dict[str, Any], wanted: float | None) -> dict[str, Any]:
    rows: list[dict[str, Any]] = data["frequencies"]
    if wanted is None:
        return rows[0]
    for row in rows:
        if abs(row["frequency_hz"] - wanted) <= 1e-6 * row["frequency_hz"]:
            return row
    have = ", ".join(f"{r['frequency_hz'] / 1e9:g} GHz" for r in rows)
    raise ValueError(f"{wanted / 1e9:g} GHz was not solved; have {have}")


def _pick(
    rows: list[dict[str, Any]], theta: float | None, phi: float | None
) -> list[dict[str, Any]]:
    """Every entry for one beam; the first beam that fits what is left open."""

    def close(a: float, b: float | None) -> bool:
        return b is None or abs(a - b) < 1e-6

    for row in rows:
        if close(row["theta_deg"], theta) and close(row["phi_deg"], phi):
            beam = (row["theta_deg"], row["phi_deg"])
            return [r for r in rows if (r["theta_deg"], r["phi_deg"]) == beam]
    first = rows[0]
    ask = (
        f"theta {first['theta_deg'] if theta is None else theta:g}, "
        f"phi {first['phi_deg'] if phi is None else phi:g}"
    )
    beams = dict.fromkeys((r["theta_deg"], r["phi_deg"]) for r in rows)
    have = "; ".join(f"theta {t:g}, phi {p:g}" for t, p in beams)
    raise ValueError(f"no beam at {ask} was saved; have {have}")


def _style(axes: Any) -> None:
    axes.tick_params(colors=_MUTED, labelsize=8, length=0)
    for side in axes.spines.values():
        side.set_visible(False)


def _colormap(colors: tuple[str, ...]) -> Any:
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("edgecem", colors).with_extremes(bad=_HIDDEN)


def _draw_plane(
    figure: Any,
    data: dict[str, Any],
    at: dict[str, Any],
    theta: float | None,
    phi: float | None,
    view: str,
) -> tuple[float, float]:
    if not at["planes"]:
        raise ValueError("this run has no near fields; run it again with --fields")
    planes = _saved_planes(at["planes"], phi)
    if "beams" in data:
        planes = _pick(planes, theta, phi)
        theta = float(planes[0]["theta_deg"])
    theta = _within(data["scan"]["theta_deg"][0] if theta is None else theta)
    slices = [(p["case"], plane_beam(p, at["frequency_hz"], theta)) for p in planes]
    plain = slices[-1][1]  # without the radome if there is one: it sets the scale for both
    size = plain.magnitude(0)[plain.valid]
    pole = plain.polarization(0)
    values: Callable[[FieldSlice], FloatArray]
    if view == "wave":
        top = float(np.percentile(size, 97))
        low, cmap = -top, _colormap(_POLES)
        words = f"electric field at one instant, {pole} (V/m, 0.5 W {_power(data)})"
        values = lambda s: np.real(s.wave(0, pole))
    else:
        top = float(20 * np.log10(np.percentile(size, 99.5)))
        low, cmap = top - 40, _colormap(_RAMP)
        words = f"electric field strength (dB relative to 1 V/m, 0.5 W {_power(data)})"
        values = lambda s: 20 * np.log10(np.maximum(s.magnitude(0), 1e-30))
    scale, unit = (1e3, "mm") if np.ptp(plain.a) < 2 else (1.0, "m")
    panels = figure.subplots(1, len(slices), sharey=True, squeeze=False)[0]
    panels[0].set_ylabel(f"z ({unit})", color=_MUTED, fontsize=9)
    # as tall as the panels need, so that no empty band is left above and below them
    shape = np.ptp(plain.b) / np.ptp(plain.a)
    figure.set_size_inches(10, float(np.clip(8.6 / len(slices) * shape + 1.9, 4, 11)))
    image = None
    for axes, (case, s) in zip(panels, slices, strict=True):
        step = s.spacing / 2
        ends = [s.a[0] - step, s.a[-1] + step, s.b[0] - step, s.b[-1] + step]
        image = axes.imshow(
            np.ma.masked_invalid(values(s)),
            origin="lower",
            extent=[x * scale for x in ends],
            cmap=cmap,
            vmin=low,
            vmax=top,
            interpolation="nearest",
        )
        for name, mesh in data["meshes"].items():
            if name == "array" and "beams" in data:
                shown = mesh["tags"] == _port(data, theta, plain.phi_deg)
                mesh = {**mesh, "triangles": mesh["triangles"][shown]}
            if name != "radome" or case == "covered":
                _outline(axes, mesh, s, scale)
        radome = "radome" in data["meshes"]
        axes.set_title(_NAMES[case] if radome else "", color=_INK, fontsize=10, loc="left")
        axes.set_xlim(ends[0] * scale, ends[1] * scale)
        axes.set_ylim(ends[2] * scale, ends[3] * scale)
        axes.set_xlabel(f"along phi {s.phi_deg:g} deg ({unit})", color=_MUTED, fontsize=9)
        _style(axes)
        _scale_bar(axes, wavelength(at["frequency_hz"]) * scale)
    bar = figure.colorbar(image, ax=panels, extend="both", shrink=0.75, pad=0.01)
    bar.set_label(words, color=_MUTED, fontsize=8.5)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=_MUTED, labelsize=8, length=0)
    margin = max(s.margin for _, s in slices) * scale
    panels[0].annotate(
        f"Grey: no trustworthy field, within {margin:.2g} {unit} of a surface or inside a solid",
        (0, 0),
        xycoords="axes fraction",
        xytext=(0, -44),
        textcoords="offset points",
        color=_MUTED,
        fontsize=8,
    )
    return theta, plain.phi_deg


def _saved_planes(entries: list[dict[str, Any]], phi: float | None) -> list[dict[str, Any]]:
    """The entries of one scan plane, by default the first."""
    phi = entries[0]["phi_deg"] if phi is None else phi
    match = [e for e in entries if abs(e["phi_deg"] - phi) < 1e-6]
    if not match:
        have = ", ".join(f"phi {p:g}" for p in dict.fromkeys(e["phi_deg"] for e in entries))
        raise ValueError(f"nothing was saved in the plane phi {phi:g}; have {have}")
    return match


def _within(theta: float) -> float:
    if not abs(theta) <= 90:
        raise ValueError("theta must lie within 90 degrees")
    return float(theta)


def _outline(axes: Any, mesh: dict[str, Any], s: FieldSlice, scale: float) -> None:
    """Draw where a mesh crosses the plane of a slice."""
    from matplotlib.collections import LineCollection

    u, v = s.u, s.v
    points = np.asarray(mesh["vertices"], dtype=float) - s.origin
    # a tiny shift, so that no vertex lies exactly on the plane
    side = points @ np.cross(u, v) + 1e-7 * float(np.ptp(points))
    flat = np.stack([points @ u, points @ v], axis=1)
    triangles = np.asarray(mesh["triangles"], dtype=np.int64)
    crossing = triangles[np.ptp(np.sign(side[triangles]), axis=1) > 0]
    ends = []
    for tri in crossing:
        cut = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            p, q = tri[i], tri[j]
            if side[p] * side[q] < 0:
                t = side[p] / (side[p] - side[q])
                cut.append((flat[p] + t * (flat[q] - flat[p])) * scale)
        if len(cut) == 2:
            ends.append(cut)
    axes.add_collection(LineCollection(ends, colors=_INK, linewidths=1.2))


def _scale_bar(axes: Any, length: float) -> None:
    low, high = axes.get_xlim()
    bottom, top = axes.get_ylim()
    x, y = low + 0.04 * (high - low), bottom + 0.04 * (top - bottom)
    axes.plot([x, x + length], [y, y], color=_INK, linewidth=2, solid_capstyle="butt")
    axes.text(x, y + 0.015 * (top - bottom), "1 wavelength", color=_INK, fontsize=8)


def _power(data: dict[str, Any]) -> str:
    return "radiated without a radome" if "beams" in data else "incident"


def _port(data: dict[str, Any], theta: float, phi: float) -> int:
    """The port of a beam of an antenna on a gimbal."""
    return int(_pick(data["beams"], theta, phi)[0]["port"])


def _draw_pattern(
    figure: Any, data: dict[str, Any], at: dict[str, Any], theta: float | None, phi: float | None
) -> tuple[float, float]:
    theta = _within(data["scan"]["theta_deg"][0] if theta is None else theta)
    cuts = {case: _saved_planes(p["cuts"], phi)[0] for case, p in at["patterns"].items()}
    phi = float(next(iter(cuts.values()))["phi_deg"])
    axes = figure.subplots()
    peak = -np.inf
    for case, cut in cuts.items():
        pattern = at["patterns"][case]
        weights = beam_weights(data, pattern["positions"], at["frequency_hz"], theta, phi)
        gain = cut_gain(cut, weights)
        peak = max(peak, float(gain.max()))
        name = _NAMES[case] if len(cuts) > 1 else "antenna"
        # dashed and on top, so that both curves can be seen where they agree
        dash = "--" if case == "bare" and len(cuts) > 1 else "-"
        axes.plot(cut["theta_deg"], gain, dash, color=_SERIES[case], linewidth=2, label=name)
    axes.axvline(theta, color=_MUTED, linewidth=0.8, zorder=0)
    axes.annotate(
        "commanded direction",
        (theta, 1),
        xycoords=("data", "axes fraction"),
        xytext=(4, -10),
        textcoords="offset points",
        color=_MUTED,
        fontsize=8,
    )
    axes.set_ylim(peak - 45, peak + 3)
    axes.set_xlim(-180, 180)
    axes.set_xticks(range(-180, 181, 30))
    axes.set_xlabel(f"theta in the phi {phi:g} deg plane (deg)", color=_MUTED, fontsize=9)
    axes.set_ylabel("realized gain (dBi)", color=_MUTED, fontsize=9)
    axes.grid(color=_GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    _style(axes)
    if len(cuts) > 1:
        axes.legend(frameon=False, labelcolor=_INK, fontsize=9, loc="upper right")
    return theta, phi


def beam_weights(
    data: dict[str, Any], positions: FloatArray, frequency: float, theta_deg: float, phi_deg: float
) -> ComplexArray:
    """What drives each port for one beam of a loaded run.

    An array can be steered anywhere. An antenna on a gimbal has only the beams it was solved for.
    """
    if "beams" in data:
        out: ComplexArray = np.zeros(len(positions), dtype=complex)
        out[_port(data, theta_deg, phi_deg)] = 1
        return out
    return steering_weights(positions, frequency, np.radians(theta_deg), np.radians(phi_deg))


def cut_gain(cut: dict[str, Any], weights: ComplexArray) -> FloatArray:
    """Realized gain in dBi along a saved cut for a beam from :func:`beam_weights`."""
    power = np.abs(weights @ cut["f_theta"]) ** 2 + np.abs(weights @ cut["f_phi"]) ** 2
    return db10(4 * np.pi * power / ETA0)  # half a watt arrives at the ports


def _draw_wall(
    figure: Any,
    data: dict[str, Any],
    at: dict[str, Any],
    theta: float | None,
    phi: float | None,
    quantity: str,
) -> tuple[float, float]:
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    if "radome" not in data["meshes"]:
        raise ValueError("this run has no radome")
    if not at["wall_maps"]:
        raise ValueError("this run has no wall maps; scan fewer beams")
    (m,) = _pick(at["wall_maps"], theta, phi)[:1]
    lit = m["power_density"] >= _FAINT * m["power_density"].max()
    if quantity == "phase":
        turn = np.exp(1j * np.radians(m["phase_deg"]))
        mean = np.angle(np.sum(turn * m["power_density"]))
        values = np.degrees(np.angle(turn * np.exp(-1j * mean)))
        reach = max(float(np.abs(values[lit]).max()), 0.1)
        norm, cmap = Normalize(-reach, reach), _colormap(_POLES)
        words = f"phase the wall adds, relative to its mean of {np.degrees(mean):.0f} deg (deg)"
    else:
        key = {"incidence": "incidence_deg", "loss": "loss_db"}[quantity]
        values = m[key]
        norm = Normalize(0, max(float(values[lit].max()), 1e-3))
        cmap = _colormap(_RAMP)
        words = {
            "incidence": "angle of incidence on the wall (deg)",
            "loss": "loss of the wall where the beam meets it (dB)",
        }[quantity]
    mesh = data["meshes"]["radome"]
    scale, unit = (1e3, "mm") if np.ptp(mesh["vertices"]) < 2 else (1.0, "m")
    corners = np.asarray(mesh["vertices"], dtype=float)[mesh["triangles"]] * scale
    colors = np.where(lit[:, None], cmap(norm(values)), np.array([0.86, 0.86, 0.86, 1.0]))
    axes = figure.add_subplot(projection="3d")
    axes.add_collection3d(
        Poly3DCollection(corners, facecolors=colors, edgecolors=colors, linewidths=0.2)
    )
    low, high = corners.min(axis=(0, 1)), corners.max(axis=(0, 1))
    axes.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2] + 1e-9))
    axes.set_box_aspect(np.maximum(high - low, 0.05 * (high - low).max()))
    # look from the side the beam leaves on
    side = 0 if m["theta_deg"] >= 0 else 180
    axes.view_init(elev=30, azim=float(m["phi_deg"]) + side + 40)
    axes.set_axis_off()
    middle, reach = (low + high) / 2, float((high - low).max())
    beam = directions(np.radians(m["theta_deg"]), np.radians(m["phi_deg"]))
    start = middle + (0.62 * reach) * beam
    arrow = 0.22 * reach * beam
    axes.quiver(*start, *arrow, color=_INK, linewidth=1.5, arrow_length_ratio=0.3)
    axes.text(*(start + 1.1 * arrow), "beam", color=_INK, fontsize=9)
    size = " by ".join(f"{x:.3g}" for x in high - low)
    bar = figure.colorbar(ScalarMappable(norm, cmap), ax=axes, shrink=0.7, pad=0.02)
    bar.set_label(words, color=_MUTED, fontsize=9)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=_MUTED, labelsize=8, length=0)
    axes.text2D(
        0,
        0,
        f"Radome {size} {unit}. Grey: under {_FAINT:.0%} of the peak power density arrives here",
        transform=axes.transAxes,
        color=_MUTED,
        fontsize=8,
    )
    return float(m["theta_deg"]), float(m["phi_deg"])
