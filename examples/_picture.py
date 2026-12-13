"""A 3D picture of an installed array, with the aircraft coloured by its surface current."""

import matplotlib.pyplot as plt
import numpy as np
from _style import MUTED, ORANGE
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgba
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from edgecem.installed import InstalledResult

CURRENT = LinearSegmentedColormap.from_list("current", ["#eef2f6", "#9cc3f0", "#257de0", "#0b2f66"])
SPAN_DB = 40


def draw(installed: InstalledResult, weights: np.ndarray, title: str) -> plt.Figure:
    """Aircraft, array and the far half of its radome. Lengths in wavelengths."""
    covered, body = installed.antenna, installed.platform.platform
    lam = 299792458 / installed.frequency
    moments = (installed.platform.currents.jdl @ weights).reshape(body.n_triangles, -1, 3)
    current = np.linalg.norm(moments.sum(axis=1), axis=1) / body.areas
    level = 20 * np.log10(np.maximum(current / current.max(), 1e-6))
    shade = CURRENT(Normalize(-SPAN_DB, 0)(level))
    # a little light from above, so that the shape reads where no current flows
    shade[:, :3] *= (0.82 + 0.18 * np.clip(body.normals @ [0.3, -0.5, 0.81], 0, 1))[:, None]

    wall = covered.radome.mesh
    far_half = wall.centroids[:, 1] > 0
    antenna = covered.bare.array.mesh
    metal = np.tile(to_rgba("#fbd3bd"), (antenna.n_triangles, 1))
    metal[~antenna.region_mask("ground")] = to_rgba(ORANGE)
    parts = (
        (body.corners, shade),
        (antenna.corners, metal),
        (wall.corners[far_half], np.tile((0.45, 0.45, 0.45, 0.16), (far_half.sum(), 1))),
    )
    figure = plt.figure(figsize=(9.5, 4.6), layout="none")
    axes = figure.add_axes((-0.07, -0.3, 1.1, 1.6), projection="3d", computed_zorder=False)
    corners = np.concatenate([c for c, _ in parts]) / lam
    colours = np.concatenate([c for _, c in parts])
    edges = np.where(colours[:, 3:] < 1, 0.0, colours)  # hides the seams between triangles
    faces = Poly3DCollection(corners, facecolors=colours, edgecolors=edges, linewidths=0.3)
    axes.add_collection3d(faces)
    low, high = corners.min(axis=(0, 1)), corners.max(axis=(0, 1))
    axes.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]))
    axes.set_box_aspect(high - low, zoom=1.12)
    axes.view_init(elev=32, azim=-58)
    axes.set_axis_off()
    figure.text(0.02, 0.95, title, fontsize=10)
    figure.text(0.02, 0.905, "orange: dipoles over their ground plane", color=MUTED, fontsize=8)
    figure.text(0.02, 0.865, "grey: far half of the radome", color=MUTED, fontsize=8)
    scale = plt.cm.ScalarMappable(Normalize(-SPAN_DB, 0), CURRENT)
    bar = figure.colorbar(scale, cax=figure.add_axes((0.91, 0.2, 0.013, 0.6)))
    bar.set_label("surface current on the aircraft (dB)", color=MUTED)
    bar.outline.set_visible(False)
    bar.ax.grid(visible=False)
    return figure
