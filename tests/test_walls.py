"""The first-order wall operator where the exact answer is known: a tilted flat wall."""

from dataclasses import replace

import numpy as np
import pytest

from edgecem.apertures import Aperture
from edgecem.constants import C0
from edgecem.fixed import aperture_antenna, cover_fixed
from edgecem.layers import Layer, LayerStack
from edgecem.radome import Radome
from edgecem.walls import Slopes, SmoothWall

F = C0  # one metre is one wavelength
FOAM = LayerStack([Layer(1.0, 1.1)])
LAMINATE = LayerStack([Layer(0.5 / np.sqrt(3.2), 3.2)])


def gradient_error(edge):
    """RMS error of the derivative of x y + j z along a dome, away from its rim."""
    dome = Radome.dome(LAMINATE, 3.0, edge).mesh
    x, y, z = dome.centroids.T
    exact = np.stack([y + 0j, x + 0j, 1j + 0 * x], axis=1)
    exact -= dome.normals * np.sum(dome.normals * exact, axis=1, keepdims=True)
    got = Slopes(dome.centroids, dome.normals).gradient((x * y + 1j * z)[:, None])[:, :, 0]
    return np.sqrt(np.mean(np.abs(got - exact)[z > 0.5] ** 2))


def test_derivatives_along_a_surface():
    assert gradient_error(0.2) < 0.02  # of a slope of up to 3
    assert gradient_error(0.1) < 0.55 * gradient_error(0.2)
    dome = Radome.dome(LAMINATE, 3.0, 0.2).mesh
    slopes = Slopes(dome.centroids, dome.normals)
    np.testing.assert_allclose(slopes.divergence(dome.centroids + 0j), 2, rtol=1e-12)
    with pytest.raises(ValueError, match="more than 12 triangles"):
        Slopes(dome.centroids[:10], dome.normals[:10])


@pytest.mark.parametrize("polarization", [0.0, 90.0], ids=["tm", "te"])
@pytest.mark.parametrize(("stack", "most"), [(FOAM, 0.012), (LAMINATE, 0.02)])
def test_a_tilted_flat_wall_multiplies_the_far_field_by_its_transmission(
    stack, most, polarization, monkeypatch
):
    tilt = np.radians(45)
    c, s = np.cos(tilt), np.sin(tilt)
    turn = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    a = aperture_antenna(Aperture.circular(3.0, edge_taper_db=20, polarization_deg=polarization), F)
    panel = Radome.flat(stack, 20.0, 14.0, 0.0, 0.2).mesh  # its edges matter if it is smaller
    panel = replace(panel, vertices=panel.vertices @ turn.T).translate((0, 0, 5.0))
    theta = np.radians(np.arange(-14, 15, 2.0))
    grid = np.abs(theta), np.where(theta >= 0, 0.0, np.pi)
    w, part = a.steering_weights(0, 0), int(polarization == 90)
    exact = stack.response(F, np.cos(theta - tilt))
    exact = exact.t_te if part else exact.t_tm
    # against air of the same thickness, which the wave would have crossed otherwise
    exact = exact * np.exp(2j * np.pi * stack.thickness * np.cos(theta - tilt))
    assert np.abs(exact - 1).min() > 0.2  # the wall does something in every direction

    def error():
        before, after = (
            x.embedded_field(*grid)[:, part] @ w for x in (a, cover_fixed(a, Radome(panel, stack)))
        )
        return np.sqrt(np.mean(np.abs(after / before - exact) ** 2))

    first_order = error()
    monkeypatch.setattr(
        SmoothWall, "respond_to", lambda self, e, h, rays, _: self.respond(e, h, rays, first=True)
    )
    assert first_order < most
    assert first_order < 0.6 * error()  # the locally flat rule
