import numpy as np
import pytest

from edgecem.constants import C0, ETA0
from edgecem.layers import Layer, LayerStack
from edgecem.results import spherical_basis
from edgecem.verify.shell import centred_dipole_impedance_change, dipole_in_shell

F = C0  # one-metre wavelength
K = 2 * np.pi
TH = np.linspace(0.05, np.pi - 0.05, 19)
PH = np.linspace(0.1, 6, 19)


@pytest.mark.parametrize("position", [(0, 0, 0), (0.3, -0.8, 1.1)])
def test_without_a_shell_the_series_gives_a_free_dipole(position):
    p = np.array([1.0, 0.5j, -0.3])
    got = dipole_in_shell(F, 3.0, None, position, p, TH, PH)
    r = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)], 1)
    phase = np.exp(1j * K * r @ np.array(position))
    for f, hat in zip(got, spherical_basis(TH, PH), strict=True):
        np.testing.assert_allclose(f, -1j * K * ETA0 / (4 * np.pi) * phase * (hat @ p), atol=1e-10)


def test_air_shell_changes_nothing():
    air = LayerStack([Layer(0.1, 1.0), Layer(0.2, 1.0)])
    a = dipole_in_shell(F, 2.0, air, (0.5, 0.2, 0.9), (1, 0, 0), TH, PH)
    b = dipole_in_shell(F, 2.0, None, (0.5, 0.2, 0.9), (1, 0, 0), TH, PH)
    np.testing.assert_allclose(a, b, atol=1e-9)
    assert abs(centred_dipole_impedance_change(F, 2.0, air)) < 1e-12


def test_lossless_shell_radiates_the_power_its_impedance_says():
    """Radiated power from the pattern must equal 1 + Re(dZ) from the near field."""
    wall = LayerStack([Layer(0.04, 4.0), Layer(0.1, 1.5), Layer(0.03, 3.0)])
    x, w = np.polynomial.legendre.leggauss(30)
    th = np.arccos(x)
    for radius in (1.0, 1.13, 2.4):
        power = []
        for stack in (wall, None):
            f_t, f_p = dipole_in_shell(F, radius, stack, (0, 0, 0), (0, 0, 1), th, 0 * th)
            power.append(w @ (abs(f_t) ** 2 + abs(f_p) ** 2))
        change = centred_dipole_impedance_change(F, radius, wall)
        assert power[0] / power[1] == pytest.approx(1 + change.real, rel=1e-10)


def test_lossy_shell_radiates_less_than_the_dipole_delivers():
    wall = LayerStack([Layer(0.1, 4.0, 0.05)])
    x, w = np.polynomial.legendre.leggauss(30)
    th = np.arccos(x)
    f = [dipole_in_shell(F, 2.0, s, (0, 0, 0), (0, 0, 1), th, 0 * th)[0] for s in (wall, None)]
    ratio = (w @ abs(f[0]) ** 2) / (w @ abs(f[1]) ** 2)
    assert ratio < 1 + centred_dipole_impedance_change(F, 2.0, wall).real


def test_large_shell_tends_to_the_flat_wall():
    """With the dipole central and the radius large, transmission approaches normal incidence."""
    wall = LayerStack([Layer(0.05, 3.0)])
    t = wall.response(F, [1.0])
    f = dipole_in_shell(F, 400.0, wall, (0, 0, 0), (0, 0, 1), [np.pi / 2], [0.0])[0][0]
    free = dipole_in_shell(F, 400.0, None, (0, 0, 0), (0, 0, 1), [np.pi / 2], [0.0])[0][0]
    gamma = centred_dipole_impedance_change(F, 400.0, wall)
    # the regular wave is half incoming and half outgoing, so the wall sees 1 + gamma / 2
    # arriving and returns gamma / 2
    assert abs((gamma / 2) / (1 + gamma / 2)) == pytest.approx(abs(t.r_te[0]), rel=1e-3)
    assert abs(f / free) == pytest.approx(abs(t.t_te[0] * (1 + gamma / 2)), rel=1e-3)


def test_dipole_must_be_inside():
    with pytest.raises(ValueError, match="inside"):
        dipole_in_shell(F, 1.0, None, (0, 0, 1.0), (1, 0, 0), [0.0], [0.0])
