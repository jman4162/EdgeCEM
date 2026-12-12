import numpy as np
import pytest

from edgecem.constants import C0
from edgecem.layers import Layer, LayerStack

F = 10e9
LAM = C0 / F
COS = np.cos(np.radians([0, 10, 35, 60, 80, 89]))
SANDWICH = LayerStack.a_sandwich(Layer(0.8e-3, 4.1, 0.01), Layer(6e-3, 1.1, 0.002))


def slab(eps, d, cos, tm):
    """Textbook single-slab result from multiple reflections."""
    s2 = 1 - cos**2
    root = np.sqrt(eps - s2 + 0j)
    y0, y1 = (1 / cos, eps / root) if tm else (cos, root)
    r = (y0 - y1) / (y0 + y1)
    p = np.exp(-2j * np.pi / LAM * d * root)
    denominator = 1 - r**2 * p**2
    return (1 - r**2) * p / denominator, r * (1 - p**2) / denominator


@pytest.mark.parametrize("loss", [0, 0.02, 0.5])
def test_single_slab_matches_the_closed_form(loss):
    w = LayerStack([Layer(4.3e-3, 3.2, loss)]).response(F, COS)
    for tm, t, r in ((False, w.t_te, w.r_te), (True, w.t_tm, w.r_tm)):
        want_t, want_r = slab(3.2 * (1 - 1j * loss), 4.3e-3, COS, tm)
        np.testing.assert_allclose(t, want_t, rtol=1e-10)
        np.testing.assert_allclose(r, want_r, rtol=1e-10)


def test_stack_matches_the_abcd_matrix_product():
    w = SANDWICH.response(F, COS)
    for tm, t, r in ((False, w.t_te, w.r_te), (True, w.t_tm, w.r_tm)):
        for n, c in enumerate(COS):
            y0 = 1 / c if tm else c
            m = np.eye(2, dtype=complex)
            for layer in SANDWICH.layers:
                eps = layer.permittivity
                root = np.sqrt(eps - 1 + c**2)
                y = eps / root if tm else root
                b = 2 * np.pi / LAM * layer.thickness * root
                m = m @ np.array([[np.cos(b), 1j * np.sin(b) / y], [1j * y * np.sin(b), np.cos(b)]])
            (a, b), (cc, d) = m
            q = a + b * y0 + cc / y0 + d
            assert t[n] == pytest.approx(2 / q, rel=1e-10)
            assert r[n] == pytest.approx((a + b * y0 - cc / y0 - d) / q, rel=1e-10, abs=1e-12)


def test_lossless_wall_conserves_energy_and_a_lossy_one_absorbs():
    clear = LayerStack([Layer(2e-3, 4), Layer(5e-3, 1.5), Layer(1e-3, 9)]).response(F, COS)
    for t, r in ((clear.t_te, clear.r_te), (clear.t_tm, clear.r_tm)):
        np.testing.assert_allclose(abs(t) ** 2 + abs(r) ** 2, 1, rtol=1e-10)
    lossy = SANDWICH.response(F, COS)
    assert np.all(abs(lossy.t_te) ** 2 + abs(lossy.r_te) ** 2 < 1)


def test_splitting_a_layer_changes_nothing():
    whole = LayerStack([Layer(5e-3, 3, 0.01)]).response(F, COS)
    parts = LayerStack([Layer(d, 3, 0.01) for d in (1e-3, 2.5e-3, 1.5e-3)]).response(F, COS)
    for name in ("t_te", "r_te", "t_tm", "r_tm"):
        np.testing.assert_allclose(getattr(whole, name), getattr(parts, name), rtol=1e-10)


def test_air_layer_only_delays():
    w = LayerStack([Layer(7e-3, 1.0)]).response(F, COS)
    for t, r in ((w.t_te, w.r_te), (w.t_tm, w.r_tm)):
        np.testing.assert_allclose(t, np.exp(-2j * np.pi / LAM * 7e-3 * COS), rtol=1e-10)
        assert np.abs(r).max() < 1e-14


def test_brewster_angle_and_half_wave_wall():
    c = np.cos(np.arctan(2.0))  # eps_r = 4
    assert abs(LayerStack([Layer(3e-3, 4)]).response(F, [c]).r_tm[0]) < 1e-12
    for theta in (0.0, 0.7):
        w = LayerStack.half_wave(F, 4.0, theta=theta).response(F, [np.cos(theta)])
        assert abs(w.r_te[0]) < 1e-12
        assert abs(w.r_tm[0]) < 1e-12


def test_wall_is_reciprocal_but_reflects_differently_from_each_side():
    stack = LayerStack([Layer(1e-3, 4, 0.02), Layer(5e-3, 1.5)])
    a, b = stack.response(F, COS), stack.reversed.response(F, COS)
    np.testing.assert_allclose(a.t_te, b.t_te, rtol=1e-10)
    np.testing.assert_allclose(a.t_tm, b.t_tm, rtol=1e-10)
    assert abs(a.r_te[0] - b.r_te[0]) > 1e-3


def test_thick_lossy_wall_stays_finite():
    w = LayerStack([Layer(5.0, 10, 1.0)]).response(F, COS)
    assert np.all(abs(w.t_te) < 1e-100)
    np.testing.assert_allclose(w.r_te[0], slab(10 - 10j, 5.0, COS, False)[1][0], rtol=1e-10)


def test_bad_inputs_are_rejected():
    for bad in ((0, 2, 0), (1e-3, 0.5, 0), (1e-3, 2, -0.1)):
        with pytest.raises(ValueError, match="a layer needs"):
            Layer(*bad)
    with pytest.raises(ValueError, match="at least one layer"):
        LayerStack([])
    with pytest.raises(ValueError, match="cos_theta"):
        SANDWICH.response(F, [0.0])
