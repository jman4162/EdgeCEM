import numpy as np
import pytest
from scipy.integrate import dblquad

from edgecem import kernels as kn
from edgecem.constants import ETA0

TRI = np.array([[0.0, 0.0, 0.0], [1.0, 0.1, 0.0], [0.2, 0.9, 0.0]])
NORMAL = np.array([0.0, 0.0, 1.0])
AREA = 0.5 * abs(np.cross(TRI[1] - TRI[0], TRI[2] - TRI[0])[2])


def brute(r, f):
    """Adaptive quadrature over TRI in mapped coordinates."""

    def integrand(v, u):
        p = TRI[0] + u * (TRI[1] - TRI[0]) + v * (TRI[2] - TRI[0])
        return f(p) / np.linalg.norm(r - p) * 2 * AREA

    return dblquad(integrand, 0, 1, 0, lambda u: 1 - u, epsabs=1e-10, epsrel=1e-10)[0]


@pytest.mark.parametrize(
    "r",
    [(0.3, 0.3, 0.4), (2.0, -1.0, 0.5), (0.4, 0.3, -0.05), (1.5, 0.15, 0.0), (-0.5, 0.2, 0.0)],
    ids=["above", "far", "close below", "in plane on edge line", "in plane"],
)
def test_static_potentials_match_brute_force(r):
    r = np.array(r)
    got = kn.static_potentials(r, TRI, NORMAL)
    want = [brute(r, f) for f in (lambda p: 1.0, lambda p: p[0], lambda p: p[1], lambda p: p[2])]
    np.testing.assert_allclose(got, want, atol=1e-8)


@pytest.mark.parametrize("eps", [1e-8, 1e-10, 1e-11, 1e-12])
def test_static_potentials_stays_finite_near_edge_interior(eps):
    tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0]])
    r = np.array([0.1, 0.0, eps])
    got = kn.static_potentials(r, tri, NORMAL)
    assert all(np.isfinite(got))
    assert got[0] == pytest.approx(1.3592763, abs=1e-5)


def test_static_self_integral_matches_the_closed_form():
    """Double integral of 1/R over an equilateral triangle: (3 ln 3 / 4... ) via perimeter form."""
    v = np.array([[0, 0, 0], [1, 0, 0], [0.5, np.sqrt(3) / 2, 0]])
    area = np.sqrt(3) / 4
    # Eibert & Hansen (1995): I = -(4 A^2 / 3) sum_i (1 / l_i) ln(1 - 2 l_i / perimeter)
    want = -(4 * area**2 / 3) * 3 * np.log(1 - 2 / 3)
    out = np.zeros(8, complex)
    for level, tol in ((1, 1e-2), (2, 3e-3)):
        kn.pair_moments(1e-9, v, NORMAL, area, v, NORMAL, area, level, out)
        assert out[0].real == pytest.approx(want, rel=tol)


def test_pair_moments_are_symmetric_under_exchange():
    q = TRI + np.array([0.9, 0.2, 0.1])
    a, b = np.zeros(8, complex), np.zeros(8, complex)
    for level in (0, 1, 2):
        kn.pair_moments(3.0, TRI, NORMAL, AREA, q, NORMAL, AREA, level, a)
        kn.pair_moments(3.0, q, NORMAL, AREA, TRI, NORMAL, AREA, level, b)
        np.testing.assert_allclose(a[[0, 7]], b[[0, 7]], rtol=1e-12)
        np.testing.assert_allclose(a[1:4], b[4:7], rtol=1e-12)


def test_near_and_far_quadrature_agree_at_the_switching_distance():
    out = [np.zeros(8, complex) for _ in range(2)]
    q = TRI + np.array([3.1, 0.0, 0.0])
    for level, o in enumerate(out):
        kn.pair_moments(0.6, TRI, NORMAL, AREA, q, NORMAL, AREA, level, o)
    np.testing.assert_allclose(out[0], out[1], rtol=2e-3, atol=1e-3 * abs(out[1]).max())


def hertzian(k, r, theta, il=1.0):
    """Textbook z-directed current element (Balanis 4-8, 4-10)."""
    g = np.exp(-1j * k * r)
    er = ETA0 * il * np.cos(theta) / (2 * np.pi * r**2) * (1 + 1 / (1j * k * r)) * g
    et = 1j * ETA0 * k * il * np.sin(theta) / (4 * np.pi * r)
    et *= (1 + 1 / (1j * k * r) - 1 / (k * r) ** 2) * g
    hp = 1j * k * il * np.sin(theta) / (4 * np.pi * r) * (1 + 1 / (1j * k * r)) * g
    return er, et, hp


@pytest.mark.parametrize("r", [0.05, 0.3, 4.0])
def test_electric_dipole_matches_the_textbook(r):
    k, th = 7.0, 0.7
    obs = r * np.array([[np.sin(th), 0, np.cos(th)]])
    jdl = np.zeros((1, 3, 1), complex)
    jdl[0, 2, 0] = 1.0
    e, h = kn.dipole_fields(k, ETA0, obs, np.zeros((1, 3)), jdl, np.zeros((0, 3, 1), complex))
    er, et, hp = hertzian(k, r, th)
    want_e = er * np.array([np.sin(th), 0, np.cos(th)]) + et * np.array(
        [np.cos(th), 0, -np.sin(th)]
    )
    np.testing.assert_allclose(e[0, :, 0], want_e, rtol=1e-12)
    np.testing.assert_allclose(h[0, :, 0], [0, hp, 0], rtol=1e-12)


def test_magnetic_dipole_is_the_dual():
    k = 5.0
    obs = np.array([[0.3, -0.2, 0.6]])
    v = np.array([0.2 + 1j, -0.5, 0.7]).reshape(1, 3, 1)
    zero = np.zeros((1, 3, 1), complex)
    ej, hj = kn.dipole_fields(k, ETA0, obs, np.zeros((1, 3)), v, zero)
    em, hm = kn.dipole_fields(k, ETA0, obs, np.zeros((1, 3)), zero, v)
    np.testing.assert_allclose(hm, ej / ETA0**2, rtol=1e-12)
    np.testing.assert_allclose(em, -hj, rtol=1e-12)


def test_occlusion():
    tri = np.array([[[-1, -1, 1], [2, -1, 1], [-1, 2, 1]]], float)
    o = np.zeros((3, 3))
    t = np.array([[0, 0, 2], [5, 5, 2], [0, 0, 0.5]], float)
    got = kn.occluded(o, t, tri, np.full(3, -1), 1e-6)
    np.testing.assert_array_equal(got, [True, False, False])
    assert not kn.occluded(o[:1], t[:1], tri, np.array([0]), 1e-6)[0]
