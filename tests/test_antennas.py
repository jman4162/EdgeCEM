import nec
import numpy as np
import phased_array as pa
import pytest
from shapes import round_wire

from edgecem.constants import C0
from edgecem.mesh import merge
from edgecem.mom import solve_mom
from edgecem.primitives import plate, strip_dipole, strip_monopole
from edgecem.sources import PlaneWave

F = C0  # one-metre wavelength
L = 0.47


def test_round_wire_impedance_matches_nec2():
    want = nec.driven(F, [(0, 0, 0)], L, 0.0005, {0: 1 + 0j}, segments=81)[0]
    got = solve_mom(round_wire(L, 0.0005, 80), F).z_matrix[0, 0]
    assert abs(got - want) < 0.01 * abs(want)


def test_narrow_strip_impedance_matches_nec2():
    want = nec.driven(F, [(0, 0, 0)], L, 0.0005, {0: 1 + 0j})[0]
    got = solve_mom(strip_dipole(L, 0.002, 40), F).z_matrix[0, 0]
    assert abs(got - want) < 0.05 * abs(want)


@pytest.mark.parametrize("d", [0.25, 0.5, 1.0])
def test_mutual_impedance_matches_nec2(d):
    centres = [(0, 0, 0), (0, d, 0)]
    even = nec.driven(F, centres, L, 0.0025, {0: 1 + 0j, 1: 1 + 0j})[0]
    odd = nec.driven(F, centres, L, 0.0025, {0: 1 + 0j, 1: -1 + 0j})[0]
    want = (even - odd) / 2
    e = strip_dipole(L, 0.01, 40)
    got = solve_mom(merge(*[e.translate(c) for c in centres]), F).z_matrix[0, 1]
    assert abs(got - want) < 0.05 * abs(want)


def test_mutual_impedance_approaches_sinusoidal_theory_as_the_strip_narrows():
    want = pa.dipole_mutual_impedance(0.5, 0.0, L, 1.0)
    err = []
    for w in (0.02, 0.005, 0.00125):
        e = strip_dipole(L, w, 40)
        got = solve_mom(merge(e, e.translate((0, 0.5, 0))), F).z_matrix[0, 1]
        err.append(abs(got - want) / abs(want))
    assert err[0] > err[1] > err[2]


def test_lossless_power_balance():
    e = strip_dipole(L, 0.01, 20)
    s = solve_mom(merge(e, e.translate((0.1, 0.3, 0.05)), e.translate((0, 0.7, 0))), F)
    np.testing.assert_allclose(s.power_balance(70.0), 1.0, atol=0.01)


def test_resistive_sheet_absorbs_power():
    s = solve_mom(strip_dipole(L, 0.01, 20), F, sheet_impedance={"element": 1.0})
    assert s.power_balance(70.0)[0] < 0.9


def test_symmetry_plane_leaves_a_dipole_unchanged():
    """A plate across the middle of a dipole lies on an equipotential, so it does nothing.

    The arms meet the plate at four-triangle junctions, which makes this an exact check of
    the junction basis functions and of the port signs there.
    """
    w, h = 0.05, 0.2
    arm = strip_monopole(h, w, 4)
    ground = plate(0.5, 0.5, max_edge=w).translate((w / 2, 0, 0))
    m = merge(ground, arm, arm.rotate("x", 180))
    y = solve_mom(m, F).y
    got = 2 / (y[0, 0] - y[0, 1])
    want = solve_mom(strip_dipole(2 * h, w, 8), F).z_matrix[0, 0]
    assert abs(got - want) < 0.01 * abs(want)


def test_loaded_scatterers_match_nec2():
    centres = [((i - 1) * 0.6, (j - 1) * 0.4, 0) for i in range(3) for j in range(3)]
    loads = {i: [0j, 100j, -100j][i % 3] for i in range(9)}
    theta = np.radians([0, 10, 20, 30])
    want = nec.scattering(F, centres, L, 0.0025, loads, theta)
    s = solve_mom(merge(*[strip_dipole(L, 0.01, 40).translate(c) for c in centres]), F)
    i = s.loaded(s.illuminate(PlaneWave.arriving_from(0, 0)), [loads[n] for n in range(9)])
    ff = s.far_field(i, theta, [0])
    got = 10 * np.log10(8 * np.pi * 376.73 * ff.intensity[:, 0])  # 4 pi |F|^2 / lambda^2
    np.testing.assert_allclose(got, want, atol=0.5)


def test_port_loading_equals_loads_inside_the_matrix():
    """Reducing loads to the ports must match putting them in the full system."""
    e = strip_dipole(L, 0.01, 20)
    m = merge(e, e.translate((0, 0.3, 0)))
    s = solve_mom(m, F)
    load = np.array([30 - 80j, 250j])
    rhs = s.incidence[:, :1].astype(complex)
    got = s.loaded(s.solve(rhs), load)
    rows = np.concatenate([b for _, b in _rows(s)])[np.argsort(_order(s))]
    full = rows + s.incidence @ np.diag(load) @ s.incidence.T
    np.testing.assert_allclose(got, np.linalg.solve(full, rhs), rtol=1e-9, atol=1e-12)


def _rows(s):
    from edgecem.mom import _blocks

    return list(_blocks(s.mesh, s.basis, s.k, None))


def _order(s):
    return np.concatenate([r for r, _ in _rows(s)])


def test_open_short_and_matched_loads():
    s = solve_mom(strip_dipole(L, 0.01, 20), F)
    isc = s.illuminate(PlaneWave.arriving_from(0, 0))
    opened = s.incidence.T @ s.loaded(isc, np.inf)
    np.testing.assert_allclose(opened, 0, atol=1e-12 * np.abs(s.incidence.T @ isc).max())
    np.testing.assert_allclose(s.loaded(isc, 0.0), isc)
    big = s.incidence.T @ s.loaded(isc, 1e12)
    np.testing.assert_allclose(big, 0, atol=1e-8 * np.abs(s.incidence.T @ isc).max())


def test_s_matrix_is_passive_and_consistent_with_z():
    e = strip_dipole(L, 0.01, 20)
    s = solve_mom(merge(e, e.translate((0, 0.3, 0))), F)
    sm, z = s.s_matrix(75.0), s.z_matrix
    eye = np.eye(2)
    np.testing.assert_allclose(sm, (z - 75 * eye) @ np.linalg.inv(z + 75 * eye), atol=1e-10)
    assert np.linalg.norm(sm, 2) < 1


def test_receive_and_transmit_patterns_are_reciprocal():
    """Port current under a plane wave must reproduce the transmit pattern."""
    e = strip_dipole(L, 0.01, 20)
    s = solve_mom(
        merge(e, e.translate((0.2, 0.3, 0.1)), plate(0.6, 0.6, 0.1).translate((0, 0, -0.2))), F
    )
    th, ph = 0.6, 0.9
    tx = s.embedded_patterns([th], [ph], z0=50.0)
    rx = s.loaded(s.illuminate(PlaneWave.arriving_from(th, ph)), 50.0)
    i = (s.incidence.T @ rx)[:, 0]
    # reciprocity: b = sqrt(Z0) i and F / (-j k eta / 4 pi) are the same reaction integral
    want = -1j * s.k * 376.730313 / (4 * np.pi) * 2 * np.sqrt(50.0) * i
    np.testing.assert_allclose(tx.f_theta[:, 0, 0], want, rtol=2e-3)
