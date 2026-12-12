import json

import numpy as np
import pytest

from edgecem.array import FiniteArray
from edgecem.constants import C0, ETA0
from edgecem.mesh import merge
from edgecem.primitives import ground_plane, plate, strip_dipole, strip_monopole, vivaldi

F = C0
Z0 = 70.0


@pytest.fixture(scope="module")
def dipoles():
    ground = plate(2.0, 2.0, 0.125).translate((0, 0, -0.25))
    a = FiniteArray.rectangular(strip_dipole(0.45, 0.02, 10), 3, 3, 0.5, 0.5, extras=[ground])
    return a.solve(F, Z0)


def test_superposition_of_embedded_patterns_equals_a_direct_solve(dipoles):
    """Drive every port through its source impedance in one solve and compare."""
    th, ph = np.radians([0, 25, 60]), np.radians([0, 45])
    a = dipoles.steering_weights(np.radians(30), np.radians(45))
    sys = dipoles.system
    n = dipoles.array.n_elements
    gap = np.linalg.solve(np.eye(n) + Z0 * sys.y, 2 * np.sqrt(Z0) * a)
    direct = sys.far_field(sys.solve(sys.incidence @ gap[:, None])[:, 0], th, ph)
    summed = dipoles.patterns(th, ph).combine(a)
    np.testing.assert_allclose(summed.f_theta, direct.f_theta, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(summed.f_phi, direct.f_phi, rtol=1e-9, atol=1e-12)


def test_power_is_conserved_for_every_port_and_scanned_beam(dipoles):
    np.testing.assert_allclose(dipoles.system.power_balance(Z0), 1.0, atol=0.01)
    ff = dipoles.far_field(dipoles.steering_weights(0.6, 0.0), [0.6], [0.0])
    assert ff.radiated_power == pytest.approx(ff.accepted_power, rel=0.01)
    assert ff.realized_gain[0, 0] < ff.gain[0, 0]


def test_symmetry_of_the_lattice_shows_up_in_s(dipoles):
    s = np.abs(dipoles.s)
    corners, centre = [0, 2, 6, 8], 4
    np.testing.assert_allclose(s[corners, corners], s[0, 0], rtol=0.01)
    assert abs(s[centre, centre] - s[0, 0]) > 1e-3  # edge elements differ from the middle


def test_scan_report(dipoles):
    r = dipoles.scan([0, 30, 60, 90], phi_deg=90)
    assert abs(r.pointing_error[0]) < 0.3
    # a three-element beam is ~39 deg wide here, so the element pattern pulls it inward
    assert -6 < r.pointing_error[1] < 0
    assert r.realized_gain[0] > r.realized_gain[2] > r.realized_gain[3]
    np.testing.assert_allclose(
        r.accepted_fraction[0],
        1 - np.sum(np.abs(dipoles.s @ dipoles.steering_weights(0, 0)) ** 2),
    )
    assert np.all(r.active_vswr >= 1)
    assert r.grating_lobes.tolist() == [0, 0, 0, 1]
    out = json.loads(json.dumps(r.to_dict()))
    assert len(out["scan"]) == 4


def test_grating_lobes_follow_the_spacing_rule():
    e = strip_dipole(0.3, 0.02, 4)
    # spacing just inside and just outside lambda / (1 + sin 60 deg)
    limit = 1 / (1 + np.sin(np.radians(60)))
    for d, want in ((0.99 * limit, 0), (1.01 * limit, 1)):
        a = FiniteArray.rectangular(e, 1, 3, 0.5, d)
        assert a.grating_lobes(F, np.radians(60), np.pi / 2) == want


def test_isolated_elements_reduce_to_the_array_factor():
    """Far apart, a driven pair follows element pattern times array factor."""
    e = strip_dipole(0.45, 0.01, 10)
    d = 40.0
    pair = FiniteArray.from_positions(e, [(0, 0, 0), (0, d, 0)]).solve(F, Z0)
    one = FiniteArray.from_positions(e, [(0, 0, 0)]).solve(F, Z0)
    th, ph = np.radians([10.0, 20.0]), [np.pi / 2]
    af = 1 + np.exp(2j * np.pi * d * np.sin(th))
    got = pair.patterns(th, ph).combine([1, 1])
    want = one.patterns(th, ph).combine([1]).f_phi[:, 0] * af
    np.testing.assert_allclose(got.f_phi[:, 0], want, rtol=0.02)


def test_local_phase_removes_the_element_position():
    e = strip_dipole(0.45, 0.01, 10)
    offset = np.array([0.7, -1.3, 0.4])
    th, ph = np.radians([5.0, 50.0, 120.0]), np.radians([0.0, 70.0])
    at_origin = FiniteArray.from_positions(e, [(0, 0, 0)]).solve(F, Z0).patterns(th, ph)
    moved = FiniteArray.from_positions(e, [offset]).solve(F, Z0).patterns(th, ph)
    for got, want in zip(moved.local_phase(), (at_origin.f_theta, at_origin.f_phi), strict=True):
        np.testing.assert_allclose(got, want, atol=1e-9 * np.abs(at_origin.f_theta).max())


def test_elements_need_exactly_one_port():
    with pytest.raises(ValueError, match="exactly one port"):
        FiniteArray.from_positions(plate(1, 1, 0.5), [(0, 0, 0)])


def test_dipole_gain_is_about_2_15_dbi():
    r = FiniteArray.from_positions(strip_dipole(0.47, 0.005, 20), [(0, 0, 0)]).solve(F, 72.0)
    ff = r.far_field([1.0], [0.0], [0.0])
    assert 10 * np.log10(ff.gain[0, 0]) == pytest.approx(2.13, abs=0.05)
    assert 4 * np.pi * ff.intensity[0, 0] / 0.5 == pytest.approx(ff.realized_gain[0, 0])
    assert pytest.approx(376.73, abs=0.01) == ETA0


def small_vivaldi(edge=0.12, **kw):
    """Half-wave pitch at the design frequency, where one wavelength is one metre."""
    return vivaldi(pitch=0.5, length=1.5, mouth=0.45, slot=0.04, max_edge=edge, **kw)


def test_vivaldi_impedance_and_pattern_converge_with_the_mesh():
    th = np.radians(np.arange(0, 91, 15))
    s11, gain = [], []
    for edge in (0.12, 0.08, 0.05):
        r = FiniteArray.from_positions(small_vivaldi(edge), [(0, 0, 0)]).solve(F, 150.0)
        assert r.system.power_balance(150.0)[0] == pytest.approx(1, abs=0.01)
        s11.append(r.s[0, 0])
        gain.append(r.far_field([1.0], th, [0, np.pi / 2]).gain)
    assert abs(s11[1] - s11[2]) < abs(s11[0] - s11[2]) + 0.01
    assert abs(s11[1] - s11[2]) < 0.04
    strong = gain[2] > 0.1 * gain[2].max()
    assert np.abs(10 * np.log10(gain[1] / gain[2]))[strong].max() < 0.5


def test_connected_vivaldi_array_radiates_forward_over_a_wide_band():
    a = FiniteArray.rectangular(small_vivaldi(0.14), 3, 3, 0.5, 0.5).on_ground(0.1, 0.14)
    assert a.mesh.n_components == 1
    for f in (0.5 * F, F):
        r = a.solve(f, 150.0)
        scan = r.scan([0, 30], 90)
        assert scan.accepted_fraction.min() > 0.7
        assert scan.realized_gain[0] > scan.aperture_limit[0] - 2.5
        assert abs(scan.pointing_error[0]) < 1


def test_scan_reports_no_beam_rather_than_a_false_angle():
    """Uniformly excited short dipoles have no peak near endfire in the dipole's own plane."""
    r = FiniteArray.rectangular(strip_dipole(0.45, 0.02, 10), 1, 1, 0.5, 0.5).solve(F, Z0)
    s = r.scan([80], 0)
    assert np.isnan(s.beam_theta[0])
    assert s.to_dict()["scan"][0]["beam_theta_deg"] is None


def test_ground_plane_connects_monopoles():
    mono = strip_monopole(0.23, 0.02, 8)
    a = FiniteArray.rectangular(mono, 2, 2, 0.5, 0.5).on_ground(0.3, 0.1)
    assert a.mesh.n_components == 1
    r = a.solve(F, 50.0)
    np.testing.assert_allclose(r.system.power_balance(50.0), 1, atol=0.01)


def test_ground_plane_rejects_elements_it_cannot_connect():
    # a tilted base lies on a cell diagonal; only one of the two diagonals is an edge
    outcomes = []
    for angle in (30, -30):
        tilted = strip_monopole(0.23, 0.2, 8).rotate("z", angle)
        try:
            assert merge(tilted, ground_plane(tilted, 0.3, 0.3)).n_components == 1
            outcomes.append("connected")
        except ValueError:
            outcomes.append("rejected")
    assert sorted(outcomes) == ["connected", "rejected"]
    aligned = strip_monopole(0.23, 0.2, 8)
    assert merge(aligned, ground_plane(aligned, 0.3, 0.1)).n_components == 1
