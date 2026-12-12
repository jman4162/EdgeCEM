import numpy as np
import pytest

from edgecem.constants import C0, ETA0
from edgecem.mesh import merge
from edgecem.mom import solve_mom
from edgecem.primitives import loaded_patch, plate
from edgecem.ris import FiniteRIS, sheet_impedance_for_phase
from edgecem.sources import PlaneWave, PointSources

F = C0  # one-metre wavelength
GAP = 0.08
REACTANCE = np.concatenate([-np.geomspace(3000, 5, 60), [0], np.geomspace(5, 3000, 60)])


@pytest.fixture(scope="module")
def surface():
    cell = loaded_patch(0.34, 0.3, 0.1)
    ris = FiniteRIS.rectangular(cell, 6, 6, 0.4, 0.4, ground_spacing=GAP, ground_edge=0.11)
    return ris.solve(F)


@pytest.fixture(scope="module")
def lit(surface):
    return surface.illuminate(PlaneWave.arriving_from(0, 0))


@pytest.fixture(scope="module")
def two_bit(lit):
    curve = lit.phase_curve(1j * REACTANCE)
    phase = np.unwrap(np.angle(curve))
    want = phase.max() - 0.05 - np.arange(4) * np.pi / 2
    pick = [int(np.argmin(np.abs(phase - w))) for w in want]
    return 1j * REACTANCE[pick], curve[pick]


def test_bare_conductor_reflects_minus_one():
    ris = FiniteRIS.rectangular(loaded_patch(0.4, 0.4, 0.1), 8, 8, 0.4, 0.4)
    gamma = ris.solve(F).illuminate(PlaneWave.arriving_from(0, 0)).phase_curve([0.0])[0]
    assert gamma == pytest.approx(-1, abs=0.06)


def test_lossless_reactance_sweeps_the_phase_through_most_of_a_turn(lit):
    curve = lit.phase_curve(1j * REACTANCE)
    phase = np.unwrap(np.angle(curve))
    assert np.all(np.diff(phase) < 1e-6)  # monotonic in load reactance
    assert np.degrees(np.ptp(phase)) > 330
    np.testing.assert_allclose(np.abs(curve), 1, atol=0.1)


def test_load_states_match_loads_in_the_full_matrix(surface, lit):
    rng = np.random.default_rng(1)
    z = rng.uniform(0, 5, 36) + 1j * rng.uniform(-300, 300, 36)
    s = surface.system
    p = s.incidence
    full = np.linalg.inv(s.solve(np.eye(s.basis.n, dtype=complex))) + p @ np.diag(z) @ p.T
    z0 = full - p @ np.diag(z) @ p.T
    direct = np.linalg.solve(full, z0 @ lit.shorted)[:, 0]
    np.testing.assert_allclose(lit.currents(z), direct, rtol=1e-7, atol=1e-9 * abs(direct).max())


def test_search_beats_ideal_phases_once_cells_couple(lit, two_bit):
    loads, gamma = two_bit
    gains = []
    for theta, phi in ((20, 0), (40, 0), (60, 0), (40, 90), (40, 45)):
        th, ph = np.radians(theta), np.radians(phi)
        start = lit.nearest_states(lit.ideal_phases(th, ph), loads, gamma)
        found = lit.optimize_states(loads, th, ph, start)
        before = lit.efficiency(loads[start], th, ph)
        after = lit.efficiency(found.loads, th, ph)
        assert np.all(np.diff(found.history) >= -1e-9 * found.history[0])
        assert 10 * np.log10(after / before) == pytest.approx(found.improvement_db, abs=1e-6)
        gains.append(found.improvement_db)
    assert min(gains) >= 0
    assert np.mean(gains) > 0.5


def test_steered_beam_leaves_the_specular_direction(lit, two_bit):
    loads, gamma = two_bit
    th = np.radians(40)
    start = lit.nearest_states(lit.ideal_phases(th, 0), loads, gamma)
    found = lit.optimize_states(loads, th, 0, start)
    angles = np.radians(np.arange(0, 91, 1.0))
    cut = lit.far_field(found.loads, angles, [0]).intensity[:, 0]
    beamwidth = 0.886 / (6 * 0.4 * np.cos(th))  # uniform 2.4-wavelength aperture
    assert abs(angles[np.argmax(cut)] - th) < beamwidth / 4
    assert cut[0] < 0.25 * cut.max()


def test_search_handles_open_and_short_states(lit):
    loads = np.array([0.0, np.inf])
    start = np.zeros(36, dtype=int)
    found = lit.optimize_states(loads, np.radians(30), 0, start)
    ff = lit.far_field(found.loads, [np.radians(30)], [0])
    power = abs(ff.f_theta[0, 0]) ** 2 + abs(ff.f_phi[0, 0]) ** 2
    assert power == pytest.approx(found.history[-1], rel=1e-5)


def test_resistive_loads_absorb_and_reactive_loads_do_not(lit):
    assert np.abs(lit.absorbed_power(np.full(36, 40j))).max() < 1e-15
    assert lit.absorbed_power(np.full(36, 50.0)).min() > 0


def test_near_feed_illumination_and_its_limits(surface):
    feed = PointSources(
        np.array([[0.0, 0.0, 3.0]]), np.array([[[1.0], [0], [0]]]), np.zeros((1, 3, 1))
    )
    lit = surface.illuminate(feed)
    assert np.isfinite(lit.far_field(np.zeros(36), [0.3], [0]).intensity).all()
    with pytest.raises(TypeError, match="plane-wave"):
        lit.phase_curve([0])


def test_sheet_impedance_formula_round_trips():
    phase = np.radians([-150, -60, 10, 90, 170])
    z = sheet_impedance_for_phase(phase, GAP, F)
    ground = 1j * ETA0 * np.tan(2 * np.pi * GAP)
    total = z * ground / (z + ground)
    np.testing.assert_allclose((total - ETA0) / (total + ETA0), np.exp(1j * phase), atol=1e-12)


def test_homogenised_sheet_steers_like_the_discrete_surface():
    """An averaged-impedance metasurface with a phase ramp sends the wave to 30 degrees."""
    sheet = plate(4.0, 2.0, 0.1, "sheet")
    ground = plate(4.0, 2.0, 0.12, "ground").translate((0, 0, -GAP))
    mesh = merge(sheet, ground)
    ramp = -2 * np.pi * np.sin(np.radians(30)) * mesh.centroids[:, 0] + 0.3
    zs = sheet_impedance_for_phase(ramp, GAP, F)
    zs = np.where(mesh.region_mask("sheet"), 1j * np.clip(zs.imag, -5e3, 5e3), 0)
    s = solve_mom(mesh, F, sheet_impedance=zs)
    currents = s.illuminate(PlaneWave.arriving_from(0, 0, 0, 1))[:, 0]
    angles = np.radians(np.arange(-90, 91, 1.0))
    cut = np.array(
        [s.far_field(currents, [abs(a)], [0 if a >= 0 else np.pi]).intensity[0, 0] for a in angles]
    )
    assert abs(np.degrees(angles[np.argmax(cut)]) - 30) < 4
