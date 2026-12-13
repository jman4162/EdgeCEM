from types import SimpleNamespace

import numpy as np
import pytest

from edgecem.array import FiniteArray
from edgecem.constants import C0, ETA0
from edgecem.interop.edgefem import from_huygens_surface
from edgecem.interop.metasurface import lattice, load_states
from edgecem.interop.opensatcom import write_npz
from edgecem.interop.phased_array import element_patterns
from edgecem.interop.touchstone import write_touchstone
from edgecem.primitives import loaded_patch, plate, sphere, strip_dipole
from edgecem.ris import FiniteRIS
from edgecem.sources import PlaneWave

F = C0  # one-metre wavelength
THETA = np.radians(np.arange(0, 181, 2.0))
PHI = np.radians(np.arange(0, 360, 5.0))


@pytest.fixture(scope="module")
def array():
    ground = plate(1.8, 1.8, 0.13).translate((0, 0, -0.25))
    a = FiniteArray.rectangular(strip_dipole(0.45, 0.02, 8), 3, 3, 0.5, 0.5, [ground])
    return a.solve(F, 50.0)  # poorly matched on purpose, so a double-counted mismatch shows


@pytest.fixture(scope="module")
def patterns(array):
    return array.patterns(THETA, PHI)


@pytest.mark.parametrize("n", [1, 2, 3, 6])
def test_touchstone_round_trip_through_phased_array_modeling(tmp_path, n):
    pam = pytest.importorskip("phased_array")
    rng = np.random.default_rng(n)
    f = np.array([1e9, 1.5e9])
    s = rng.normal(size=(2, n, n)) + 1j * rng.normal(size=(2, n, n))
    path = write_touchstone(tmp_path / "net", f, s, 75.0, comment="made by a test")
    assert path.suffix == f".s{n}p"
    back = pam.read_touchstone(path)
    np.testing.assert_allclose(back["frequencies"], f, rtol=1e-12)
    np.testing.assert_array_equal(back["s"], s)
    assert back["z0"] == 75.0


def test_touchstone_rejects_a_wrong_port_count(tmp_path):
    with pytest.raises(ValueError, match="does not match"):
        write_touchstone(tmp_path / "a.s2p", [1e9], np.zeros((1, 3, 3)))
    out = write_touchstone(tmp_path / "antenna.step", [1e9], np.zeros((1, 2, 2)))
    assert out.name == "antenna.step.s2p"


def test_phased_array_modeling_reproduces_the_scanned_gain(array, patterns):
    """Sum the exported patterns the way that package's array factor does."""
    pytest.importorskip("phased_array")
    elements = element_patterns(patterns)
    k = 2 * np.pi
    for th0, ph0 in ((0.0, 0.0), (30.0, 90.0), (50.0, 45.0)):
        th0, ph0 = np.radians(th0), np.radians(ph0)
        a = array.steering_weights(th0, ph0)
        r = np.array([np.sin(th0) * np.cos(ph0), np.sin(th0) * np.sin(ph0), np.cos(th0)])
        phase = np.exp(1j * k * array.array.positions @ r)
        e = sum(
            w * p * np.array(g(np.array([th0]), np.array([ph0])))[:, 0]
            for w, p, g in zip(a, phase, elements, strict=True)
        )
        got = 10 * np.log10(np.sum(np.abs(e) ** 2))
        want = 10 * np.log10(array.far_field(a, [th0], [ph0]).realized_gain[0, 0])
        assert got == pytest.approx(want, abs=0.05)


def test_opensatcom_reads_the_same_gain(array, patterns, tmp_path):
    coupling = pytest.importorskip("opensatcom.antenna.coupling")
    loader = pytest.importorskip("opensatcom.antenna.edgefem_loader")
    data = loader.load_npz_artifact(write_npz(tmp_path / "array", patterns))
    for theta, phi in ((0.0, 0.0), (20.0, 0.0), (35.0, 90.0)):
        antenna = coupling.CouplingAwareAntenna(data, steering_az_deg=phi, steering_el_deg=theta)
        got = float(np.squeeze(antenna.gain_dbi(np.array([theta]), np.array([phi]), F)))
        th, ph = np.radians([theta]), np.radians([phi])
        co, _ = array.far_field(array.steering_weights(th[0], ph[0]), th, ph).co_cross()
        want = 10 * np.log10(4 * np.pi * abs(co[0, 0]) ** 2 / ETA0)
        assert got == pytest.approx(want, abs=0.1)
    bad = patterns.__class__(
        patterns.frequency,
        patterns.theta,
        patterns.phi,
        patterns.f_theta,
        patterns.f_phi,
        patterns.positions,
        np.eye(patterns.n_ports, dtype=complex) * 1.1,
        patterns.z0,
    )
    with pytest.raises(ValueError, match="non-passive"):
        write_npz(tmp_path / "bad", bad)


def test_metasurface_states_map_onto_loads():
    pytest.importorskip("metasurface_py")
    from metasurface_py.elements.states import ContinuousPhaseSpace
    from metasurface_py.em.steering import steering_phase
    from metasurface_py.surfaces.state import SurfaceState

    ris = FiniteRIS.rectangular(loaded_patch(0.34, 0.3, 0.1), 4, 3, 0.4, 0.42, ground_spacing=0.08)
    lit = ris.solve(F).illuminate(PlaneWave.arriving_from(0, 0))
    grid = lattice(ris, 4, 3)
    th = np.radians(30)
    theirs = steering_phase(grid, th, 0.0, F)
    ours = lit.ideal_phases(th, 0.0)
    np.testing.assert_allclose(np.exp(1j * theirs), np.exp(1j * ours), atol=1e-6)
    loads = 1j * np.array([-700.0, -8.0, 14.0, 37.0])
    state = SurfaceState(theirs, ContinuousPhaseSpace())
    index, phase = load_states(lit, state, loads)
    assert index.shape == (12,)
    assert phase.shape == (4,)
    np.testing.assert_array_equal(index, load_states(lit, theirs, loads)[0])


def huygens(array, port=4):
    """Fields of one embedded element on a sphere, in EdgeFEM's layout."""
    ball = sphere(1.9, 0.12)
    e, h = array.sources().fields(2 * np.pi, np.ascontiguousarray(ball.centroids))
    n = ball.normals
    e, h = e[:, :, port], h[:, :, port]

    def tangential(f):
        return f - np.einsum("ij,ij->i", f, n)[:, None] * n

    return SimpleNamespace(
        r=ball.centroids, n=n, E_tan=tangential(e), H_tan=tangential(h), area=ball.areas
    )


def test_huygens_surface_reradiates_the_same_pattern(array):
    source = from_huygens_surface(huygens(array))
    th = np.radians(np.arange(0, 181, 10.0))
    got = np.stack(source.far_field(2 * np.pi, th, 0 * th), axis=1)[:, :, 0]
    want = array.embedded_field(th, 0 * th)[:, :, 4]
    assert np.abs(got - want).max() < 0.02 * np.abs(want).max()


def test_edgefem_transform_agrees_with_ours(array):
    edgefem = pytest.importorskip("pyedgefem")
    d = huygens(array)
    th, ph = np.radians(np.arange(10, 171, 20.0)), np.radians([0.0, 60.0])
    out = edgefem.stratton_chu_3d(
        [*d.r], [*d.n], [*d.E_tan], [*d.H_tan], [*d.area], [*th], [*ph], 2 * np.pi
    )
    tt, pp = np.meshgrid(th, ph, indexing="ij")
    ours = from_huygens_surface(d).far_field(2 * np.pi, tt, pp)
    for theirs, mine in zip((out.E_theta, out.E_phi), ours, strict=True):
        t = np.asarray(theirs).reshape(tt.shape)
        m = mine.reshape(tt.shape)
        assert np.abs(np.abs(t) - np.abs(m)).max() < 0.02 * np.abs(ours[0]).max()
