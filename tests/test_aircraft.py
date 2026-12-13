"""Physical optics against full MoM on a realistic airframe, for the errors the planner states."""

import sys
from pathlib import Path

import numpy as np
import pytest

from edgecem.array import FiniteArray
from edgecem.cad import load_mesh
from edgecem.constants import C0
from edgecem.installed import install, solve_installed
from edgecem.planner import PO, PO_OPEN
from edgecem.primitives import plate, strip_dipole, vivaldi

pytest.importorskip("gmsh")
sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))
from _aircraft import write_aircraft

pytestmark = [pytest.mark.slow, pytest.mark.filterwarnings("ignore:closed conductor")]
DIPOLE = strip_dipole(0.46, 0.02, 8)  # lengths in wavelengths


@pytest.fixture(scope="module")
def aircraft(tmp_path_factory):
    path = tmp_path_factory.mktemp("cad") / "aircraft.step"
    write_aircraft(path, 8.0)
    return load_mesh(path, 0.12)


def main_beam_error(array, aircraft, theta_deg, phi_deg, z0=70.0):
    """RMS error in dB where the MoM gain is within 3 dB of its peak."""
    fast = install(array.solve(C0, z0), aircraft)
    full = solve_installed(array, aircraft, C0, z0)
    th, ph = np.meshgrid(np.radians(np.arange(0, 91, 3.0)), np.radians(np.arange(0, 360, 15)))
    w = full.steering_weights(np.radians(theta_deg), np.radians(phi_deg))
    a, b = (
        np.sum(np.abs(r.embedded_field(th.ravel(), ph.ravel()) @ w) ** 2, 1) for r in (fast, full)
    )
    beam = b > 0.5 * b.max()
    return float(np.sqrt(np.mean((10 * np.log10(a[beam] / b[beam])) ** 2)))


@pytest.mark.parametrize("scan", [(0, 0), (60, 0), (60, 90)])
def test_array_with_a_ground_plane(aircraft, scan):
    ground = plate(2.2, 2.2, 0.13).translate((0, 0, -0.25))
    array = FiniteArray.rectangular(DIPOLE, 4, 4, 0.5, 0.5, [ground])
    assert main_beam_error(array, aircraft.translate((0, 0, -0.6)), *scan) < PO.error_db


def test_ground_plane_no_larger_than_the_array_needs_the_larger_figure(aircraft):
    ground = plate(1.4, 1.4, 0.12).translate((0, 0, -0.25))
    array = FiniteArray.rectangular(DIPOLE, 3, 3, 0.5, 0.5, [ground])
    error = main_beam_error(array, aircraft.translate((0, 0, -0.76)), 60, 0)
    assert PO.error_db < error < PO_OPEN.error_db


def test_connected_vivaldis_with_a_back_plate(aircraft):
    element = vivaldi(0.5, 1.0, 0.45, 0.04, 0.13)
    array = FiniteArray.rectangular(element, 3, 3, 0.5, 0.5).on_ground(0.1, 0.13)
    below = aircraft.translate((0, 0, array.mesh.vertices[:, 2].min() - 0.6))
    assert main_beam_error(array, below, 60, 0, z0=150.0) < PO.error_db


def test_lone_dipole_is_worse_but_within_its_own_figure(aircraft):
    array = FiniteArray.from_positions(DIPOLE, [(0.6, 0, 0.5)])
    error = main_beam_error(array, aircraft, 0, 0)
    assert PO.error_db < error < PO_OPEN.error_db
