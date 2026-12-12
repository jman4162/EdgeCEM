import numpy as np
import pytest

from edgecem.constants import C0
from edgecem.mom import solve_mom
from edgecem.primitives import sphere
from edgecem.sources import PlaneWave
from edgecem.verify import sphere_rcs

THETA = np.linspace(0, np.pi, 61)


def rcs_error_db(ka, edge, zs=0.0, **kw):
    """RMS error in dB against the series, over both principal planes."""
    f = ka * C0 / (2 * np.pi)
    m = sphere(1.0, max_edge=edge)
    m = m.scale(np.sqrt(4 * np.pi / m.areas.sum()))  # match the true surface area
    sheet = {"sphere": zs} if zs else None
    sys = solve_mom(m, f, sheet_impedance=sheet, **kw)
    i = sys.illuminate(PlaneWave([0, 0, 1.0], [1.0, 0, 0]))
    ff = sys.far_field(i, THETA, [0, np.pi / 2])
    lam = 2 * np.pi / ka
    got = 4 * np.pi * (np.abs(ff.f_theta) ** 2 + np.abs(ff.f_phi) ** 2) / lam**2
    want = np.column_stack(sphere_rcs(ka, THETA, zs))
    mask = want > 1e-3 * want.max()
    return float(np.sqrt(np.mean((10 * np.log10(got[mask] / want[mask])) ** 2))), sys


def test_series_rayleigh_and_optical_limits():
    # Rayleigh limit of a PEC sphere: sigma_back = 9 pi a^2 (ka)^4
    ka = 0.02
    back = sphere_rcs(ka, np.pi)[0][0] * (2 * np.pi / ka) ** 2
    assert back == pytest.approx(9 * np.pi * ka**4, rel=2e-3)
    # large sphere: sigma_back -> pi a^2
    back = sphere_rcs(80.0, np.pi)[0][0] * (2 * np.pi / 80.0) ** 2
    assert back == pytest.approx(np.pi, rel=0.02)


def test_lossless_sheet_series_conserves_energy():
    """Optical theorem: forward scattering gives the total scattered power."""
    from edgecem.constants import ETA0
    from edgecem.verify.sphere import riccati

    n = np.arange(1, 25)
    psi, xi, dpsi, dxi = riccati(n, 2.0)
    for zs in (0.0, 1j * 200, -1j * 90):
        for c in (
            ETA0 * psi**2 / (zs + ETA0 * psi * xi),
            ETA0 * dpsi**2 / (zs + ETA0 * dpsi * dxi),
        ):
            np.testing.assert_allclose(c.real, np.abs(c) ** 2, atol=1e-12)


@pytest.mark.parametrize("ka", [1.0, 2.0])
def test_pec_sphere_matches_mie(ka):
    coarse, _ = rcs_error_db(ka, 0.45)
    fine, _ = rcs_error_db(ka, 0.25)
    assert fine < 0.3
    assert fine < coarse


@pytest.mark.parametrize("zs", [200.0, 150j, -250j])
def test_impedance_sheet_sphere_matches_series(zs):
    err, _ = rcs_error_db(1.5, 0.25, zs)
    assert err < 0.3


def test_mixed_precision_agrees_with_double():
    f = C0 / (2 * np.pi) * 1.5
    m = sphere(1.0, max_edge=0.45)
    pw = PlaneWave([0, 0, 1.0], [1.0, 0, 0])
    a = solve_mom(m, f).illuminate(pw)
    b = solve_mom(m, f, precision="mixed").illuminate(pw)
    assert np.linalg.norm(a - b) < 1e-8 * np.linalg.norm(a)


def test_memory_guard_refuses_before_allocating():
    with pytest.raises(MemoryError, match="unknowns need"):
        solve_mom(sphere(1.0, 0.45), 1e8, memory_limit=1e6)


def test_active_sheets_need_permission():
    with pytest.raises(ValueError, match="active"):
        solve_mom(sphere(1.0, 0.45), 1e7, sheet_impedance={"sphere": -5.0})
