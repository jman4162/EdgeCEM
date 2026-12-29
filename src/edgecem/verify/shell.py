"""Exact field of a dipole inside a concentric multilayer spherical shell.

The far field follows from reciprocity: it is the field a plane wave from the far
direction produces at the dipole. That interior field is a vector spherical harmonic
series whose layer coefficients come from matching tangential fields at every interface.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from edgecem.constants import ETA0, wavenumber
from edgecem.layers import Layer, LayerStack
from edgecem.results import directions, spherical_basis
from edgecem.verify.sphere import angular_functions, riccati

ComplexArray = NDArray[np.complex128]


def _waves(n: NDArray[np.int64], index: complex, kr: float, tm: bool) -> ComplexArray:
    """Tangential (E, H) of regular and outgoing waves, shape (2, 2, n_orders)."""
    psi, xi, dpsi, dxi = riccati(n, index * kr)
    if tm:
        return np.array([[dpsi, dxi], [index * psi, index * xi]])
    return np.array([[psi, xi], [index * dpsi, index * dxi]])


def _cross(a: ComplexArray, b: ComplexArray) -> ComplexArray:
    out: ComplexArray = a[0] * b[1] - a[1] * b[0]
    return out


def _through_shell(
    n: NDArray[np.int64], k: float, inner: float, layers: tuple[Layer, ...], tm: bool
) -> tuple[ComplexArray, ComplexArray]:
    """Inner free-space waves carried to the outer face, and the outer waves there."""
    state = _waves(n, 1.0, k * inner, tm)
    r = inner
    for layer in layers:
        index = complex(np.sqrt(layer.permittivity))
        a = np.moveaxis(_waves(n, index, k * r, tm), 2, 0)
        r += layer.thickness
        b = np.moveaxis(_waves(n, index, k * r, tm), 2, 0)
        state = np.moveaxis(b @ np.linalg.solve(a, np.moveaxis(state, 2, 0)), 0, 2)
    return state, _waves(n, 1.0, k * r, tm)


def dipole_in_shell(
    frequency: float,
    inner_radius: float,
    stack: LayerStack | None,
    position: ArrayLike,
    moment: ArrayLike,
    theta: ArrayLike,
    phi: ArrayLike,
    magnetic: bool = False,
) -> tuple[ComplexArray, ComplexArray]:
    """Far field ``(F_theta, F_phi)`` in volts for matching direction arrays.

    Parameters
    ----------
    frequency : float
        Frequency in hertz.
    inner_radius : float
        Inner radius of the shell, which is centred on the origin.
    stack : LayerStack or None
        Layers from the inside out; ``None`` removes the shell.
    position, moment : array, shape (3,)
        Dipole position in metres (inside the shell) and moment in ampere metres, or in volt
        metres for a magnetic dipole.
    theta, phi : array
        Far-field directions in radians.
    magnetic : bool
        Whether the dipole is a magnetic one.
    """
    k = wavenumber(frequency)
    r_d, p = np.asarray(position, dtype=float), np.asarray(moment, dtype=complex)
    if np.linalg.norm(r_d) >= inner_radius:
        raise ValueError("the dipole must be inside the shell")
    rho = max(k * float(np.linalg.norm(r_d)), 1e-10)
    n = np.arange(1, math.ceil(rho + 4 * rho ** (1 / 3)) + 11)
    inside = []
    for tm in (False, True):
        if stack is None:
            inside.append(np.ones(len(n), dtype=complex))
            continue
        carried, outer = _through_shell(n, k, inner_radius, stack.at(frequency), tm)
        inside.append(_cross(outer[:, 0], outer[:, 1]) / _cross(carried[:, 0], outer[:, 1]))
    # the magnetic field inside is the electric field of the dual problem: polarization turned by a
    # quarter turn, and the two kinds of waves with each other's coefficients
    c, d = inside[::-1] if magnetic else inside
    psi, _, dpsi, _ = riccati(n, rho)
    t, f = np.atleast_1d(np.asarray(theta, float)), np.atleast_1d(np.asarray(phi, float))
    t, f = np.broadcast_arrays(t, f)
    far = directions(t, f)
    unit = r_d / np.linalg.norm(r_d) if np.linalg.norm(r_d) > 0 else np.array([0.0, 0.0, 1.0])
    out = []
    for pol in spherical_basis(t, f):
        # wave frame: z along propagation (-far), x along the polarization
        z = -far
        if magnetic:
            pol = np.cross(z, pol)
        y = np.cross(z, pol)
        ux, uy, uz = pol @ unit, y @ unit, np.clip(z @ unit, -1, 1)
        ang, az = np.arccos(uz), np.arctan2(uy, ux)
        pi, tau = angular_functions(len(n), ang)
        e_n = (-1j) ** n * (2 * n + 1) / (n * (n + 1))
        cm, dn = (e_n * c)[:, None], (1j * e_n * d)[:, None]
        jn, djn = (psi / rho)[:, None], (dpsi / rho)[:, None]
        nn = (n * (n + 1))[:, None]
        e_r = np.cos(az) * np.sin(ang) * np.sum(dn * nn * pi * jn / rho, axis=0)
        e_t = np.cos(az) * np.sum(cm * pi * jn + dn * tau * djn, axis=0)
        e_p = -np.sin(az) * np.sum(cm * tau * jn + dn * pi * djn, axis=0)
        th_hat, ph_hat = spherical_basis(ang, az)
        local = e_r[:, None] * directions(ang, az) + e_t[:, None] * th_hat + e_p[:, None] * ph_hat
        field = local[:, :1] * pol + local[:, 1:2] * y + local[:, 2:] * z
        out.append(-1j * k / (4 * np.pi) * (-1.0 if magnetic else ETA0) * (field @ p))
    return out[0], out[1]


def centred_dipole_impedance_change(
    frequency: float, inner_radius: float, stack: LayerStack
) -> complex:
    """Change in a short centred dipole's impedance, divided by its radiation resistance."""
    carried, outer = _through_shell(
        np.array([1]), wavenumber(frequency), inner_radius, stack.at(frequency), tm=True
    )
    ratio = -_cross(carried[:, 1], outer[:, 1]) / _cross(carried[:, 0], outer[:, 1])
    return complex(ratio[0])
