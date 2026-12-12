"""Exact plane-wave scattering by a thin spherical sheet, including the PEC sphere."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import spherical_jn, spherical_yn

from edgecem.constants import ETA0

ComplexArray = NDArray[np.complex128]


def riccati(
    n: NDArray[np.int64], z: complex
) -> tuple[ComplexArray, ComplexArray, ComplexArray, ComplexArray]:
    """Riccati-Bessel ``z j_n``, ``z h_n^(2)`` and their derivatives with respect to ``z``."""
    j, dj = spherical_jn(n, z), spherical_jn(n, z, derivative=True)
    y, dy = spherical_yn(n, z), spherical_yn(n, z, derivative=True)
    h, dh = j - 1j * y, dj - 1j * dy
    return (
        np.asarray(z * j, dtype=complex),
        np.asarray(z * h, dtype=complex),
        np.asarray(j + z * dj, dtype=complex),
        np.asarray(h + z * dh, dtype=complex),
    )


def angular_functions(n_max: int, theta: ArrayLike) -> tuple[NDArray[np.float64], ...]:
    """``pi_n`` and ``tau_n`` for n = 1..n_max, each with shape (n_max, n_theta)."""
    mu = np.cos(np.atleast_1d(np.asarray(theta, dtype=float)))
    pi = np.zeros((n_max + 1, mu.size))
    tau = np.zeros_like(pi)
    pi[1] = 1.0
    tau[1] = mu
    for n in range(2, n_max + 1):
        pi[n] = ((2 * n - 1) * mu * pi[n - 1] - n * pi[n - 2]) / (n - 1)
        tau[n] = n * mu * pi[n] - (n + 1) * pi[n - 1]
    return pi[1:], tau[1:]


def sphere_rcs(
    ka: float, theta: ArrayLike, sheet_impedance: complex = 0.0
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Bistatic RCS divided by the squared wavelength, in the E and H planes.

    The sphere is an infinitely thin sheet with surface impedance ``sheet_impedance`` in
    ohms and free space on both sides; zero gives a perfect conductor. ``theta`` is the
    angle from the direction of propagation, so pi is backscatter.
    """
    n_max = math.ceil(ka + 4 * ka ** (1 / 3) + 10)
    n = np.arange(1, n_max + 1)
    psi, xi, dpsi, dxi = riccati(n, ka)
    # multiplied through by Zs so that Zs = 0 is the PEC limit without a special case
    electric = ETA0 * dpsi**2 / (sheet_impedance + ETA0 * dpsi * dxi)
    magnetic = ETA0 * psi**2 / (sheet_impedance + ETA0 * psi * xi)
    pi, tau = angular_functions(n_max, theta)
    w = (2 * n + 1) / (n * (n + 1))
    s_e = (w * electric) @ tau + (w * magnetic) @ pi
    s_h = (w * electric) @ pi + (w * magnetic) @ tau
    return np.abs(s_e) ** 2 / np.pi, np.abs(s_h) ** 2 / np.pi
