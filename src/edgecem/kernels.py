"""Numba kernels. Plain arrays in, plain arrays out.

Nothing outside this module depends on Numba, so these functions can be replaced by a
compiled extension without touching the rest of the package.
"""

from __future__ import annotations

import math
from types import FunctionType
from typing import Any

import numpy as np
from numba import njit, prange

# Symmetric triangle rules: barycentric coordinates and weights that sum to one.
_A1, _B1 = 0.059715871789770, 0.470142064105115
_A2, _B2 = 0.797426985353087, 0.101286507323456
QUAD3 = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
WEIGHT3 = np.full(3, 1 / 3)
QUAD7 = np.array(
    [
        [1 / 3, 1 / 3, 1 / 3],
        [_A1, _B1, _B1],
        [_B1, _A1, _B1],
        [_B1, _B1, _A1],
        [_A2, _B2, _B2],
        [_B2, _A2, _B2],
        [_B2, _B2, _A2],
    ]
)
WEIGHT7 = np.array([0.225] + [0.132394152788506] * 3 + [0.125939180544827] * 3)

_FOUR_PI = 4.0 * math.pi


def _subdivided_rule():
    """Seven-point rule on each of the four half-size sub-triangles (28 points)."""
    e = np.eye(3)
    m = [(e[1] + e[2]) / 2, (e[2] + e[0]) / 2, (e[0] + e[1]) / 2]
    subs = [(e[0], m[2], m[1]), (m[2], e[1], m[0]), (m[1], m[0], e[2]), (m[0], m[1], m[2])]
    quad = np.concatenate([QUAD7 @ np.array(s) for s in subs])
    return np.ascontiguousarray(quad), np.tile(WEIGHT7 / 4, 4)


QUAD28, WEIGHT28 = _subdivided_rule()


@njit(cache=True)
def static_potentials(r, v, normal):
    """Closed-form integrals of ``1/R`` and ``r'/R`` over one triangle.

    ``r`` is the observation point and ``v`` the corners, counter-clockwise about
    ``normal``. Follows Wilton et al. (1984) and Graglia (1993). Returns the scalar
    integral and the three components of the vector integral.
    """
    d = 0.0
    for c in range(3):
        d += normal[c] * (r[c] - v[0, c])
    ad = abs(d)
    scalar = 0.0
    ix = iy = iz = 0.0
    for e in range(3):
        a, b = v[e], v[(e + 1) % 3]
        sx, sy, sz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        length = math.sqrt(sx * sx + sy * sy + sz * sz)
        sx, sy, sz = sx / length, sy / length, sz / length
        mx = sy * normal[2] - sz * normal[1]
        my = sz * normal[0] - sx * normal[2]
        mz = sx * normal[1] - sy * normal[0]
        ax, ay, az = a[0] - r[0], a[1] - r[1], a[2] - r[2]
        s_minus = ax * sx + ay * sy + az * sz
        s_plus = s_minus + length
        t0 = ax * mx + ay * my + az * mz
        r0_sq = t0 * t0 + d * d
        r_minus = math.sqrt(r0_sq + s_minus * s_minus)
        r_plus = math.sqrt(r0_sq + s_plus * s_plus)
        if r0_sq > 1e-24 * length * length:
            if s_minus < 0.0 < s_plus:
                f = math.log((r_plus + s_plus) * (r_minus - s_minus) / r0_sq)
            elif s_plus + s_minus >= 0.0:
                f = math.log((r_plus + s_plus) / (r_minus + s_minus))
            else:
                f = math.log((r_minus - s_minus) / (r_plus - s_plus))
            scalar += t0 * f
            if ad > 0.0:
                scalar -= ad * (
                    math.atan2(t0 * s_plus, r0_sq + ad * r_plus)
                    - math.atan2(t0 * s_minus, r0_sq + ad * r_minus)
                )
        else:
            f = 0.0
        g = 0.5 * (r0_sq * f + s_plus * r_plus - s_minus * r_minus)
        ix += mx * g
        iy += my * g
        iz += mz * g
    return (
        scalar,
        ix + (r[0] - d * normal[0]) * scalar,
        iy + (r[1] - d * normal[1]) * scalar,
        iz + (r[2] - d * normal[2]) * scalar,
    )


@njit(cache=True)
def _near_moments(k, v_p, area_p, v_q, normal_q, area_q, quad, weight, out):
    """Add double-integral moments with the source triangle's 1/R part done analytically.

    ``out`` receives ``[S, S r, S r', S r.r']`` (8 complex numbers) where ``S`` stands for
    the double integral of ``exp(-jkR)/R``.
    """
    n = len(weight)
    for i in range(n):
        r = quad[i, 0] * v_p[0] + quad[i, 1] * v_p[1] + quad[i, 2] * v_p[2]
        s, gx, gy, gz = static_potentials(r, v_q, normal_q)
        g0 = complex(s, 0.0)
        cx, cy, cz = complex(gx, 0.0), complex(gy, 0.0), complex(gz, 0.0)
        for j in range(7):
            x = QUAD7[j, 0] * v_q[0, 0] + QUAD7[j, 1] * v_q[1, 0] + QUAD7[j, 2] * v_q[2, 0]
            y = QUAD7[j, 0] * v_q[0, 1] + QUAD7[j, 1] * v_q[1, 1] + QUAD7[j, 2] * v_q[2, 1]
            z = QUAD7[j, 0] * v_q[0, 2] + QUAD7[j, 1] * v_q[1, 2] + QUAD7[j, 2] * v_q[2, 2]
            dist = math.sqrt((r[0] - x) ** 2 + (r[1] - y) ** 2 + (r[2] - z) ** 2)
            kr = k * dist
            if kr < 1e-4:
                g = complex(-0.5 * k * kr, -k)
            else:
                g = complex((math.cos(kr) - 1.0) / dist, -math.sin(kr) / dist)
            g *= WEIGHT7[j] * area_q
            g0 += g
            cx += g * x
            cy += g * y
            cz += g * z
        w = weight[i] * area_p
        out[0] += w * g0
        out[1] += w * g0 * r[0]
        out[2] += w * g0 * r[1]
        out[3] += w * g0 * r[2]
        out[4] += w * cx
        out[5] += w * cy
        out[6] += w * cz
        out[7] += w * (cx * r[0] + cy * r[1] + cz * r[2])


@njit(cache=True)
def pair_moments(k, v_p, normal_p, area_p, v_q, normal_q, area_q, near_level, out):
    """Moments of ``exp(-jkR)/R`` over a triangle pair; see ``_near_moments`` for layout.

    ``near_level`` 0 uses plain 3 x 3 quadrature. Levels 1 and 2 extract the singularity
    with 7 and 28 outer points and average over which triangle is integrated
    analytically, which keeps the matrix symmetric.
    """
    out[:] = 0.0
    if near_level == 0:
        for i in range(3):
            rx = QUAD3[i, 0] * v_p[0, 0] + QUAD3[i, 1] * v_p[1, 0] + QUAD3[i, 2] * v_p[2, 0]
            ry = QUAD3[i, 0] * v_p[0, 1] + QUAD3[i, 1] * v_p[1, 1] + QUAD3[i, 2] * v_p[2, 1]
            rz = QUAD3[i, 0] * v_p[0, 2] + QUAD3[i, 1] * v_p[1, 2] + QUAD3[i, 2] * v_p[2, 2]
            for j in range(3):
                x = QUAD3[j, 0] * v_q[0, 0] + QUAD3[j, 1] * v_q[1, 0] + QUAD3[j, 2] * v_q[2, 0]
                y = QUAD3[j, 0] * v_q[0, 1] + QUAD3[j, 1] * v_q[1, 1] + QUAD3[j, 2] * v_q[2, 1]
                z = QUAD3[j, 0] * v_q[0, 2] + QUAD3[j, 1] * v_q[1, 2] + QUAD3[j, 2] * v_q[2, 2]
                dist = math.sqrt((rx - x) ** 2 + (ry - y) ** 2 + (rz - z) ** 2)
                w = area_p * area_q / (9.0 * dist)
                g = complex(w * math.cos(k * dist), -w * math.sin(k * dist))
                out[0] += g
                out[1] += g * rx
                out[2] += g * ry
                out[3] += g * rz
                out[4] += g * x
                out[5] += g * y
                out[6] += g * z
                out[7] += g * (rx * x + ry * y + rz * z)
        return
    quad, weight = (QUAD7, WEIGHT7) if near_level == 1 else (QUAD28, WEIGHT28)
    other = np.zeros(8, dtype=np.complex128)
    _near_moments(k, v_p, area_p, v_q, normal_q, area_q, quad, weight, out)
    _near_moments(k, v_q, area_q, v_p, normal_p, area_p, quad, weight, other)
    out[0] = 0.5 * (out[0] + other[0])
    out[7] = 0.5 * (out[7] + other[7])
    for c in range(3):
        a = 0.5 * (out[1 + c] + other[4 + c])
        b = 0.5 * (out[4 + c] + other[1 + c])
        out[1 + c], out[4 + c] = a, b


@njit(cache=True, parallel=True)
def assemble_rows(
    k, corners, normals, areas, centroids, size, tri, free, length, rows, row_tris, scalar_factor
):
    """Rows of the EFIE matrix without its ``j omega mu / 4 pi`` prefactor.

    Parameters
    ----------
    k : float
        Wavenumber.
    corners, normals, areas, centroids, size
        Triangle geometry; ``size`` is the longest edge of each triangle.
    tri, free, length
        Basis description, see ``RWGBasis``.
    rows : int array
        Basis functions to compute.
    row_tris : int array
        Sorted triangles that support those basis functions.
    scalar_factor : float
        Coefficient of the charge term, ``4 / k**2``.
    """
    nt, n = len(areas), len(length)
    nb = len(row_tris)
    # source-side scatter lists: which basis functions live on corner b of triangle q
    count = np.zeros(nt * 3 + 1, dtype=np.int64)
    for m in range(n):
        for s in range(2):
            count[tri[m, s] * 3 + free[m, s] + 1] += 1
    start = np.cumsum(count)
    fill = start.copy()
    member = np.empty(2 * n, dtype=np.int64)
    sign = np.empty(2 * n)
    for m in range(n):
        for s in range(2):
            slot = tri[m, s] * 3 + free[m, s]
            member[fill[slot]] = m
            sign[fill[slot]] = (1.0 - 2.0 * s) * length[m] / (2.0 * areas[tri[m, s]])
            fill[slot] += 1
    work = np.zeros((nb, 3, n), dtype=np.complex128)
    for ip in prange(nb):
        p = row_tris[ip]
        mom = np.zeros(8, dtype=np.complex128)
        for q in range(nt):
            dx = centroids[p, 0] - centroids[q, 0]
            dy = centroids[p, 1] - centroids[q, 1]
            dz = centroids[p, 2] - centroids[q, 2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            h = max(size[p], size[q])
            level = 2 if dist < 1.2 * h else (1 if dist < 3.0 * h else 0)
            pair_moments(
                k, corners[p], normals[p], areas[p], corners[q], normals[q], areas[q], level, mom
            )
            for a in range(3):
                va = corners[p, a]
                for b in range(3):
                    vb = corners[q, b]
                    val = (
                        mom[7]
                        - (va[0] * mom[4] + va[1] * mom[5] + va[2] * mom[6])
                        - (vb[0] * mom[1] + vb[1] * mom[2] + vb[2] * mom[3])
                        + (va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2] - scalar_factor) * mom[0]
                    )
                    for i in range(start[3 * q + b], start[3 * q + b + 1]):
                        work[ip, a, member[i]] += sign[i] * val
    out = np.empty((len(rows), n), dtype=np.complex128)
    for i in prange(len(rows)):
        m = rows[i]
        ip = np.searchsorted(row_tris, tri[m, 0])
        iq = np.searchsorted(row_tris, tri[m, 1])
        sp = length[m] / (2.0 * areas[tri[m, 0]])
        sq = length[m] / (2.0 * areas[tri[m, 1]])
        a, b = free[m, 0], free[m, 1]
        for c in range(n):
            out[i, c] = sp * work[ip, a, c] - sq * work[iq, b, c]
    return out


@njit(cache=True, parallel=True)
def dipole_fields(k, eta, obs, src, jdl, mdl):
    """E and H at ``obs`` from electric and magnetic point dipoles, all terms included.

    ``jdl`` and ``mdl`` have shape (n_src, 3, n_cases). Returns arrays (n_obs, 3, n_cases).
    Pass an array with zero sources in the first axis of ``mdl`` to skip magnetic terms.
    """
    no, ns, nc = len(obs), len(src), jdl.shape[2]
    magnetic = len(mdl) == ns and ns > 0
    e = np.zeros((no, 3, nc), dtype=np.complex128)
    h = np.zeros((no, 3, nc), dtype=np.complex128)
    for i in prange(no):
        for s in range(ns):
            dx = obs[i, 0] - src[s, 0]
            dy = obs[i, 1] - src[s, 1]
            dz = obs[i, 2] - src[s, 2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist == 0.0:
                continue
            x, y, z = dx / dist, dy / dist, dz / dist
            inv = 1.0 / (k * dist)
            g = complex(math.cos(k * dist), -math.sin(k * dist)) / (_FOUR_PI * dist)
            # -j k [(1 - j inv - inv^2) v - (1 - 3j inv - 3 inv^2) (v.R) R]
            c1 = -1j * k * g * complex(1.0 - inv * inv, -inv)
            c2 = -1j * k * g * complex(1.0 - 3.0 * inv * inv, -3.0 * inv)
            c3 = 1j * k * g * complex(1.0, -inv)
            for c in range(nc):
                jx, jy, jz = jdl[s, 0, c], jdl[s, 1, c], jdl[s, 2, c]
                jr = jx * x + jy * y + jz * z
                e[i, 0, c] += eta * (c1 * jx - c2 * jr * x)
                e[i, 1, c] += eta * (c1 * jy - c2 * jr * y)
                e[i, 2, c] += eta * (c1 * jz - c2 * jr * z)
                h[i, 0, c] += c3 * (jy * z - jz * y)
                h[i, 1, c] += c3 * (jz * x - jx * z)
                h[i, 2, c] += c3 * (jx * y - jy * x)
                if magnetic:
                    mx, my, mz = mdl[s, 0, c], mdl[s, 1, c], mdl[s, 2, c]
                    mr = mx * x + my * y + mz * z
                    h[i, 0, c] += (c1 * mx - c2 * mr * x) / eta
                    h[i, 1, c] += (c1 * my - c2 * mr * y) / eta
                    h[i, 2, c] += (c1 * mz - c2 * mr * z) / eta
                    e[i, 0, c] -= c3 * (my * z - mz * y)
                    e[i, 1, c] -= c3 * (mz * x - mx * z)
                    e[i, 2, c] -= c3 * (mx * y - my * x)
    return e, h


@njit(cache=True, parallel=True)
def radiation_vector(k, directions, src, jdl):
    """Sum of ``jdl * exp(+j k rhat . r')``; returns (n_directions, 3, n_cases)."""
    nd, ns, nc = len(directions), len(src), jdl.shape[2]
    out = np.zeros((nd, 3, nc), dtype=np.complex128)
    for i in prange(nd):
        for s in range(ns):
            phase = k * (
                directions[i, 0] * src[s, 0]
                + directions[i, 1] * src[s, 1]
                + directions[i, 2] * src[s, 2]
            )
            w = complex(math.cos(phase), math.sin(phase))
            for a in range(3):
                for c in range(nc):
                    out[i, a, c] += w * jdl[s, a, c]
    return out


def _alone(kernel: Any) -> Any:
    """The same kernel on one thread, under a name of its own.

    Numba aborts the process if two threads of it enter parallel code. Planning may happen while
    something else solves, so it must use these. The cache tells kernels apart by name only.
    """
    f = kernel.py_func
    name = f.__name__ + "_alone"
    out = FunctionType(f.__code__, f.__globals__, name, f.__defaults__)
    out.__qualname__, out.__module__ = name, f.__module__
    return njit(cache=True)(out)


dipole_fields_alone = _alone(dipole_fields)
radiation_vector_alone = _alone(radiation_vector)


@njit(cache=True, parallel=True)
def occluded(origins, targets, corners, skip, tol):
    """Whether any triangle blocks the segment from each origin to its target.

    ``skip[i]`` is a triangle to ignore for segment ``i`` (the one the target lies on).
    Hits closer than ``tol`` (a fraction of the segment) to either end do not count.
    """
    n, nt = len(targets), len(corners)
    out = np.zeros(n, dtype=np.bool_)
    for i in prange(n):
        ox, oy, oz = origins[i, 0], origins[i, 1], origins[i, 2]
        dx, dy, dz = targets[i, 0] - ox, targets[i, 1] - oy, targets[i, 2] - oz
        for t in range(nt):
            if t == skip[i]:
                continue
            a, b, c = corners[t, 0], corners[t, 1], corners[t, 2]
            e1x, e1y, e1z = b[0] - a[0], b[1] - a[1], b[2] - a[2]
            e2x, e2y, e2z = c[0] - a[0], c[1] - a[1], c[2] - a[2]
            px, py, pz = dy * e2z - dz * e2y, dz * e2x - dx * e2z, dx * e2y - dy * e2x
            det = e1x * px + e1y * py + e1z * pz
            if abs(det) < 1e-300:
                continue
            tx, ty, tz = ox - a[0], oy - a[1], oz - a[2]
            u = (tx * px + ty * py + tz * pz) / det
            if u < 0.0 or u > 1.0:
                continue
            qx, qy, qz = ty * e1z - tz * e1y, tz * e1x - tx * e1z, tx * e1y - ty * e1x
            w = (dx * qx + dy * qy + dz * qz) / det
            if w < 0.0 or u + w > 1.0:
                continue
            s = (e2x * qx + e2y * qy + e2z * qz) / det
            if tol < s < 1.0 - tol:
                out[i] = True
                break
    return out


@njit(cache=True, nogil=True)
def solid_angle(points, corners):
    """Signed solid angle a surface fills around each point, in steradians.

    Not parallel: planning calls this, perhaps while another thread solves, and Numba ends the
    process when two threads enter parallel code at once. Callers may split the points over
    threads of their own.
    """
    n = len(points)
    out = np.zeros(n)
    for i in range(n):
        x, y, z = points[i, 0], points[i, 1], points[i, 2]
        total = 0.0
        for t in range(len(corners)):
            ax, ay, az = corners[t, 0, 0] - x, corners[t, 0, 1] - y, corners[t, 0, 2] - z
            bx, by, bz = corners[t, 1, 0] - x, corners[t, 1, 1] - y, corners[t, 1, 2] - z
            cx, cy, cz = corners[t, 2, 0] - x, corners[t, 2, 1] - y, corners[t, 2, 2] - z
            la = math.sqrt(ax * ax + ay * ay + az * az)
            lb = math.sqrt(bx * bx + by * by + bz * bz)
            lc = math.sqrt(cx * cx + cy * cy + cz * cz)
            top = ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)
            ab = ax * bx + ay * by + az * bz
            bc = bx * cx + by * cy + bz * cz
            ca = cx * ax + cy * ay + cz * az
            total += 2.0 * math.atan2(top, la * lb * lc + ab * lc + bc * la + ca * lb)
        out[i] = total
    return out


@njit(cache=True, parallel=True)
def facing_fields(k, eta, points, normals, jdl, mdl, lo, hi):
    """Fields that sources on a wall send to the other parts of the same wall.

    Each pair is weighted by how steeply the line between the two points meets the wall:
    zero when the sine of the smaller angle is below ``lo``, one above ``hi``, smooth in
    between. Nearly coplanar neighbours are left out because the flat-wall reflection
    already contains their effect.
    """
    n, nc = len(points), jdl.shape[2]
    e = np.zeros((n, 3, nc), dtype=np.complex128)
    h = np.zeros((n, 3, nc), dtype=np.complex128)
    for i in prange(n):
        for s in range(n):
            dx = points[i, 0] - points[s, 0]
            dy = points[i, 1] - points[s, 1]
            dz = points[i, 2] - points[s, 2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist == 0.0:
                continue
            x, y, z = dx / dist, dy / dist, dz / dist
            at_source = abs(x * normals[s, 0] + y * normals[s, 1] + z * normals[s, 2])
            at_target = abs(x * normals[i, 0] + y * normals[i, 1] + z * normals[i, 2])
            ramp = (min(at_source, at_target) - lo) / (hi - lo)
            if ramp <= 0.0:
                continue
            weight = 1.0 if ramp >= 1.0 else ramp * ramp * (3.0 - 2.0 * ramp)
            inv = 1.0 / (k * dist)
            g = weight * complex(math.cos(k * dist), -math.sin(k * dist)) / (_FOUR_PI * dist)
            c1 = -1j * k * g * complex(1.0 - inv * inv, -inv)
            c2 = -1j * k * g * complex(1.0 - 3.0 * inv * inv, -3.0 * inv)
            c3 = 1j * k * g * complex(1.0, -inv)
            for c in range(nc):
                jx, jy, jz = jdl[s, 0, c], jdl[s, 1, c], jdl[s, 2, c]
                mx, my, mz = mdl[s, 0, c], mdl[s, 1, c], mdl[s, 2, c]
                jr = jx * x + jy * y + jz * z
                mr = mx * x + my * y + mz * z
                e[i, 0, c] += eta * (c1 * jx - c2 * jr * x) - c3 * (my * z - mz * y)
                e[i, 1, c] += eta * (c1 * jy - c2 * jr * y) - c3 * (mz * x - mx * z)
                e[i, 2, c] += eta * (c1 * jz - c2 * jr * z) - c3 * (mx * y - my * x)
                h[i, 0, c] += c3 * (jy * z - jz * y) + (c1 * mx - c2 * mr * x) / eta
                h[i, 1, c] += c3 * (jz * x - jx * z) + (c1 * my - c2 * mr * y) / eta
                h[i, 2, c] += c3 * (jx * y - jy * x) + (c1 * mz - c2 * mr * z) / eta
    return e, h
