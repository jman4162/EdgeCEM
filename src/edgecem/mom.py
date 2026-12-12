"""Method of moments: electric-field integral equation with RWG functions and dense LU."""

from __future__ import annotations

import os
import warnings
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse import coo_matrix, csr_matrix

from edgecem import kernels
from edgecem.constants import ETA0, wavenumber
from edgecem.mesh import Mesh
from edgecem.results import (
    AccuracyWarning,
    ComplexArray,
    Diagnostics,
    EmbeddedPatterns,
    FarField,
    FloatArray,
)
from edgecem.rwg import RWGBasis, build_rwg
from edgecem.sources import IncidentField, PointSources

_WORK_BYTES = 256e6
SheetImpedance = Mapping[str, complex] | ArrayLike | None


def estimate_memory(unknowns: int, precision: str = "double") -> float:
    """Peak bytes needed to assemble and factor a dense system."""
    return unknowns**2 * (16.0 if precision == "double" else 8.0) + 2 * _WORK_BYTES


def physical_memory() -> float:
    """Installed memory in bytes."""
    return float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))


def sphere_grid(order: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Directions and solid-angle weights that integrate harmonics up to ``order`` exactly."""
    x, w = np.polynomial.legendre.leggauss(order + 1)
    phi = 2 * np.pi * np.arange(2 * order + 2) / (2 * order + 2)
    t, p = np.meshgrid(np.arccos(x), phi, indexing="ij")
    weight = np.repeat(w * 2 * np.pi / len(phi), len(phi))
    return t.ravel(), p.ravel(), weight


@dataclass
class MoMSystem:
    """A structure's factored EFIE matrix at one frequency.

    Use :func:`solve_mom` to build one. The single factorization serves every port
    excitation, load state and incident field.
    """

    mesh: Mesh
    frequency: float
    basis: RWGBasis
    precision: str
    sheet: ComplexArray | None
    incidence: FloatArray
    diagnostics: Diagnostics
    _lu: tuple[np.ndarray, np.ndarray]
    _corner: csr_matrix
    _gram: csr_matrix | None
    port_currents: ComplexArray = field(init=False)
    y: ComplexArray = field(init=False)

    def __post_init__(self) -> None:
        self.port_currents = self.solve(self.incidence)
        self.y = self.incidence.T @ self.port_currents

    # --------------------------------------------------------------------- solve
    @property
    def k(self) -> float:
        """Free-space wavenumber."""
        return wavenumber(self.frequency)

    @property
    def n_ports(self) -> int:
        """Number of ports."""
        return self.incidence.shape[1]

    def solve(self, rhs: ArrayLike) -> ComplexArray:
        """Basis coefficients for tested fields ``rhs`` (n, n_cases) with ports shorted."""
        b = np.asarray(rhs, dtype=complex)
        if b.shape[1] == 0:
            return np.zeros_like(b)
        if self.precision == "double":
            out: ComplexArray = lu_solve(self._lu, b, trans=1, check_finite=False)
            return out
        norm = np.linalg.norm(b, axis=0)
        norm[norm == 0] = 1.0
        x = np.zeros_like(b)
        r, previous = b, np.inf
        for _ in range(12):
            x += lu_solve(self._lu, r.astype(np.complex64), trans=1, check_finite=False)
            r = b - self._apply(x)
            worst = float(np.max(np.linalg.norm(r, axis=0) / norm))
            if worst < 1e-10:
                return x
            if worst > 0.5 * previous:
                break
            previous = worst
        raise RuntimeError(
            f"mixed-precision refinement stalled at a relative residual of {worst:.1e}; "
            "the matrix is too ill-conditioned, so solve with precision='double'"
        )

    def _apply(self, x: ComplexArray) -> ComplexArray:
        out = np.zeros_like(x)
        for rows, block in _blocks(self.mesh, self.basis, self.k, self._gram):
            out[rows] = block @ x
        return out

    def loaded(self, incident_currents: ComplexArray, load: ArrayLike) -> ComplexArray:
        """Currents when the ports are closed by impedances instead of shorted.

        Parameters
        ----------
        incident_currents : array, shape (n, n_cases)
            Solution of the same excitation with every port shorted.
        load : array, shape (n_ports,)
            Load impedances in ohms; ``inf`` is an open circuit.
        """
        return incident_currents + self.port_currents @ self.gap_voltages(
            self.incidence.T @ incident_currents, load
        )

    def gap_voltages(self, short_circuit: ComplexArray, load: ArrayLike) -> ComplexArray:
        """Voltages across loaded ports, given the currents they carry when shorted."""
        z = np.broadcast_to(np.asarray(load, dtype=complex), (self.n_ports,))
        small = np.abs(z) <= 1.0
        with np.errstate(divide="ignore", invalid="ignore"):
            admittance = np.where(np.isinf(z), 0.0, 1.0 / np.where(small, 1.0, z))
        row = np.where(small, z, 1.0)
        a = row[:, None] * self.y + np.diag(np.where(small, 1.0, admittance))
        out: ComplexArray = np.linalg.solve(a, -row[:, None] * short_circuit)
        return out

    # ------------------------------------------------------------------- network
    def s_matrix(self, z0: float = 50.0) -> ComplexArray:
        """Scattering matrix for a real reference impedance ``z0``."""
        eye = np.eye(self.n_ports)
        out: ComplexArray = np.linalg.solve((eye + z0 * self.y).T, (eye - z0 * self.y).T).T
        return out

    @property
    def z_matrix(self) -> ComplexArray:
        """Open-circuit impedance matrix in ohms."""
        return np.linalg.inv(self.y)

    def embedded_currents(self, z0: float = 50.0) -> ComplexArray:
        """Basis coefficients per port: unit incident wave on it, the others matched."""
        gap = np.linalg.solve(
            np.eye(self.n_ports) + z0 * self.y, 2 * np.sqrt(z0) * np.eye(self.n_ports)
        )
        out: ComplexArray = self.port_currents @ gap
        return out

    # -------------------------------------------------------------------- fields
    def test_field(self, e: ComplexArray, quad: FloatArray | None = None) -> ComplexArray:
        """Project an electric field sampled at :meth:`quadrature_points` onto the basis."""
        rule, weight = (kernels.QUAD3, kernels.WEIGHT3) if quad is None else (quad, kernels.WEIGHT7)
        pts = np.einsum("qa,tac->tqc", rule, self.mesh.corners)
        e = e.reshape(self.mesh.n_triangles, len(rule), 3, -1)
        rho = pts[:, None] - self.mesh.corners[:, :, None]  # (t, corner, q, 3)
        tested = np.einsum("taqc,tqcm,q,t->tam", rho, e, weight, self.mesh.areas)
        out: ComplexArray = self._corner.T @ tested.reshape(3 * self.mesh.n_triangles, -1)
        return out

    def quadrature_points(self) -> FloatArray:
        """Three sample points per triangle, shape (3 n_triangles, 3)."""
        pts = np.einsum("qa,tac->tqc", kernels.QUAD3, self.mesh.corners)
        return np.ascontiguousarray(pts.reshape(-1, 3))

    def illuminate(self, source: IncidentField) -> ComplexArray:
        """Short-circuit currents induced by an incident field, shape (n, n_cases)."""
        pts = np.einsum("qa,tac->tqc", kernels.QUAD7, self.mesh.corners).reshape(-1, 3)
        e, _ = source.fields(self.k, np.ascontiguousarray(pts))
        return self.solve(self.test_field(e, kernels.QUAD7))

    def sources(self, currents: ComplexArray) -> PointSources:
        """Represent surface currents by three current elements per triangle."""
        coeff = (self._corner @ currents).reshape(self.mesh.n_triangles, 3, -1)
        pts = np.einsum("qa,tac->tqc", kernels.QUAD3, self.mesh.corners)
        rho = pts[:, None] - self.mesh.corners[:, :, None]
        j = np.einsum("taqc,tam,q,t->tqcm", rho, coeff, kernels.WEIGHT3, self.mesh.areas)
        return PointSources.electric(
            np.ascontiguousarray(pts.reshape(-1, 3)),
            np.ascontiguousarray(j.reshape(-1, 3, currents.shape[1])),
        )

    def far_field(
        self,
        currents: ComplexArray,
        theta: ArrayLike,
        phi: ArrayLike,
        incident_power: float | None = None,
        accepted_power: float | None = None,
    ) -> FarField:
        """Far field of one current vector on a theta-phi grid."""
        t, p = np.atleast_1d(np.asarray(theta, float)), np.atleast_1d(np.asarray(phi, float))
        tt, pp = np.meshgrid(t, p, indexing="ij")
        src = self.sources(currents.reshape(self.basis.n, 1))
        f_t, f_p = src.far_field(self.k, tt, pp)
        return FarField(
            self.frequency,
            t,
            p,
            f_t.reshape(tt.shape),
            f_p.reshape(tt.shape),
            incident_power,
            accepted_power,
            float(self.radiated_power(currents.reshape(self.basis.n, 1))[0]),
            self.diagnostics,
        )

    def embedded_patterns(
        self, theta: ArrayLike, phi: ArrayLike, z0: float = 50.0
    ) -> EmbeddedPatterns:
        """Embedded element pattern of every port."""
        t, p = np.atleast_1d(np.asarray(theta, float)), np.atleast_1d(np.asarray(phi, float))
        tt, pp = np.meshgrid(t, p, indexing="ij")
        f_t, f_p = self.sources(self.embedded_currents(z0)).far_field(self.k, tt, pp)
        shape = (self.n_ports, *tt.shape)
        return EmbeddedPatterns(
            self.frequency,
            t,
            p,
            f_t.T.reshape(shape),
            f_p.T.reshape(shape),
            self.mesh.port_positions,
            self.s_matrix(z0),
            z0,
            self.diagnostics,
        )

    def radiated_power(self, currents: ComplexArray) -> FloatArray:
        """Power through the far sphere in watts, integrated from the pattern."""
        lo, hi = self.mesh.vertices.min(axis=0), self.mesh.vertices.max(axis=0)
        centre = 0.5 * (lo + hi)
        ka = self.k * 0.5 * float(np.linalg.norm(hi - lo))
        t, p, w = sphere_grid(int(np.ceil(ka + 6 * ka ** (1 / 3))) + 8)
        src = self.sources(currents)
        centred = PointSources(src.points - centre, src.jdl, src.mdl)
        f_t, f_p = centred.far_field(self.k, t, p)
        out: FloatArray = w @ (np.abs(f_t) ** 2 + np.abs(f_p) ** 2) / (2 * ETA0)
        return out

    def power_balance(self, z0: float = 50.0) -> FloatArray:
        """Radiated over accepted power for each embedded excitation; 1 if lossless."""
        s = self.s_matrix(z0)
        accepted = 0.5 * (1 - np.sum(np.abs(s) ** 2, axis=0))
        return self.radiated_power(self.embedded_currents(z0)) / accepted


def solve_mom(
    mesh: Mesh,
    frequency: float,
    *,
    sheet_impedance: SheetImpedance = None,
    precision: str = "double",
    memory_limit: float | None = None,
    allow_gain: bool = False,
) -> MoMSystem:
    """Assemble and factor the EFIE for a thin conducting structure in free space.

    Parameters
    ----------
    mesh : Mesh
        Surface mesh with ports.
    frequency : float
        Frequency in hertz.
    sheet_impedance : mapping or array, optional
        Surface impedance in ohms per square, as ``{region: value}`` or one value per
        triangle. Regions left out are perfect conductors.
    precision : {"double", "mixed"}
        ``"mixed"`` stores and factors the matrix in single precision, which halves the
        memory, then refines every solution against a double-precision residual.
    memory_limit : float, optional
        Refuse to start above this many bytes. Default is 80% of installed memory.
    allow_gain : bool
        Permit sheet impedances with a negative real part.
    """
    if precision not in ("double", "mixed"):
        raise ValueError("precision must be 'double' or 'mixed'")
    if not frequency > 0:
        raise ValueError("frequency must be positive")
    basis = build_rwg(mesh)
    if basis.n == 0:
        raise ValueError("the mesh has no interior edges, so it cannot carry current")
    limit = 0.8 * physical_memory() if memory_limit is None else memory_limit
    need = estimate_memory(basis.n, precision)
    if need > limit:
        raise MemoryError(
            f"{basis.n} unknowns need {need / 1e9:.1f} GB in {precision} precision, above the "
            f"limit of {limit / 1e9:.1f} GB; coarsen the mesh, shrink the structure or use "
            "precision='mixed'"
        )
    k = wavenumber(frequency)
    notes = _accuracy_notes(mesh, k)
    for note in notes:
        warnings.warn(note, AccuracyWarning, stacklevel=2)
    sheet = _sheet_values(mesh, sheet_impedance, allow_gain)
    corner = _corner_matrix(mesh, basis)
    gram = None if sheet is None else _sheet_matrix(mesh, corner, sheet)
    dtype = np.complex128 if precision == "double" else np.complex64
    z = np.empty((basis.n, basis.n), dtype=dtype)
    for rows, block in _blocks(mesh, basis, k, gram):
        z[rows] = block
    # z.T is Fortran-ordered, so LAPACK factors it in place; solve() uses trans=1 to undo it
    lu = lu_factor(z.T, overwrite_a=True, check_finite=False)
    diagnostics = Diagnostics(
        method="MoM (EFIE, RWG, dense LU)",
        fidelity="full-wave",
        unknowns=basis.n,
        approximations=("infinitely thin conductors", "delta-gap ports"),
        warnings=tuple(notes),
        details={
            "precision": precision,
            "matrix_bytes": int(z.nbytes),
            "triangles": mesh.n_triangles,
            "edge_per_wavelength": float(2 * np.pi / k / mesh.max_edge),
        },
    )
    return MoMSystem(
        mesh,
        frequency,
        basis,
        precision,
        sheet,
        basis.port_incidence(mesh),
        diagnostics,
        lu,
        corner,
        gram,
    )


def _accuracy_notes(mesh: Mesh, k: float) -> list[str]:
    notes = []
    lam = 2 * np.pi / k
    if mesh.max_edge > lam / 5:
        notes.append(
            f"coarse mesh: the longest edge is {mesh.max_edge / lam:.2f} wavelengths; "
            "keep it below 0.2"
        )
    centre = 0.5 * (mesh.vertices.min(axis=0) + mesh.vertices.max(axis=0))
    radius = float(np.linalg.norm(mesh.vertices - centre, axis=1).max())
    # the lowest interior resonance of a sphere is at ka = 2.744
    if mesh.is_closed and k * radius > 2.7:
        notes.append(
            "closed conductor: the EFIE has spurious interior resonances at isolated "
            "frequencies; compare with a nearby frequency"
        )
    return notes


def _sheet_values(mesh: Mesh, value: SheetImpedance, allow_gain: bool) -> ComplexArray | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        z = np.zeros(mesh.n_triangles, dtype=complex)
        for name, v in value.items():
            z[mesh.region_mask(name)] = v
    else:
        z = np.asarray(value, dtype=complex)
        if z.shape != (mesh.n_triangles,):
            raise ValueError("sheet_impedance needs one value per triangle")
    if not np.all(np.isfinite(z)):
        raise ValueError("sheet impedances must be finite; leave the region out of the mesh")
    if not allow_gain and np.any(z.real < 0):
        raise ValueError("negative sheet resistance is active; pass allow_gain=True if intended")
    return z


def _corner_matrix(mesh: Mesh, basis: RWGBasis) -> csr_matrix:
    """Map basis coefficients to the coefficient of ``r - v_a`` on each triangle corner."""
    col = np.tile(np.arange(basis.n), 2)
    row = np.concatenate([3 * basis.tri[:, s] + basis.free[:, s] for s in (0, 1)])
    val = np.concatenate(
        [(1 - 2 * s) * basis.length / (2 * mesh.areas[basis.tri[:, s]]) for s in (0, 1)]
    )
    return coo_matrix((val, (row, col)), shape=(3 * mesh.n_triangles, basis.n)).tocsr()


def _sheet_matrix(mesh: Mesh, corner: csr_matrix, sheet: ComplexArray) -> csr_matrix:
    """Galerkin matrix of ``Zs J``; the midpoint rule is exact for this integrand."""
    mid = np.array([[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    pts = np.einsum("qa,tac->tqc", mid, mesh.corners)
    rho = pts[:, None] - mesh.corners[:, :, None]
    local = np.einsum("taqc,tbqc,t->tab", rho, rho, mesh.areas / 3) * sheet[:, None, None]
    first = 3 * np.arange(mesh.n_triangles)[:, None, None]
    row = (first + np.arange(3)[None, :, None]) + np.zeros_like(local, dtype=np.int64)
    col = (first + np.arange(3)[None, None, :]) + np.zeros_like(local, dtype=np.int64)
    n = 3 * mesh.n_triangles
    diagonal = coo_matrix((local.ravel(), (row.ravel(), col.ravel())), shape=(n, n)).tocsr()
    return (corner.T @ diagonal @ corner).tocsr()


def _blocks(
    mesh: Mesh, basis: RWGBasis, k: float, gram: csr_matrix | None
) -> Iterator[tuple[np.ndarray, ComplexArray]]:
    """Yield row indices and the matching rows of the system matrix, in double precision."""
    order = np.lexsort((basis.tri.max(axis=1), basis.tri.min(axis=1)))
    step = max(16, int(_WORK_BYTES / (16.0 * 4 * basis.n)))
    size = mesh.edge_lengths.max(axis=1)
    factor = 1j * k * ETA0 / (4 * np.pi)
    for i in range(0, basis.n, step):
        rows = np.sort(order[i : i + step])
        block = kernels.assemble_rows(
            k,
            mesh.corners,
            mesh.normals,
            mesh.areas,
            mesh.centroids,
            size,
            basis.tri,
            basis.free,
            basis.length,
            rows,
            np.unique(basis.tri[rows]),
            4.0 / k**2,
        )
        block *= factor
        if gram is not None:
            block += gram[rows].toarray()
        yield rows, block
