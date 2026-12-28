import itertools
import time

import numpy as np
import pytest

from edgecem.mesh import Mesh, _point_triangle, clearance, encloses, merge, within
from edgecem.primitives import (
    box,
    cylinder,
    loaded_patch,
    plate,
    revolve,
    sphere,
    strip_dipole,
    strip_monopole,
    vivaldi,
)
from edgecem.rwg import build_rwg


def test_plate_area_and_normals():
    m = plate(2.0, 1.0, max_edge=0.3)
    assert m.areas.sum() == pytest.approx(2.0)
    np.testing.assert_allclose(np.abs(m.normals[:, 2]), 1.0)
    assert m.max_edge <= 0.3 * np.sqrt(2) + 1e-12


def test_sphere_is_closed_and_converges_to_the_analytic_area():
    coarse, fine = sphere(1.0, max_edge=0.4), sphere(1.0, max_edge=0.15)
    assert coarse.is_closed
    assert fine.is_closed
    err = [abs(m.areas.sum() - 4 * np.pi) for m in (coarse, fine)]
    assert err[1] < err[0] / 4
    # outward normals
    assert np.all(np.einsum("ij,ij->i", fine.normals, fine.centroids) > 0)


def test_box_and_cylinder_are_closed():
    b = box(1.0, 2.0, 0.5, max_edge=0.25)
    assert b.is_closed
    assert b.areas.sum() == pytest.approx(2 * (2 + 0.5 + 1.0))
    c = cylinder(0.5, 2.0, max_edge=0.1)
    assert c.is_closed
    assert c.areas.sum() == pytest.approx(2 * np.pi * 0.5 * 2 + 2 * np.pi * 0.25, rel=0.02)


def test_revolve_open_cap_has_a_boundary():
    t = np.linspace(0, np.pi / 2, 12)
    m = revolve(np.column_stack([np.sin(t), np.cos(t)]), max_edge=0.2)
    assert not m.is_closed
    assert m.areas.sum() == pytest.approx(2 * np.pi, rel=0.03)


def test_closed_manifold_has_three_halves_as_many_edges_as_triangles():
    m = sphere(1.0, max_edge=0.4)
    basis = build_rwg(m)
    assert basis.n == 3 * m.n_triangles // 2


def test_junction_edge_gets_one_fewer_basis_than_triangles():
    g = plate(1.0, 1.0, max_edge=0.5)
    mono = strip_monopole(height=0.5, width=0.5, segments=2).translate((0.25, 0, 0))
    m = merge(g, mono)
    n_flat = build_rwg(g).n
    n_mono = build_rwg(strip_monopole(height=0.5, width=0.5, segments=2)).n
    assert m.n_vertices < g.n_vertices + mono.n_vertices  # welded at the base
    # base strip edge touches two plate triangles: two extra junction functions minus the
    # plate function that already existed there and is replaced by the pair
    assert build_rwg(m).n == n_flat + n_mono + 1


def test_port_signs_do_not_depend_on_triangle_order():
    g = plate(1.0, 1.0, max_edge=0.5)
    mono = strip_monopole(height=0.5, width=0.5, segments=2).translate((0.25, 0, 0))
    for m in (merge(g, mono), merge(mono, g)):
        inc = build_rwg(m).port_incidence(m)
        assert inc.shape[1] == 1
        nz = inc[:, 0][np.abs(inc[:, 0]) > 0]
        assert len(nz) >= 1
        assert len(set(np.round(np.abs(nz), 12))) == 1


def test_dipole_port_sits_at_the_centre():
    d = strip_dipole(length=1.0, width=0.05, segments=10)
    assert len(d.ports) == 1
    np.testing.assert_allclose(d.port_positions[0], 0.0, atol=1e-12)
    inc = build_rwg(d).port_incidence(d)
    assert np.abs(inc).sum() == pytest.approx(0.05)


def test_odd_dipole_segments_are_rejected():
    with pytest.raises(ValueError, match="even"):
        strip_dipole(length=1.0, width=0.05, segments=9)


def test_transforms_move_ports_with_the_mesh():
    d = strip_dipole(length=1.0, width=0.05, segments=10).translate((1, 2, 3)).rotate("z", 90)
    np.testing.assert_allclose(d.port_positions[0], [-2, 1, 3], atol=1e-12)
    np.testing.assert_allclose(d.ports[0].direction, [0, 1, 0], atol=1e-12)


def test_loaded_patch_area():
    p = loaded_patch(0.4, 0.3, max_edge=0.1)
    assert p.areas.sum() == pytest.approx(0.12)
    assert len(p.ports) == 1
    assert np.abs(build_rwg(p).port_incidence(p)).sum() == pytest.approx(0.3)


def test_vivaldi_is_symmetric_connected_and_fed():
    v = vivaldi(pitch=0.5, length=1.5, mouth=0.42, slot=0.03, max_edge=0.12)
    assert len(v.ports) == 1
    assert v.port_positions[0][0] == pytest.approx(0.0)
    assert v.vertices[:, 2].min() == pytest.approx(0.0)
    assert v.vertices[:, 2].max() == pytest.approx(1.5)
    np.testing.assert_allclose(np.abs(v.vertices[:, 0]).max(), 0.25)
    # mirror symmetric in x
    key = {tuple(np.round(p, 9)) for p in v.vertices}
    assert all(tuple(np.round(p * [-1, 1, 1], 9) + 0.0) in key for p in v.vertices)
    assert v.min_angle_deg > 5
    # one connected piece
    assert v.n_components == 1


def test_neighbouring_vivaldis_weld_into_one_conductor():
    v = vivaldi(pitch=0.5, length=1.5, mouth=0.42, slot=0.03, max_edge=0.12)
    pair = merge(v, v.translate((0.5, 0, 0)))
    assert pair.n_components == 1
    assert len(pair.ports) == 2


def test_degenerate_triangles_are_rejected():
    with pytest.raises(ValueError, match="degenerate"):
        Mesh(np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], float), np.array([[0, 1, 2]]))


def test_clearance_between_surfaces():
    panel = plate(1, 1, 0.25)
    for gap in (0.013, 0.2, 5.0):
        assert clearance(panel, panel.translate((0.07, 0.04, gap))) == pytest.approx(gap, rel=0.02)
    assert clearance(panel, panel.rotate("y", 90).translate((0.03, 0, 0.11))) == 0
    assert clearance(panel, panel.translate((1.0, 0, 0))) == pytest.approx(0, abs=1e-12)
    beside = panel.rotate("y", 90).translate((0.03, 0, 0.52))
    assert clearance(panel, beside) == pytest.approx(0.02)


def test_encloses():
    body = box(2, 1, 1, 0.3).translate((0, 0, 3))
    points = [(0, 0, 3), (0.9, 0.4, 3.4), (1.1, 0, 3), (0, 0, 0)]
    np.testing.assert_array_equal(encloses(body, points), [True, True, False, False])
    np.testing.assert_array_equal(encloses(body.flipped(), points), [True, True, False, False])


def test_clearance_detects_coplanar_crossing_and_skew_edges():
    a, b = plate(2.0, 0.2, 2.0), plate(0.2, 2.0, 2.0)
    assert clearance(a, b) == 0.0
    ta = Mesh(
        np.array([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [-2.0, 0.0, 0.0]]), np.array([[0, 1, 2]])
    )
    tb = Mesh(
        np.array([[-1.0, 0.0, 0.001], [1.0, 0.0, 0.001], [0.0, 2.0, 1.001]]), np.array([[0, 1, 2]])
    )
    assert clearance(ta, tb) == pytest.approx(0.001, abs=1e-12)


def test_empty_mesh_and_invalid_tags():
    empty = Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
    assert not empty.is_closed
    assert empty.n_components == 0
    assert empty.closed_component_radii() == []
    with pytest.raises(ValueError, match="tags refer to regions"):
        Mesh(
            np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float),
            np.array([[0, 1, 2]]),
            tags=np.array([2]),
            regions=("only",),
        )


def test_oriented_outward_and_closed_component_radii():
    b = box(1.0, 1.0, 1.0, 0.5)
    inv = b.flipped()
    fixed = inv.oriented_outward()
    vol = np.einsum("ij,ij->i", fixed.centroids, fixed.normals) @ fixed.areas / 3
    assert vol == pytest.approx(1.0)
    # flip a single triangle to test mixed orientation recovery
    mixed_tris = b.triangles.copy()
    mixed_tris[0] = mixed_tris[0, ::-1]
    mixed = Mesh(b.vertices, mixed_tris).oriented_outward()
    vol_mixed = np.einsum("ij,ij->i", mixed.centroids, mixed.normals) @ mixed.areas / 3
    assert vol_mixed == pytest.approx(1.0)
    combined = merge(b, plate(1.0, 1.0, 0.5).translate((0, 0, 2.0)))
    assert not combined.is_closed
    radii = combined.closed_component_radii()
    assert len(radii) == 1
    assert radii[0] == pytest.approx(np.sqrt(3) / 2)


def test_primitives_validate_dimensions_and_vivaldi_zero_opening_rate():
    with pytest.raises(ValueError, match="positive"):
        plate(-1.0, 1.0, 0.2)
    with pytest.raises(ValueError, match="positive"):
        strip_dipole(-0.5, 0.02, 8)
    v = vivaldi(pitch=0.5, length=1.5, mouth=0.42, slot=0.03, max_edge=0.12, opening_rate=0.0)
    assert v.n_components == 1


def brute_distance(surface, points):
    """Distance from each point to a surface, triangle by triangle."""
    out = []
    for p in points:
        repeated = np.repeat(p[None], surface.n_triangles, axis=0)
        out.append(_point_triangle(repeated, surface.corners).min())
    return np.array(out)


def test_within_matches_exact_distances():
    ball = sphere(1.0, 0.3)
    points = np.random.default_rng(0).uniform(-1.6, 1.6, (400, 3))
    exact = brute_distance(ball, points)
    for distance in (0.02, 0.15, 0.6):
        np.testing.assert_array_equal(within(ball, points, distance), exact <= distance)


def test_within_handles_no_points_and_far_points():
    assert within(sphere(1.0, 0.4), np.zeros((0, 3)), 0.1).shape == (0,)
    assert not within(sphere(1.0, 0.4), [[50.0, 0, 0]], 0.1).any()
    with pytest.raises(ValueError, match="distance"):
        within(sphere(1.0, 0.4), [[0.0, 0, 0]], -1.0)


def test_encloses_is_quick_enough_for_a_picture():
    """A field slice asks about tens of thousands of points against a large platform."""
    ball = sphere(3.0, 0.17)
    points = np.random.default_rng(1).uniform(-4, 4, (20_000, 3))
    encloses(ball, points[:10])  # compile
    start = time.perf_counter()
    inside = encloses(ball, points)
    assert time.perf_counter() - start < 10
    r = np.linalg.norm(points, axis=1)
    assert inside[r < 2.95].all()
    assert not inside[r > 3.0].any()


def test_a_closed_body_with_a_fin_still_encloses_its_volume():
    """The fin's outer edges are free, but the body it stands on is as solid as without it."""
    body = box(1.0, 1.0, 1.0, 0.25)
    top = np.flatnonzero(np.isclose(body.vertices[:, 2], 0.5) & np.isclose(body.vertices[:, 1], 0))
    ridge = top[np.argsort(body.vertices[top, 0])]
    n = len(body.vertices)
    step = np.array([0, 0, 0.3])
    above = body.vertices[ridge] + step
    higher = above + step
    rows = [ridge, n + np.arange(len(ridge)), n + len(ridge) + np.arange(len(ridge))]
    fin = [
        t
        for low, high in itertools.pairwise(rows)
        for i in range(len(ridge) - 1)
        for t in ((low[i], low[i + 1], high[i]), (low[i + 1], high[i + 1], high[i]))
    ]
    finned = Mesh(
        np.concatenate([body.vertices, above, higher]), np.concatenate([body.triangles, fin])
    )
    assert not finned.is_closed
    (solid,) = finned.closed_parts()
    assert solid.n_triangles == body.n_triangles
    np.testing.assert_array_equal(encloses(solid, [[0, 0, 0.4], [0, 0, 0.7]]), [True, False])
