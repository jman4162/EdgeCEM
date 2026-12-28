"""Imported near fields: what the check accepts and refuses, and the two file formats."""

import tracemalloc
from dataclasses import replace

import numpy as np
import pytest

from edgecem.apertures import SUM, Aperture
from edgecem.constants import C0, wavenumber
from edgecem.fixed import aperture_antenna, cover_fixed
from edgecem.interop.nearfield import (
    COLUMNS,
    NearField,
    at_frequency,
    near_field_antenna,
    read_csv,
    read_hfss,
    write_csv,
)
from edgecem.layers import Layer, LayerStack
from edgecem.primitives import box, cylinder, sphere
from edgecem.radome import Radome, compare
from edgecem.results import AccuracyWarning
from edgecem.sources import PointSources

F = C0  # one metre is one wavelength
K = wavenumber(F)
DISH = Aperture.circular(3.0, edge_taper_db=10)
SOURCE = DISH.sources(F).combine(SUM)
SHAPES = {"box": box(4.0, 4.0, 1.6, 0.2), "sphere": sphere(2.1, 0.2)}


def around(mesh, source=SOURCE):
    e, h = source.fields(K, np.ascontiguousarray(mesh.centroids))
    return NearField(F, mesh.centroids, mesh.normals, mesh.areas, e[:, :, 0], h[:, :, 0])


def gain(antenna, theta_deg):
    w = antenna.steering_weights(0, 0)
    t = np.radians(np.asarray(theta_deg, float))
    f = np.concatenate([antenna.embedded_field(t, 0 * t + p) @ w for p in (0, np.pi / 2)])
    return 10 * np.log10(np.sum(np.abs(f) ** 2, axis=1))


@pytest.mark.parametrize("shape", SHAPES)
def test_an_imported_dish_radiates_like_the_dish(shape):
    data = around(SHAPES[shape])
    facts = data.check()
    assert facts["power_through_surface_w"] == pytest.approx(0.5, rel=0.002)
    assert facts["field_left_inside"] < 0.002
    assert facts["opposite_convention_leaves_times"] > 20
    direct, got = aperture_antenna(DISH, F), near_field_antenna(data)
    np.testing.assert_allclose(gain(got, range(0, 21, 2)), gain(direct, range(0, 21, 2)), atol=0.05)
    np.testing.assert_allclose(got.power_balance(), 1, atol=1e-6)
    # the outline holds every point and no edge of it is long
    outline = got.array.mesh
    assert outline.is_closed
    assert outline.max_edge <= 0.3
    np.testing.assert_allclose(np.ptp(outline.vertices, axis=0), np.ptp(data.points, axis=0))


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize(
    ("change", "says"),
    [
        (lambda d: replace(d, e=d.e.conj(), h=d.h.conj()), "exp\\(-j omega t\\)"),
        (lambda d: replace(d, h=1.2 * d.h), "leave .* inside"),
        (lambda d: replace(d, h=np.exp(0.5j) * d.h), "leave .* inside"),
        (lambda d: replace(d, h=-d.h), "power flows into"),
        (lambda d: replace(d, normals=-d.normals), "point inward"),
        (lambda d: around_part(d, d.normals[:, 0] < 0.6), "not closed"),
        (lambda d: replace(d, e=np.roll(d.e, 7, axis=0)), "leave .* inside"),
    ],
    ids=["time", "scale", "phase", "sign", "normals", "hole", "order"],
)
def test_a_wrong_field_is_refused(shape, change, says):
    with pytest.raises(ValueError, match=says):
        change(around(SHAPES[shape])).check()


def around_part(d, keep):
    return NearField(d.frequency, *(v[keep] for v in (d.points, d.normals, d.area, d.e, d.h)))


def test_samples_too_far_apart_are_refused():
    with pytest.raises(ValueError, match="more than a quarter of a wavelength apart"):
        around(box(3.6, 3.6, 0.8, 0.4)).check()


def test_an_antenna_whose_time_convention_cannot_be_told_warns():
    """A single point in the centre of a sphere, where turning the phases around changes little."""
    j = np.zeros((1, 3, 1), dtype=complex)
    j[0, 0] = 1.0
    point = PointSources.electric(np.zeros((1, 3)), j)
    with pytest.warns(AccuracyWarning, match="does not tell whether its phases"):
        near_field_antenna(around(sphere(6.0, 0.9), point))


@pytest.mark.parametrize(
    ("change", "says"),
    [
        ({"area": np.zeros(8)}, "area must be positive"),
        ({"normals": np.ones((8, 3))}, "length 1"),
        ({"e": np.zeros((8, 3))}, "one of them is zero"),
        ({"h": np.full((8, 3), np.nan)}, "not finite"),
        ({"points": np.zeros((8, 2))}, "must have shape"),
        ({"frequency": -1.0}, "frequency must be positive"),
    ],
)
def test_impossible_data_is_refused(change, says):
    unit = np.tile([0.0, 0.0, 1.0], (8, 1))
    good = {"frequency": 1e9, "points": unit, "normals": unit, "area": np.ones(8)}
    with pytest.raises(ValueError, match=says):
        NearField(**(good | {"e": unit, "h": unit} | change))


def test_csv_round_trip(tmp_path):
    d = around(box(4.0, 4.0, 1.6, 0.5))
    path = write_csv(tmp_path / "dish.csv", [d, replace(d, frequency=1.1 * F)], "a dish\nof mine")
    assert path.read_text().startswith("# a dish\n# of mine\n")
    one, two = read_csv(path)
    for key in ("points", "normals", "area", "e", "h"):
        np.testing.assert_allclose(getattr(one, key), getattr(d, key), rtol=1e-8, atol=1e-12)
    assert at_frequency([one, two], 1.1 * F) is two
    with pytest.raises(ValueError, match=r"dish.csv has no field at 1 GHz; it has 0.299792, 0.32"):
        at_frequency([one, two], 1e9)


@pytest.mark.parametrize(
    ("text", "says"),
    [
        ("", "has no rows"),
        ("x,y,z\n1,2,3\n", "must start with the columns"),
        ("{columns}\n", "has no rows"),
        ("{columns}\n1,2,3\n", "line 2 has 3 values"),
        ("{columns}\n" + ",".join(["1"] * 19) + ",x\n", "line 2 holds more than numbers"),
    ],
)
def test_unreadable_tables_are_refused(tmp_path, text, says):
    path = tmp_path / "bad.csv"
    path.write_text(text.format(columns=COLUMNS))
    with pytest.raises(ValueError, match=says):
        read_csv(path)


def numbers(where, e, h):
    parts = np.stack([np.hstack([e, h]).real, np.hstack([e, h]).imag], axis=2).reshape(len(e), 12)
    return np.hstack([where, parts])


def describe(folder, header, tables, split=False):
    """Write files in the format of Ansys's help page."""
    lines = ["$begin 'NearFieldHeader'", "type='nfd'", "fields='EH'", *header]
    lines += ["$end 'NearFieldHeader '", "$begin 'NearFieldData'"]
    for f, table in tables.items():
        parts = (
            {"": table}
            if not split
            else {"_e": table[:, :9], "_h": table[:, [0, 1, 2, *range(9, 15)]]}
        )
        names = []
        for end, values in parts.items():
            names.append(f"near_{f:g}{end}.nfd")
            rows = [", ".join([str(i + 1), *(f"{x:.9e}" for x in r)]) for i, r in enumerate(values)]
            text = ["#Index, X, Y, Z, ...", "Frequencies 1", f"Frequency {f:e}", *rows]
            (folder / names[-1]).write_text("\n".join(text) + "\n")
        lines.append(
            f'FreqData("{f / 1e9:.9g}GHz", {", ".join(chr(34) + n + chr(34) for n in names)})'
        )
    path = folder / "near.and"
    path.write_text("\n".join([*lines, "$end 'NearFieldData'"]) + "\n")
    return path


def on_box(nodes):
    """Points on a 4 by 4 by 1.6 m box, at the corners of its cells or at their centres."""
    half, out = np.array([2.0, 2.0, 0.8]), []
    for axis in range(3):
        u, v = (a for a in range(3) if a != axis)
        lines = []
        for a in (u, v):
            n = round(2 * half[a] / 0.2)
            edges = np.linspace(-half[a], half[a], n + 1)
            lines.append(edges if nodes else (edges[1:] + edges[:-1]) / 2)
        for side in (-1, 1):
            uu, vv = np.meshgrid(*lines, indexing="ij")
            p = np.zeros((uu.size, 3))
            p[:, u], p[:, v], p[:, axis] = uu.ravel(), vv.ravel(), side * half[axis]
            out.append(p)
    return np.unique(np.round(np.concatenate(out), 9), axis=0)


@pytest.mark.parametrize("nodes", [True, False], ids=["corners", "centres"])
def test_a_box_in_the_format_of_hfss(tmp_path, nodes):
    p = on_box(nodes)
    e, h = (x[:, :, 0] for x in SOURCE.fields(K, np.ascontiguousarray(p)))
    header = ["geometry='box'", "center='0mm,0mm,0mm'", "size='4000mm,4000mm,1.6meter'"]
    path = describe(tmp_path, [*header, "fsweep='0.299792458GHz'"], {F: numbers(p, e, h)}, nodes)
    (data,) = read_hfss(path)
    assert data.area.sum() == pytest.approx(2 * (16 + 6.4 + 6.4))
    assert data.check()["field_left_inside"] < 0.02
    direct, got = aperture_antenna(DISH, F), near_field_antenna(data)
    np.testing.assert_allclose(gain(got, range(0, 21, 4)), gain(direct, range(0, 21, 4)), atol=0.05)


def test_a_sphere_in_the_format_of_hfss(tmp_path):
    theta, phi = np.meshgrid(
        np.linspace(0, np.pi, 34), np.linspace(0, 2 * np.pi, 61), indexing="ij"
    )
    theta, phi = theta.ravel(), phi.ravel()
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    r = np.column_stack([st * cp, st * sp, ct])
    axes = [r, np.column_stack([ct * cp, ct * sp, -st]), np.column_stack([-sp, cp, 0 * sp])]
    e, h = (x[:, :, 0] for x in SOURCE.fields(K, np.ascontiguousarray(2.1 * r)))
    e, h = (np.column_stack([np.sum(x * a, axis=1) for a in axes]) for x in (e, h))
    table = numbers(np.column_stack([0 * theta, theta, phi]), e, h)[:, 1:]
    # index, theta and phi only: the format has no radius in its rows
    lines = [", ".join([str(i + 1), *(f"{x:.9e}" for x in row)]) for i, row in enumerate(table)]
    text = ["#Index, Theta, Phi, Er(real, imag), ...", "Frequencies 1", f"Frequency {F:e}", *lines]
    (tmp_path / "ball.nfd").write_text("\n".join(text) + "\n")
    (tmp_path / "ball.and").write_text(
        "$begin 'NearFieldHeader'\ntype='nfd'\ngeometry='sphere'\ncenter='0mm,0mm,0mm'\n"
        "radius='2100mm'\nfsweep='0.299792458GHz'\n$end 'NearFieldHeader'\n"
        "$begin 'NearFieldData'\nFreqData(\"0\", \"ball.nfd\")\n$end 'NearFieldData'\n"
    )
    (data,) = read_hfss(tmp_path / "ball.and")
    assert data.area.sum() == pytest.approx(4 * np.pi * 2.1**2)
    direct, got = aperture_antenna(DISH, F), near_field_antenna(data)
    np.testing.assert_allclose(gain(got, range(0, 21, 4)), gain(direct, range(0, 21, 4)), atol=0.05)


def test_a_description_cannot_name_files_elsewhere(tmp_path):
    (tmp_path / "a.and").write_text(
        "$begin 'NearFieldHeader'\ngeometry='sphere'\ncenter='0,0,0'\nradius='1'\n"
        "$end 'NearFieldHeader'\n$begin 'NearFieldData'\nFreqData(\"0\", \"../secret.nfd\")\n"
        "$end 'NearFieldData'\n"
    )
    with pytest.raises(ValueError, match="must be the name of a file in the same folder"):
        read_hfss(tmp_path / "a.and")


def test_an_imported_dish_behind_a_wall_matches_the_dish(tmp_path):
    """The same dish as an aperture and as a field on a drum around it."""
    wall = LayerStack([Layer(0.5 / np.sqrt(3.2), 3.2, 0.01)])
    radome = Radome.ogive(wall, 2.9, 5.6, 0.2).translate((0, 0, -1.2))
    shallow = around(cylinder(1.8, 1.0, 0.15))
    loss = []
    for bare in (aperture_antenna(DISH, F), near_field_antenna(shallow)):
        loss.append(compare(bare, cover_fixed(bare, radome), [0]).insertion_loss[0])
    assert loss[0] > 0.1
    assert loss[1] == pytest.approx(loss[0], abs=0.05)


def test_a_finely_sampled_sphere_is_checked_within_little_memory():
    """Every one of its samples is a corner of the convex surface around it."""
    t, p = np.meshgrid(np.radians(np.arange(1, 180, 2)), np.radians(np.arange(0, 360, 1.5)))
    n = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], axis=-1).reshape(-1, 3)
    n = np.ascontiguousarray(n)
    area = (np.sin(t) * np.radians(2) * np.radians(1.5) * 2.1**2).ravel()
    e, h = SOURCE.fields(K, 2.1 * n)
    data = NearField(F, 2.1 * n, n, area, e[:, :, 0], h[:, :, 0])
    tracemalloc.start()
    data.check()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 2.5e8  # all at once took 700 MB


def test_the_check_tells_how_wide_the_beam_is_and_where_it_points():
    facts = around(SHAPES["sphere"]).check()
    assert facts["widest_beamwidth_deg"] == pytest.approx(21.6, abs=0.2)
    assert facts["beam_points_off_z_deg"] == 0
    panel = Aperture.rectangular(3.0, 2.0).sources(F).combine(SUM)
    facts = around(SHAPES["box"], panel).check()
    assert facts["widest_beamwidth_deg"] == pytest.approx(25.2, abs=0.3)


def test_a_file_is_replaced_only_by_a_complete_one(tmp_path):
    path = write_csv(tmp_path / "a.csv", around(SHAPES["box"]))
    before = path.read_bytes()

    def breaks_off():
        yield around(SHAPES["box"])
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        write_csv(path, breaks_off())
    assert path.read_bytes() == before
    assert [x.name for x in tmp_path.iterdir()] == ["a.csv"]
