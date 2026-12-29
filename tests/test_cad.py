import numpy as np
import pytest

from edgecem.cad import load_mesh
from edgecem.constants import C0
from edgecem.po import solve_po
from edgecem.sources import PlaneWave

gmsh = pytest.importorskip("gmsh")


@pytest.fixture
def files(tmp_path):
    """A 2 x 1 x 0.5 m box with a 0.3 m sphere on top, written in millimetres."""
    gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("source")
    box = gmsh.model.occ.addBox(-1000, -500, -250, 2000, 1000, 500)
    ball = gmsh.model.occ.addSphere(0, 0, 250, 300)
    gmsh.model.occ.fuse([(3, box)], [(3, ball)])
    gmsh.model.occ.synchronize()
    gmsh.write(str(tmp_path / "part.step"))
    gmsh.option.setNumber("Mesh.MeshSizeMax", 60)
    gmsh.model.mesh.generate(2)
    for kind in ("stl", "msh"):
        gmsh.write(str(tmp_path / f"part.{kind}"))
    gmsh.finalize()
    return tmp_path


AREA = 2 * (2 * 1 + 2 * 0.5 + 1 * 0.5) - np.pi * 0.3**2 + 2 * np.pi * 0.3**2


@pytest.mark.parametrize(("kind", "unit"), [("step", "m"), ("stl", "mm"), ("msh", "mm")])
def test_import_gives_a_closed_surface_in_metres(files, kind, unit):
    m = load_mesh(files / f"part.{kind}", 0.1, unit)
    assert m.is_closed
    assert m.n_components == 1
    assert m.areas.sum() == pytest.approx(AREA, rel=0.01)
    np.testing.assert_allclose(np.ptp(m.vertices, axis=0)[:2], [2, 1], atol=1e-6)
    # An STL file has no sphere, only facets, and new 100 mm triangles on them can miss the top.
    # A triangle with that edge, its corners on a 300 mm sphere, lies e^2 / 6R = 5.6 mm inside.
    lost = 0.8 - np.ptp(m.vertices[:, 2])
    assert -1e-6 < lost < (0.1**2 / (6 * 0.3) if kind == "stl" else 2e-3)
    assert m.max_edge < 0.16
    volume = np.einsum("ij,ij->i", m.centroids, m.normals) @ m.areas / 3
    assert volume == pytest.approx(1 + 2 / 3 * np.pi * 0.027, rel=0.02)  # normals point out
    assert m.regions == ("part",)


def test_imported_body_can_be_lit(files):
    m = load_mesh(files / "part.step", 0.15, name="body")
    po = solve_po(m, C0, PlaneWave.arriving_from(np.pi, 0))
    assert po.lit_fraction[0] == pytest.approx(2 / AREA, rel=0.01)


def write_box(path):
    gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("box")
    gmsh.model.occ.addBox(0, 0, 0, 2000, 1000, 500)
    gmsh.model.occ.synchronize()
    gmsh.write(str(path))
    gmsh.finalize()


def test_importing_does_not_corrupt_step_files_written_afterwards(tmp_path):
    """An in-process import in metres makes gmsh write later STEP files 1000x too large."""
    for n in range(3):
        path = tmp_path / f"{n}.step"
        write_box(path)
        assert "2000000." not in path.read_text()
        m = load_mesh(path, 0.5)
        np.testing.assert_allclose(np.ptp(m.vertices, axis=0), [2, 1, 0.5], atol=1e-9)


def test_unreadable_file_gives_a_clear_error(tmp_path):
    (tmp_path / "broken.step").write_text("not a STEP file")
    with pytest.raises(ValueError, match=r"could not read broken\.step"):
        load_mesh(tmp_path / "broken.step", 0.1)


def test_files_in_the_working_folder_are_not_imported(files, monkeypatch):
    """Planning reads CAD files in a server, whose folder others may be able to write to."""
    for name in ("gmsh.py", "json.py"):
        (files / name).write_text("raise SystemExit('planted')")
    monkeypatch.chdir(files)
    assert load_mesh(files / "part.stl", 0.1, "mm").is_closed


def test_import_leaves_a_callers_gmsh_session_alone(files):
    gmsh.initialize(interruptible=False)
    try:
        gmsh.model.add("mine")
        gmsh.model.occ.addBox(0, 0, 0, 1, 1, 1)
        gmsh.model.occ.synchronize()
        load_mesh(files / "part.step", 0.2)
        assert gmsh.isInitialized()
        assert gmsh.model.getCurrent() == "mine"
        assert len(gmsh.model.getEntities(3)) == 1
    finally:
        gmsh.finalize()


def test_physical_groups_become_regions(tmp_path):
    gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("two")
    for i, name in enumerate(("wing", "tail")):
        s = gmsh.model.occ.addRectangle(2 * i, 0, 0, 1, 1)
        gmsh.model.occ.synchronize()
        gmsh.model.addPhysicalGroup(2, [s], name=name)
    gmsh.model.mesh.generate(2)
    gmsh.write(str(tmp_path / "two.msh"))
    gmsh.finalize()
    m = load_mesh(tmp_path / "two.msh", 1.0)
    assert set(m.regions) == {"wing", "tail"}
    assert m.areas[m.region_mask("tail")].sum() == pytest.approx(1)


def test_bad_requests(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_mesh(tmp_path / "none.step", 0.1)
    (tmp_path / "a.txt").write_text("x")
    with pytest.raises(ValueError, match="cannot read"):
        load_mesh(tmp_path / "a.txt", 0.1)
    (tmp_path / "a.stl").write_text("x")
    with pytest.raises(ValueError, match="unit must be"):
        load_mesh(tmp_path / "a.stl", 0.1, unit="furlong")
    with pytest.raises(ValueError, match="timeout"):
        load_mesh(tmp_path / "a.stl", 0.1, timeout=0.0)


def test_inverted_msh_is_oriented_outward_and_sparse_tags_stay_compact(tmp_path):
    from edgecem.primitives import box

    inv = box(1.0, 1.0, 1.0, 0.5).flipped()
    base = 10_000_000_000  # would allocate ~80 GB if indexed densely by max tag
    nv, nt = inv.n_vertices, inv.n_triangles
    lines = [
        "$MeshFormat",
        "4.1 0 8",
        "$EndMeshFormat",
        "$Entities",
        "0 0 1 0",
        "1 -1 -1 -1 1 1 1 0 0",
        "$EndEntities",
        "$Nodes",
        f"1 {nv} {base} {base + nv - 1}",
        f"2 1 0 {nv}",
        *[str(base + i) for i in range(nv)],
        *[f"{v[0]:.12g} {v[1]:.12g} {v[2]:.12g}" for v in inv.vertices],
        "$EndNodes",
        "$Elements",
        f"1 {nt} 1 {nt}",
        f"2 1 2 {nt}",
        *[
            f"{i + 1} {base + t[0]} {base + t[1]} {base + t[2]}"
            for i, t in enumerate(inv.triangles)
        ],
        "$EndElements",
    ]
    path = tmp_path / "inverted_sparse.msh"
    path.write_text("\n".join(lines) + "\n")
    m = load_mesh(path, 0.5)
    assert m.is_closed
    volume = np.einsum("ij,ij->i", m.centroids, m.normals) @ m.areas / 3
    assert volume == pytest.approx(1.0, rel=1e-6)
