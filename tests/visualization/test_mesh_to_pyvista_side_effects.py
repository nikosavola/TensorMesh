"""``mesh_to_pyvista`` must not touch the CWD or the global NumPy RNG.

The VTU round-trip used to write ``.tmp_mesh_<pid>_<np.random.randint>.vtu``
into ``os.getcwd()``: it failed on a read-only CWD, leaked the file if the
process died mid-call, collided within 10 000 draws, and — the subtle one —
advanced the *global* NumPy random stream, so drawing a plot changed the
results of a seeded training run.
"""
import os

import numpy as np
import pytest

import tensormesh as tm

pv = pytest.importorskip("pyvista")

from tensormesh.visualization.utils import mesh_to_pyvista  # noqa: E402


@pytest.fixture
def mesh():
    return tm.Mesh.gen_rectangle(chara_length=0.5)


def test_does_not_write_into_the_cwd(mesh, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    before = set(os.listdir(tmp_path))
    mesh_to_pyvista(mesh)
    assert set(os.listdir(tmp_path)) == before


def test_leaves_no_scratch_file_anywhere_visible(mesh, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mesh_to_pyvista(mesh)
    assert not list(tmp_path.glob(".tmp_mesh*"))
    assert not list(tmp_path.glob("*.vtu"))


def test_does_not_advance_the_global_numpy_rng(mesh):
    np.random.seed(1234)
    expected = np.random.random()
    np.random.seed(1234)
    mesh_to_pyvista(mesh)
    assert np.random.random() == expected


def test_works_with_a_read_only_cwd(mesh, tmp_path, monkeypatch):
    workdir = tmp_path / "ro"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    workdir.chmod(0o500)
    try:
        result = mesh_to_pyvista(mesh)
        assert result.n_points == mesh.points.shape[0]
    finally:
        workdir.chmod(0o700)


def test_honours_tmpdir(mesh, tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch))
    mesh_to_pyvista(mesh)
    assert not list(scratch.iterdir())        # created and cleaned up


# --------------------------------------------------------------------------
# the conversion itself must still work
# --------------------------------------------------------------------------

def test_round_trip_preserves_geometry(mesh):
    result = mesh_to_pyvista(mesh)
    assert result.n_points == mesh.points.shape[0]
    assert result.n_cells > 0
    # a 2D mesh is padded to 3D by the VTU writer; compare the xy plane
    np.testing.assert_allclose(
        result.points[:, :2], mesh.points.detach().cpu().numpy(), atol=1e-12)


def test_point_data_survives_the_round_trip(mesh):
    values = np.arange(mesh.points.shape[0], dtype=float)
    result = mesh_to_pyvista(mesh, point_data={"f": values})
    np.testing.assert_allclose(result.point_data["f"], values, atol=1e-12)


def test_arrays_are_readable_after_the_tempdir_is_gone(mesh):
    """Guards the .copy(): a lazily-populated reader would fail here."""
    values = np.arange(mesh.points.shape[0], dtype=float)
    result = mesh_to_pyvista(mesh, point_data={"f": values})
    assert float(result.point_data["f"].sum()) == pytest.approx(values.sum())
    assert float(result.points.sum()) == pytest.approx(
        float(mesh.points.sum()))
