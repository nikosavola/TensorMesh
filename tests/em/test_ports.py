"""Port geometry, the vector port operator, and the rectangular-guide helpers."""

import math

import pytest
import torch

from tensormesh import Mesh
from tensormesh.em import (TerminalPort, c0, curl_curl_matrix,
                           evanescent_decay_length, eta0, fold_onto_layout,
                           planar_port_normal, port_operator,
                           rectangular_cutoff_frequency, rectangular_te10_port,
                           tangential_projection, te10_propagation_constant,
                           te10_wave_impedance)

# WR-90
A, B = 22.86e-3, 10.16e-3


@pytest.fixture(scope="module")
def cube():
    return Mesh.gen_cube(chara_length=0.4, order=1).double()


# --------------------------------------------------------------------------- #
# tangential_projection
# --------------------------------------------------------------------------- #
def test_projection_is_symmetric_idempotent_rank_two():
    for normal in (torch.tensor([0.0, 0.0, 1.0]),
                   torch.tensor([1.0, 1.0, 1.0]),
                   torch.tensor([0.0, -3.0, 4.0])):
        P = tangential_projection(normal.double())
        assert torch.allclose(P, P.T)
        assert torch.allclose(P @ P, P, atol=1e-14)
        assert float(torch.linalg.matrix_rank(P)) == 2
        # kills the normal, preserves anything tangential
        unit = normal.double() / normal.double().norm()
        assert torch.allclose(P @ unit, torch.zeros(3, dtype=torch.float64),
                              atol=1e-14)


def test_projection_reproduces_the_double_cross_product():
    r""":math:`(\hat n\times u)\cdot(\hat n\times v) = u^\top P v`."""
    torch.manual_seed(0)
    n = torch.randn(3, dtype=torch.float64)
    unit = n / n.norm()
    u, v = torch.randn(3, dtype=torch.float64), torch.randn(3, dtype=torch.float64)
    lhs = torch.cross(unit, u, dim=0) @ torch.cross(unit, v, dim=0)
    rhs = u @ (tangential_projection(n) @ v)
    assert float(lhs) == pytest.approx(float(rhs), rel=1e-12)


def test_projection_is_sign_independent():
    n = torch.tensor([0.3, -0.5, 0.8], dtype=torch.float64)
    assert torch.allclose(tangential_projection(n), tangential_projection(-n))


# --------------------------------------------------------------------------- #
# planar_port_normal
# --------------------------------------------------------------------------- #
def test_planar_normal_of_a_cube_face(cube):
    face = cube.points[:, 2].abs() < 1e-12
    normal = planar_port_normal(cube, face)
    assert torch.allclose(normal.abs(), torch.tensor([0.0, 0.0, 1.0],
                                                     dtype=torch.float64),
                          atol=1e-12)


def test_planar_normal_rejects_a_non_planar_patch(cube):
    """Two perpendicular faces at once is not a port."""
    x, z = cube.points[:, 0], cube.points[:, 2]
    two_faces = (z.abs() < 1e-12) | (x.abs() < 1e-12)
    with pytest.raises(ValueError, match="not planar"):
        planar_port_normal(cube, two_faces)


def test_planar_normal_rejects_an_empty_patch(cube):
    with pytest.raises(ValueError, match="selects no boundary facets"):
        planar_port_normal(cube, torch.zeros(cube.n_points, dtype=torch.bool))


# --------------------------------------------------------------------------- #
# port_operator
# --------------------------------------------------------------------------- #
def test_port_operator_is_symmetric_and_semidefinite(cube):
    face = cube.points[:, 2].abs() < 1e-12
    B_port = port_operator(cube, face)
    assert B_port.shape == (3 * cube.n_points, 3 * cube.n_points)
    dense = torch.as_tensor(B_port.to_scipy_coo().toarray())
    assert torch.allclose(dense, dense.T, atol=1e-14)
    eigenvalues = torch.linalg.eigvalsh(dense)
    assert float(eigenvalues.min()) > -1e-12          # PSD


def test_port_operator_integrates_the_tangential_field(cube):
    r"""For a z-normal unit face, :math:`u^\top B u = \oint |u_t|^2 = 2` when
    :math:`u = (1, 1, 7)`: the normal component must not contribute."""
    face = cube.points[:, 2].abs() < 1e-12
    B_port = port_operator(cube, face)
    ones = torch.ones(cube.n_points, dtype=torch.float64)
    field = torch.stack((ones, ones, 7.0 * ones), dim=1).reshape(-1)
    assert float(field @ (B_port @ field)) == pytest.approx(2.0, rel=1e-10)


def test_port_operator_ignores_the_normal_component(cube):
    face = cube.points[:, 2].abs() < 1e-12
    B_port = port_operator(cube, face)
    zeros = torch.zeros(cube.n_points, dtype=torch.float64)
    ones = torch.ones(cube.n_points, dtype=torch.float64)
    normal_only = torch.stack((zeros, zeros, ones), dim=1).reshape(-1)
    assert abs(float(normal_only @ (B_port @ normal_only))) < 1e-14


def test_port_operator_rejects_2d():
    mesh = Mesh.gen_rectangle(chara_length=0.5).double()
    with pytest.raises(ValueError, match="3D"):
        port_operator(mesh, mesh.boundary_mask)


# --------------------------------------------------------------------------- #
# fold_onto_layout
# --------------------------------------------------------------------------- #
def test_fold_preserves_the_matrix_action(cube):
    """Folding must not change what the matrix does to a vector."""
    face = cube.points[:, 2].abs() < 1e-12
    K = curl_curl_matrix(cube)
    B_port = port_operator(cube, face)
    folded = fold_onto_layout(K, B_port)
    from tensormesh.sparse import SparseMatrix
    refolded = SparseMatrix(folded, K.row, K.col, K.shape)
    torch.manual_seed(0)
    vector = torch.randn(3 * cube.n_points, dtype=torch.float64)
    assert torch.allclose(refolded @ vector, B_port @ vector, atol=1e-12)


def test_fold_result_can_be_added_to_the_target(cube):
    face = cube.points[:, 2].abs() < 1e-12
    K = curl_curl_matrix(cube)
    folded = fold_onto_layout(K, port_operator(cube, face), dtype=torch.complex128)
    combined = K.values.to(torch.complex128) + 1j * folded
    assert combined.shape == K.values.shape


def test_fold_is_differentiable(cube):
    face = cube.points[:, 2].abs() < 1e-12
    K = curl_curl_matrix(cube)
    B_port = port_operator(cube, face)
    values = B_port.values.detach().requires_grad_(True)
    from tensormesh.sparse import SparseMatrix
    folded = fold_onto_layout(K, SparseMatrix(values, B_port.row, B_port.col,
                                              B_port.shape))
    folded.sum().backward()
    assert torch.allclose(values.grad, torch.ones_like(values))


def test_fold_rejects_entries_outside_the_target_pattern(cube):
    """A pattern that is *not* a subset must fail loudly, not silently drop."""
    from tensormesh.sparse import SparseMatrix
    K = curl_curl_matrix(cube)
    n = K.shape[0]
    stray = SparseMatrix(torch.ones(1, dtype=torch.float64),
                         torch.tensor([0]), torch.tensor([n - 1]), K.shape)
    with pytest.raises(ValueError, match="absent from the target"):
        fold_onto_layout(K, stray)


# --------------------------------------------------------------------------- #
# Rectangular-guide analytics
# --------------------------------------------------------------------------- #
def test_wr90_cutoff_frequencies():
    """Standard WR-90 numbers: TE10 6.557 GHz, TE20 13.114 GHz, TE01 14.754 GHz."""
    assert float(rectangular_cutoff_frequency(A, B, 1, 0)) == \
        pytest.approx(6.5571e9, rel=1e-4)
    assert float(rectangular_cutoff_frequency(A, B, 2, 0)) == \
        pytest.approx(13.1143e9, rel=1e-4)
    assert float(rectangular_cutoff_frequency(A, B, 0, 1)) == \
        pytest.approx(14.7536e9, rel=1e-4)


def test_cutoff_scales_with_the_refractive_index():
    plain = float(rectangular_cutoff_frequency(A, B, 1, 0))
    filled = float(rectangular_cutoff_frequency(A, B, 1, 0, eps_r=4.0))
    assert filled == pytest.approx(plain / 2.0, rel=1e-12)


def test_te10_propagation_constant_matches_the_formula():
    frequency = torch.tensor([9e9, 10e9, 12e9], dtype=torch.float64)
    beta = te10_propagation_constant(A, frequency)
    k0 = 2 * math.pi * frequency / c0
    expected = torch.sqrt(k0 ** 2 - (math.pi / A) ** 2)
    assert torch.allclose(beta.real, expected, rtol=1e-12)
    assert torch.allclose(beta.imag, torch.zeros_like(beta.imag), atol=1e-14)
    # dispersive: beta/k0 < 1 and rises toward 1 with frequency
    ratio = beta.real / k0
    assert bool((ratio < 1).all()) and bool((torch.diff(ratio) > 0).all())


def test_below_cutoff_mode_is_evanescent_and_decaying():
    """The branch must be chosen so ``exp(-i beta z)`` decays, i.e. Im(beta) < 0."""
    beta = te10_propagation_constant(A, torch.tensor([4e9], dtype=torch.float64))
    assert abs(float(beta.real)) < 1e-9
    assert float(beta.imag) < 0.0


def test_te10_wave_impedance_exceeds_free_space_and_falls_with_frequency():
    r"""A TE mode has :math:`Z_w = k_0\eta_0/\beta > \eta_0`, tending to
    :math:`\eta_0` far above cutoff."""
    frequency = torch.tensor([7e9, 9e9, 12e9], dtype=torch.float64)
    Z = te10_wave_impedance(A, frequency).real
    assert bool((Z > eta0).all())
    assert bool((torch.diff(Z) < 0).all())
    far = float(te10_wave_impedance(A, torch.tensor([200e9],
                                                    dtype=torch.float64)).real)
    assert far == pytest.approx(eta0, rel=1e-3)


def test_evanescent_decay_length_grows_toward_cutoff():
    frequency = torch.tensor([9e9, 11e9, 12.5e9], dtype=torch.float64)
    decay = evanescent_decay_length(A, B, frequency)
    assert bool((torch.diff(decay) > 0).all())
    assert float(decay[0]) == pytest.approx(5.0e-3, rel=1e-2)   # ~5 mm at 9 GHz
    # above TE20 cutoff the mode propagates, so there is no decay length
    propagating = evanescent_decay_length(A, B, torch.tensor([14e9],
                                                            dtype=torch.float64))
    assert torch.isinf(propagating).all()


# --------------------------------------------------------------------------- #
# TerminalPort
# --------------------------------------------------------------------------- #
def _guide_mesh():
    """A short WR-90 box, coarse — only the port bookkeeping is under test."""
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        volume = gmsh.model.occ.addBox(0, 0, 0, A, B, 12e-3)
        gmsh.model.occ.synchronize()
        gmsh.model.addPhysicalGroup(3, [volume], 1, "air")
        for option in ("Mesh.MeshSizeMin", "Mesh.MeshSizeMax"):
            gmsh.option.setNumber(option, 7e-3)
        gmsh.option.setNumber("Mesh.ElementOrder", 2)
        gmsh.model.mesh.generate(3)
        gmsh.write("/tmp/tm_test_port.msh")
    finally:
        gmsh.finalize()
    return Mesh.read("/tmp/tm_test_port.msh", reorder=True).double()


@pytest.fixture(scope="module")
def guide():
    return _guide_mesh()


def test_te10_port_profile_is_a_half_sine_along_the_broad_wall(guide):
    face = guide.points[:, 2].abs() < 1e-12
    port = rectangular_te10_port(guide, face, width=A, transverse_axis=0,
                                 polarization_axis=1, name="in")
    x = guide.points[:, 0]
    assert torch.allclose(port.mode[:, 1], torch.sin(math.pi * x / A), atol=1e-12)
    assert torch.allclose(port.mode[:, 0], torch.zeros_like(x))
    assert torch.allclose(port.mode[:, 2], torch.zeros_like(x))
    # vanishes on the narrow walls, peaks at the centre
    on_wall = (x.abs() < 1e-12) | ((x - A).abs() < 1e-12)
    assert float(port.mode[on_wall, 1].abs().max()) < 1e-12


def test_te10_port_impedance_tracks_the_sweep(guide):
    face = guide.points[:, 2].abs() < 1e-12
    port = rectangular_te10_port(guide, face, width=A, transverse_axis=0,
                                 polarization_axis=1)
    frequency = torch.tensor([9e9, 11e9], dtype=torch.float64)
    # the port reports the raw (possibly complex) wave impedance; the driven
    # solver is what checks it is real, i.e. that the mode propagates
    assert torch.allclose(port.impedance(frequency),
                          te10_wave_impedance(A, frequency))


def test_te10_port_width_is_differentiable(guide):
    """The mode profile depends on the broad-wall width, so shape gradients flow."""
    face = guide.points[:, 2].abs() < 1e-12
    width = torch.tensor(A, dtype=torch.float64, requires_grad=True)
    port = rectangular_te10_port(guide, face, width=width, transverse_axis=0,
                                 polarization_axis=1)
    port.mode.sum().backward()
    assert torch.isfinite(width.grad) and float(width.grad) != 0.0


def test_mode_vector_confines_to_the_face_and_respects_constraints(guide):
    face = guide.points[:, 2].abs() < 1e-12
    port = rectangular_te10_port(guide, face, width=A, transverse_axis=0,
                                 polarization_axis=1)
    vector = port.mode_vector().reshape(-1, 3)
    assert float(vector[~face].abs().max()) == 0.0
    assert float(vector[face].abs().max()) > 0.1

    free = torch.ones(3 * guide.n_points, dtype=torch.bool)
    free[1::3] = False                                      # clamp every E_y
    constrained = port.mode_vector(free_mask=free)
    assert float(constrained.abs().max()) == 0.0


def test_terminal_port_validates_its_inputs(guide):
    face = guide.points[:, 2].abs() < 1e-12
    good = torch.zeros(guide.n_points, 3, dtype=torch.float64)
    with pytest.raises(ValueError, match=r"expected \[n_points, 3\]"):
        TerminalPort(boundary_mask=face, mode=torch.zeros(guide.n_points))
    with pytest.raises(ValueError, match="but mode has"):
        TerminalPort(boundary_mask=torch.zeros(5, dtype=torch.bool), mode=good)
    with pytest.raises(ValueError, match="selects no nodes"):
        TerminalPort(boundary_mask=torch.zeros_like(face), mode=good)


def test_te10_port_rejects_a_degenerate_axis_pair(guide):
    face = guide.points[:, 2].abs() < 1e-12
    with pytest.raises(ValueError, match="must differ"):
        rectangular_te10_port(guide, face, width=A, transverse_axis=1,
                              polarization_axis=1)
