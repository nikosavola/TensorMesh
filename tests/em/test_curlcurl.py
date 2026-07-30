"""Vector curl-curl operators and the PEC boundary mask."""

import pytest
import torch

from tensormesh import Mesh
from tensormesh.em import (curl_curl_matrix, curl_operator, divergence_matrix,
                           pec_mask, vector_mass_matrix)
from tensormesh.em.curlcurl import boundary_facet_normals


@pytest.fixture(scope="module")
def cube():
    return Mesh.gen_cube(chara_length=0.5, order=1).double()


# --------------------------------------------------------------------------- #
# curl_operator
# --------------------------------------------------------------------------- #
def test_curl_operator_is_the_cross_product_matrix():
    torch.manual_seed(0)
    g = torch.randn(3, dtype=torch.float64)
    u = torch.randn(3, dtype=torch.float64)
    assert torch.allclose(curl_operator(g) @ u, torch.cross(g, u, dim=0))


def test_curl_operator_columns_are_the_basis_curls():
    r"""Column ``c`` must be :math:`\nabla N \times \mathbf e_c`."""
    g = torch.tensor([0.3, -1.2, 2.0], dtype=torch.float64)
    C = curl_operator(g)
    for c in range(3):
        e = torch.zeros(3, dtype=torch.float64)
        e[c] = 1.0
        assert torch.allclose(C[:, c], torch.cross(g, e, dim=0))


def test_curl_operator_annihilates_its_own_gradient_direction():
    g = torch.tensor([1.0, 2.0, -0.5], dtype=torch.float64)
    assert torch.allclose(curl_operator(g) @ g, torch.zeros(3, dtype=torch.float64))


# --------------------------------------------------------------------------- #
# Assembled operators
# --------------------------------------------------------------------------- #
def test_operators_are_symmetric_and_correctly_sized(cube):
    n = 3 * cube.n_points
    for matrix in (curl_curl_matrix(cube), vector_mass_matrix(cube),
                   divergence_matrix(cube)):
        assert matrix.shape == (n, n)
        dense = matrix.to_scipy_coo().toarray()
        assert abs(dense - dense.T).max() < 1e-12 * abs(dense).max()


def test_vector_mass_integrates_the_volume(cube):
    """``1^T M 1`` over one component is the domain volume (unit cube)."""
    M = vector_mass_matrix(cube)
    ones = torch.zeros(3 * cube.n_points, dtype=torch.float64)
    ones[0::3] = 1.0                                     # E = e_x everywhere
    assert float(ones @ (M @ ones)) == pytest.approx(1.0, rel=1e-10)


def test_scaling_the_permittivity_scales_the_mass_matrix(cube):
    eps_r = 7.5
    M1 = vector_mass_matrix(cube)
    M2 = vector_mass_matrix(cube, eps_r)
    assert torch.allclose(M2.values, eps_r * M1.values)


def _interleave(*components):
    """Pack per-node components into the ``dof = 3*node + component`` layout."""
    return torch.stack(components, dim=1).reshape(-1)


def test_both_operators_annihilate_a_constant_field(cube):
    """A uniform E has neither curl nor divergence, exactly."""
    ones = torch.ones(cube.n_points, dtype=torch.float64)
    E = _interleave(2.0 * ones, -1.0 * ones, 3.0 * ones)
    for matrix in (curl_curl_matrix(cube), divergence_matrix(cube)):
        assert abs(float(E @ (matrix @ E))) < 1e-12


def test_divergence_energy_of_a_known_field_is_exact(cube):
    r"""``E = (x, 0, 0)`` is linear, hence exact in P1: :math:`\nabla\cdot E = 1`
    and :math:`\nabla\times E = 0`, so over the unit cube the divergence energy is
    the volume and the curl energy vanishes."""
    x = cube.points[:, 0]
    zero = torch.zeros_like(x)
    E = _interleave(x, zero, zero)
    assert float(E @ (divergence_matrix(cube) @ E)) == pytest.approx(1.0, rel=1e-10)
    assert abs(float(E @ (curl_curl_matrix(cube) @ E))) < 1e-12


def test_curl_energy_of_a_known_field_is_exact(cube):
    r"""``E = (0, z, 0)`` gives :math:`\nabla\times E = (-1, 0, 0)` and
    :math:`\nabla\cdot E = 0` — the complementary check."""
    z = cube.points[:, 2]
    zero = torch.zeros_like(z)
    E = _interleave(zero, z, zero)
    assert float(E @ (curl_curl_matrix(cube) @ E)) == pytest.approx(1.0, rel=1e-10)
    assert abs(float(E @ (divergence_matrix(cube) @ E))) < 1e-12


def test_per_cell_coefficient_is_accepted_and_weighted(cube):
    n_cells = cube.elements().shape[0]
    eps = torch.full((n_cells,), 3.0, dtype=torch.float64)
    assert torch.allclose(vector_mass_matrix(cube, eps).values,
                          vector_mass_matrix(cube, 3.0).values)


def test_wrong_sized_coefficient_is_rejected(cube):
    with pytest.raises(ValueError, match="one value per cell"):
        vector_mass_matrix(cube, torch.ones(7, dtype=torch.float64))


def test_curl_curl_rejects_2d_meshes():
    mesh = Mesh.gen_rectangle(chara_length=0.5).double()
    with pytest.raises(ValueError, match="3D"):
        curl_curl_matrix(mesh)


def test_mass_matrix_is_differentiable_in_the_permittivity(cube):
    eps_r = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    M = vector_mass_matrix(cube, eps_r)
    M.values.sum().backward()
    reference = float(vector_mass_matrix(cube, 1.0).values.sum())
    assert float(eps_r.grad) == pytest.approx(reference, rel=1e-12)


# --------------------------------------------------------------------------- #
# PEC mask
# --------------------------------------------------------------------------- #
def test_boundary_facet_normals_are_axis_aligned_on_a_cube(cube):
    normals, facet_nodes = boundary_facet_normals(cube)
    assert normals.shape[0] == facet_nodes.shape[0] > 0
    assert torch.allclose(normals.norm(dim=1),
                          torch.ones(normals.shape[0], dtype=torch.float64))
    # every normal has exactly one nonzero component
    assert bool((normals.abs().max(dim=1).values > 1.0 - 1e-9).all())


def test_pec_mask_clamps_tangential_components_on_a_cube(cube):
    r"""On the ``x = 0`` face, PEC clamps :math:`E_y` and :math:`E_z` but leaves
    :math:`E_x` free — except at the edges, where a second face joins in."""
    mask = pec_mask(cube).reshape(cube.n_points, 3)
    x, y, z = cube.points[:, 0], cube.points[:, 1], cube.points[:, 2]
    tol = 1e-12
    on_x0 = x.abs() < tol
    on_other = (y.abs() < tol) | ((y - 1).abs() < tol) | \
               (z.abs() < tol) | ((z - 1).abs() < tol)
    face_interior = on_x0 & ~on_other
    assert bool(face_interior.any())
    assert bool(mask[face_interior, 1].all())            # E_y clamped
    assert bool(mask[face_interior, 2].all())            # E_z clamped
    assert not bool(mask[face_interior, 0].any())        # E_x free


def test_pec_mask_pins_all_components_at_a_corner(cube):
    mask = pec_mask(cube).reshape(cube.n_points, 3)
    corner = ((cube.points - torch.tensor([0.0, 0.0, 0.0],
                                          dtype=torch.float64)).norm(dim=1) < 1e-12)
    assert bool(corner.any())
    assert bool(mask[corner].all())


def test_pec_mask_leaves_the_interior_free(cube):
    mask = pec_mask(cube).reshape(cube.n_points, 3)
    interior = ~cube.boundary_mask
    assert bool(interior.any())
    assert not bool(mask[interior].any())


def test_pec_mask_rejects_non_axis_aligned_walls():
    """A sphere's normals are not axis-aligned, so the per-component reduction of
    ``n x E = 0`` does not apply — the failure must be explicit, not silent."""
    sphere = Mesh.gen_sphere(chara_length=0.5).double()
    with pytest.raises(NotImplementedError, match="axis-aligned"):
        pec_mask(sphere)
