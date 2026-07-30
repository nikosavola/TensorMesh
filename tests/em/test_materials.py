"""Materials, per-cell material fields, and their differentiability."""

import math

import pytest
import torch

from tensormesh import Mesh
from tensormesh.em import (SILICON, VACUUM, Material, cell_centroids, eps0,
                           material_field)


@pytest.fixture(scope="module")
def mesh():
    return Mesh.gen_rectangle(chara_length=0.25).double()


def test_vacuum_defaults_are_lossless_and_unity():
    assert float(VACUUM.eps_r) == 1.0
    assert float(VACUUM.mu_r) == 1.0
    assert float(VACUUM.loss_tangent()) == 0.0
    assert VACUUM.complex_eps_r() == pytest.approx(1.0 + 0.0j)


def test_dielectric_loss_tangent_is_frequency_independent():
    material = Material(eps_r=10.0, tan_delta=1e-3)
    assert float(material.loss_tangent()) == pytest.approx(1e-3)
    assert float(material.loss_tangent(frequency=1e9)) == pytest.approx(1e-3)
    # e^{+i omega t} convention: loss sits in the *negative* imaginary part
    assert complex(material.complex_eps_r()) == pytest.approx(10.0 - 1e-2j)


def test_conductivity_adds_a_frequency_dependent_loss_tangent():
    sigma, eps_r, frequency = 1e-3, 4.0, 5e9
    material = Material(eps_r=eps_r, sigma=sigma)
    expected = sigma / (2 * math.pi * frequency * eps0 * eps_r)
    assert float(material.loss_tangent(frequency)) == pytest.approx(expected)
    # halving the frequency doubles the ohmic loss tangent
    assert float(material.loss_tangent(frequency / 2)) == pytest.approx(2 * expected)


def test_conductive_material_requires_a_frequency():
    with pytest.raises(ValueError, match="frequency"):
        Material(sigma=1.0).loss_tangent()


def test_cell_centroids_are_inside_their_cell(mesh):
    centroids = cell_centroids(mesh)
    cells = mesh.elements()
    assert centroids.shape == (cells.shape[0], 2)
    corners = mesh.points[cells]
    assert bool((centroids >= corners.min(dim=1).values - 1e-12).all())
    assert bool((centroids <= corners.max(dim=1).values + 1e-12).all())


def test_material_field_defaults_to_the_background(mesh):
    eps = material_field(mesh, [], SILICON)
    assert eps.shape == (mesh.elements().shape[0],)
    assert torch.allclose(eps, torch.full_like(eps, 11.45))


def test_material_field_regions_apply_in_order(mesh):
    """A later region overwrites an earlier one where the masks overlap."""
    n_cells = mesh.elements().shape[0]
    everything = torch.ones(n_cells, dtype=torch.bool)
    left_half = cell_centroids(mesh)[:, 0] < 0.5

    eps = material_field(mesh, [(everything, Material(eps_r=2.0)),
                                (left_half, Material(eps_r=7.0))])
    assert torch.allclose(eps[left_half], torch.full((int(left_half.sum()),), 7.0,
                                                     dtype=eps.dtype))
    assert torch.allclose(eps[~left_half], torch.full((int((~left_half).sum()),), 2.0,
                                                      dtype=eps.dtype))


def test_material_field_quantities(mesh):
    mu_r = 4.0
    inv_mu = material_field(mesh, [], Material(mu_r=mu_r), quantity="inv_mu_r")
    assert torch.allclose(inv_mu, torch.full_like(inv_mu, 1.0 / mu_r))
    tand = material_field(mesh, [], Material(tan_delta=3e-4), quantity="tan_delta")
    assert torch.allclose(tand, torch.full_like(tand, 3e-4))
    complex_eps = material_field(mesh, [], Material(eps_r=9.0, tan_delta=1e-2),
                                 quantity="complex_eps_r")
    assert complex_eps.is_complex()
    assert torch.allclose(complex_eps, torch.full_like(complex_eps, 9.0 - 0.09j))


def test_material_field_rejects_unknown_quantity(mesh):
    with pytest.raises(ValueError, match="unknown quantity"):
        material_field(mesh, [], quantity="permittivity")


def test_material_field_rejects_node_sized_masks(mesh):
    """The classic mistake: building a region predicate from node coordinates."""
    node_mask = mesh.points[:, 0] < 0.5
    with pytest.raises(ValueError, match="one entry per cell"):
        material_field(mesh, [(node_mask, SILICON)])


def test_material_field_is_differentiable_in_the_material_value(mesh):
    eps_r = torch.tensor(11.45, dtype=torch.float64, requires_grad=True)
    left = cell_centroids(mesh)[:, 0] < 0.5
    eps = material_field(mesh, [(left, Material(eps_r=eps_r))])
    eps.sum().backward()
    # d(sum)/d(eps_r) counts exactly the cells the region claims
    assert float(eps_r.grad) == pytest.approx(float(left.sum()))
