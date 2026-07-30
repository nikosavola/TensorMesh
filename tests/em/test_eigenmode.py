"""Cavity eigenmode analysis against the analytic rectangular-box spectrum."""

import numpy as np
import pytest
import torch

from tensormesh import Mesh
from tensormesh.em import (Material, c0, cavity_eigenmodes, material_field,
                           rectangular_cavity_frequencies)

# 50 x 35 x 25 mm box: fundamental just above 5 GHz, no accidental degeneracies
# among the lowest modes beyond the (1,1,1) doublet.
EDGES = (50.0e-3, 35.0e-3, 25.0e-3)


def _scaled(mesh, edges=EDGES):
    return torch.stack([mesh.points[:, i] * edges[i] for i in range(3)], dim=1)


@pytest.fixture(scope="module")
def order2_mesh():
    return Mesh.gen_cube(chara_length=0.22, order=2).double()


@pytest.fixture(scope="module")
def order2_modes(order2_mesh):
    return cavity_eigenmodes(order2_mesh, n_modes=4, points=_scaled(order2_mesh))


# --------------------------------------------------------------------------- #
# The analytic reference itself
# --------------------------------------------------------------------------- #
def test_analytic_spectrum_multiplicities():
    r"""``(1,1,1)`` is a TE/TM doublet; a mode with one zero index is simple."""
    a, b, d = EDGES
    frequencies = rectangular_cavity_frequencies(a, b, d, n_modes=8)
    assert np.all(np.diff(frequencies) >= 0)
    f111 = 0.5 * c0 * np.sqrt(1 / a ** 2 + 1 / b ** 2 + 1 / d ** 2)
    assert np.isclose(frequencies, f111).sum() == 2
    f110 = 0.5 * c0 * np.sqrt(1 / a ** 2 + 1 / b ** 2)
    assert frequencies[0] == pytest.approx(f110)
    assert np.isclose(frequencies, f110).sum() == 1


def test_analytic_spectrum_scales_with_the_refractive_index():
    plain = rectangular_cavity_frequencies(*EDGES, n_modes=4)
    filled = rectangular_cavity_frequencies(*EDGES, n_modes=4, eps_r=4.0)
    assert np.allclose(filled, plain / 2.0)


# --------------------------------------------------------------------------- #
# The solver
# --------------------------------------------------------------------------- #
def test_order2_matches_the_analytic_spectrum(order2_modes):
    exact = rectangular_cavity_frequencies(*EDGES, n_modes=len(order2_modes))
    got = order2_modes.frequency.detach().numpy()
    relative = np.abs(got - exact) / exact
    assert relative.max() < 0.01, (
        f"frequencies {got / 1e9} GHz vs exact {exact / 1e9} GHz, "
        f"max relative error {relative.max():.4f}"
    )


def test_returned_modes_are_divergence_free(order2_modes):
    """Physical modes must clear the filter threshold by a wide margin."""
    assert float(order2_modes.divergence_ratio.max()) < 1e-2
    assert order2_modes.fields.shape == (len(order2_modes),
                                         order2_modes.fields.shape[1], 3)
    # normalised to unit peak magnitude
    for field in order2_modes.fields:
        assert float(field.abs().max()) == pytest.approx(1.0)


def test_frequencies_are_sorted(order2_modes):
    frequency = order2_modes.frequency.detach()
    assert bool((frequency[1:] >= frequency[:-1]).all())


def test_uniform_dielectric_fill_shifts_every_mode_by_sqrt_eps(order2_mesh):
    r"""Filling the cavity uniformly divides every resonance by
    :math:`\sqrt{\varepsilon_r}` exactly — a check that the permittivity enters
    only through the mass matrix."""
    points = _scaled(order2_mesh)
    empty = cavity_eigenmodes(order2_mesh, n_modes=3, points=points)
    eps_cells = material_field(order2_mesh, [], Material(eps_r=4.0))
    filled = cavity_eigenmodes(order2_mesh, n_modes=3, eps_r=eps_cells,
                               points=points)
    ratio = (empty.frequency / filled.frequency).detach().numpy()
    assert np.allclose(ratio, 2.0, rtol=1e-9)


def test_quality_factor_of_a_uniform_fill_is_one_over_tan_delta(order2_mesh,
                                                               order2_modes):
    tan_delta = 2.5e-4
    tand = material_field(order2_mesh, [], Material(tan_delta=tan_delta),
                          quantity="tan_delta")
    Q = order2_modes.quality_factor(order2_mesh, tand,
                                    points=_scaled(order2_mesh))
    assert torch.allclose(Q, torch.full_like(Q, 1.0 / tan_delta), rtol=1e-10)


def test_order1_is_much_worse_than_order2():
    """Documented limitation, pinned so it cannot silently become the default
    recommendation: nodal order-1 curl-curl is badly inaccurate here."""
    mesh = Mesh.gen_cube(chara_length=0.16, order=1).double()
    modes = cavity_eigenmodes(mesh, n_modes=1, points=_scaled(mesh))
    exact = rectangular_cavity_frequencies(*EDGES, n_modes=1)[0]
    error = abs(float(modes.frequency[0].detach()) - exact) / exact
    assert error > 0.005, (
        "order-1 error unexpectedly small — if the formulation improved, relax "
        "the order-2-only guidance in tensormesh.em.curlcurl"
    )


def test_rejects_2d_meshes():
    mesh = Mesh.gen_rectangle(chara_length=0.4).double()
    with pytest.raises(ValueError, match="3D"):
        cavity_eigenmodes(mesh)


def test_rejects_a_wrongly_sized_dirichlet_mask(order2_mesh):
    with pytest.raises(ValueError, match="interleaved layout"):
        cavity_eigenmodes(order2_mesh, n_modes=1,
                          dirichlet_mask=torch.zeros(order2_mesh.n_points,
                                                     dtype=torch.bool))


def test_reports_when_the_filter_runs_out_of_modes(order2_mesh):
    """Asking for more modes than the candidate pool can supply must say so."""
    with pytest.raises(RuntimeError, match="survived the divergence filter"):
        cavity_eigenmodes(order2_mesh, n_modes=6, n_candidates=2,
                          points=_scaled(order2_mesh))


# --------------------------------------------------------------------------- #
# Differentiability
# --------------------------------------------------------------------------- #
def test_permittivity_gradient_matches_the_closed_form(order2_mesh):
    r""":math:`f \propto \varepsilon_r^{-1/2}`, so
    :math:`\partial f/\partial\varepsilon_r = -f/(2\varepsilon_r)` exactly."""
    eps_r = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
    eps_cells = material_field(order2_mesh, [], Material(eps_r=eps_r))
    modes = cavity_eigenmodes(order2_mesh, n_modes=1, eps_r=eps_cells,
                              points=_scaled(order2_mesh))
    frequency = modes.frequency[0]
    frequency.backward()
    expected = -float(frequency.detach()) / (2 * 3.0)
    assert float(eps_r.grad) == pytest.approx(expected, rel=1e-10)


def test_shape_gradient_matches_central_differences(order2_mesh):
    """Stretching the box along x: autograd vs a central finite difference."""
    def frequency_at(scale) -> torch.Tensor:
        edges = (EDGES[0] * scale, EDGES[1], EDGES[2])
        points = torch.stack(
            [order2_mesh.points[:, i] * edges[i] for i in range(3)], dim=1)
        return cavity_eigenmodes(order2_mesh, n_modes=1,
                                 points=points).frequency[0]

    scale = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    (grad,) = torch.autograd.grad(frequency_at(scale), scale)

    step = 1e-5
    fd = (float(frequency_at(torch.tensor(1.0 + step, dtype=torch.float64)))
          - float(frequency_at(torch.tensor(1.0 - step, dtype=torch.float64)))) \
        / (2 * step)
    assert float(grad) == pytest.approx(fd, rel=1e-5)


def test_geometric_log_sensitivities_sum_to_minus_one(order2_mesh):
    """Scaling every edge scales every wavelength, so the three logarithmic
    derivatives of any resonance must add up to exactly -1."""
    edges = [torch.tensor(v, dtype=torch.float64, requires_grad=True)
             for v in EDGES]
    points = torch.stack(
        [order2_mesh.points[:, i] * edges[i] for i in range(3)], dim=1)
    frequency = cavity_eigenmodes(order2_mesh, n_modes=1,
                                  points=points).frequency[0]
    frequency.backward()
    f0 = float(frequency.detach())
    total = sum(float(e.grad) * v / f0 for e, v in zip(edges, EDGES))
    assert total == pytest.approx(-1.0, abs=1e-9)
