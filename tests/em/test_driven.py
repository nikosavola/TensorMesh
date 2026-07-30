r"""Driven N-port solver against the closed forms a rectangular guide provides.

Three exact references, all for WR-90 air-filled guide:

* a matched straight section — :math:`S_{11}=0`, :math:`S_{21}=e^{-i\beta L}`;
* a PEC-shorted section — :math:`S_{11}=-e^{-2i\beta L}`;
* and, for any lossless reciprocal structure, :math:`\mathbf S=\mathbf S^\top`
  with :math:`\mathbf S^H\mathbf S=\mathbf I`.

Meshes are kept deliberately coarse; the tolerances below are what that coarseness
buys, and :func:`test_refinement_improves_the_reflection_floor` pins the trend.
"""

import math

import pytest
import torch

from tensormesh import Mesh
from tensormesh.em import (Material, SParameters, driven_terminal,
                           evanescent_decay_length, material_field, pec_mask,
                           rectangular_te10_port, te10_propagation_constant,
                           te10_wave_impedance)

A, B = 22.86e-3, 10.16e-3            # WR-90
LENGTH = 30.0e-3
MID_BAND = 10.0e9


def guide_mesh(length: float = LENGTH, h: float = 4.5e-3, order: int = 2,
               path: str = "/tmp/tm_test_driven.msh") -> Mesh:
    """A WR-90 box ``length`` long along z (physical scale, uniform elements)."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        volume = gmsh.model.occ.addBox(0, 0, 0, A, B, length)
        gmsh.model.occ.synchronize()
        gmsh.model.addPhysicalGroup(3, [volume], 1, "air")
        for option in ("Mesh.MeshSizeMin", "Mesh.MeshSizeMax"):
            gmsh.option.setNumber(option, h)
        gmsh.option.setNumber("Mesh.ElementOrder", order)
        gmsh.model.mesh.generate(3)
        gmsh.write(path)
    finally:
        gmsh.finalize()
    return Mesh.read(path, reorder=True).double()


def two_ports(mesh: Mesh, length: float = LENGTH, *, points=None,
              width=None) -> list:
    z = mesh.points[:, 2]
    tol = 1e-9 * length
    return [
        rectangular_te10_port(mesh, z.abs() < tol, width=width or A,
                              transverse_axis=0, polarization_axis=1,
                              name="in", points=points),
        rectangular_te10_port(mesh, (z - length).abs() < tol, width=width or A,
                              transverse_axis=0, polarization_axis=1,
                              name="out", points=points),
    ]


@pytest.fixture(scope="module")
def mesh():
    return guide_mesh()


@pytest.fixture(scope="module")
def straight(mesh):
    frequency = torch.tensor([9.0e9, MID_BAND, 11.0e9], dtype=torch.float64)
    return driven_terminal(mesh, two_ports(mesh), frequency)


# --------------------------------------------------------------------------- #
# Straight section: the exact two-port
# --------------------------------------------------------------------------- #
def test_returns_sparameters_of_the_right_shape(straight):
    assert isinstance(straight, SParameters)
    assert straight.S.shape == (3, 2, 2)
    assert straight.port_names == ("in", "out")
    assert straight.S.is_complex()


def test_matched_section_barely_reflects(straight):
    assert float(straight.S[:, 0, 0].detach().abs().max()) < 2e-3


def test_matched_section_transmits_everything(straight):
    magnitude = straight.S[:, 1, 0].detach().abs()
    assert torch.allclose(magnitude, torch.ones_like(magnitude), atol=1e-4)


def test_transmission_phase_matches_the_analytic_beta(straight):
    r""":math:`\angle S_{21} = -\beta L`, to the mesh's phase accuracy."""
    beta = te10_propagation_constant(A, straight.frequency)
    for k in range(straight.n_freq):
        exact = torch.exp(-1j * beta[k] * LENGTH)
        error = float(torch.angle(straight.S[k, 1, 0].detach() / exact))
        electrical = float(beta[k].real) * LENGTH
        assert abs(error) / electrical < 3e-3, (k, error, electrical)


def test_reciprocity_is_exact_to_round_off(straight):
    """The operator is complex *symmetric*, so S comes out symmetric exactly."""
    assert float(straight.reciprocity_error().max()) < 1e-13


def test_lossless_section_conserves_power(straight):
    assert float(straight.unitarity_error().max()) < 1e-3
    assert float(straight.passivity().max()) < 1.0 + 1e-9


def test_port_impedance_is_the_te10_wave_impedance(straight):
    expected = te10_wave_impedance(A, straight.frequency).real
    assert torch.allclose(straight.port_impedance[:, 0], expected, rtol=1e-12)
    assert torch.allclose(straight.port_impedance[:, 1], expected, rtol=1e-12)


def test_scalar_frequency_is_accepted(mesh):
    sp = driven_terminal(mesh, two_ports(mesh), MID_BAND)
    assert sp.S.shape == (1, 2, 2)


def test_reference_impedance_argument_renormalises(mesh):
    frequency = torch.tensor([MID_BAND], dtype=torch.float64)
    raw = driven_terminal(mesh, two_ports(mesh), frequency)
    renormalised = driven_terminal(mesh, two_ports(mesh), frequency,
                                   reference_impedance=50.0)
    assert torch.allclose(renormalised.port_impedance,
                          torch.full_like(renormalised.port_impedance, 50.0))
    assert torch.allclose(renormalised.S, raw.renormalize(50.0).S, atol=1e-12)
    # Z is reference-independent, so it must survive the renormalisation
    assert torch.allclose(renormalised.to_impedance(), raw.to_impedance(),
                          rtol=1e-8)


def test_refinement_improves_the_reflection_floor():
    """|S11| of a matched section is pure discretisation error, so refining must
    drive it down.

    Not asserted point-to-point monotonically: the floor is the residual impedance
    mismatch of a particular unstructured mesh, so it fluctuates by a factor of a
    few between neighbouring sizes even while trending down. The claim that
    matters — and that a broken port normalisation would fail — is that it falls
    by an order of magnitude over a real refinement.
    """
    frequency = torch.tensor([MID_BAND], dtype=torch.float64)
    floors = []
    for h in (7.5e-3, 4.5e-3, 3.2e-3):
        mesh = guide_mesh(h=h, path="/tmp/tm_test_driven_conv.msh")
        sp = driven_terminal(mesh, two_ports(mesh), frequency)
        floors.append(float(sp.S[0, 0, 0].detach().abs()))
    assert min(floors[1:]) < floors[0] / 5.0, floors
    assert max(floors) < 1e-2, floors


# --------------------------------------------------------------------------- #
# Shorted section: the exact one-port
# --------------------------------------------------------------------------- #
def test_shorted_section_reflects_with_the_round_trip_phase(mesh):
    r"""One port declared; everything else is PEC by default, so the far end is a
    short and :math:`S_{11} = -e^{-2i\beta L}`."""
    frequency = torch.tensor([9.5e9, 10.5e9], dtype=torch.float64)
    ports = two_ports(mesh)[:1]
    sp = driven_terminal(mesh, ports, frequency)
    assert sp.S.shape == (2, 1, 1)
    beta = te10_propagation_constant(A, frequency)
    for k in range(2):
        exact = -torch.exp(-2j * beta[k] * LENGTH)
        got = sp.S[k, 0, 0].detach()
        assert float(got.abs()) == pytest.approx(1.0, abs=1e-3)
        assert abs(float(torch.angle(got / exact))) < 2e-2


# --------------------------------------------------------------------------- #
# Physics knobs
# --------------------------------------------------------------------------- #
def test_dielectric_fill_shortens_the_guide_wavelength(mesh):
    r"""Filling with :math:`\varepsilon_r` raises :math:`\beta`, so the
    transmission phase advances further over the same length."""
    frequency = torch.tensor([MID_BAND], dtype=torch.float64)
    eps_r = 1.6
    filled_ports = [
        rectangular_te10_port(mesh, port.boundary_mask, width=A,
                              transverse_axis=0, polarization_axis=1,
                              eps_r=eps_r, name=port.name)
        for port in two_ports(mesh)
    ]
    sp = driven_terminal(mesh, filled_ports, frequency,
                         eps_r=material_field(mesh, [], Material(eps_r=eps_r)))
    beta = te10_propagation_constant(A, frequency, eps_r=eps_r)
    exact = torch.exp(-1j * beta[0] * LENGTH)
    assert abs(float(torch.angle(sp.S[0, 1, 0].detach() / exact))) < 3e-2
    assert float(sp.S[0, 1, 0].detach().abs()) == pytest.approx(1.0, abs=2e-3)


def test_lossy_fill_attenuates_transmission(mesh):
    r"""A complex :math:`\varepsilon_r` must reduce :math:`|S_{21}|` below 1 and
    make the network non-unitary while staying passive and reciprocal."""
    frequency = torch.tensor([MID_BAND], dtype=torch.float64)
    lossy = material_field(mesh, [], Material(eps_r=1.0, tan_delta=0.05),
                           quantity="complex_eps_r")
    sp = driven_terminal(mesh, two_ports(mesh), frequency, eps_r=lossy)
    assert float(sp.S[0, 1, 0].detach().abs()) < 0.99
    assert float(sp.passivity().max()) < 1.0
    assert float(sp.reciprocity_error().max()) < 1e-12


def test_penalty_zero_still_solves_but_reflects_more(mesh):
    """The divergence penalty is consistent, not essential — but it helps."""
    frequency = torch.tensor([MID_BAND], dtype=torch.float64)
    with_penalty = driven_terminal(mesh, two_ports(mesh), frequency, penalty=1.0)
    without = driven_terminal(mesh, two_ports(mesh), frequency, penalty=0.0)
    assert float(without.S[0, 0, 0].detach().abs()) > \
        float(with_penalty.S[0, 0, 0].detach().abs())


def test_explicit_dirichlet_mask_is_honoured(mesh):
    """Passing the default mask explicitly must reproduce the default result."""
    frequency = torch.tensor([MID_BAND], dtype=torch.float64)
    ports = two_ports(mesh)
    union = ports[0].boundary_mask | ports[1].boundary_mask
    explicit = driven_terminal(mesh, ports, frequency,
                               dirichlet_mask=pec_mask(mesh, exclude=union))
    default = driven_terminal(mesh, ports, frequency)
    assert torch.allclose(explicit.S, default.S, atol=1e-12)


# --------------------------------------------------------------------------- #
# Error paths
# --------------------------------------------------------------------------- #
def test_rejects_no_ports(mesh):
    with pytest.raises(ValueError, match="at least one excitation"):
        driven_terminal(mesh, [], MID_BAND)


def test_rejects_overlapping_ports(mesh):
    port = two_ports(mesh)[0]
    with pytest.raises(ValueError, match="shares"):
        driven_terminal(mesh, [port, port], MID_BAND)


def test_rejects_2d_mesh():
    flat = Mesh.gen_rectangle(chara_length=0.4).double()
    with pytest.raises(ValueError, match="3D"):
        driven_terminal(flat, [], MID_BAND)


def test_rejects_a_wrongly_sized_dirichlet_mask(mesh):
    with pytest.raises(ValueError, match="interleaved layout"):
        driven_terminal(mesh, two_ports(mesh), MID_BAND,
                        dirichlet_mask=torch.zeros(mesh.n_points,
                                                   dtype=torch.bool))


def test_rejects_non_positive_frequency(mesh):
    with pytest.raises(ValueError, match="must be positive"):
        driven_terminal(mesh, two_ports(mesh), 0.0)


def test_rejects_a_below_cutoff_port(mesh):
    """A port below its cutoff carries no real power, so there is no S to report."""
    below = 0.5 * float(te10_propagation_constant(A, torch.tensor([1e9])).real) + 4e9
    with pytest.raises(ValueError, match="evanescent"):
        driven_terminal(mesh, two_ports(mesh), below)


def test_rejects_a_multidimensional_frequency(mesh):
    with pytest.raises(ValueError, match="scalar or 1D"):
        driven_terminal(mesh, two_ports(mesh),
                        torch.full((2, 2), MID_BAND, dtype=torch.float64))


# --------------------------------------------------------------------------- #
# Differentiability
# --------------------------------------------------------------------------- #
def _phase(mesh, *, stretch=None, eps_r=None) -> torch.Tensor:
    """``angle(S21)`` with a live graph in ``stretch`` / ``eps_r``."""
    points = mesh.points
    if stretch is not None:
        points = torch.stack((points[:, 0], points[:, 1],
                              points[:, 2] * stretch), dim=1)
    keywords = {}
    if eps_r is not None:
        keywords["eps_r"] = material_field(mesh, [], Material(eps_r=eps_r))
    sp = driven_terminal(mesh, two_ports(mesh, points=points),
                         torch.tensor([MID_BAND], dtype=torch.float64),
                         points=points, **keywords)
    return torch.angle(sp.S[0, 1, 0])


def test_length_gradient_matches_finite_differences_and_minus_beta(mesh):
    r"""``d(angle S21)/d(stretch) = -beta L`` — a true shape derivative, taken
    through a differentiable stretch of the node coordinates."""
    stretch = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    (gradient,) = torch.autograd.grad(_phase(mesh, stretch=stretch), stretch)

    step = 1e-5
    fd = (float(_phase(mesh, stretch=torch.tensor(1.0 + step, dtype=torch.float64)))
          - float(_phase(mesh, stretch=torch.tensor(1.0 - step,
                                                    dtype=torch.float64)))) / (2 * step)
    assert float(gradient) == pytest.approx(fd, rel=1e-6)

    beta = float(te10_propagation_constant(A, torch.tensor([MID_BAND]))[0].real)
    assert float(gradient) == pytest.approx(-beta * LENGTH, rel=1e-2)


def test_permittivity_gradient_matches_finite_differences_and_closed_form(mesh):
    r"""``d(angle S21)/d(eps_r) = -L k0^2/(2 beta)``."""
    eps_r = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    (gradient,) = torch.autograd.grad(_phase(mesh, eps_r=eps_r), eps_r)

    step = 1e-6
    fd = (float(_phase(mesh, eps_r=torch.tensor(1.0 + step, dtype=torch.float64)))
          - float(_phase(mesh, eps_r=torch.tensor(1.0 - step,
                                                  dtype=torch.float64)))) / (2 * step)
    assert float(gradient) == pytest.approx(fd, rel=1e-6)

    k0 = 2 * math.pi * MID_BAND / 299_792_458.0
    beta = float(te10_propagation_constant(A, torch.tensor([MID_BAND]))[0].real)
    assert float(gradient) == pytest.approx(-LENGTH * k0 ** 2 / (2 * beta), rel=1e-2)


def test_db_objective_is_differentiable(mesh):
    """The realistic optimisation objective: insertion loss in dB."""
    eps_r = torch.tensor(1.2, dtype=torch.float64, requires_grad=True)
    sp = driven_terminal(mesh, two_ports(mesh),
                         torch.tensor([MID_BAND], dtype=torch.float64),
                         eps_r=material_field(mesh, [], Material(eps_r=eps_r)))
    sp.db()[0, 1, 0].backward()
    assert torch.isfinite(eps_r.grad)


# --------------------------------------------------------------------------- #
# Three ports: properties no two-port test can catch
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def tee():
    """A symmetric WR-90 tee with its ports set back from the junction.

    The arms are sized from :func:`evanescent_decay_length`: single-mode ports
    mis-terminate the higher-order modes a junction radiates, so power
    conservation only holds once those have decayed.
    """
    import gmsh

    frequency = torch.tensor([10.0e9], dtype=torch.float64)
    setback = 5.0 * float(evanescent_decay_length(A, B, float(frequency[0])))
    main_length = 2.0 * setback + A
    branch_length = setback
    origin = 0.5 * (main_length - A)

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ
        fused, _ = occ.fuse([(3, occ.addBox(0, 0, 0, A, B, main_length))],
                            [(3, occ.addBox(A, 0, origin, branch_length, B, A))])
        occ.synchronize()
        gmsh.model.addPhysicalGroup(3, [tag for _, tag in fused], 1, "air")
        for option in ("Mesh.MeshSizeMin", "Mesh.MeshSizeMax"):
            gmsh.option.setNumber(option, 5.0e-3)
        gmsh.option.setNumber("Mesh.ElementOrder", 2)
        gmsh.model.mesh.generate(3)
        gmsh.write("/tmp/tm_test_tee.msh")
    finally:
        gmsh.finalize()
    mesh = Mesh.read("/tmp/tm_test_tee.msh", reorder=True).double()

    x, z = mesh.points[:, 0], mesh.points[:, 2]
    tol = 1e-9 * main_length
    ports = [
        rectangular_te10_port(mesh, z.abs() < tol, width=A, transverse_axis=0,
                              polarization_axis=1, name="P1"),
        rectangular_te10_port(mesh, (z - main_length).abs() < tol, width=A,
                              transverse_axis=0, polarization_axis=1, name="P2"),
        rectangular_te10_port(mesh, (x - (A + branch_length)).abs() < tol,
                              width=A, transverse_axis=2, polarization_axis=1,
                              origin=origin, name="P3"),
    ]
    return driven_terminal(mesh, ports, frequency)


def test_three_port_shape_and_names(tee):
    assert tee.S.shape == (1, 3, 3)
    assert tee.port_names == ("P1", "P2", "P3")


def test_three_port_is_reciprocal(tee):
    assert float(tee.reciprocity_error().max()) < 1e-12


def test_three_port_conserves_power(tee):
    """Lossless and fully enclosed, so every column must sum to unit power."""
    power = (tee.S[0].detach().abs() ** 2).sum(dim=0)
    assert torch.allclose(power, torch.ones_like(power), atol=2e-3), power
    assert float(tee.passivity().max()) < 1.0 + 1e-9


def test_three_port_respects_the_geometric_symmetry(tee):
    r"""The tee is symmetric about its mid-plane, so :math:`S_{11}=S_{22}` and
    :math:`S_{31}=S_{32}`. Nothing in the solver knows that."""
    S = tee.S[0].detach()
    scale = float(S.abs().max())
    assert float((S[0, 0] - S[1, 1]).abs()) < 1e-2 * scale
    assert float((S[2, 0] - S[2, 1]).abs()) < 1e-2 * scale


def test_three_port_splits_power_into_both_arms(tee):
    """A tee is a divider: both the through and branch arms must carry real power."""
    S = tee.S[0].detach()
    assert 0.1 < float(S[1, 0].abs()) < 0.99
    assert 0.1 < float(S[2, 0].abs()) < 0.99
