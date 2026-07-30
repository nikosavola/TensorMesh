"""Quasi-TEM transmission-line extraction against closed-form references.

Two references are used, both exact:

* a **parallel-plate** line, where the field is uniform, so the extraction has to
  reproduce :math:`C = \\varepsilon_0\\varepsilon_r W/h` and
  :math:`Z_0 = (h/W)\\,\\eta_0/\\sqrt{\\varepsilon_r}` to machine precision (the
  solution is linear, hence exact in P1);
* a **coplanar waveguide**, where Wen's conformal-mapping solution gives
  :math:`\\varepsilon_\\text{eff} = (1+\\varepsilon_r)/2` and a closed form for
  :math:`Z_0` — approached to a fraction of a percent on a graded mesh.
"""

import math

import pytest
import torch

from tensormesh import Mesh
from tensormesh.em import (SILICON, Material, capacitance_per_length,
                           cell_centroids, cpw_analytic, electrostatic_potential,
                           energy_participation, eps0, eta0, line_parameters,
                           material_field)
from tensormesh.em.transmission_line import LineParameters

PLATE_WIDTH = 4.0          # the "line" cross-section is width x height
PLATE_HEIGHT = 1.0


@pytest.fixture(scope="module")
def plate():
    """Parallel-plate cross-section: driven top edge, grounded bottom edge."""
    return Mesh.gen_rectangle(chara_length=0.2, right=PLATE_WIDTH,
                              top=PLATE_HEIGHT).double()


def plate_masks(mesh):
    y = mesh.points[:, 1]
    return (y - PLATE_HEIGHT).abs() < 1e-12, y.abs() < 1e-12


# --------------------------------------------------------------------------- #
# Parallel plate: exact
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("eps_r", [1.0, 3.9, 11.45])
def test_parallel_plate_capacitance_is_exact(plate, eps_r):
    r"""The plate field is uniform, so :math:`C = \varepsilon_0\varepsilon_r W/h`
    and P1 reproduces it exactly (the potential is linear in y).

    Side edges are left natural (Neumann), which is the correct 2D idealisation of
    an infinitely wide plate pair.
    """
    signal, ground = plate_masks(plate)
    C = capacitance_per_length(plate, signal_mask=signal, ground_mask=ground,
                               eps_r=eps_r)
    expected = eps0 * eps_r * PLATE_WIDTH / PLATE_HEIGHT
    assert float(C) == pytest.approx(expected, rel=1e-12)


def test_parallel_plate_line_parameters_are_exact(plate):
    eps_r = 3.9
    signal, ground = plate_masks(plate)
    line = line_parameters(plate, signal_mask=signal, ground_mask=ground,
                           eps_r=eps_r)
    assert float(line.eps_eff) == pytest.approx(eps_r, rel=1e-12)
    assert float(line.Z0) == pytest.approx(
        PLATE_HEIGHT / PLATE_WIDTH * eta0 / math.sqrt(eps_r), rel=1e-12)
    assert float(line.v_phase) == pytest.approx(
        299_792_458.0 / math.sqrt(eps_r), rel=1e-12)
    # L is purely geometric: it must not move with the dielectric
    vacuum = line_parameters(plate, signal_mask=signal, ground_mask=ground)
    assert float(line.L) == pytest.approx(float(vacuum.L), rel=1e-12)


def test_kinetic_inductance_raises_impedance_and_slows_the_wave(plate):
    signal, ground = plate_masks(plate)
    plain = line_parameters(plate, signal_mask=signal, ground_mask=ground)
    Lk = 0.5 * float(plain.L)
    loaded = line_parameters(plate, signal_mask=signal, ground_mask=ground,
                             kinetic_inductance=Lk)
    assert float(loaded.C) == pytest.approx(float(plain.C), rel=1e-12)
    assert float(loaded.L) == pytest.approx(1.5 * float(plain.L), rel=1e-12)
    assert float(loaded.Z0) == pytest.approx(
        math.sqrt(1.5) * float(plain.Z0), rel=1e-12)
    assert float(loaded.v_phase) == pytest.approx(
        float(plain.v_phase) / math.sqrt(1.5), rel=1e-12)


def test_potential_respects_the_dirichlet_data(plate):
    signal, ground = plate_masks(plate)
    potential, _ = electrostatic_potential(plate, signal_mask=signal,
                                           ground_mask=ground, voltage=2.5)
    assert torch.allclose(potential[signal],
                          torch.full_like(potential[signal], 2.5))
    assert torch.allclose(potential[ground], torch.zeros_like(potential[ground]))
    # uniform field: phi = 2.5 * y / h everywhere
    assert torch.allclose(potential, 2.5 * plate.points[:, 1] / PLATE_HEIGHT,
                          atol=1e-12)


def test_overlapping_conductor_masks_are_rejected(plate):
    signal, ground = plate_masks(plate)
    with pytest.raises(ValueError, match="overlap"):
        capacitance_per_length(plate, signal_mask=signal,
                               ground_mask=ground | signal)


def test_missing_ground_is_rejected(plate):
    signal, _ = plate_masks(plate)
    with pytest.raises(ValueError, match="ground_mask selects no nodes"):
        capacitance_per_length(plate, signal_mask=signal,
                               ground_mask=torch.zeros_like(signal))


def test_missing_signal_is_rejected(plate):
    _, ground = plate_masks(plate)
    with pytest.raises(ValueError, match="signal_mask selects no nodes"):
        capacitance_per_length(plate, signal_mask=torch.zeros_like(ground),
                               ground_mask=ground)


# --------------------------------------------------------------------------- #
# Energy participation
# --------------------------------------------------------------------------- #
def test_participation_of_the_whole_domain_is_one(plate):
    signal, ground = plate_masks(plate)
    n_cells = plate.elements().shape[0]
    potential, _ = electrostatic_potential(plate, signal_mask=signal,
                                           ground_mask=ground)
    everything = torch.ones(n_cells, dtype=torch.bool)
    nothing = torch.zeros(n_cells, dtype=torch.bool)
    assert float(energy_participation(plate, potential, eps_r=1.0,
                                      region=everything)) == pytest.approx(1.0)
    assert float(energy_participation(plate, potential, eps_r=1.0,
                                      region=nothing)) == pytest.approx(0.0)


def test_participation_of_a_uniform_field_is_the_area_fraction(plate):
    r"""With :math:`|\nabla\varphi|` uniform, the energy fraction in a set of cells
    is exactly its area fraction — an identity that holds mesh by mesh."""
    signal, ground = plate_masks(plate)
    potential, _ = electrostatic_potential(plate, signal_mask=signal,
                                           ground_mask=ground)
    lower = cell_centroids(plate)[:, 1] < 0.5 * PLATE_HEIGHT

    # area fraction, computed independently of the participation machinery
    cells = plate.elements()
    corners = plate.points[cells]
    edge1 = corners[:, 1] - corners[:, 0]
    edge2 = corners[:, 2] - corners[:, 0]
    area = 0.5 * (edge1[:, 0] * edge2[:, 1] - edge1[:, 1] * edge2[:, 0]).abs()
    fraction = float(area[lower].sum() / area.sum())

    p = energy_participation(plate, potential, eps_r=1.0, region=lower)
    assert float(p) == pytest.approx(fraction, rel=1e-10)


def test_participation_rejects_node_sized_regions(plate):
    signal, ground = plate_masks(plate)
    potential, _ = electrostatic_potential(plate, signal_mask=signal,
                                           ground_mask=ground)
    with pytest.raises(ValueError, match="one entry per cell"):
        energy_participation(plate, potential, eps_r=1.0,
                             region=plate.points[:, 1] < 0.5)


# --------------------------------------------------------------------------- #
# Resonance frequencies
# --------------------------------------------------------------------------- #
def _line(v_phase: float) -> LineParameters:
    """A LineParameters with a prescribed phase velocity (C and L are dummies)."""
    C = torch.tensor(1e-10, dtype=torch.float64)
    L = 1.0 / (C * v_phase ** 2)
    return LineParameters(C=C, L=L, C_vacuum=C)


def test_half_wave_and_quarter_wave_resonances():
    v_phase, length = 1.2e8, 8.0e-3
    line = _line(v_phase)
    assert float(line.v_phase) == pytest.approx(v_phase, rel=1e-12)
    assert float(line.resonance_frequency(length)) == pytest.approx(
        v_phase / (2 * length))
    assert float(line.resonance_frequency(length, harmonic=3)) == pytest.approx(
        3 * v_phase / (2 * length))
    assert float(line.resonance_frequency(length, mode="quarter")) == pytest.approx(
        v_phase / (4 * length))
    # the quarter-wave ladder is the odd harmonics
    assert float(line.resonance_frequency(length, harmonic=2, mode="quarter")) \
        == pytest.approx(3 * v_phase / (4 * length))


def test_resonance_frequency_rejects_bad_arguments():
    line = _line(1e8)
    with pytest.raises(ValueError, match="harmonic must be"):
        line.resonance_frequency(1e-3, harmonic=0)
    with pytest.raises(ValueError, match="'half' or 'quarter'"):
        line.resonance_frequency(1e-3, mode="full")


def test_propagation_constant_is_omega_over_v_phase():
    v_phase, frequency = 1.5e8, 6e9
    line = _line(v_phase)
    assert float(line.propagation_constant(frequency)) == pytest.approx(
        2 * math.pi * frequency / v_phase, rel=1e-12)


def test_resonance_frequency_is_differentiable_in_the_length(plate):
    signal, ground = plate_masks(plate)
    line = line_parameters(plate, signal_mask=signal, ground_mask=ground,
                           eps_r=4.0)
    length = torch.tensor(5e-3, dtype=torch.float64, requires_grad=True)
    frequency = line.resonance_frequency(length)
    frequency.backward()
    # f = v/(2 l)  ->  df/dl = -f/l
    assert float(length.grad) == pytest.approx(
        -float(frequency.detach()) / 5e-3, rel=1e-12)


# --------------------------------------------------------------------------- #
# Coplanar waveguide against the conformal-mapping solution
# --------------------------------------------------------------------------- #
def build_cpw_mesh(a, b, box, h_min, grade=0.25, order=1,
                   path="/tmp/tm_test_cpw.msh"):
    """CPW cross-section with the conductor edges resolved (see the example)."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        geo = gmsh.model.geo
        p = [geo.addPoint(-box, 0, 0), geo.addPoint(-b, 0, 0),
             geo.addPoint(-a, 0, 0), geo.addPoint(a, 0, 0),
             geo.addPoint(b, 0, 0), geo.addPoint(box, 0, 0)]
        bl, br = geo.addPoint(-box, -box, 0), geo.addPoint(box, -box, 0)
        tr, tl = geo.addPoint(box, box, 0), geo.addPoint(-box, box, 0)
        interface = [geo.addLine(p[i], p[i + 1]) for i in range(5)]
        sub = [geo.addLine(p[5], br), geo.addLine(br, bl), geo.addLine(bl, p[0])]
        air = [geo.addLine(p[5], tr), geo.addLine(tr, tl), geo.addLine(tl, p[0])]
        s_sub = geo.addPlaneSurface([geo.addCurveLoop(interface + sub)])
        s_air = geo.addPlaneSurface([geo.addCurveLoop(
            [-air[2], -air[1], -air[0]] + [-line for line in reversed(interface)])])
        geo.synchronize()
        gmsh.model.addPhysicalGroup(2, [s_sub], 1, "substrate")
        gmsh.model.addPhysicalGroup(2, [s_air], 2, "air")

        field = gmsh.model.mesh.field
        distance = field.add("Distance")
        field.setNumbers(distance, "PointsList", p[1:5])
        threshold = field.add("Threshold")
        field.setNumber(threshold, "InField", distance)
        field.setNumber(threshold, "SizeMin", h_min)
        field.setNumber(threshold, "SizeMax", box / 10.0)
        field.setNumber(threshold, "DistMin", h_min / grade)
        field.setNumber(threshold, "DistMax", box / 10.0 / grade)
        field.setAsBackgroundMesh(threshold)
        for option in ("Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature",
                       "Mesh.MeshSizeExtendFromBoundary"):
            gmsh.option.setNumber(option, 0)
        gmsh.option.setNumber("Mesh.ElementOrder", order)
        gmsh.model.mesh.generate(2)
        gmsh.write(path)
    finally:
        gmsh.finalize()
    return Mesh.read(path, reorder=True).double()


def cpw_masks(mesh, a, b, box):
    x, y = mesh.points[:, 0], mesh.points[:, 1]
    tol_x, tol_y = 1e-6 * a, 1e-12 * box
    on_interface = y.abs() <= tol_y
    signal = on_interface & (x.abs() <= a + tol_x)
    ground = ((on_interface & (x.abs() >= b - tol_x))
              | (x.abs() >= box - tol_x)
              | ((y + box).abs() <= tol_y) | ((y - box).abs() <= tol_y))
    return signal, ground & ~signal


@pytest.fixture(scope="module")
def cpw():
    """10 µm trace, 5 µm gaps — the canonical ~50 ohm CPW on silicon."""
    a, b = 5.0e-6, 10.0e-6
    box = 40.0 * b
    mesh = build_cpw_mesh(a, b, box, h_min=b / 200.0, order=2)
    return mesh, a, b, box


def test_cpw_matches_the_conformal_mapping_solution(cpw):
    mesh, a, b, box = cpw
    eps_r = 11.45
    signal, ground = cpw_masks(mesh, a, b, box)
    in_substrate = cell_centroids(mesh)[:, 1] < 0.0
    eps_cells = material_field(mesh, [(in_substrate, Material(eps_r=eps_r))])
    line = line_parameters(mesh, signal_mask=signal, ground_mask=ground,
                           eps_r=eps_cells)

    eps_eff_exact, Z0_exact, _ = cpw_analytic(2 * a, b - a, eps_r)
    assert eps_eff_exact == pytest.approx(0.5 * (1 + eps_r))
    assert float(line.eps_eff) == pytest.approx(eps_eff_exact, rel=2e-4)
    assert float(line.Z0) == pytest.approx(Z0_exact, rel=5e-3)


def test_cpw_substrate_participation_is_the_dominant_share(cpw):
    r"""Most of a CPW's energy sits in the high-permittivity substrate; the
    participation ratio is what turns ``tan_delta`` into an internal Q."""
    mesh, a, b, box = cpw
    signal, ground = cpw_masks(mesh, a, b, box)
    in_substrate = cell_centroids(mesh)[:, 1] < 0.0
    eps_cells = material_field(mesh, [(in_substrate, SILICON)])
    potential, _ = electrostatic_potential(mesh, signal_mask=signal,
                                           ground_mask=ground, eps_r=eps_cells)
    p = energy_participation(mesh, potential, eps_r=eps_cells,
                             region=in_substrate)
    assert 0.85 < float(p) < 0.97


def test_cpw_impedance_gradient_matches_central_differences(cpw):
    r"""``dZ0/d(eps_r)`` through two electrostatic solves, versus a finite
    difference. This is the derivative the example's Newton design loop uses."""
    mesh, a, b, box = cpw
    signal, ground = cpw_masks(mesh, a, b, box)
    in_substrate = cell_centroids(mesh)[:, 1] < 0.0

    def Z0_at(eps_value) -> torch.Tensor:
        eps_cells = material_field(mesh, [(in_substrate,
                                           Material(eps_r=eps_value))])
        return line_parameters(mesh, signal_mask=signal, ground_mask=ground,
                               eps_r=eps_cells).Z0

    eps_r = torch.tensor(11.45, dtype=torch.float64, requires_grad=True)
    (grad,) = torch.autograd.grad(Z0_at(eps_r), eps_r)

    step = 1e-4
    fd = (float(Z0_at(torch.tensor(11.45 + step, dtype=torch.float64)))
          - float(Z0_at(torch.tensor(11.45 - step, dtype=torch.float64)))) \
        / (2 * step)
    assert float(grad) == pytest.approx(fd, rel=1e-6)

    # and Z0 ~ 1/sqrt(eps_eff) with eps_eff = (1+eps_r)/2 gives the closed form
    Z0 = float(Z0_at(torch.tensor(11.45, dtype=torch.float64)))
    assert float(grad) == pytest.approx(-0.5 * Z0 / (1 + 11.45), rel=2e-3)
