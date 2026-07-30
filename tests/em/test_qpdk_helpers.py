"""Multi-conductor extraction helpers behind the qpdk coupled-resonator notebook.

These do not need ``qpdk`` itself — only its published cross-section numbers —
so they run anywhere. The notebook is the narrative; this pins the physics.
"""

import sys
from pathlib import Path

import pytest
import torch

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "maxwell" / \
    "qpdk_coupled_resonators"
sys.path.insert(0, str(EXAMPLE))

from qpdk_cpw import (CPWStack, build_cross_section, capacitance_matrix,  # noqa: E402
                      conductor_masks, coupled_line_analysis, notch_frequency,
                      notch_response, single_line_parameters)

from tensormesh.em import cpw_analytic  # noqa: E402

# the qpdk "cpw" cross-section
WIDTH, GAP, EPS_R = 10.0e-6, 6.0e-6, 11.45


@pytest.fixture(scope="module")
def single():
    stack = CPWStack(trace_width=WIDTH, gap=GAP, eps_r=EPS_R, mesh_refine=90.0)
    mesh = build_cross_section(stack, path="/tmp/tm_test_qpdk_single.msh")
    return stack, mesh, single_line_parameters(mesh, stack)


@pytest.fixture(scope="module")
def pair():
    stack = CPWStack(trace_width=WIDTH, gap=GAP, eps_r=EPS_R, coupling_gap=20e-6,
                     box_factor=25.0, mesh_refine=70.0)
    mesh = build_cross_section(stack, path="/tmp/tm_test_qpdk_pair.msh")
    return stack, mesh, coupled_line_analysis(mesh, stack)


# --------------------------------------------------------------------------- #
# Single line
# --------------------------------------------------------------------------- #
def test_single_line_matches_wen(single):
    """Zero-thickness conductors are exactly Wen's assumption."""
    _, _, (line, _) = single
    eps_eff, z0, _ = cpw_analytic(WIDTH, GAP, EPS_R)
    assert float(line.eps_eff) == pytest.approx(eps_eff, rel=1e-3)
    assert float(line.Z0) == pytest.approx(z0, rel=6e-3)


def test_masks_are_disjoint_and_nonempty(single):
    stack, mesh, _ = single
    masks = conductor_masks(mesh, stack)
    assert bool(masks["signal"].any()) and bool(masks["ground"].any())
    assert not bool((masks["signal"] & masks["ground"]).any())


def test_substrate_participation_is_the_dominant_share(single):
    _, _, (_, participation) = single
    assert 0.85 < float(participation) < 0.97


def test_finite_metal_thickness_lowers_eps_eff_and_raises_z0():
    r"""Thick metal pushes field into the air: :math:`\varepsilon_\text{eff}`
    falls. This is the effect the PDK's Gupta correction models."""
    thin = CPWStack(trace_width=WIDTH, gap=GAP, eps_r=EPS_R, mesh_refine=120.0)
    thick = CPWStack(trace_width=WIDTH, gap=GAP, eps_r=EPS_R,
                     metal_thickness=200e-9, mesh_refine=120.0)
    results = []
    for stack, name in ((thin, "thin"), (thick, "thick")):
        mesh = build_cross_section(stack, path=f"/tmp/tm_test_qpdk_{name}.msh")
        line, _ = single_line_parameters(mesh, stack)
        results.append((float(line.eps_eff), float(line.Z0)))
    (eps_thin, _), (eps_thick, _) = results
    assert eps_thick < eps_thin
    # the shift is a few percent for 200 nm on a 6 um gap
    assert 0.01 < (eps_thin - eps_thick) / eps_thin < 0.08


# --------------------------------------------------------------------------- #
# Capacitance matrix
# --------------------------------------------------------------------------- #
def test_capacitance_matrix_is_symmetric_and_diagonally_dominant(pair):
    stack, mesh, _ = pair
    C = capacitance_matrix(mesh, stack).detach()
    assert C.shape == (2, 2)
    assert float((C[0, 1] - C[1, 0]).abs()) < 1e-24        # exact by construction
    assert float(C[0, 1]) < 0.0                            # Maxwell off-diagonal
    assert float(C[0, 1].abs()) < float(C[0, 0])
    # the two lines are geometrically identical
    assert float(C[0, 0]) == pytest.approx(float(C[1, 1]), rel=1e-3)


def test_capacitance_matrix_needs_a_coupled_pair(single):
    stack, mesh, _ = single
    with pytest.raises(ValueError, match="coupled pair"):
        capacitance_matrix(mesh, stack)


def test_even_mode_impedance_exceeds_the_odd_mode(pair):
    r"""In-phase driving sees less capacitance, hence a higher impedance, so
    :math:`Z_e > Z_o` and the coupling coefficient is positive."""
    _, _, coupled = pair
    assert float(coupled.Z_even) > float(coupled.Z_odd)
    assert 0.0 < float(coupled.coupling_coefficient) < 0.2
    assert float(coupled.C_mutual) > 0.0


def test_both_cpw_modes_share_the_same_effective_permittivity(pair):
    """A CPW pair couples through impedance, not through a velocity difference."""
    _, _, coupled = pair
    assert float(coupled.eps_eff_even) == pytest.approx(
        float(coupled.eps_eff_odd), rel=2e-3)


def test_coupling_falls_with_the_gap():
    coupling = []
    for gap in (12e-6, 24e-6, 48e-6):
        stack = CPWStack(trace_width=WIDTH, gap=GAP, eps_r=EPS_R,
                         coupling_gap=gap, box_factor=22.0, mesh_refine=55.0)
        mesh = build_cross_section(stack, path="/tmp/tm_test_qpdk_sweep.msh")
        coupling.append(float(coupled_line_analysis(mesh, stack).C_mutual))
    assert coupling[0] > coupling[1] > coupling[2], coupling


def test_capacitance_matrix_is_differentiable(pair):
    stack, mesh, _ = pair
    eps_r = torch.tensor(EPS_R, dtype=torch.float64, requires_grad=True)
    mutual = -capacitance_matrix(mesh, stack, eps_r=eps_r)[0, 1]
    (grad,) = torch.autograd.grad(mutual, eps_r)

    step = 1e-4

    def at(value):
        return float(-capacitance_matrix(
            mesh, stack, eps_r=torch.tensor(value, dtype=torch.float64))[0, 1])

    fd = (at(EPS_R + step) - at(EPS_R - step)) / (2 * step)
    assert float(grad) == pytest.approx(fd, rel=1e-5)
    assert float(grad) > 0.0          # more dielectric -> more mutual coupling


# --------------------------------------------------------------------------- #
# Notch response
# --------------------------------------------------------------------------- #
def test_notch_sits_just_below_the_bare_quarter_wave_frequency():
    r"""A capacitively side-coupled shorted stub resonates where the shunt
    reactance cancels, which is slightly *below* :math:`v_p/(4\ell)`."""
    length = torch.tensor(4.0e-3, dtype=torch.float64)
    v_phase = torch.tensor(0.4 * 299_792_458.0, dtype=torch.float64)
    Z_line = torch.tensor(50.0, dtype=torch.float64)
    c_coupling = torch.tensor(1.0e-15, dtype=torch.float64)
    bare = float(v_phase) / (4.0 * float(length))

    f_notch = notch_frequency(length=length, v_phase=v_phase, Z_line=Z_line,
                              coupling_capacitance=c_coupling)
    assert f_notch < bare
    assert (bare - f_notch) / bare < 0.01          # weak coupling -> small pull

    frequency = torch.linspace(f_notch * (1 - 3e-4), f_notch * (1 + 3e-4), 801,
                               dtype=torch.float64)
    s21 = notch_response(frequency, length=length, v_phase=v_phase,
                         Z_line=Z_line, coupling_capacitance=c_coupling,
                         internal_q=torch.tensor(4.0e5, dtype=torch.float64))
    magnitude = s21.abs()
    assert float(magnitude.max()) <= 1.0 + 1e-9    # passive
    assert float(magnitude.min()) < 0.9            # a real notch
    at_notch = int(magnitude.argmin())
    assert float(frequency[at_notch]) == pytest.approx(f_notch, rel=1e-4)


def test_lossless_notch_is_deeper_than_a_lossy_one():
    r"""A hanger bottoms out at :math:`Q_c/(Q_c+Q_i)`, so no loss means
    :math:`S_{21}=0` exactly. Evaluated *at* the notch, not over a sweep: the
    lossless notch has zero width, and any grid steps over it."""
    length = torch.tensor(4.0e-3, dtype=torch.float64)
    v_phase = torch.tensor(0.4 * 299_792_458.0, dtype=torch.float64)
    Z_line = torch.tensor(50.0, dtype=torch.float64)
    c_coupling = torch.tensor(5.0e-15, dtype=torch.float64)
    common = dict(length=length, v_phase=v_phase, Z_line=Z_line,
                  coupling_capacitance=c_coupling)
    f_notch = torch.tensor(notch_frequency(**common), dtype=torch.float64)
    lossless = float(notch_response(f_notch, **common).abs())
    lossy = float(notch_response(f_notch, internal_q=torch.tensor(1.0e4),
                                 **common).abs())
    assert lossless == pytest.approx(0.0, abs=1e-9)
    assert lossless < lossy


def test_notch_frequency_brackets_the_root_for_any_coupling():
    """Strong coupling pulls the notch far below the bare resonance; the phase-space
    bracket has to follow it there rather than assuming a small pull."""
    length = torch.tensor(4.0e-3, dtype=torch.float64)
    v_phase = torch.tensor(0.4 * 299_792_458.0, dtype=torch.float64)
    Z_line = torch.tensor(50.0, dtype=torch.float64)
    bare = float(v_phase) / (4.0 * float(length))

    pulls = []
    for c in (1.0e-15, 5.0e-15, 50.0e-15, 200.0e-15):
        c_coupling = torch.tensor(c, dtype=torch.float64)
        common = dict(length=length, v_phase=v_phase, Z_line=Z_line,
                      coupling_capacitance=c_coupling)
        f_notch = notch_frequency(**common)
        assert 0.0 < f_notch < bare
        # the notch is where the shunt branch shorts the feedline
        at_notch = notch_response(torch.tensor(f_notch, dtype=torch.float64),
                                 **common).abs()
        assert float(at_notch) == pytest.approx(0.0, abs=1e-9)
        pulls.append((bare - f_notch) / bare)

    assert pulls == sorted(pulls)                      # more coupling, more pull
    assert pulls[0] < 5e-3 < 0.1 < pulls[-1]           # and it spans two decades


def test_notch_response_is_differentiable_in_the_coupling():
    length = torch.tensor(4.0e-3, dtype=torch.float64)
    v_phase = torch.tensor(0.4 * 299_792_458.0, dtype=torch.float64)
    c_coupling = torch.tensor(2.0e-15, dtype=torch.float64, requires_grad=True)
    frequency = torch.linspace(7.4e9, 7.6e9, 51, dtype=torch.float64)
    s21 = notch_response(frequency, length=length, v_phase=v_phase,
                         Z_line=torch.tensor(50.0, dtype=torch.float64),
                         coupling_capacitance=c_coupling,
                         internal_q=torch.tensor(1.0e4, dtype=torch.float64))
    s21.abs().sum().backward()
    assert torch.isfinite(c_coupling.grad)
