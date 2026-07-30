"""End-to-end checks on the three electromagnetics examples.

These run the examples' own ``run_demo`` at reduced resolution and assert the
physics claims their docstrings make — that the CPW extraction reproduces the
conformal-mapping solution, that the cavity reproduces the analytic box spectrum,
that the driven solver reproduces the analytic waveguide two-port and keeps a
three-port reciprocal and power-conserving, and that in every case autograd agrees
with finite differences.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "maxwell"
sys.path.insert(0, str(EXAMPLES / "cpw_resonator"))
sys.path.insert(0, str(EXAMPLES / "cavity_eigenmode"))
sys.path.insert(0, str(EXAMPLES / "waveguide_sparameters"))

from cavity_eigenmode import Cavity  # type: ignore  # noqa: E402
from cavity_eigenmode import run_demo as run_cavity  # type: ignore  # noqa: E402
from cpw_resonator import CPW  # type: ignore  # noqa: E402
from cpw_resonator import run_demo as run_cpw  # type: ignore  # noqa: E402
from waveguide_sparameters import Guide  # type: ignore  # noqa: E402
from waveguide_sparameters import run_demo as run_waveguide  # type: ignore  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _keep_default_dtype():
    """Every ``run_demo`` sets the global default dtype to float64, as a standalone
    script should. Restore it afterwards so tests that rely on the ambient default
    are not affected by test ordering."""
    original = torch.get_default_dtype()
    yield
    torch.set_default_dtype(original)


# --------------------------------------------------------------------------- #
# CPW resonator
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def cpw_result():
    # coarser than the example default (mesh_refine 300 -> 60) to keep CI quick;
    # eps_eff is already converged there, Z0 is within a few tenths of a percent
    problem = CPW(mesh_refine=60.0, box_factor=40.0)
    return problem, run_cpw(cpw=problem, make_plot=False, design=True)


def test_cpw_effective_permittivity_matches_conformal_mapping(cpw_result):
    r""":math:`\varepsilon_\text{eff} = (1 + \varepsilon_r)/2` exactly for a CPW on
    a semi-infinite substrate — the quantity that sets the resonance."""
    _, result = cpw_result
    assert abs(result["errors"]["eps_eff"]) < 0.02, result["errors"]


def test_cpw_impedance_matches_conformal_mapping(cpw_result):
    _, result = cpw_result
    assert abs(result["errors"]["Z0"]) < 1.0, result["errors"]


def test_cpw_resonance_lands_where_the_analytics_say(cpw_result):
    r"""``f = c0 / (2 l sqrt(eps_eff))`` for the half-wave fundamental."""
    problem, result = cpw_result
    expected = 299_792_458.0 / (2 * problem.length
                                * np.sqrt(0.5 * (1 + problem.eps_r)))
    assert float(result["frequency"].detach()) == pytest.approx(expected, rel=2e-4)


def test_cpw_substrate_participation_is_physical(cpw_result):
    _, result = cpw_result
    assert 0.85 < float(result["participation"].detach()) < 0.97


def test_cpw_autograd_agrees_with_finite_differences(cpw_result):
    _, result = cpw_result
    for name, entry in result["sensitivities"].items():
        assert entry["rel_diff"] < 1e-3, (name, entry)


def test_cpw_log_sensitivities_match_the_closed_forms(cpw_result):
    r"""``dln f/dln l = -1``, ``dln f/dln eps_r = -eps_r/(2(1+eps_r))``, and both
    cross-section parameters drop out."""
    _, result = cpw_result
    sens = result["sensitivities"]
    assert sens["length"]["log_sensitivity"] == pytest.approx(-1.0, abs=1e-9)
    assert sens["eps_r"]["log_sensitivity"] == pytest.approx(
        sens["eps_r"]["log_exact"], abs=1e-6)
    for name in ("trace_width", "gap"):
        assert abs(sens[name]["log_sensitivity"]) < 1e-3, name


def test_cpw_newton_design_hits_the_target_impedance(cpw_result):
    """Gradient-based design converges, and to a physically sensible gap."""
    problem, result = cpw_result
    design = result["design"]
    assert design is not None
    assert len(design["history"]) <= 6
    assert abs(design["history"][-1][1] - 50.0) < 1e-4
    assert problem.gap < design["gap"] < 3 * problem.gap


# --------------------------------------------------------------------------- #
# Cavity eigenmode
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def cavity_result():
    problem = Cavity(chara_length=0.22, n_modes=4)
    return problem, run_cavity(cavity=problem, make_plot=False, write_vtu=False)


def test_cavity_spectrum_matches_the_analytic_box(cavity_result):
    _, result = cavity_result
    assert np.abs(result["errors"]).max() < 1.0, result["errors"]


def test_cavity_finds_the_degenerate_pair(cavity_result):
    """The analytic reference lists degeneracies; the solver must supply both."""
    problem, result = cavity_result
    exact = result["exact"]
    got = result["modes"].frequency.detach().numpy()
    assert len(got) == len(exact) == problem.n_modes
    assert np.all(np.diff(got) >= 0)


def test_cavity_geometric_sensitivities_sum_to_minus_one(cavity_result):
    _, result = cavity_result
    sens = result["sensitivities"]
    total = sum(sens[k]["fem"] for k in "abd")
    assert total == pytest.approx(-1.0, abs=1e-8)


def test_cavity_sensitivities_match_the_closed_forms(cavity_result):
    _, result = cavity_result
    for name, entry in result["sensitivities"].items():
        assert abs(entry["fem"] - entry["exact"]) < 5e-3, (name, entry)


# --------------------------------------------------------------------------- #
# Driven N-port S-parameters
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def waveguide_result():
    # coarser and shorter than the example default to keep CI quick
    guide = Guide(n_freq=3, mesh_size=5.5e-3)
    return guide, run_waveguide(guide=guide, make_plot=False, convergence=False,
                                setback=True, gradients=True, touchstone=False)


def test_straight_section_matches_the_analytic_two_port(waveguide_result):
    r""":math:`|S_{11}|\approx 0`, :math:`|S_{21}|\approx 1`, and the phase within
    a fraction of a percent of :math:`\beta L`."""
    _, result = waveguide_result
    for row in result["straight"]["rows"]:
        assert row["s11"] < 3e-3, row
        assert abs(row["s21"] - 1.0) < 1e-3, row
        assert abs(row["relative"]) < 5e-3, row


def test_shorted_section_reflects_everything(waveguide_result):
    _, result = waveguide_result
    sp = result["short"]["sp"]
    assert sp.S.shape[1:] == (1, 1)
    assert float(sp.S[:, 0, 0].detach().abs().min()) > 0.99


def test_tee_is_a_reciprocal_passive_three_port(waveguide_result):
    _, result = waveguide_result
    sp = result["tee"]["sp"]
    assert sp.n_ports == 3
    assert float(sp.reciprocity_error().max()) < 1e-12
    assert float(sp.passivity().max()) < 1.0 + 1e-9


def test_tee_conserves_power_and_respects_symmetry(waveguide_result):
    """The port setback is chosen so the higher-order modes have decayed."""
    _, result = waveguide_result
    sp = result["tee"]["sp"]
    S = sp.S.detach()
    for k in range(sp.n_freq):
        power = (S[k].abs() ** 2).sum(dim=0)
        assert torch.allclose(power, torch.ones_like(power), atol=3e-3), (k, power)
        scale = float(S[k].abs().max())
        assert float((S[k, 0, 0] - S[k, 1, 1]).abs()) < 2e-2 * scale
        assert float((S[k, 2, 0] - S[k, 2, 1]).abs()) < 2e-2 * scale


def test_setback_study_shows_the_power_error_collapsing(waveguide_result):
    """The headline finding: a close port fakes loss, and it is not a mesh issue."""
    _, result = waveguide_result
    rows = result["setback"]["rows"]
    assert rows[0]["error"] > 20 * rows[-1]["error"], rows
    # the S-parameters themselves barely move, which is what makes it a
    # bookkeeping error rather than a physics one
    assert abs(rows[0]["s21"] - rows[-1]["s21"]) < 0.05, rows


def test_waveguide_gradients_agree_with_fd_and_closed_forms(waveguide_result):
    _, result = waveguide_result
    for name, entry in result["gradients"].items():
        assert abs(entry["autograd"] - entry["fd"]) / abs(entry["fd"]) < 1e-5, name
        assert abs(entry["autograd"] - entry["exact"]) / abs(entry["exact"]) < 2e-2, \
            name
