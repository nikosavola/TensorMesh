"""End-to-end checks on the two electromagnetics examples.

These run the examples' own ``run_demo`` at reduced resolution and assert the
physics claims their docstrings make — that the CPW extraction reproduces the
conformal-mapping solution, that the cavity reproduces the analytic box spectrum,
and that in both cases autograd agrees with finite differences.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "maxwell"
sys.path.insert(0, str(EXAMPLES / "cpw_resonator"))
sys.path.insert(0, str(EXAMPLES / "cavity_eigenmode"))

from cavity_eigenmode import Cavity  # type: ignore  # noqa: E402
from cavity_eigenmode import run_demo as run_cavity  # type: ignore  # noqa: E402
from cpw_resonator import CPW  # type: ignore  # noqa: E402
from cpw_resonator import run_demo as run_cpw  # type: ignore  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _keep_default_dtype():
    """Both ``run_demo``s set the global default dtype to float64, as a standalone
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
