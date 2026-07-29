"""The OC volume constraint must be weighted by element volume, not element count.

``dv = 1/n`` and ``rho.mean()`` only coincide with the real constraint
:math:`\\sum_e \\rho_e V_e / \\sum_e V_e` on a mesh of equal-sized elements. On an
unstructured mesh the enforced constraint was a different one, biased toward
finely meshed regions, and the reported "volume" was not a volume fraction.
"""
import warnings

import pytest
import torch

import tensormesh as tm
from tensormesh.optimizer import OCOptimizer


def _graded_volumes(n, ratio=10.0):
    """Element volumes spanning a factor ``ratio`` — a stand-in for a graded mesh."""
    return torch.linspace(1.0, ratio, n, dtype=torch.float64)


def _sensitivity(n):
    """Compliance-like sensitivity: negative, and non-uniform so lambda matters."""
    dc = -torch.linspace(2.0, 0.1, n, dtype=torch.float64)
    return dc


# --------------------------------------------------------------------------
# the fix
# --------------------------------------------------------------------------

def test_volume_weighted_constraint_is_met_on_a_graded_mesh():
    n, vf = 200, 0.5
    volumes = _graded_volumes(n)
    rho = torch.full((n,), vf, dtype=torch.float64)
    opt = OCOptimizer(rho, vf=vf, move_limit=0.5, element_volumes=volumes)
    for _ in range(30):
        opt.step(dc=_sensitivity(n))
    achieved = float((rho * volumes).sum() / volumes.sum())
    assert achieved == pytest.approx(vf, abs=1e-4)


def test_count_weighted_fallback_misses_the_volume_target():
    """Documents the size of the error the default still carries."""
    n, vf = 200, 0.5
    volumes = _graded_volumes(n)
    rho = torch.full((n,), vf, dtype=torch.float64)
    with pytest.warns(UserWarning, match="element .count."):
        opt = OCOptimizer(rho, vf=vf, move_limit=0.5)
    for _ in range(30):
        opt.step(dc=_sensitivity(n))
    volume_weighted = float((rho * volumes).sum() / volumes.sum())
    count_weighted = float(rho.mean())
    assert count_weighted == pytest.approx(vf, abs=1e-4)     # what it enforces
    assert abs(volume_weighted - vf) > 1e-2                  # what was asked for


def test_get_volume_is_volume_weighted():
    n = 50
    volumes = _graded_volumes(n)
    rho = torch.rand(n, dtype=torch.float64) * 0.5 + 0.25
    opt = OCOptimizer(rho, vf=0.5, element_volumes=volumes)
    expected = float((rho * volumes).sum() / volumes.sum())
    assert opt.get_volume() == pytest.approx(expected, rel=1e-12)
    assert opt.get_stats()["volume"] == pytest.approx(expected, rel=1e-12)


def test_step_reports_the_achieved_volume():
    n = 100
    volumes = _graded_volumes(n)
    rho = torch.full((n,), 0.5, dtype=torch.float64)
    opt = OCOptimizer(rho, vf=0.4, move_limit=0.5, element_volumes=volumes)
    info = opt.step(dc=_sensitivity(n))
    assert info["volume"] == pytest.approx(opt.get_volume(), rel=1e-12)
    assert info["feasible"]


def test_uniform_volumes_reproduce_the_count_weighted_result():
    """Regression guard: nothing changes on an equal-element mesh."""
    n, vf = 100, 0.4
    dc = _sensitivity(n)

    rho_a = torch.full((n,), 0.5, dtype=torch.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        OCOptimizer(rho_a, vf=vf, move_limit=0.2).step(dc=dc)

    rho_b = torch.full((n,), 0.5, dtype=torch.float64)
    OCOptimizer(rho_b, vf=vf, move_limit=0.2,
                element_volumes=torch.ones(n, dtype=torch.float64)).step(dc=dc)

    assert torch.allclose(rho_a, rho_b, atol=1e-12)


def test_element_volumes_from_a_real_mesh():
    """The documented recipe: JxW.sum(dim=1) off an assembler."""
    from tensormesh import ElementAssembler

    class Mass(ElementAssembler):
        def forward(self, u, v):
            return u * v

    mesh = tm.Mesh.gen_rectangle(chara_length=0.3)
    asm = Mass.from_mesh(mesh)
    volumes = asm.transformation["triangle"].JxW.sum(dim=1)
    assert float(volumes.sum()) == pytest.approx(1.0, rel=1e-10)   # unit square
    assert volumes.min() < volumes.max()                           # genuinely graded

    n = volumes.shape[0]
    rho = torch.full((n,), 0.5, dtype=volumes.dtype)
    opt = OCOptimizer(rho, vf=0.4, move_limit=0.5, element_volumes=volumes)
    for _ in range(30):
        opt.step(dc=-torch.rand(n, dtype=volumes.dtype) - 0.1)
    assert opt.get_volume() == pytest.approx(0.4, abs=1e-4)


# --------------------------------------------------------------------------
# validation and multi-parameter contract
# --------------------------------------------------------------------------

def test_wrong_shaped_element_volumes_raises():
    rho = torch.full((10,), 0.5)
    with pytest.raises(ValueError, match="shape"):
        OCOptimizer(rho, vf=0.5, element_volumes=torch.ones(9))


def test_nonpositive_element_volumes_raises():
    rho = torch.full((10,), 0.5)
    vols = torch.ones(10)
    vols[3] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        OCOptimizer(rho, vf=0.5, element_volumes=vols)


def test_zero_bisection_iterations_raises():
    with pytest.raises(ValueError, match="bisection_max_iter"):
        OCOptimizer(torch.full((4,), 0.5), vf=0.5, bisection_max_iter=0,
                    element_volumes=torch.ones(4))


def test_empty_params_raises():
    with pytest.raises(ValueError, match="at least one"):
        OCOptimizer([], vf=0.5)


def test_multiple_parameters_share_one_constraint():
    """A shared volume constraint needs one joint bisection, not one per block."""
    n1, n2, vf = 40, 60, 0.45
    rho1 = torch.full((n1,), 0.5, dtype=torch.float64)
    rho2 = torch.full((n2,), 0.5, dtype=torch.float64)
    v1 = _graded_volumes(n1)
    v2 = _graded_volumes(n2, ratio=3.0)
    opt = OCOptimizer([rho1, rho2], vf=vf, move_limit=0.5,
                      element_volumes=[v1, v2])
    for _ in range(30):
        opt.step(dc=[_sensitivity(n1), _sensitivity(n2)])
    total = float((rho1 * v1).sum() + (rho2 * v2).sum()) / float(v1.sum() + v2.sum())
    assert total == pytest.approx(vf, abs=1e-4)
    assert opt.get_volume() == pytest.approx(total, rel=1e-10)


def test_bare_tensor_dc_rejected_for_multiple_parameters():
    rho1, rho2 = torch.full((4,), 0.5), torch.full((4,), 0.5)
    opt = OCOptimizer([rho1, rho2], vf=0.5,
                      element_volumes=[torch.ones(4), torch.ones(4)])
    with pytest.raises(ValueError, match="single tensor"):
        opt.step(dc=torch.full((4,), -1.0))


def test_mismatched_dc_list_length_rejected():
    rho1, rho2 = torch.full((4,), 0.5), torch.full((4,), 0.5)
    opt = OCOptimizer([rho1, rho2], vf=0.5,
                      element_volumes=[torch.ones(4), torch.ones(4)])
    with pytest.raises(ValueError, match="one entry per parameter"):
        opt.step(dc=[torch.full((4,), -1.0)])


def test_move_limit_still_respected():
    n, move_limit = 100, 0.1
    rho = torch.full((n,), 0.5, dtype=torch.float64)
    opt = OCOptimizer(rho, vf=0.5, move_limit=move_limit,
                      element_volumes=torch.ones(n, dtype=torch.float64))
    dc = torch.zeros(n, dtype=torch.float64)
    dc[:50] = -1000.0
    opt.step(dc=dc)
    assert (rho - 0.5).abs().max() <= move_limit + 1e-9


def test_missing_gradient_raises():
    rho = torch.full((4,), 0.5, requires_grad=True)
    opt = OCOptimizer(rho, vf=0.5, element_volumes=torch.ones(4))
    with pytest.raises(RuntimeError, match="backward"):
        opt.step()
