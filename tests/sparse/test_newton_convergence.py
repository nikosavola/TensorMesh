"""Newton must not return a non-converged iterate as if it were a solution.

The previous behaviour reported exhaustion only via ``print`` under
``verbose=True`` and used an absolute-only tolerance, which is meaningless
without knowing the scale of ``F``.
"""
import warnings

import pytest
import torch

from tensormesh.sparse import SparseMatrix
from tensormesh.sparse.nonlinear_solve import _newton_solve


def _linear_problem(scale=1.0, n=4):
    """F(u) = scale * (u - target); Newton solves it in one step."""
    target = torch.arange(1.0, n + 1, dtype=torch.float64)

    def f(u):
        return scale * (u - target)

    def j(u):
        idx = torch.arange(n)
        return SparseMatrix(
            torch.full((n,), float(scale), dtype=torch.float64),
            idx, idx.clone(), (n, n))

    return f, j, target


def test_converges_on_a_linear_problem():
    f, j, target = _linear_problem()
    u = _newton_solve(f, j, torch.zeros(4, dtype=torch.float64), ())
    assert torch.allclose(u, target, atol=1e-10)


def test_non_convergence_raises():
    """A problem Newton cannot solve in the budget must not return quietly."""
    target = torch.ones(2, dtype=torch.float64)

    def f(u):
        return u - target

    def j(u):
        # A deliberately wrong Jacobian: 10x too large, so each step covers only
        # a tenth of the distance and one iteration is never enough.
        idx = torch.arange(2)
        return SparseMatrix(torch.full((2,), 10.0, dtype=torch.float64),
                            idx, idx.clone(), (2, 2))

    with pytest.raises(RuntimeError, match="did not converge"):
        _newton_solve(f, j, torch.zeros(2, dtype=torch.float64), (), max_iter=2)


def test_non_convergence_can_be_downgraded_to_a_warning():
    target = torch.ones(2, dtype=torch.float64)

    def f(u):
        return u - target

    def j(u):
        idx = torch.arange(2)
        return SparseMatrix(torch.full((2,), 10.0, dtype=torch.float64),
                            idx, idx.clone(), (2, 2))

    with pytest.warns(UserWarning, match="did not converge"):
        u = _newton_solve(f, j, torch.zeros(2, dtype=torch.float64), (),
                          max_iter=2, raise_on_failure=False)
    assert u.shape == (2,)


def test_divergence_is_detected_immediately():
    """A non-finite residual must abort, not burn the whole budget into an inf."""
    calls = []

    def f(u):
        calls.append(1)
        return u * float("inf")

    def j(u):
        idx = torch.arange(2)
        return SparseMatrix(torch.ones(2, dtype=torch.float64),
                            idx, idx.clone(), (2, 2))

    with pytest.raises(RuntimeError, match="non-finite"):
        _newton_solve(f, j, torch.ones(2, dtype=torch.float64), (), max_iter=100)
    assert len(calls) == 1


def test_relative_tolerance_handles_a_stiff_scaling():
    """An absolute-only criterion never converges when F is scaled up."""
    f, j, target = _linear_problem(scale=1e8)
    # One exact Newton step lands on the solution; the residual is then ~0, but
    # accumulate-and-compare on an absolute 1e-6 alone is scale-blind. With the
    # relative term the criterion is meaningful either way.
    u = _newton_solve(f, j, torch.zeros(4, dtype=torch.float64), (),
                      max_iter=5, tol=1e-6, rtol=1e-10)
    assert torch.allclose(u, target, rtol=1e-10)


def test_soft_scaling_does_not_declare_instant_victory():
    """With F scaled *down*, |F(u_0)| < tol, so an absolute-only test would
    accept the initial guess. The relative term is what makes this detectable."""
    f, j, target = _linear_problem(scale=1e-9)
    u = _newton_solve(f, j, torch.zeros(4, dtype=torch.float64), (),
                      max_iter=5, tol=0.0, rtol=1e-10)
    assert torch.allclose(u, target, atol=1e-8)


def test_zero_max_iter_raises():
    f, j, _ = _linear_problem()
    with pytest.raises(ValueError, match="max_iter"):
        _newton_solve(f, j, torch.zeros(4, dtype=torch.float64), (), max_iter=0)


def test_verbose_still_prints(capsys):
    f, j, _ = _linear_problem()
    _newton_solve(f, j, torch.zeros(4, dtype=torch.float64), (), verbose=True)
    assert "|F(u)|" in capsys.readouterr().out
