"""Newton-Raphson solver for ``F(u, params) = 0`` with implicit-diff support.

.. deprecated:: 0.x

   This module is a **TensorMesh-internal driver scheduled for removal**.
   The canonical nonlinear-solve path has migrated to
   :meth:`torch_sla.SparseTensor.nonlinear_solve` (available on every
   :class:`~tensormesh.sparse.SparseMatrix` since it subclasses
   ``SparseTensor``), which supports Newton / Picard / Anderson, Armijo
   line search, and an autograd-derived Jacobian — so callers no longer
   need to supply a separate Jacobian closure. See
   :doc:`/user_guide/linear_solvers`.
"""

import warnings

import torch
from torch.autograd import Function
from typing import Callable, Tuple
from ..sparse.matrix import SparseMatrix


def _newton_solve(
    f: Callable[..., torch.Tensor],
    j: Callable[..., SparseMatrix],
    u0: torch.Tensor,
    params: Tuple[torch.Tensor, ...],
    max_iter: int = 100,
    tol: float = 1e-6,
    rtol: float = 1e-8,
    verbose: bool = False,
    raise_on_failure: bool = True,
) -> torch.Tensor:
    """Plain Newton iteration; consumed by :class:`NonLinearSolveFunction`.

    Converges on ``||F(u)|| <= tol + rtol * ||F(u_0)||``. The relative term
    matters: an absolute-only criterion is meaningless without knowing the scale
    of ``F``, so a residual scaled by a stiff material constant never converges
    while one scaled by a soft constant "converges" on the first iteration.

    Parameters
    ----------
    f : Callable
        ``F(u, *params) -> torch.Tensor`` returning the residual.
    j : Callable
        ``J(u, *params) -> SparseMatrix`` returning ``dF/du`` at ``u``.
    u0 : torch.Tensor
        Initial guess.
    params : Tuple[torch.Tensor, ...]
        Forwarded to ``f`` and ``j``.
    max_iter : int, default 100
        Iteration budget.
    tol : float, default 1e-6
        Absolute tolerance on ``||F(u)||``.
    rtol : float, default 1e-8
        Relative tolerance, scaled by the initial residual norm.
    verbose : bool, default False
        Print residual norm at every step.
    raise_on_failure : bool, default True
        Raise :exc:`RuntimeError` if the iteration does not converge or the
        residual goes non-finite. Set ``False`` to downgrade to a
        :class:`UserWarning` and return the last iterate.

    Returns
    -------
    torch.Tensor
        Solution ``u``.

    Raises
    ------
    RuntimeError
        On non-convergence or a non-finite residual, unless
        ``raise_on_failure`` is ``False``.
    """
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")

    u = u0.clone()
    res_norm = None
    initial_norm = None

    for i in range(max_iter):
        res = f(u, *params)
        res_norm = torch.norm(res)

        if verbose:
            print(f"Iter {i}: |F(u)| = {res_norm:.6e}")

        if not torch.isfinite(res_norm):
            # Diverging: burning the remaining iterations only turns a
            # detectable failure into an ``inf`` that looks like a solution.
            return _report_failure(
                u, f"residual became non-finite ({res_norm}) at iteration {i}",
                raise_on_failure,
            )

        if initial_norm is None:
            initial_norm = res_norm
        if res_norm <= tol + rtol * initial_norm:
            return u

        J = j(u, *params)
        # Newton step: u_{n+1} = u_n - J^{-1} F(u_n)
        # J du = res => du = J^{-1} res
        # Solve linear system with tighter tolerance than Newton tolerance
        linear_tol = max(tol * 0.01, 1e-12)
        du = J.solve(res, tol=linear_tol)
        u = u - du

    return _report_failure(
        u,
        f"did not converge in {max_iter} iterations: "
        f"|F(u)| = {res_norm:.6e}, required "
        f"<= {tol + rtol * float(initial_norm):.6e} "
        f"(tol={tol:g}, rtol={rtol:g}, |F(u_0)| = {float(initial_norm):.6e})",
        raise_on_failure,
    )


def _report_failure(u: torch.Tensor, message: str, raise_on_failure: bool):
    """Raise or warn about a Newton failure — never fail silently.

    Returning a non-converged iterate with no signal (the previous behaviour,
    which only printed under ``verbose=True``) is the dangerous option: the
    caller consumes it as if it were a solution.
    """
    full = f"Newton solver {message}"
    if raise_on_failure:
        raise RuntimeError(
            full + ". Pass raise_on_failure=False to accept the last iterate."
        )
    warnings.warn(full + "; returning the last iterate.", UserWarning, stacklevel=3)
    return u

class NonLinearSolveFunction(Function):
    """Autograd :class:`Function` wrapping :func:`_newton_solve`.

    Forward runs Newton-Raphson in ``no_grad``. Backward applies the
    implicit-function theorem: solve ``J^T lam = grad_output`` for the
    adjoint state ``lam``, then VJP ``-lam`` against ``F`` to get the
    parameter gradients in one extra linear solve.
    """

    @staticmethod
    def forward(ctx, f, j, u0, solver_config, *params):
        with torch.no_grad():
            u = _newton_solve(f, j, u0, params, **solver_config)
        ctx.save_for_backward(u, *params)
        ctx.f = f
        ctx.j = j
        return u

    @staticmethod
    def backward(ctx, grad_output):
        u = ctx.saved_tensors[0]
        params = ctx.saved_tensors[1:]
        f = ctx.f
        j = ctx.j

        with torch.no_grad():
            J = j(u, *params)

        if not isinstance(J, SparseMatrix):
            raise TypeError(f"Jacobian function j must return a SparseMatrix, got {type(J)}")

        # Adjoint solve: J^T lam = grad_output.
        lam = J.T.solve(grad_output)

        # VJP via autograd: dL/dparams = -lam^T dF/dparams.
        with torch.enable_grad():
            res = f(u.detach(), *params)
            grads = torch.autograd.grad(
                outputs=res,
                inputs=params,
                grad_outputs=-lam,
                allow_unused=True,
            )

        # Signature: (f, j, u0, solver_config, *params).
        return (None, None, None, None) + grads

def nonlinear_solve(
    f: Callable[..., torch.Tensor],
    j: Callable[..., SparseMatrix],
    u0: torch.Tensor,
    params: Tuple[torch.Tensor, ...],
    max_iter: int = 100,
    tol: float = 1e-6,
    rtol: float = 1e-8,
    verbose: bool = False,
    raise_on_failure: bool = True,
) -> torch.Tensor:
    """Solve ``F(u, params) = 0`` for ``u`` (legacy in-tree implementation).

    .. deprecated:: 0.x

       This in-tree Newton-Raphson driver is **scheduled for removal**.
       ``torch-sla`` ships a richer
       ``torch_sla.SparseTensor.nonlinear_solve`` (also accessible
       as ``SparseMatrix.nonlinear_solve``) with Newton / Picard /
       Anderson modes, Armijo line search, and an autograd-based
       Jacobian — so the user no longer has to supply ``j``. Migrate to
       ``A.nonlinear_solve(residual, u0, *params)``; see
       :doc:`/user_guide/linear_solvers`.

    Drives Newton-Raphson on the forward pass and the implicit-function
    theorem on the backward pass: gradients w.r.t. ``params`` cost
    roughly one extra linear solve regardless of how many Newton
    iterations were taken.

    Parameters
    ----------
    f : Callable
        ``F(u, *params) -> torch.Tensor``. Must support autograd in
        ``params`` for gradients to flow.
    j : Callable
        ``J(u, *params) -> SparseMatrix``: the Jacobian ``dF/du``.
    u0 : torch.Tensor
        Initial guess.
    params : Tuple[torch.Tensor, ...]
        Optimizable parameters forwarded to ``f`` / ``j``.
    max_iter : int, default 100
        Newton iteration budget.
    tol : float, default 1e-6
        Absolute convergence tolerance on ``||F(u)||``.
    rtol : float, default 1e-8
        Relative tolerance, scaled by ``||F(u_0)||``. Convergence requires
        ``||F(u)|| <= tol + rtol * ||F(u_0)||``.
    verbose : bool, default False
        Print residual norm each Newton step.
    raise_on_failure : bool, default True
        Raise :exc:`RuntimeError` when Newton fails to converge or the residual
        goes non-finite, rather than returning the last iterate as if it were a
        solution. Pass ``False`` to downgrade to a :class:`UserWarning`.

    Returns
    -------
    torch.Tensor
        Converged ``u``; gradients route back into ``params`` via the
        adjoint solve inside ``NonLinearSolveFunction``.

    Raises
    ------
    RuntimeError
        On non-convergence or divergence, unless ``raise_on_failure=False``.
    """
    solver_config = {
        'max_iter': max_iter,
        'tol': tol,
        'rtol': rtol,
        'verbose': verbose,
        'raise_on_failure': raise_on_failure,
    }
    return NonLinearSolveFunction.apply(f, j, u0, solver_config, *params)

