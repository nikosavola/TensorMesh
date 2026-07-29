import warnings
from typing import Optional, List, Union

import torch

class OCOptimizer:
    r"""Optimality Criteria (OC) optimizer for topology optimization.
    
    Similar interface to :obj:`torch.optim.Optimizer`, but specifically designed
    for density-based topology optimization with volume constraints.
    
    The OC update rule is:
    
    .. math::
        \rho_{\text{new}} = \rho \cdot B_e^{\eta}
        
    where:
    
    .. math::
        B_e = \sqrt{\frac{-\frac{\partial C}{\partial \rho}}{\lambda \cdot \frac{\partial V}{\partial \rho}}}
    
    - :math:`\lambda`: Lagrange multiplier (found by bisection to satisfy volume constraint)
    - :math:`\eta = 0.5`: damping exponent
    
    Parameters
    ----------
    params : torch.Tensor or List[torch.Tensor]
        Tensor or list of tensors (design variables)
    vf : float
        Target volume fraction
    move_limit : float, optional
        Maximum density change per iteration
        default: ``0.2``
    rho_min : float, optional
        Minimum density
        default: :obj:`1e-3`
    rho_max : float, optional
        Maximum density
        default: ``1.0``
    eta : float, optional
        Damping exponent
        default: ``0.5``
    bisection_tol : float, optional
        Tolerance for bisection
        default: :obj:`1e-4`
    bisection_max_iter : int, optional
        Maximum bisection iterations
        default: ``50``
    volume_tol : float, optional
        How far above ``vf`` the achieved volume fraction may land before
        :meth:`step` warns that the design is infeasible. Landing *below* ``vf``
        is feasible (the constraint is :math:`V(\rho) \le v_f`) and never warns.
        Also the primary stopping criterion of the bisection: it terminates once
        the volume residual is within this tolerance, rather than only when the
        (20-decade) multiplier bracket collapses.
        default: :obj:`1e-4`
    element_volumes : torch.Tensor or List[torch.Tensor], optional
        Per-element measure :math:`V_e`, same shape as ``params``. The volume
        constraint is then :math:`\sum_e \rho_e V_e / \sum_e V_e = v_f` and the
        default volume sensitivity is :math:`V_e / \sum_e V_e`.

        Omitting it falls back to *element-count* weighting
        (:math:`\sum_e \rho_e / n`), which is only correct on a mesh of
        equal-sized elements — on an unstructured gmsh mesh it enforces a
        different constraint than requested and biases the design toward finely
        meshed regions — so a :class:`UserWarning` is issued. Get the volumes
        from an assembler with
        ``assembler.transformation[element_type].JxW.sum(dim=1)``.
        default: :obj:`None`
    
    Examples
    --------
    
    .. code-block:: python
    
        optimizer = OCOptimizer(rho, vf=0.5, move_limit=0.2)
        
        for epoch in range(max_iter):
            # Forward pass and compute compliance
            compliance = compute_compliance(rho)
            
            # Backward pass
            compliance.backward()
            
            # OC update
            optimizer.step(rho.grad)
            optimizer.zero_grad()
    """
    
    def __init__(
        self,
        params: Union[torch.Tensor, List[torch.Tensor]],
        vf: float,
        move_limit: float = 0.2,
        rho_min: float = 1e-3,
        rho_max: float = 1.0,
        eta: float = 0.5,
        bisection_tol: float = 1e-4,
        bisection_max_iter: int = 50,
        volume_tol: float = 1e-4,
        element_volumes: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
    ):
        if isinstance(params, torch.Tensor):
            self.params = [params]
        else:
            self.params = list(params)
        if not self.params:
            raise ValueError("params must contain at least one tensor")
        if bisection_max_iter < 1:
            raise ValueError(
                f"bisection_max_iter must be >= 1, got {bisection_max_iter}")

        self.vf = vf
        self.move_limit = move_limit
        self.rho_min = rho_min
        self.rho_max = rho_max
        self.eta = eta
        self.bisection_tol = bisection_tol
        self.bisection_max_iter = bisection_max_iter
        self.volume_tol = volume_tol
        self.element_volumes = self._normalize_weights(element_volumes)

        # State for tracking
        self.state = {
            'step': 0,
            'lambda': 1.0,  # Last Lagrange multiplier
        }

    def _normalize_weights(self, element_volumes):
        """Turn ``element_volumes`` into per-parameter weights summing to 1.

        ``None`` falls back to uniform ``1/n`` weights — correct only when every
        element has the same volume — and warns, because that is the assumption
        that silently produced the wrong constraint on unstructured meshes.
        """
        if element_volumes is None:
            warnings.warn(
                "OCOptimizer was constructed without element_volumes, so the "
                "volume constraint is weighted by element *count* "
                "(sum(rho)/n == vf) rather than by volume "
                "(sum(rho_e V_e)/sum(V_e) == vf). Those agree only on a mesh of "
                "equal-sized elements; on a gmsh/unstructured mesh the enforced "
                "constraint is not the one you asked for, and the design is "
                "biased toward finely meshed regions. Pass "
                "element_volumes=transformation.JxW.sum(dim=1) (or any "
                "per-element measure) to weight it correctly.",
                UserWarning, stacklevel=3,
            )
            return None

        if isinstance(element_volumes, torch.Tensor):
            volumes = [element_volumes]
        else:
            volumes = list(element_volumes)
        if len(volumes) != len(self.params):
            raise ValueError(
                f"element_volumes must have one entry per parameter "
                f"({len(self.params)}), got {len(volumes)}"
            )
        total = 0.0
        for rho, vol in zip(self.params, volumes):
            if vol.shape != rho.shape:
                raise ValueError(
                    f"element_volumes entry has shape {tuple(vol.shape)} but the "
                    f"matching parameter has shape {tuple(rho.shape)}"
                )
            if (vol <= 0).any():
                raise ValueError("element_volumes must be strictly positive")
            total = total + vol.sum()
        return [(vol / total).to(rho.dtype) for rho, vol in zip(self.params, volumes)]

    def _weights(self):
        """Per-parameter volume weights, summing to 1 across all parameters."""
        if self.element_volumes is not None:
            return self.element_volumes
        n_total = sum(p.numel() for p in self.params)
        return [torch.full_like(p, 1.0 / n_total) for p in self.params]

    def _volume_fraction(self, densities, weights):
        """:math:`\\sum_e \\rho_e V_e / \\sum_e V_e`, as a float."""
        return float(sum((rho * w).sum() for rho, w in zip(densities, weights)))

    def zero_grad(self):
        """Clear gradients of all parameters."""
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self,
             dc: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
             dv: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None):
        r"""Perform one OC update step.

        The Lagrange multiplier is found by a **single** bisection shared by all
        parameters, because the volume constraint is shared: solving one
        multiplier per parameter (as an earlier version did) enforces a separate
        constraint on each and keeps only the last multiplier in
        :attr:`state`.

        Parameters
        ----------
        dc : torch.Tensor or list of torch.Tensor, optional
            Objective sensitivity :math:`\partial C/\partial \rho` (negative for
            compliance). Defaults to each parameter's ``.grad``. A single tensor
            is accepted when there is exactly one parameter.
        dv : torch.Tensor or list of torch.Tensor, optional
            Volume sensitivity. Defaults to the normalized element volumes
            passed to the constructor, i.e. :math:`V_e/\sum_e V_e`.

        Returns
        -------
        dict
            ``lambda`` (the multiplier), ``volume`` (the achieved
            volume-weighted fraction) and ``converged`` (whether the bisection
            met the volume constraint within ``bisection_tol``).
        """
        self.state['step'] += 1

        dc_list = self._as_list(dc, "dc")
        dv_list = self._as_list(dv, "dv")
        weights = self._weights()

        if dc_list is None:
            dc_list = []
            for rho in self.params:
                if rho.grad is None:
                    raise RuntimeError("No gradient found. Call backward() first.")
                dc_list.append(rho.grad.clone())
        if dv_list is None:
            dv_list = weights

        # Bisection on the shared multiplier.
        lam_min, lam_max = 1e-10, 1e10
        lam_mid = 0.5 * (lam_min + lam_max)
        updated = None
        converged = False

        for _ in range(self.bisection_max_iter):
            lam_mid = 0.5 * (lam_min + lam_max)
            updated = [
                self._candidate(rho, dc_i, dv_i, lam_mid)
                for rho, dc_i, dv_i in zip(self.params, dc_list, dv_list)
            ]

            # Volume-weighted fraction, not the element-count mean.
            volume = self._volume_fraction(updated, weights)

            # Stop on the *volume residual* first: that is the quantity the
            # bisection exists to drive to zero, and the lambda bracket spans 20
            # decades, so a relative-bracket test alone leaves a volume error
            # far larger than the caller's tolerance.
            if abs(volume - self.vf) <= self.volume_tol:
                converged = True
                break

            if volume > self.vf:
                lam_min = lam_mid
            else:
                lam_max = lam_mid

            # Bracket exhausted: no further lambda refinement is possible, so
            # this is as close as the volume can get (the target may simply be
            # unreachable under the move limits).
            if (lam_max - lam_min) / (lam_min + lam_max) < self.bisection_tol:
                converged = True
                break

        achieved = self._volume_fraction(updated, weights)

        # The constraint is V(rho) <= vf, so landing *under* the target is
        # feasible — with move limits an aggressive vf simply is not reachable
        # in one step, and OC walks there over several. Only an overshoot means
        # the step returned an infeasible design, and only that is worth a word.
        feasible = achieved <= self.vf + self.volume_tol
        if not feasible:
            warnings.warn(
                f"OC step returned an infeasible design: volume fraction "
                f"{achieved:.6g} exceeds the target {self.vf:.6g} by more than "
                f"volume_tol={self.volume_tol:.3g} after "
                f"{self.bisection_max_iter} bisection iterations. Raise "
                f"bisection_max_iter, or check that the volume sensitivity dv "
                f"is positive.",
                UserWarning, stacklevel=2,
            )

        for rho, rho_new in zip(self.params, updated):
            rho.copy_(rho_new)
        self.state['lambda'] = lam_mid

        return {
            'lambda': lam_mid,
            'volume': achieved,
            'feasible': feasible,
            'bracket_converged': converged,
        }

    def _as_list(self, value, name):
        """Accept a bare tensor for the single-parameter case; validate length."""
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            if len(self.params) != 1:
                raise ValueError(
                    f"{name} was given as a single tensor but this optimizer "
                    f"holds {len(self.params)} parameters; pass a list with one "
                    f"entry per parameter"
                )
            return [value]
        value = list(value)
        if len(value) != len(self.params):
            raise ValueError(
                f"{name} must have one entry per parameter "
                f"({len(self.params)}), got {len(value)}"
            )
        return value

    def _candidate(self, rho, dc_local, dv_local, lam):
        """One OC candidate update at multiplier ``lam``, move-limited and clamped."""
        # OC update: Be = (-dc / (lam * dv))^eta
        # Note: dc < 0 for compliance, so -dc > 0
        dc_positive = (-dc_local).clamp(min=1e-10)
        Be = (dc_positive / (lam * dv_local)).clamp(min=1e-10) ** self.eta
        rho_new = rho * Be
        rho_new = torch.maximum(rho_new, rho - self.move_limit)
        rho_new = torch.minimum(rho_new, rho + self.move_limit)
        return rho_new.clamp(self.rho_min, self.rho_max)

    def get_volume(self):
        """Volume-weighted fraction :math:`\\sum_e \\rho_e V_e / \\sum_e V_e`."""
        return self._volume_fraction(self.params, self._weights())

    def get_stats(self):
        """Get optimizer statistics (aggregated over all parameters)."""
        rho = self.params[0] if len(self.params) == 1 else torch.cat(
            [p.reshape(-1) for p in self.params])
        return {
            'step': self.state['step'],
            'lambda': self.state['lambda'],
            'volume': self.get_volume(),
            'n_void': (rho < 0.1).sum().item(),
            'n_solid': (rho > 0.9).sum().item(),
            'rho_min': rho.min().item(),
            'rho_max': rho.max().item(),
        }

