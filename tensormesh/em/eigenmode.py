r"""Full-wave eigenmode analysis — the HFSS "Eigenmode" solution type.

Finds the resonant frequencies and field patterns of a closed, source-free
structure by solving the generalised eigenproblem that the penalised curl-curl
form of :mod:`tensormesh.em.curlcurl` produces,

.. math::

    \Big[\,\mathbf K_{\nabla\times} + s\,\mathbf S_{\nabla\cdot}\,\Big]\,\mathbf E
    = k_0^2\,\mathbf M_\varepsilon\,\mathbf E ,
    \qquad f = \frac{c_0 k_0}{2\pi} .

Two practical wrinkles, both handled here:

**Spurious modes.** The nodal discretisation admits gradient fields that are not
physical. They are filtered by their divergence content
:math:`(\mathbf E^\top\mathbf S\mathbf E)/(\mathbf E^\top\mathbf K\mathbf E)`,
which is :math:`O(h^{p})` small for a real mode and :math:`O(1)` for a parasite.
Choosing a penalty :math:`s \neq 1` also moves the parasites off the physical
eigenvalues, which is why :func:`~tensormesh.em.cavity_eigenmodes` defaults to ``penalty=2.0``.

**Differentiability.** The eigensolve itself runs on SciPy's shift-invert Lanczos
(there is no sparse shift-invert eigensolver in torch), so the eigenvectors come
back as plain arrays. The returned *frequencies*, however, are recomputed in
torch as the Rayleigh quotient

.. math::

    k_0^2 = \frac{\mathbf E^\top \mathbf A\,\mathbf E}{\mathbf E^\top \mathbf M\,\mathbf E}

with :math:`\mathbf E` held fixed. Because the Rayleigh quotient is stationary at
an eigenvector, its derivative with the eigenvector frozen is *exactly* the
derivative of the eigenvalue (first-order perturbation theory), so
``frequency.backward()`` gives correct gradients with respect to permittivity,
permeability, and node positions — no differentiation of the eigensolver needed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from ..mesh import Mesh
from ..sparse import SparseMatrix
from .constants import c0
from .curlcurl import (Coefficient, curl_curl_matrix, divergence_matrix,
                       pec_mask, single_element_type, vector_mass_matrix)

__all__ = ["Eigenmodes", "cavity_eigenmodes", "rectangular_cavity_frequencies"]


@dataclass
class Eigenmodes:
    r"""Result of an eigenmode analysis, sorted by ascending frequency.

    Attributes
    ----------
    frequency : torch.Tensor
        Resonant frequencies in Hz, shape :math:`[k]`. **Differentiable** — see
        the module docstring.
    k0 : torch.Tensor
        Free-space wavenumbers :math:`\omega/c_0` (rad/m), shape :math:`[k]`.
    fields : torch.Tensor
        Mode fields :math:`\mathbf E`, shape :math:`[k, |\mathcal V|, 3]`, each
        scaled to unit maximum magnitude. Detached (they come from SciPy).
    divergence_ratio : torch.Tensor
        Per-mode :math:`\mathbf E^\top\mathbf S\mathbf E / \mathbf E^\top\mathbf K\mathbf E`,
        shape :math:`[k]`. Near zero for a physical mode.
    n_spurious : int
        How many candidate modes the divergence filter rejected.
    """

    frequency: torch.Tensor
    k0: torch.Tensor
    fields: torch.Tensor
    divergence_ratio: torch.Tensor
    n_spurious: int = 0

    def __len__(self) -> int:
        return int(self.frequency.shape[0])

    def quality_factor(self, mesh: Mesh, tan_delta: Coefficient,
                       eps_r: Coefficient = 1.0,
                       *, points: Optional[torch.Tensor] = None,
                       element_type: Optional[str] = None) -> torch.Tensor:
        r"""Dielectric-loss quality factor of each mode, :math:`Q = 1/\tan\delta_\text{eff}`.

        Perturbational (the standard weak-loss treatment): the mode shape is taken
        from the lossless solve and the loss is integrated over it,

        .. math::

            \frac{1}{Q} = \tan\delta_\text{eff}
                = \frac{\int \varepsilon_r \tan\delta\,|\mathbf E|^2}
                       {\int \varepsilon_r\,|\mathbf E|^2} ,

        i.e. an energy-weighted average of the local loss tangent. Valid while
        :math:`\tan\delta \ll 1`, which covers every low-loss dielectric.

        Parameters
        ----------
        mesh : Mesh
        tan_delta : float or torch.Tensor
            Loss tangent per cell (or a scalar) — build it with
            ``material_field(..., quantity="tan_delta")``.
        eps_r : float or torch.Tensor, optional
            Permittivity per cell, the energy weight. Pass the same field used
            for the solve. Default ``1.0``.
        points, element_type
            As in :func:`~tensormesh.em.cavity_eigenmodes`.

        Returns
        -------
        torch.Tensor
            Shape :math:`[k]`, differentiable in ``tan_delta`` and ``eps_r``.
        """
        element_type = single_element_type(mesh, element_type)
        eps = eps_r if torch.is_tensor(eps_r) else torch.as_tensor(
            eps_r, dtype=mesh.dtype, device=mesh.points.device)
        tand = tan_delta if torch.is_tensor(tan_delta) else torch.as_tensor(
            tan_delta, dtype=mesh.dtype, device=mesh.points.device)
        M_loss = vector_mass_matrix(mesh, eps * tand, points=points,
                                    element_type=element_type)
        M_tot = vector_mass_matrix(mesh, eps, points=points,
                                   element_type=element_type)
        num, den = [], []
        for e in self.fields:
            flat = e.reshape(-1).to(M_tot.values.dtype)
            num.append(flat @ (M_loss @ flat))
            den.append(flat @ (M_tot @ flat))
        return torch.stack(den) / torch.stack(num)


def _quadratic_form(matrix: SparseMatrix, vector: torch.Tensor) -> torch.Tensor:
    """``v^T A v`` keeping ``A``'s autograd history (``v`` is treated as data)."""
    v = vector.to(matrix.values.dtype)
    return v @ (matrix @ v)


def cavity_eigenmodes(mesh: Mesh,
                      *,
                      n_modes: int = 6,
                      eps_r: Coefficient = 1.0,
                      inv_mu: Coefficient = 1.0,
                      dirichlet_mask: Optional[torch.Tensor] = None,
                      penalty: float = 2.0,
                      divergence_tol: float = 1e-2,
                      sigma: Optional[float] = None,
                      n_candidates: Optional[int] = None,
                      points: Optional[torch.Tensor] = None,
                      quadrature_order: Optional[int] = None,
                      element_type: Optional[str] = None) -> Eigenmodes:
    r"""Resonant modes of a closed structure (HFSS "Eigenmode").

    Parameters
    ----------
    mesh : Mesh
        3D mesh of the cavity interior. **Use ``order=2``** — order-1 tetrahedra
        give 10–20 % frequency errors in this formulation (see
        :mod:`tensormesh.em.curlcurl`).
    n_modes : int, optional
        How many physical modes to return. Default ``6``.
    eps_r : float or torch.Tensor, optional
        Relative permittivity per cell (or scalar). Default ``1.0``.
    inv_mu : float or torch.Tensor, optional
        Reluctivity :math:`1/\mu_r` per cell (or scalar). Default ``1.0``.
    dirichlet_mask : torch.Tensor, optional
        PEC mask of shape :math:`[3|\mathcal V|]`; defaults to
        ``pec_mask(mesh)`` — a perfectly conducting wall all the way round.
    penalty : float, optional
        Divergence penalty :math:`s`. Keep it away from ``1.0``, where the
        parasites land exactly on the physical eigenvalues. Default ``2.0``.

        The default suits a **closed cavity**, whose parasites sit above the
        physical spectrum anyway. A structure that carries a **TEM mode** — an
        open or magnetic-walled transmission line, where the fundamental sits at
        the bottom of the spectrum — needs a much larger penalty,
        :math:`s \sim 50`, to lift the parasites clear of it; at :math:`s = 2`
        the TEM mode is still found but is interleaved with parasites of
        :math:`O(1)` divergence ratio, so the shift-invert solve wastes its
        Krylov budget on them and a small ``n_candidates`` can return nothing
        physical. See ``examples/maxwell/qpdk_coupled_resonators/``.
    divergence_tol : float, optional
        Reject a candidate whose divergence ratio exceeds this. Default ``1e-2``.
    sigma : float, optional
        Shift for the shift-invert Lanczos solve, in units of :math:`k_0^2`.
        Defaults to just below the smallest sensible cavity wavenumber,
        :math:`(\pi/L_\text{max})^2`, where :math:`L_\text{max}` is the longest
        bounding-box edge.
    n_candidates : int, optional
        How many raw eigenpairs to compute before filtering. Defaults to
        ``2 * n_modes + 8``; raise it if the filter runs out of physical modes.
    points : torch.Tensor, optional
        Node coordinates; defaults to ``mesh.points``. Pass a differentiable
        warp for shape derivatives of the resonant frequency.
    quadrature_order : int, optional
        Overrides the assembler default.
    element_type : str, optional
        Element block the coefficients are sized against.

    Returns
    -------
    Eigenmodes

    Raises
    ------
    RuntimeError
        If fewer than ``n_modes`` candidates survive the divergence filter —
        raise ``n_candidates``, or refine the mesh.

    Examples
    --------
    .. code-block:: python

        mesh = Mesh.gen_cube(chara_length=0.15, order=2).double()
        modes = cavity_eigenmodes(mesh, n_modes=3)
        print(modes.frequency / 1e9)          # GHz
        modes.frequency[0].backward()          # d f_0 / d (anything upstream)
    """
    import scipy.sparse.linalg as spla

    if mesh.dim != 3:
        raise ValueError(f"cavity_eigenmodes is 3D (got a {mesh.dim}D mesh)")
    element_type = single_element_type(mesh, element_type)
    pts = mesh.points if points is None else points

    common = dict(points=pts, quadrature_order=quadrature_order,
                  element_type=element_type)
    K = curl_curl_matrix(mesh, inv_mu, **common)
    S = divergence_matrix(mesh, inv_mu, **common)
    M = vector_mass_matrix(mesh, eps_r, **common)
    A = K + penalty * S

    mask = pec_mask(mesh, points=pts) if dirichlet_mask is None else dirichlet_mask
    if mask.shape != (3 * pts.shape[0],):
        raise ValueError(
            f"dirichlet_mask has shape {tuple(mask.shape)}, expected "
            f"({3 * pts.shape[0]},) — one entry per (node, component) in the "
            "interleaved layout dof = 3*node + component"
        )
    free = (~mask).nonzero(as_tuple=True)[0].cpu().numpy()
    if free.size == 0:
        raise ValueError("the Dirichlet mask constrains every DOF")

    # --- eigensolve (SciPy shift-invert Lanczos; to_scipy_coo detaches) ----- #
    A_np = A.to_scipy_coo().tocsc()[free][:, free]
    M_np = M.to_scipy_coo().tocsc()[free][:, free]
    if sigma is None:
        extent = (pts.detach().max(dim=0).values - pts.detach().min(dim=0).values)
        sigma = float(0.5 * (np.pi / float(extent.max())) ** 2)
    k = min(int(n_candidates or 2 * n_modes + 8), A_np.shape[0] - 2)
    if k < 1:
        raise ValueError("the free system is too small to extract any eigenpair")
    lam, vec = spla.eigsh(A_np, k=k, M=M_np, sigma=sigma, which="LM")

    order = np.argsort(lam)
    lam, vec = lam[order], vec[:, order]

    # --- divergence filter + differentiable Rayleigh quotients -------------- #
    n_points = pts.shape[0]
    freq, k0s, fields, ratios = [], [], [], []
    n_spurious = 0
    for i in range(vec.shape[1]):
        full = torch.zeros(3 * n_points, dtype=pts.dtype, device=pts.device)
        full[torch.as_tensor(free, device=pts.device)] = torch.as_tensor(
            vec[:, i], dtype=pts.dtype, device=pts.device)

        curl_energy = _quadratic_form(K, full)
        div_energy = _quadratic_form(S, full)
        ratio = (div_energy / curl_energy.clamp_min(torch.finfo(pts.dtype).tiny)).real
        if float(ratio.detach()) > divergence_tol:
            n_spurious += 1
            continue

        k0_sq = _quadratic_form(A, full) / _quadratic_form(M, full)
        k0 = k0_sq.clamp_min(0.0).sqrt()
        field = full.reshape(n_points, 3)

        k0s.append(k0)
        freq.append(c0 * k0 / (2.0 * np.pi))
        ratios.append(ratio)
        fields.append(field.detach() / field.detach().abs().max().clamp_min(1e-300))
        if len(freq) == n_modes:
            break

    if len(freq) < n_modes:
        raise RuntimeError(
            f"only {len(freq)} of the requested {n_modes} modes survived the "
            f"divergence filter (tol={divergence_tol:g}) out of {vec.shape[1]} "
            f"candidates, {n_spurious} of which were rejected as spurious. "
            "Increase n_candidates, refine the mesh, or relax divergence_tol."
        )

    return Eigenmodes(frequency=torch.stack(freq),
                      k0=torch.stack(k0s),
                      fields=torch.stack(fields),
                      divergence_ratio=torch.stack(ratios),
                      n_spurious=n_spurious)


def rectangular_cavity_frequencies(a: float, b: float, d: float,
                                   *, n_modes: int = 10,
                                   eps_r: float = 1.0,
                                   mu_r: float = 1.0,
                                   max_index: int = 6) -> np.ndarray:
    r"""Analytic resonances of an :math:`a\times b\times d` PEC box (Hz).

    .. math::

        f_{mnp} = \frac{c_0}{2\sqrt{\varepsilon_r\mu_r}}
                  \sqrt{(m/a)^2 + (n/b)^2 + (p/d)^2}

    with at most one index zero. A triple with all three indices nonzero is
    **doubly degenerate** (one TE and one TM mode); with exactly one zero index it
    is simple. The returned array repeats degenerate frequencies accordingly, so
    it lines up entry-by-entry with a sorted numerical spectrum.

    Parameters
    ----------
    a, b, d : float
        Box edge lengths (m).
    n_modes : int, optional
        How many of the lowest frequencies to return. Default ``10``.
    eps_r, mu_r : float, optional
        Uniform filling. Default vacuum.
    max_index : int, optional
        Largest mode index searched. Default ``6``.

    Returns
    -------
    numpy.ndarray
        Ascending frequencies in Hz, shape ``[n_modes]``.
    """
    speed = c0 / np.sqrt(eps_r * mu_r)
    out = []
    for m in range(max_index + 1):
        for n in range(max_index + 1):
            for p in range(max_index + 1):
                n_zero = (m == 0) + (n == 0) + (p == 0)
                if n_zero > 1:
                    continue
                f = 0.5 * speed * np.sqrt((m / a) ** 2 + (n / b) ** 2 + (p / d) ** 2)
                out += [f] * (2 if n_zero == 0 else 1)
    return np.sort(np.asarray(out))[:n_modes]
