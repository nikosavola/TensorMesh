r"""Terminal / wave ports for the driven vector solver.

A port is a **planar** patch of the boundary through which a single guided mode
is allowed to enter and leave. Its weak-form contribution is the first-order
modal (absorbing-plus-incident) condition, the vector analogue of the scalar
Robin port in :mod:`tensormesh.operator`.

Starting from the :math:`\mathbf E`-field weak form,

.. math::

    \int_\Omega \frac{1}{\mu_r}(\nabla\times\mathbf E)\cdot(\nabla\times\mathbf v)
    - k_0^2\!\int_\Omega \varepsilon_r\,\mathbf E\cdot\mathbf v
    + \oint_{\partial\Omega}\Big[\hat n\times\tfrac{1}{\mu_r}\nabla\times\mathbf E\Big]\cdot\mathbf v
    = 0 ,

and using :math:`\tfrac{1}{\mu_r}\nabla\times\mathbf E = -i k_0\eta_0\mathbf H`
together with the outgoing-wave relation
:math:`\hat n\times\mathbf H = \mathbf E_t/Z_w`, a port of wave impedance
:math:`Z_w` carrying an incident transverse field :math:`\mathbf e` contributes

* to the **operator**
  :math:`+\,i k_0\dfrac{\eta_0}{Z_w}\displaystyle\oint_{\Gamma}(\hat n\times\mathbf E)\cdot(\hat n\times\mathbf v)\,\mathrm dS`,
* to the **right-hand side**
  :math:`+\,2 i k_0\dfrac{\eta_0}{Z_w}\displaystyle\oint_{\Gamma}(\hat n\times\mathbf e)\cdot(\hat n\times\mathbf v)\,\mathrm dS`.

Dropping the second term leaves a purely absorbing port; a boundary that is
neither a port nor left natural is a PEC wall (see
:func:`~tensormesh.em.pec_mask`).

The tangential form factorises. Since
:math:`(\hat n\times\mathbf u)\cdot(\hat n\times\mathbf v) = (\mathbf P\mathbf u)\cdot(\mathbf P\mathbf v)`
with the projector :math:`\mathbf P = \mathbf I - \hat n\hat n^\top`, and since a
*planar* port has one :math:`\hat n` for the whole patch, the vector boundary
matrix is the scalar boundary mass matrix tensored with a constant
:math:`3\times3` block:

.. math::

    \mathbf B^{(3N)}_{3i+a,\,3j+b} = P_{ab}\oint_\Gamma N_i N_j\,\mathrm dS .

That is why :func:`~tensormesh.em.port_operator` only needs the existing scalar
:func:`~tensormesh.robin_operator` — and why ports must be planar, which is
checked rather than assumed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Union

import torch

from ..mesh import Mesh
from ..operator import robin_operator
from ..sparse import SparseMatrix
from .constants import c0, eta0
from .curlcurl import boundary_facet_normals

__all__ = [
    "TerminalPort",
    "fold_onto_layout",
    "tangential_projection",
    "planar_port_normal",
    "port_operator",
    "te10_propagation_constant",
    "te10_wave_impedance",
    "rectangular_te10_port",
    "rectangular_cutoff_frequency",
    "evanescent_decay_length",
]

Number = Union[float, int, torch.Tensor]
Impedance = Union[float, int, torch.Tensor, Callable[[torch.Tensor], torch.Tensor]]


# --------------------------------------------------------------------------- #
# Sparse plumbing
# --------------------------------------------------------------------------- #
def fold_onto_layout(target: SparseMatrix, matrix: SparseMatrix,
                     dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    r"""Re-express ``matrix`` on ``target``'s sparsity pattern.

    :class:`~tensormesh.sparse.SparseMatrix` addition requires identical layouts,
    but a boundary matrix has a much sparser pattern than the volume operator it
    has to be added to. Every boundary entry *is* in the volume pattern — two
    nodes sharing a facet also share a cell — so the boundary values can be
    scattered onto the volume's edge list, and the sum stays a single matrix.

    Parameters
    ----------
    target : SparseMatrix
        The matrix whose layout to adopt (typically the volume operator).
    matrix : SparseMatrix
        The matrix to fold in; the same shape as ``target``, and its pattern must
        be a subset.
    dtype : torch.dtype, optional
        Output dtype; defaults to the promotion of both value dtypes.

    Returns
    -------
    torch.Tensor
        Values aligned with ``target.row`` / ``target.col``, so
        ``target.values + result`` is a legal same-layout combination.
        Differentiable in ``matrix.values``.

    Raises
    ------
    ValueError
        If ``matrix`` has an entry that ``target``'s pattern does not contain.
    """
    if tuple(target.shape) != tuple(matrix.shape):
        raise ValueError(
            f"shape mismatch: target {tuple(target.shape)} vs "
            f"{tuple(matrix.shape)}")
    if dtype is None:
        dtype = torch.promote_types(target.values.dtype, matrix.values.dtype)

    n = int(target.shape[1])
    target_key = target.row.long() * n + target.col.long()
    order = torch.argsort(target_key)
    sorted_key = target_key[order]

    key = matrix.row.long() * n + matrix.col.long()
    position = torch.searchsorted(sorted_key, key).clamp_max(sorted_key.numel() - 1)
    hit = order[position]
    if not bool(torch.equal(target_key[hit], key)):
        missing = int((target_key[hit] != key).sum())
        raise ValueError(
            f"{missing} of {key.numel()} entries are absent from the target "
            "sparsity pattern. A boundary matrix should always be a subset of "
            "the volume operator — check that both were assembled from the same "
            "mesh and element block."
        )
    out = torch.zeros(target.values.shape[0], dtype=dtype,
                      device=target.values.device)
    return out.index_add(0, hit, matrix.values.to(dtype))


# --------------------------------------------------------------------------- #
# Port geometry
# --------------------------------------------------------------------------- #
def tangential_projection(normal: torch.Tensor) -> torch.Tensor:
    r"""Projector onto the plane of a surface, :math:`\mathbf P = \mathbf I - \hat n\hat n^\top`.

    Symmetric and idempotent, so :math:`\mathbf P^\top\mathbf P = \mathbf P` and
    :math:`(\mathbf P\mathbf u)\cdot(\mathbf P\mathbf v) = \mathbf u^\top\mathbf P\mathbf v`
    — which is what makes the port block a single constant matrix.

    Parameters
    ----------
    normal : torch.Tensor
        Shape ``[3]``; normalised internally, and its sign is irrelevant.

    Returns
    -------
    torch.Tensor
        Shape ``[3, 3]``.
    """
    unit = normal / normal.norm().clamp_min(1e-300)
    return torch.eye(3, dtype=unit.dtype, device=unit.device) - torch.outer(unit, unit)


def planar_port_normal(mesh: Mesh, boundary_mask: torch.Tensor, *,
                       points: Optional[torch.Tensor] = None,
                       atol: float = 1e-6) -> torch.Tensor:
    r"""Unit normal of a **planar** boundary patch, verifying that it is planar.

    Parameters
    ----------
    mesh : Mesh
    boundary_mask : torch.Tensor
        Per-node boolean selecting the port face.
    points : torch.Tensor, optional
        Node coordinates; defaults to ``mesh.points``.
    atol : float, optional
        A facet counts as coplanar with the first when
        :math:`1 - |\hat n\cdot\hat n_0| \leq` ``atol``. Default ``1e-6``.

    Returns
    -------
    torch.Tensor
        Shape ``[3]``; the sign is arbitrary.

    Raises
    ------
    ValueError
        If the patch selects no facets, or if its facets are not coplanar. A
        curved port is not a port: the modal condition assumes a single
        propagation direction across the patch.
    """
    normals, _ = boundary_facet_normals(mesh, boundary_mask, points=points)
    if normals.shape[0] == 0:
        raise ValueError(
            "the port mask selects no boundary facets. A facet is selected only "
            "when *all* of its nodes are flagged, so a mask that merely touches "
            "the face (or is one node short along an edge) selects nothing."
        )
    reference = normals[0]
    alignment = (normals @ reference).abs()
    if not bool((alignment >= 1.0 - atol).all()):
        worst = float(alignment.min())
        raise ValueError(
            f"the port face is not planar: {int((alignment < 1.0 - atol).sum())} "
            f"of {normals.shape[0]} facets deviate (worst |n.n0| = {worst:.6f}). "
            "A port must be a flat patch — the first-order modal condition "
            "assumes one propagation direction over the whole face."
        )
    return reference


def port_operator(mesh: Mesh, boundary_mask: torch.Tensor, *,
                  points: Optional[torch.Tensor] = None,
                  quadrature_order: int = 2,
                  normal: Optional[torch.Tensor] = None) -> SparseMatrix:
    r"""Vector port boundary matrix :math:`\oint_\Gamma(\hat n\times u)\cdot(\hat n\times v)\,\mathrm dS`.

    Assembled as the scalar boundary mass matrix tensored with
    :math:`\mathbf P = \mathbf I - \hat n\hat n^\top` (see the module docstring),
    in the interleaved layout ``dof = 3*node + component``.

    Parameters
    ----------
    mesh : Mesh
        3D mesh.
    boundary_mask : torch.Tensor
        Per-node boolean selecting the (planar) port face.
    points : torch.Tensor, optional
        Node coordinates; defaults to ``mesh.points``. Differentiable.
    quadrature_order : int, optional
        Facet quadrature order. Default ``2``.
    normal : torch.Tensor, optional
        Face normal; computed and checked for planarity when omitted.

    Returns
    -------
    SparseMatrix
        Shape :math:`[3|\mathcal V|, 3|\mathcal V|]`, real and symmetric
        positive-semidefinite.
    """
    if mesh.dim != 3:
        raise ValueError(f"port_operator is 3D (got a {mesh.dim}D mesh)")
    pts = mesh.points if points is None else points
    if normal is None:
        normal = planar_port_normal(mesh, boundary_mask, points=pts)
    projector = tangential_projection(normal.to(pts.dtype))

    scalar = robin_operator(mesh, boundary_mask, 1.0, points=pts,
                            quadrature_order=quadrature_order)
    n_points = pts.shape[0]
    # the sparsity test is on the *value*, so detach for it; the entries kept
    # still carry the graph through `projector` and `scalar`
    pattern = projector.detach().abs()
    rows, cols, values = [], [], []
    for a in range(3):
        for b in range(3):
            weight = projector[a, b]
            if float(pattern[a, b]) < 1e-14:
                continue
            rows.append(3 * scalar.row + a)
            cols.append(3 * scalar.col + b)
            values.append(scalar.values * weight)
    return SparseMatrix(torch.cat(values), torch.cat(rows), torch.cat(cols),
                        shape=(3 * n_points, 3 * n_points))


# --------------------------------------------------------------------------- #
# The port object
# --------------------------------------------------------------------------- #
@dataclass
class TerminalPort:
    r"""A single-mode port: a planar face, a transverse mode, and its impedance.

    Parameters
    ----------
    boundary_mask : torch.Tensor
        Per-node boolean of shape :math:`[|\mathcal V|]` selecting the port face,
        which must be planar (checked).
    mode : torch.Tensor
        Transverse field profile of the port mode, shape
        :math:`[|\mathcal V|, 3]`, nonzero only on the face. Its overall scale is
        irrelevant — the solver normalises by
        :math:`\oint_\Gamma|\mathbf e|^2\,\mathrm dS` — but its *shape* must be
        the mode's, since it is both the excitation and the projector used to
        read the outgoing amplitude.
    wave_impedance : float, torch.Tensor, or ``callable``
        The mode's wave impedance :math:`Z_w` in ohms. Either a constant, a
        ``[n_freq]`` tensor matching the sweep, or a callable
        ``frequency -> Z_w`` (the usual case for a dispersive waveguide mode,
        where :math:`Z_w = k_0\eta_0\mu_r/\beta` varies across the band). This
        sets both the absorbing coefficient and the power normalisation of the
        resulting S-matrix.
    name : str, optional
        Label carried into the result's ``port_names``.

    Notes
    -----
    One mode per port — this is the single-mode (single-terminal) case, which is
    what a coaxial, microstrip, or below-multimode-cutoff waveguide feed is. A
    port carrying several propagating modes, or a multiconductor port with
    several terminals, would need one :class:`~tensormesh.em.TerminalPort` per mode with
    mutually orthogonal profiles.

    Examples
    --------
    .. code-block:: python

        port = TerminalPort(
            boundary_mask=(z.abs() < tol),
            mode=torch.stack((zeros, torch.sin(pi * x / a), zeros), dim=1),
            wave_impedance=lambda f: te10_wave_impedance(a, f),
            name="in")
    """

    boundary_mask: torch.Tensor
    mode: torch.Tensor
    wave_impedance: Impedance = eta0
    name: str = ""

    def __post_init__(self) -> None:
        if self.boundary_mask.dtype != torch.bool:
            self.boundary_mask = self.boundary_mask.to(torch.bool)
        if self.mode.ndim != 2 or self.mode.shape[1] != 3:
            raise ValueError(
                f"mode has shape {tuple(self.mode.shape)}; expected "
                "[n_points, 3]")
        if self.boundary_mask.shape != (self.mode.shape[0],):
            raise ValueError(
                f"boundary_mask has {self.boundary_mask.shape[0]} entries but "
                f"mode has {self.mode.shape[0]} nodes")
        if not bool(self.boundary_mask.any()):
            raise ValueError(f"port {self.name or '<unnamed>'} selects no nodes")

    def impedance(self, frequency: torch.Tensor) -> torch.Tensor:
        r"""Wave impedance evaluated over a sweep, shape :math:`[n_f]`.

        Parameters
        ----------
        frequency : torch.Tensor
            Sweep frequencies in Hz, shape :math:`[n_f]`.
        """
        if callable(self.wave_impedance):
            value = self.wave_impedance(frequency)
        else:
            value = self.wave_impedance
        tensor = value if torch.is_tensor(value) else torch.as_tensor(
            value, dtype=frequency.dtype, device=frequency.device)
        if tensor.ndim == 0:
            return tensor.expand(frequency.shape[0])
        if tensor.shape != frequency.shape:
            raise ValueError(
                f"port {self.name or '<unnamed>'} produced a wave impedance of "
                f"shape {tuple(tensor.shape)} for a sweep of "
                f"{frequency.shape[0]} points"
            )
        return tensor

    def mode_vector(self, *, dtype: torch.dtype = torch.complex128,
                    free_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        r"""The mode as a flat :math:`[3|\mathcal V|]` vector in the solver's layout.

        Zeroed off the port face and, when ``free_mask`` is given, at every
        constrained DOF. That second step matters: the discrete incident field
        has to live in the same constrained space as the solution, or the modal
        projection picks up contributions from DOFs the solve holds at zero.

        Parameters
        ----------
        dtype : torch.dtype, optional
            Output dtype, complex by default.
        free_mask : torch.Tensor, optional
            Boolean :math:`[3|\mathcal V|]`, ``True`` where the DOF is free.
        """
        confined = torch.where(self.boundary_mask[:, None], self.mode,
                               torch.zeros_like(self.mode))
        vector = confined.reshape(-1).to(dtype)
        if free_mask is not None:
            vector = torch.where(free_mask, vector, torch.zeros_like(vector))
        return vector


# --------------------------------------------------------------------------- #
# Rectangular-waveguide TE10 helpers
# --------------------------------------------------------------------------- #
def te10_propagation_constant(width: Number, frequency: Number,
                              *, eps_r: Number = 1.0,
                              mu_r: Number = 1.0) -> torch.Tensor:
    r"""TE\ :sub:`10` propagation constant of a rectangular guide (rad/m).

    .. math::

        \beta = \sqrt{k_0^2\varepsilon_r\mu_r - (\pi/a)^2},
        \qquad k_0 = 2\pi f/c_0 ,

    with the branch chosen so a wave travels as :math:`e^{-i\beta z}` and an
    **evanescent** (below-cutoff) mode decays: :math:`\mathrm{Im}\,\beta \le 0`.

    Parameters
    ----------
    width : float or torch.Tensor
        Broad-wall dimension :math:`a` (m), the one that sets the cutoff
        :math:`f_c = c_0/(2a\sqrt{\varepsilon_r\mu_r})`.
    frequency : float or torch.Tensor
        Frequency in Hz; any shape.
    eps_r, mu_r : float or torch.Tensor, optional
        Guide filling. Default vacuum.

    Returns
    -------
    torch.Tensor
        Complex, broadcast to ``frequency``'s shape. Differentiable in ``width``.
    """
    f = torch.as_tensor(frequency, dtype=torch.float64) \
        if not torch.is_tensor(frequency) else frequency
    a = torch.as_tensor(width, dtype=f.dtype) if not torch.is_tensor(width) else width
    eps = torch.as_tensor(eps_r, dtype=f.dtype) if not torch.is_tensor(eps_r) else eps_r
    mu = torch.as_tensor(mu_r, dtype=f.dtype) if not torch.is_tensor(mu_r) else mu_r

    k0 = 2.0 * torch.pi * f / c0
    cdtype = torch.complex128 if f.dtype == torch.float64 else torch.complex64
    squared = (k0 ** 2 * eps * mu - (torch.pi / a) ** 2).to(cdtype)
    beta = torch.sqrt(squared)
    # sqrt of a negative real returns +i|.|; flip so evanescent modes decay
    return torch.where(beta.imag > 0, -beta, beta)


def te10_wave_impedance(width: Number, frequency: Number,
                        *, eps_r: Number = 1.0,
                        mu_r: Number = 1.0) -> torch.Tensor:
    r"""TE\ :sub:`10` wave impedance :math:`Z_w = k_0\eta_0\mu_r/\beta` (Ω).

    Diverges at cutoff and is imaginary below it, which is the physics: an
    evanescent mode carries no real power, so it cannot be a power-normalised
    port. Arguments as in :func:`~tensormesh.em.te10_propagation_constant`.
    """
    f = torch.as_tensor(frequency, dtype=torch.float64) \
        if not torch.is_tensor(frequency) else frequency
    mu = torch.as_tensor(mu_r, dtype=f.dtype) if not torch.is_tensor(mu_r) else mu_r
    k0 = 2.0 * torch.pi * f / c0
    beta = te10_propagation_constant(width, f, eps_r=eps_r, mu_r=mu_r)
    return (k0 * eta0 * mu).to(beta.dtype) / beta


def rectangular_te10_port(mesh: Mesh, boundary_mask: torch.Tensor,
                          *,
                          width: Number,
                          transverse_axis: int,
                          polarization_axis: int,
                          origin: Number = 0.0,
                          eps_r: Number = 1.0,
                          mu_r: Number = 1.0,
                          name: str = "",
                          points: Optional[torch.Tensor] = None) -> TerminalPort:
    r"""Build a TE\ :sub:`10` port on a rectangular-waveguide face.

    The mode is :math:`\mathbf e = \hat p\,\sin\!\big(\pi(x_t - x_0)/a\big)`,
    where :math:`\hat p` is the polarisation direction (along the *narrow* wall)
    and :math:`x_t` runs across the broad wall of width :math:`a`.

    Parameters
    ----------
    mesh : Mesh
    boundary_mask : torch.Tensor
        Per-node boolean selecting the port face.
    width : float or torch.Tensor
        Broad-wall dimension :math:`a` (m). Differentiable.
    transverse_axis : int
        Axis (0, 1, 2) along the broad wall — the one the sine varies over.
    polarization_axis : int
        Axis the field points along; must differ from ``transverse_axis`` and
        from the face normal.
    origin : float or torch.Tensor, optional
        Coordinate of the broad wall's start along ``transverse_axis``.
        Default ``0.0``.
    eps_r, mu_r : float or torch.Tensor, optional
        Guide filling, used for the wave impedance. Default vacuum.
    name : str, optional
    points : torch.Tensor, optional
        Node coordinates; defaults to ``mesh.points``.

    Returns
    -------
    TerminalPort
        With a frequency-dependent :func:`~tensormesh.em.te10_wave_impedance`.

    Examples
    --------
    A WR-90 face at ``z = 0``, broad wall along x, field along y:

    .. code-block:: python

        port = rectangular_te10_port(mesh, z.abs() < tol, width=22.86e-3,
                                     transverse_axis=0, polarization_axis=1,
                                     name="in")
    """
    if transverse_axis == polarization_axis:
        raise ValueError(
            "transverse_axis and polarization_axis must differ: TE10 varies "
            "across the broad wall and points along the narrow one")
    pts = mesh.points if points is None else points
    a = torch.as_tensor(width, dtype=pts.dtype) if not torch.is_tensor(width) else width
    x0 = torch.as_tensor(origin, dtype=pts.dtype) if not torch.is_tensor(origin) else origin

    profile = torch.sin(torch.pi * (pts[:, transverse_axis] - x0) / a)
    # built functionally (not by in-place assignment into zeros) so autograd
    # through `width` and through `points` stays unambiguous
    mode = torch.stack([profile if i == polarization_axis
                        else torch.zeros_like(profile) for i in range(3)], dim=1)

    return TerminalPort(
        boundary_mask=boundary_mask,
        mode=mode,
        wave_impedance=lambda f: te10_wave_impedance(a, f, eps_r=eps_r, mu_r=mu_r),
        name=name,
    )


def rectangular_cutoff_frequency(width: Number, height: Number,
                                 m: int = 1, n: int = 0,
                                 *, eps_r: Number = 1.0,
                                 mu_r: Number = 1.0) -> torch.Tensor:
    r"""Cutoff frequency of the :math:`(m, n)` mode of a rectangular guide (Hz).

    .. math::

        f_{c,mn} = \frac{c_0}{2\sqrt{\varepsilon_r\mu_r}}
                   \sqrt{(m/a)^2 + (n/b)^2}

    Same for TE and TM. The **second** mode's cutoff is the practical band edge:
    above it a port carries more than one propagating mode, and a single
    :class:`~tensormesh.em.TerminalPort` no longer describes it.

    Parameters
    ----------
    width, height : float or torch.Tensor
        Guide cross-section :math:`a \times b` (m).
    m, n : int, optional
        Mode indices. Default ``(1, 0)``, the fundamental.
    eps_r, mu_r : float or torch.Tensor, optional
        Guide filling. Default vacuum.

    Returns
    -------
    torch.Tensor
        0-dim (or broadcast) cutoff frequency in Hz.
    """
    a = torch.as_tensor(width, dtype=torch.float64) if not torch.is_tensor(width) else width
    b = torch.as_tensor(height, dtype=a.dtype) if not torch.is_tensor(height) else height
    eps = torch.as_tensor(eps_r, dtype=a.dtype) if not torch.is_tensor(eps_r) else eps_r
    mu = torch.as_tensor(mu_r, dtype=a.dtype) if not torch.is_tensor(mu_r) else mu_r
    transverse = (m / a) ** 2 + (n / b) ** 2
    return 0.5 * c0 / torch.sqrt(eps * mu) * torch.sqrt(transverse)


def evanescent_decay_length(width: Number, height: Number, frequency: Number,
                            *, m: int = 2, n: int = 0,
                            eps_r: Number = 1.0,
                            mu_r: Number = 1.0) -> torch.Tensor:
    r"""How far a below-cutoff mode reaches, :math:`1/\alpha` (m).

    An evanescent mode decays as :math:`e^{-\alpha \ell}` with

    .. math::

        \alpha = \sqrt{k_c^2 - k^2},
        \qquad k_c = \pi\sqrt{(m/a)^2 + (n/b)^2},
        \qquad k = 2\pi f\sqrt{\varepsilon_r\mu_r}/c_0 .

    **Why this matters for a driven solve.** A discontinuity — a junction, a step,
    a bend — radiates higher-order modes as well as the fundamental. The
    first-order port condition of :func:`~tensormesh.em.port_operator` is matched to *one* mode,
    so any residual higher-order field arriving at a port is terminated wrongly,
    which shows up as a violation of power conservation. Placing each port about
    **five decay lengths** clear of the nearest discontinuity brings the residual
    down to :math:`e^{-5} \approx 0.7\,\%` in amplitude, and
    :meth:`~tensormesh.em.SParameters.unitarity_error` then reads ~1e-5 instead of
    ~5e-2. It is the single most common reason a driven model looks lossy when it
    should not be.

    Parameters
    ----------
    width, height : float or torch.Tensor
        Guide cross-section :math:`a \times b` (m).
    frequency : float or torch.Tensor
        Frequency in Hz. Use the **top** of the sweep: the decay length grows as
        the mode's cutoff is approached from below, so that is the worst case.
    m, n : int, optional
        Which evanescent mode to size against. Default ``(2, 0)``, the first
        higher mode of a guide with :math:`a > b`.
    eps_r, mu_r : float or torch.Tensor, optional
        Guide filling. Default vacuum.

    Returns
    -------
    torch.Tensor
        Decay length in metres, or ``inf`` where the mode actually propagates —
        in which case it is not evanescent at all and needs its own port.
    """
    f = torch.as_tensor(frequency, dtype=torch.float64) \
        if not torch.is_tensor(frequency) else frequency
    a = torch.as_tensor(width, dtype=f.dtype) if not torch.is_tensor(width) else width
    b = torch.as_tensor(height, dtype=f.dtype) if not torch.is_tensor(height) else height
    eps = torch.as_tensor(eps_r, dtype=f.dtype) if not torch.is_tensor(eps_r) else eps_r
    mu = torch.as_tensor(mu_r, dtype=f.dtype) if not torch.is_tensor(mu_r) else mu_r

    k_cutoff_sq = torch.pi ** 2 * ((m / a) ** 2 + (n / b) ** 2)
    k_sq = (2.0 * torch.pi * f / c0) ** 2 * eps * mu
    alpha_sq = k_cutoff_sq - k_sq
    return torch.where(alpha_sq > 0,
                       1.0 / torch.sqrt(alpha_sq.clamp_min(1e-300)),
                       torch.full_like(alpha_sq, float("inf")))
