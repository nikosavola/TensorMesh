r"""Vector curl-curl operators on nodal Lagrange elements.

The time-harmonic electric-field wave equation

.. math::

    \nabla\times\!\left(\frac{1}{\mu_r}\nabla\times\mathbf E\right)
    - k_0^2\,\varepsilon_r\,\mathbf E = 0 ,
    \qquad k_0 = \omega/c_0 ,

is what an HFSS-style full-wave solver discretises.  TensorMesh ships continuous
**nodal Lagrange** elements (H(curl)-conforming Nédélec elements are roadmap item
5), and a naive nodal discretisation of :math:`(\nabla\times\cdot,\nabla\times\cdot)`
has a huge null space: every gradient field :math:`\nabla\phi` is curl-free, so
the discrete operator is singular and its spurious ("vector-parasite") modes sit
right on top of the physical spectrum.

The classical fix, used here, is the **penalised / regularised** formulation:
add a divergence term back in,

.. math::

    a(\mathbf E, \mathbf v) =
      \int_\Omega \frac{1}{\mu_r}(\nabla\times\mathbf E)\cdot(\nabla\times\mathbf v)
      \;+\; s \int_\Omega (\nabla\cdot\mathbf E)(\nabla\cdot\mathbf v)\,\mathrm d\Omega .

Physical fields are divergence-free, so they are untouched by the penalty; the
gradient fields are not, and get pushed to :math:`s\lambda_\Delta` — away from
the physical eigenvalues whenever :math:`s \neq 1`.  What survives can then be
told apart by its divergence content, which is what
:func:`~tensormesh.em.cavity_eigenmodes` uses as a spurious-mode
filter.

**Element order matters here.** With ``order=1`` tetrahedra the penalised nodal
form converges slowly enough (10–20 % eigenvalue error on a coarse cavity) to be
useless; with ``order=2`` it reproduces a rectangular cavity's analytic spectrum,
degeneracies included, to well under 1 %. Use order-2 meshes.

DOF layout
----------
A 3-component nodal field is stored **interleaved**, ``dof = 3*node + component``
— the block layout :class:`~tensormesh.ElementAssembler` produces when
``forward`` returns a :math:`[3, 3]` block, and the layout
:func:`~tensormesh.em.pec_mask` emits its mask in.
"""
from __future__ import annotations

from typing import Optional, Union

import torch

from ..assemble import ElementAssembler
from ..element import Transformation, element_type2element
from ..mesh import Mesh
from ..sparse import SparseMatrix

__all__ = [
    "curl_operator",
    "CurlCurlElementAssembler",
    "VectorMassElementAssembler",
    "DivergenceElementAssembler",
    "curl_curl_matrix",
    "vector_mass_matrix",
    "divergence_matrix",
    "boundary_facet_normals",
    "pec_mask",
    "single_element_type",
]

Coefficient = Union[float, torch.Tensor]


# --------------------------------------------------------------------------- #
# The curl of a nodal vector basis function
# --------------------------------------------------------------------------- #
def curl_operator(grad: torch.Tensor) -> torch.Tensor:
    r"""Matrix :math:`C(\nabla N)` whose columns are :math:`\nabla N \times \mathbf e_c`.

    For a nodal vector basis function :math:`N\,\mathbf e_c` the curl is
    :math:`\nabla\times(N\mathbf e_c) = \nabla N \times \mathbf e_c`, so

    .. math::

        C(\mathbf g) = \begin{pmatrix}
            0 & -g_z & g_y \\ g_z & 0 & -g_x \\ -g_y & g_x & 0
        \end{pmatrix},
        \qquad C(\mathbf g)\,\mathbf u = \mathbf g \times \mathbf u ,

    and the element block of :math:`\int(\nabla\times u)\cdot(\nabla\times v)`
    is simply :math:`C(\nabla N_u)^\top C(\nabla N_v)`.

    Parameters
    ----------
    grad : torch.Tensor
        Shape ``[3]`` shape-function gradient at one quadrature point.

    Returns
    -------
    torch.Tensor
        Shape ``[3, 3]``.
    """
    zero = torch.zeros_like(grad[0])
    return torch.stack((
        torch.stack((zero, -grad[2], grad[1])),
        torch.stack((grad[2], zero, -grad[0])),
        torch.stack((-grad[1], grad[0], zero)),
    ))


# --------------------------------------------------------------------------- #
# Assemblers
# --------------------------------------------------------------------------- #
class CurlCurlElementAssembler(ElementAssembler):
    r"""Reluctivity-weighted curl-curl form :math:`\int \nu\, (\nabla\times u)\cdot(\nabla\times v)`.

    The coefficient ``nu`` is the reluctivity :math:`1/\mu_r`, supplied per cell
    through ``element_data`` (or per node through ``point_data``). 3D only.

    Examples
    --------
    .. code-block:: python

        nu = material_field(mesh, quantity="inv_mu_r")           # [n_cells]
        K = CurlCurlElementAssembler.from_mesh(mesh)(element_data={"nu": nu})
    """

    def forward(self, gradu, gradv, nu):
        return nu * (curl_operator(gradu).T @ curl_operator(gradv))


class VectorMassElementAssembler(ElementAssembler):
    r"""Permittivity-weighted vector mass :math:`\int \varepsilon_r\, u \cdot v`.

    The block is diagonal, :math:`\varepsilon_r N_u N_v\,\mathbf I_3`, because a
    nodal vector basis has no component coupling in the mass term.
    """

    def forward(self, u, v, eps):
        eye = torch.eye(3, dtype=(eps * u * v).dtype, device=u.device)
        return (eps * u * v) * eye


class DivergenceElementAssembler(ElementAssembler):
    r"""Divergence-divergence form :math:`\int c\, (\nabla\cdot u)(\nabla\cdot v)`.

    Since :math:`\nabla\cdot(N\mathbf e_a) = \partial_a N`, the element block is
    the outer product :math:`c\,\nabla N_u \otimes \nabla N_v`. Used both as the
    spurious-mode penalty of the regularised curl-curl form and, on its own, as
    the divergence-content measure that identifies the parasites.
    """

    def forward(self, gradu, gradv, c):
        return c * torch.outer(gradu, gradv)


# --------------------------------------------------------------------------- #
# Functional wrappers
# --------------------------------------------------------------------------- #
def single_element_type(mesh: Mesh, element_type: Optional[str] = None) -> str:
    """The one volume element type of ``mesh``, or a clear error if there are several.

    Element-wise material coefficients are sized per cell, so a mixed-element
    mesh needs the block spelled out explicitly.
    """
    if element_type is not None:
        return element_type
    default = mesh.default_element_type
    if isinstance(default, str):
        return default
    raise ValueError(
        f"mesh has several element types ({list(default)}); pass "
        "element_type=... to say which block the coefficient is sized against"
    )


def _coefficient_data(mesh: Mesh,
                      coeff: Coefficient,
                      name: str,
                      element_type: Optional[str]):
    """Normalise a scalar-or-per-cell coefficient into an ``element_data`` dict."""
    element_type = single_element_type(mesh, element_type)
    n_cells = mesh.elements(element_type).shape[0]
    if torch.is_tensor(coeff):
        if coeff.shape == ():
            values = coeff.expand(n_cells)
        elif coeff.shape == (n_cells,):
            values = coeff
        else:
            raise ValueError(
                f"coefficient {name!r} has shape {tuple(coeff.shape)}; expected a "
                f"scalar or one value per cell ({n_cells},). Material coefficients "
                "are element-wise — see tensormesh.em.material_field."
            )
    else:
        values = torch.full((n_cells,), float(coeff),
                            dtype=mesh.dtype, device=mesh.points.device)
    return {name: values}


def _assemble(assembler_cls, mesh, coeff, name, *,
              points, quadrature_order, element_type) -> SparseMatrix:
    if mesh.dim != 3:
        raise ValueError(
            f"the curl-curl operators are 3D (got a {mesh.dim}D mesh). For a 2D "
            "cross-section use the scalar Helmholtz path (tensormesh.operator) or "
            "the quasi-TEM solver in tensormesh.em.transmission_line."
        )
    kwargs = {} if quadrature_order is None else {"quadrature_order": quadrature_order}
    asm = assembler_cls.from_mesh(mesh, **kwargs)
    data = _coefficient_data(mesh, coeff, name, element_type)
    return asm(mesh.points if points is None else points, element_data=data)


def curl_curl_matrix(mesh: Mesh,
                     inv_mu: Coefficient = 1.0,
                     *,
                     points: Optional[torch.Tensor] = None,
                     quadrature_order: Optional[int] = None,
                     element_type: Optional[str] = None) -> SparseMatrix:
    r"""Assemble :math:`\int (1/\mu_r)(\nabla\times u)\cdot(\nabla\times v)\,\mathrm d\Omega`.

    Parameters
    ----------
    mesh : Mesh
        A 3D mesh; use ``order=2`` for eigenmode work (see the module docstring).
    inv_mu : float or torch.Tensor, optional
        Reluctivity :math:`1/\mu_r`: a scalar, or one value per cell (from
        :func:`~tensormesh.em.material_field`). Default ``1.0``.
    points : torch.Tensor, optional
        Node coordinates; defaults to ``mesh.points``. Pass a differentiable
        warp to get shape derivatives.
    quadrature_order : int, optional
        Overrides the assembler default.
    element_type : str, optional
        Element block whose cell count ``inv_mu`` is sized against.

    Returns
    -------
    SparseMatrix
        Shape :math:`[3|\mathcal V|, 3|\mathcal V|]`, interleaved layout.
    """
    return _assemble(CurlCurlElementAssembler, mesh, inv_mu, "nu",
                     points=points, quadrature_order=quadrature_order,
                     element_type=element_type)


def vector_mass_matrix(mesh: Mesh,
                       eps_r: Coefficient = 1.0,
                       *,
                       points: Optional[torch.Tensor] = None,
                       quadrature_order: Optional[int] = None,
                       element_type: Optional[str] = None) -> SparseMatrix:
    r"""Assemble :math:`\int \varepsilon_r\, u\cdot v\,\mathrm d\Omega` (see :func:`~tensormesh.em.curl_curl_matrix`)."""
    return _assemble(VectorMassElementAssembler, mesh, eps_r, "eps",
                     points=points, quadrature_order=quadrature_order,
                     element_type=element_type)


def divergence_matrix(mesh: Mesh,
                      coeff: Coefficient = 1.0,
                      *,
                      points: Optional[torch.Tensor] = None,
                      quadrature_order: Optional[int] = None,
                      element_type: Optional[str] = None) -> SparseMatrix:
    r"""Assemble :math:`\int c\,(\nabla\cdot u)(\nabla\cdot v)\,\mathrm d\Omega` (see :func:`~tensormesh.em.curl_curl_matrix`)."""
    return _assemble(DivergenceElementAssembler, mesh, coeff, "c",
                     points=points, quadrature_order=quadrature_order,
                     element_type=element_type)


# --------------------------------------------------------------------------- #
# PEC (perfect electric conductor) boundaries
# --------------------------------------------------------------------------- #
def boundary_facet_normals(mesh: Mesh,
                           boundary_mask: Optional[torch.Tensor] = None,
                           *,
                           exclude: Optional[torch.Tensor] = None,
                           points: Optional[torch.Tensor] = None):
    r"""Unit normals of the mesh's boundary facets, and the nodes on each.

    Boundary facets are found **topologically** — a facet lies on the boundary iff
    it belongs to exactly one cell. That matters: the "all of my nodes are flagged
    as boundary nodes" rule that :class:`~tensormesh.FacetAssembler` uses also
    catches *interior* facets on a coarse mesh, where every node happens to sit on
    the boundary, and such a facet has no meaningful outward normal.

    ``boundary_mask``, when given, narrows the result to facets all of whose nodes
    are flagged — i.e. it selects part of the boundary, it does not define it.

    Parameters
    ----------
    mesh : Mesh
    boundary_mask : torch.Tensor, optional
        Per-node boolean of shape :math:`[|\mathcal V|]` selecting a portion of the
        boundary; ``None`` (default) keeps the whole boundary.
    exclude : torch.Tensor, optional
        Per-node boolean; a facet **all** of whose nodes are flagged here is
        dropped. This is the right way to carve ports out of a PEC wall: a wall
        facet that merely *touches* the port rim is not entirely inside the port,
        so it stays — whereas narrowing ``boundary_mask`` with ``~port`` would
        wrongly drop it and leave the wall unconstrained near the rim.
    points : torch.Tensor, optional
        Node coordinates; defaults to ``mesh.points``.

    Returns
    -------
    normals : torch.Tensor
        Shape :math:`[N_f, D]`, unit length, from a cross product of two facet
        edges — exact to round-off for a planar facet. The **sign** (inward vs
        outward) is arbitrary: every consumer here (the PEC component mask, the
        tangential projector) depends only on the direction.
    facet_nodes : torch.Tensor
        Shape :math:`[N_f, B_f]`, the node indices of each facet.
    """
    pts = mesh.points if points is None else points
    dim = pts.shape[1]

    all_normals, all_nodes = [], []
    for element_type, cells in mesh.elements(-1).items():
        element = element_type2element(element_type)
        if element.is_mix_facet:
            raise NotImplementedError(
                f"element type {element_type!r} has mixed facet types; pass an "
                "explicit PEC mask instead"
            )
        trans = Transformation(pts, cells, element_type, 1)
        facets = trans.facets                       # [n_cells, n_facet, n_facet_basis]
        flat = facets.reshape(-1, facets.shape[-1])

        # two cells sharing a facet list exactly the same node set, so a sorted
        # node tuple is a permutation-proof facet key
        key = flat.sort(dim=1).values
        _, inverse, counts = torch.unique(
            key, dim=0, return_inverse=True, return_counts=True)
        on_boundary = counts[inverse] == 1
        if boundary_mask is not None:
            on_boundary = on_boundary & boundary_mask[flat].all(-1)
        if exclude is not None:
            on_boundary = on_boundary & ~exclude[flat].all(-1)

        facet_nodes = flat[on_boundary]
        if facet_nodes.numel() == 0:
            continue

        coords = pts[facet_nodes]                        # [N_f, B_f, D]
        edges = coords[:, 1:] - coords[:, :1]            # [N_f, B_f-1, D]
        if dim == 3:
            # A planar facet's normal is a cross product of two of its edges,
            # exact to round-off — much better than the least-variance direction
            # of the node cloud, whose accuracy in the *null* direction is only
            # ~1e-9 and which then leaks into the tangential projector.
            # Several edge pairs are tried and the best-conditioned one wins, so
            # a degenerate choice of nodes cannot produce a garbage normal.
            pairs = [(i, j) for i in range(edges.shape[1])
                     for j in range(i + 1, edges.shape[1])]
            candidates = torch.stack(
                [torch.cross(edges[:, i], edges[:, j], dim=1) for i, j in pairs],
                dim=1)                                   # [N_f, n_pairs, 3]
            best = candidates.norm(dim=2).argmax(dim=1)  # [N_f]
            normals = candidates.gather(
                1, best[:, None, None].expand(-1, 1, 3)).squeeze(1)
        else:
            normals = torch.stack((-edges[:, 0, 1], edges[:, 0, 0]), dim=1)
        normals = normals / normals.norm(dim=1, keepdim=True).clamp_min(1e-300)
        all_normals.append(normals)
        all_nodes.append(facet_nodes)

    if not all_normals:
        return (pts.new_zeros((0, dim)),
                torch.zeros((0, 0), dtype=torch.long, device=pts.device))
    return torch.cat(all_normals), torch.cat(all_nodes)


def pec_mask(mesh: Mesh,
             boundary_mask: Optional[torch.Tensor] = None,
             *,
             exclude: Optional[torch.Tensor] = None,
             points: Optional[torch.Tensor] = None,
             atol: float = 1e-6) -> torch.Tensor:
    r"""Dirichlet mask for a perfect electric conductor, :math:`\mathbf n\times\mathbf E = 0`.

    On a PEC wall the electric field must be normal to the surface, so the two
    components *tangential* to the wall are constrained to zero. For an
    **axis-aligned** wall those are exactly the two Cartesian components other
    than the wall normal, which makes the condition expressible as a plain
    per-DOF Dirichlet mask that :class:`~tensormesh.Condenser` can consume. At an
    edge or corner the constraints from each incident wall accumulate, correctly
    pinning all three components.

    Parameters
    ----------
    mesh : Mesh
        3D mesh.
    boundary_mask : torch.Tensor, optional
        Which nodes are PEC, shape :math:`[|\mathcal V|]`; defaults to the whole
        boundary (``mesh.boundary_mask``) — the closed metal box of a cavity.
    exclude : torch.Tensor, optional
        Per-node boolean carving faces *out* of the PEC wall — pass the union of
        the port masks to get "everything that is not a port is a conductor".
        Facet-level, so the port rim stays correctly constrained; see
        :func:`~tensormesh.em.boundary_facet_normals`.
    points : torch.Tensor, optional
        Node coordinates; defaults to ``mesh.points``.
    atol : float, optional
        A facet normal counts as axis-aligned when one of its components has
        magnitude ``> 1 - atol``. Default ``1e-6``.

    Returns
    -------
    torch.Tensor
        Boolean mask of shape :math:`[3|\mathcal V|]` in the interleaved layout
        ``dof = 3*node + component``, ready for
        ``Condenser(pec_mask(mesh))``.

    Raises
    ------
    NotImplementedError
        If any selected facet normal is not axis-aligned. A general PEC surface
        needs a rotated (constraint-operator) condensation, which TensorMesh does
        not have yet; for such geometries build the mask yourself, or align the
        conducting walls with the axes.

    Examples
    --------
    .. code-block:: python

        condenser = Condenser(pec_mask(mesh))     # closed metal cavity
    """
    if mesh.dim != 3:
        raise ValueError(f"pec_mask is 3D (got a {mesh.dim}D mesh)")
    pts = mesh.points if points is None else points
    normals, facet_nodes = boundary_facet_normals(
        mesh, boundary_mask, exclude=exclude, points=pts)

    mask = torch.zeros((pts.shape[0], 3), dtype=torch.bool, device=pts.device)
    if facet_nodes.numel() == 0:
        return mask.flatten()

    absn = normals.abs()
    axis = absn.argmax(dim=1)                                   # [N_f]
    aligned = absn.gather(1, axis[:, None]).squeeze(1) > 1.0 - atol
    if not bool(aligned.all()):
        bad = int((~aligned).sum())
        worst = normals[~aligned][0].tolist()
        raise NotImplementedError(
            f"{bad} of {len(normals)} PEC facets have a non-axis-aligned normal "
            f"(e.g. {[round(v, 4) for v in worst]}). The tangential condition "
            "n x E = 0 is only a per-component Dirichlet constraint on "
            "axis-aligned walls — pass an explicit `boundary_mask` selecting only "
            "the axis-aligned walls, or supply your own [3*n_points] mask."
        )

    # each facet clamps the two components orthogonal to its normal, at every
    # node of the facet; accumulate with a scatter-or over facets.
    for component in range(3):
        tangential = axis != component                          # [N_f]
        nodes = facet_nodes[tangential].reshape(-1)
        mask[:, component].index_fill_(0, nodes, True)

    return mask.flatten()
