r"""Electromagnetic materials and per-cell material fields.

The HFSS-style workflow assigns a **material to a body**, not to a node: a
dielectric substrate has a permittivity jump *across* its surface, and smearing
that jump over one layer of nodes is a first-order geometry error that no mesh
refinement in the tangential direction removes.  So every material coefficient
produced here is **element-wise** (one value per cell), which the assemblers
consume through ``element_data`` — see :mod:`tensormesh.em.curlcurl`.

A :class:`Material` carries the three quantities the frequency-domain solvers
need — relative permittivity, relative permeability, and loss — and knows how to
collapse them into the single complex permittivity

.. math::

    \varepsilon_r(\omega) = \varepsilon_r'\,(1 - i\tan\delta)
                            - i\,\frac{\sigma}{\omega\varepsilon_0}

that the time-harmonic problem actually sees (dielectric loss and ohmic loss are
indistinguishable once you are at a single frequency).

Every field may be a :class:`torch.Tensor`, in which case it flows through
:func:`~tensormesh.em.material_field` and on into assembly with its autograd history intact —
that is what makes ``d f_resonance / d eps_r`` a one-liner.

Examples
--------
.. code-block:: python

    from tensormesh.em import Material, SILICON, material_field

    # a differentiable permittivity
    eps_r = torch.tensor(11.45, requires_grad=True)
    substrate = Material(eps_r=eps_r, tan_delta=1e-5, name="Si")

    # cells with a centroid below y = 0 are substrate, the rest is vacuum
    centroids = cell_centroids(mesh)
    eps_cells = material_field(mesh, [(centroids[:, 1] < 0.0, substrate)])
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

import torch

from ..mesh import Mesh
from .constants import eps0

Number = Union[float, int, torch.Tensor]

__all__ = [
    "Material",
    "cell_centroids",
    "material_field",
    "VACUUM",
    "SILICON",
    "SAPPHIRE",
    "FUSED_SILICA",
    "ALUMINA",
    "FR4",
    "PTFE",
]


def _as_tensor(value: Number, *, dtype: torch.dtype, device) -> torch.Tensor:
    """Scalar -> 0-dim tensor, preserving autograd history if already a tensor."""
    if torch.is_tensor(value):
        return value.to(device=device) if value.device != device else value
    return torch.as_tensor(value, dtype=dtype, device=device)


@dataclass(frozen=True)
class Material:
    r"""An isotropic, linear electromagnetic material.

    Parameters
    ----------
    eps_r : float or torch.Tensor, optional
        Relative permittivity :math:`\varepsilon_r'` (real part). Default ``1.0``.
    mu_r : float or torch.Tensor, optional
        Relative permeability :math:`\mu_r`. Default ``1.0``.
    tan_delta : float or torch.Tensor, optional
        Dielectric loss tangent :math:`\tan\delta`, frequency-independent.
        Default ``0.0``.
    sigma : float or torch.Tensor, optional
        Bulk conductivity (S/m), which contributes a *frequency-dependent*
        loss tangent :math:`\sigma/(\omega\varepsilon_0\varepsilon_r')`.
        Default ``0.0``.
    name : str, optional
        Label, used only in ``repr`` and in solver printouts.

    Notes
    -----
    Any field may be a tensor; arithmetic on the material then participates in
    autograd. The dataclass is frozen, so a material is safe to share between
    regions — build a new one with :func:`dataclasses.replace` to vary a value.
    """

    eps_r: Number = 1.0
    mu_r: Number = 1.0
    tan_delta: Number = 0.0
    sigma: Number = 0.0
    name: str = ""

    # -- derived quantities ------------------------------------------------ #
    def loss_tangent(self, frequency: Optional[Number] = None) -> torch.Tensor:
        r"""Total loss tangent :math:`\tan\delta + \sigma/(\omega\varepsilon_0\varepsilon_r')`.

        Parameters
        ----------
        frequency : float or torch.Tensor, optional
            Frequency in Hz. Required only when ``sigma`` is nonzero —
            ohmic loss is frequency dependent, dielectric loss is not.

        Returns
        -------
        torch.Tensor
            0-dim tensor (or the broadcast shape of ``frequency``).
        """
        eps_r = _as_tensor(self.eps_r, dtype=torch.float64, device="cpu")
        total = _as_tensor(self.tan_delta, dtype=eps_r.dtype, device=eps_r.device)
        sigma = _as_tensor(self.sigma, dtype=eps_r.dtype, device=eps_r.device)
        if bool((sigma != 0).any()):
            if frequency is None:
                raise ValueError(
                    f"material {self.name or '<unnamed>'} has sigma != 0, so its loss "
                    "tangent is frequency dependent — pass frequency=..."
                )
            omega = 2.0 * torch.pi * _as_tensor(
                frequency, dtype=eps_r.dtype, device=eps_r.device)
            total = total + sigma / (omega * eps0 * eps_r)
        return total

    def complex_eps_r(self, frequency: Optional[Number] = None) -> torch.Tensor:
        r"""Complex relative permittivity :math:`\varepsilon_r'(1 - i\tan\delta_\text{tot})`.

        Uses the :math:`e^{+i\omega t}` convention (loss appears as a *negative*
        imaginary part), matching the Helmholtz / PML helpers in
        :mod:`tensormesh.functional.pml`.
        """
        eps_r = _as_tensor(self.eps_r, dtype=torch.float64, device="cpu")
        tand = self.loss_tangent(frequency)
        cdtype = torch.complex128 if eps_r.dtype == torch.float64 else torch.complex64
        return (eps_r * (1.0 - 1j * tand)).to(cdtype)

    def __repr__(self) -> str:                                  # pragma: no cover
        def fmt(v):
            return f"{float(v):g}" if not torch.is_tensor(v) or v.numel() == 1 else "tensor"
        tag = f"{self.name!r}, " if self.name else ""
        return (f"Material({tag}eps_r={fmt(self.eps_r)}, mu_r={fmt(self.mu_r)}, "
                f"tan_delta={fmt(self.tan_delta)}, sigma={fmt(self.sigma)})")


# --------------------------------------------------------------------------- #
# A small stock library — the handful that show up in RF / superconducting-
# circuit models. Values are room-temperature unless noted.
# --------------------------------------------------------------------------- #
#: Vacuum / air.
VACUUM = Material(name="vacuum")
#: High-resistivity silicon at millikelvin temperatures (eps_r = 11.45).
SILICON = Material(eps_r=11.45, tan_delta=1e-6, name="silicon")
#: Sapphire, isotropic average of the c-axis and a-axis permittivities.
SAPPHIRE = Material(eps_r=10.06, tan_delta=1e-6, name="sapphire")
#: Fused silica (SiO2).
FUSED_SILICA = Material(eps_r=3.78, tan_delta=1e-4, name="fused_silica")
#: 99.5 % alumina ceramic.
ALUMINA = Material(eps_r=9.8, tan_delta=1e-4, name="alumina")
#: FR-4 laminate at ~1 GHz (lossy, and quite variable batch to batch).
FR4 = Material(eps_r=4.4, tan_delta=0.02, name="FR4")
#: PTFE (Teflon).
PTFE = Material(eps_r=2.1, tan_delta=2e-4, name="PTFE")


# --------------------------------------------------------------------------- #
# Cell geometry + region assignment
# --------------------------------------------------------------------------- #
def cell_centroids(mesh: Mesh,
                   element_type: Optional[str] = None,
                   *,
                   points: Optional[torch.Tensor] = None) -> torch.Tensor:
    r"""Centroid of every cell, shape :math:`[|\mathcal C|, D]`.

    The centroid is the mean of the cell's *corner* nodes as stored in the
    connectivity — for a straight-sided Lagrange cell of any order that is the
    barycentre, which is all a region predicate needs.

    Parameters
    ----------
    mesh : Mesh
    element_type : str, optional
        Which element block to use; defaults to ``mesh.default_element_type``.
    points : torch.Tensor, optional
        Node coordinates (defaults to ``mesh.points``). Pass a differentiable
        warp here and the centroids inherit its autograd history.
    """
    element_type = element_type or mesh.default_element_type
    pts = mesh.points if points is None else points
    cells = mesh.elements(element_type)
    return pts[cells].mean(dim=1)


def material_field(mesh: Mesh,
                   regions: Sequence[Tuple[torch.Tensor, Material]] = (),
                   default: Material = VACUUM,
                   *,
                   quantity: str = "eps_r",
                   element_type: Optional[str] = None,
                   frequency: Optional[Number] = None,
                   dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    r"""Build a per-cell material coefficient from region masks.

    Regions are applied **in order**, each overwriting the cells it selects, so
    a later entry wins where masks overlap (the usual "background first, details
    later" modelling order).

    Parameters
    ----------
    mesh : Mesh
    regions : sequence of tuple
        Each entry is a ``(mask, material)`` pair, where ``mask`` is a boolean
        tensor of shape :math:`[|\mathcal C|]` — typically a predicate on
        :func:`~tensormesh.em.cell_centroids` — and ``material`` is a :class:`Material`.
    default : Material, optional
        Material for cells no region claims. Default :data:`~tensormesh.em.materials.VACUUM`.
    quantity : {'eps_r', 'inv_mu_r', 'mu_r', 'complex_eps_r', 'tan_delta'}, optional
        Which coefficient to emit. ``'inv_mu_r'`` is the reluctivity
        :math:`1/\mu_r` that the curl-curl form wants directly. Default
        ``'eps_r'``.
    element_type : str, optional
        Element block; defaults to ``mesh.default_element_type``.
    frequency : float or torch.Tensor, optional
        Needed for ``'complex_eps_r'`` / ``'tan_delta'`` when any material has a
        nonzero conductivity.
    dtype : torch.dtype, optional
        Output dtype; defaults to the mesh dtype (or its complex counterpart for
        ``'complex_eps_r'``).

    Returns
    -------
    torch.Tensor
        Shape :math:`[|\mathcal C|]`, differentiable in whichever material
        values were passed as tensors.

    Examples
    --------
    .. code-block:: python

        centroids = cell_centroids(mesh)
        eps_cells = material_field(mesh, [(centroids[:, 1] < 0, SILICON)])
        nu_cells  = material_field(mesh, quantity="inv_mu_r")   # all ones
    """
    element_type = element_type or mesh.default_element_type
    n_cells = mesh.elements(element_type).shape[0]
    device = mesh.points.device

    def value_of(material: Material) -> torch.Tensor:
        if quantity == "eps_r":
            return _as_tensor(material.eps_r, dtype=mesh.dtype, device=device)
        if quantity == "mu_r":
            return _as_tensor(material.mu_r, dtype=mesh.dtype, device=device)
        if quantity == "inv_mu_r":
            return 1.0 / _as_tensor(material.mu_r, dtype=mesh.dtype, device=device)
        if quantity == "tan_delta":
            return material.loss_tangent(frequency).to(dtype=mesh.dtype, device=device)
        if quantity == "complex_eps_r":
            return material.complex_eps_r(frequency).to(device=device)
        raise ValueError(
            f"unknown quantity {quantity!r}; expected one of 'eps_r', 'mu_r', "
            "'inv_mu_r', 'tan_delta', 'complex_eps_r'"
        )

    out = value_of(default).expand(n_cells).clone()
    if dtype is not None:
        out = out.to(dtype)

    for mask, material in regions:
        mask = torch.as_tensor(mask, device=device)
        if mask.shape != (n_cells,):
            raise ValueError(
                f"region mask has shape {tuple(mask.shape)}, expected "
                f"({n_cells},) — one entry per cell of element block "
                f"{element_type!r}. Did you build it from node coordinates "
                "instead of cell_centroids(mesh)?"
            )
        value = value_of(material).to(out.dtype)
        out = torch.where(mask, value.expand(n_cells), out)

    return out
