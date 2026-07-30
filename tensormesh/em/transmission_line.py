r"""Quasi-TEM transmission-line extraction from a 2D cross-section.

A planar transmission line — microstrip, stripline, coplanar waveguide — carries
a fundamental mode whose fields are, to excellent accuracy below the onset of
higher-order modes, those of a **static** 2D problem in the cross-section. That
is what a 2D field extractor (Ansys Q2D/Q3D, the cross-section step of an HFSS
driven-modal port solve) computes, and it is far cheaper than meshing the whole
three-dimensional structure: an 8 mm resonator with 5 µm gaps is a 1600:1 aspect
ratio in 3D, and a 2D cross-section in the plane it varies in.

The recipe
----------
Solve the electrostatic problem twice on the same mesh, once with the real
dielectric and once with everything replaced by vacuum:

.. math::

    \nabla\cdot(\varepsilon_r \nabla \varphi) = 0, \qquad
    \varphi = 1 \text{ on the signal conductor}, \quad
    \varphi = 0 \text{ on the ground conductors},

and read the capacitance per unit length off the stored energy,
:math:`C = 2W/V^2 = \boldsymbol\varphi^\top \mathbf K_\varepsilon \boldsymbol\varphi`.
Because the magnetic problem of a quasi-TEM line has the *same* field pattern as
the vacuum electric problem, the inductance follows from the vacuum capacitance
without a second kind of solve:

.. math::

    L = \frac{\mu_0\varepsilon_0}{C_\text{vac}} = \frac{1}{c_0^2\,C_\text{vac}},
    \qquad
    \varepsilon_\text{eff} = \frac{C}{C_\text{vac}},
    \qquad
    Z_0 = \sqrt{L/C},
    \qquad
    v_p = \frac{1}{\sqrt{LC}} = \frac{c_0}{\sqrt{\varepsilon_\text{eff}}} .

Everything here is a differentiable torch expression built on
:class:`~tensormesh.ElementAssembler` and :class:`~tensormesh.Condenser`, so
``Z0.backward()`` or ``f_resonance.backward()`` gives sensitivities with respect
to the permittivity, the node coordinates, or anything upstream of them.

Examples
--------
.. code-block:: python

    line = line_parameters(mesh, signal_mask=trace, ground_mask=gnd, eps_r=eps_cells)
    print(f"Z0 = {line.Z0:.2f} ohm, eps_eff = {line.eps_eff:.3f}")
    f0 = line.resonance_frequency(length=8e-3, mode="half")
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch

from ..assemble import ElementAssembler
from ..mesh import Mesh
from ..operator import Condenser
from ..sparse import SparseMatrix
from .constants import c0, eps0
from .curlcurl import Coefficient, single_element_type

__all__ = [
    "DielectricLaplaceElementAssembler",
    "LineParameters",
    "electrostatic_potential",
    "capacitance_per_length",
    "energy_participation",
    "line_parameters",
    "cpw_analytic",
]


class DielectricLaplaceElementAssembler(ElementAssembler):
    r"""Permittivity-weighted stiffness :math:`\int \varepsilon_0\varepsilon_r \nabla u\cdot\nabla v`.

    The absolute :math:`\varepsilon_0` is folded in so the quadratic form
    :math:`\varphi^\top K \varphi` is an energy per unit length in J/m and the
    capacitance comes out in F/m without a stray unit factor.

    The coefficient ``eps`` is per-cell (``element_data``), which is what a
    dielectric interface needs: a nodal permittivity would smear the jump across
    one layer of elements.
    """

    def forward(self, gradu, gradv, eps):
        return (eps0 * eps) * (gradu @ gradv)


def _eps_element_data(mesh: Mesh, eps_r: Coefficient,
                      element_type: Optional[str]) -> dict:
    element_type = single_element_type(mesh, element_type)
    n_cells = mesh.elements(element_type).shape[0]
    if torch.is_tensor(eps_r):
        if eps_r.shape == ():
            values = eps_r.expand(n_cells)
        elif eps_r.shape == (n_cells,):
            values = eps_r
        else:
            raise ValueError(
                f"eps_r has shape {tuple(eps_r.shape)}; expected a scalar or one "
                f"value per cell ({n_cells},) — see tensormesh.em.material_field"
            )
    else:
        values = torch.full((n_cells,), float(eps_r),
                            dtype=mesh.dtype, device=mesh.points.device)
    return {"eps": values}


def _stiffness(mesh: Mesh, eps_r: Coefficient, *, points, quadrature_order,
               element_type) -> SparseMatrix:
    kwargs = {} if quadrature_order is None else {"quadrature_order": quadrature_order}
    asm = DielectricLaplaceElementAssembler.from_mesh(mesh, **kwargs)
    return asm(mesh.points if points is None else points,
               element_data=_eps_element_data(mesh, eps_r, element_type))


def electrostatic_potential(mesh: Mesh,
                            *,
                            signal_mask: torch.Tensor,
                            ground_mask: torch.Tensor,
                            eps_r: Coefficient = 1.0,
                            voltage: float = 1.0,
                            points: Optional[torch.Tensor] = None,
                            quadrature_order: Optional[int] = None,
                            element_type: Optional[str] = None
                            ) -> Tuple[torch.Tensor, SparseMatrix]:
    r"""Solve :math:`\nabla\cdot(\varepsilon_r\nabla\varphi)=0` between two conductor sets.

    Parameters
    ----------
    mesh : Mesh
        2D cross-section mesh.
    signal_mask : torch.Tensor
        Per-node boolean :math:`[|\mathcal V|]` marking the driven conductor
        (held at ``voltage``).
    ground_mask : torch.Tensor
        Per-node boolean marking the grounded conductors *and* the enclosing
        shield, held at 0. Must not overlap ``signal_mask``.
    eps_r : float or torch.Tensor, optional
        Relative permittivity per cell (or scalar). Default ``1.0``.
    voltage : float, optional
        Signal-conductor potential in volts. Default ``1.0``.
    points : torch.Tensor, optional
        Node coordinates; defaults to ``mesh.points``.
    quadrature_order : int, optional
        Overrides the assembler default.
    element_type : str, optional
        Element block ``eps_r`` is sized against.

    Returns
    -------
    potential : torch.Tensor
        Nodal potential :math:`[|\mathcal V|]`, differentiable.
    stiffness : SparseMatrix
        The assembled :math:`\mathbf K_\varepsilon`, returned so callers can reuse
        it for energy integrals without reassembling.
    """
    pts = mesh.points if points is None else points
    if bool((signal_mask & ground_mask).any()):
        raise ValueError(
            "signal_mask and ground_mask overlap — a node cannot be held at two "
            "potentials at once"
        )
    if not bool(signal_mask.any()):
        raise ValueError("signal_mask selects no nodes")
    if not bool(ground_mask.any()):
        raise ValueError(
            "ground_mask selects no nodes — the potential would be defined only "
            "up to a constant and the capacitance would be meaningless"
        )

    K = _stiffness(mesh, eps_r, points=pts, quadrature_order=quadrature_order,
                   element_type=element_type)

    dirichlet_mask = signal_mask | ground_mask
    dirichlet_value = torch.where(
        signal_mask,
        torch.as_tensor(voltage, dtype=pts.dtype, device=pts.device),
        torch.zeros((), dtype=pts.dtype, device=pts.device))

    condenser = Condenser(dirichlet_mask, dirichlet_value)
    K_inner, rhs_inner = condenser(K, torch.zeros_like(dirichlet_value))
    potential = condenser.recover(K_inner.solve(rhs_inner))
    return potential, K


def capacitance_per_length(mesh: Mesh,
                           *,
                           signal_mask: torch.Tensor,
                           ground_mask: torch.Tensor,
                           eps_r: Coefficient = 1.0,
                           points: Optional[torch.Tensor] = None,
                           quadrature_order: Optional[int] = None,
                           element_type: Optional[str] = None) -> torch.Tensor:
    r"""Capacitance per unit length (F/m) from the electrostatic energy.

    :math:`C = 2W/V^2` with :math:`W = \tfrac12\varphi^\top K_\varepsilon\varphi`
    and :math:`V = 1`. Arguments are those of :func:`~tensormesh.em.electrostatic_potential`.

    Returns
    -------
    torch.Tensor
        0-dim, differentiable.
    """
    potential, K = electrostatic_potential(
        mesh, signal_mask=signal_mask, ground_mask=ground_mask, eps_r=eps_r,
        voltage=1.0, points=points, quadrature_order=quadrature_order,
        element_type=element_type)
    return potential @ (K @ potential)


def energy_participation(mesh: Mesh,
                         potential: torch.Tensor,
                         *,
                         eps_r: Coefficient,
                         region: torch.Tensor,
                         points: Optional[torch.Tensor] = None,
                         quadrature_order: Optional[int] = None,
                         element_type: Optional[str] = None) -> torch.Tensor:
    r"""Fraction of the electric energy stored in a set of cells.

    .. math::

        p = \frac{\int_{\Omega_\text{region}} \varepsilon_r |\nabla\varphi|^2}
                 {\int_\Omega \varepsilon_r |\nabla\varphi|^2}

    The energy-participation ratio is what turns a material loss tangent into a
    line (or resonator) loss: :math:`1/Q = \sum_i p_i \tan\delta_i`. It is the
    quantity superconducting-circuit designers run HFSS for.

    Parameters
    ----------
    mesh : Mesh
    potential : torch.Tensor
        Nodal potential from :func:`~tensormesh.em.electrostatic_potential`.
    eps_r : float or torch.Tensor
        Per-cell permittivity used for the solve.
    region : torch.Tensor
        Per-cell boolean selecting the region of interest.
    points, quadrature_order, element_type
        As in :func:`~tensormesh.em.electrostatic_potential`.

    Returns
    -------
    torch.Tensor
        0-dim participation ratio in :math:`[0, 1]`, differentiable.
    """
    element_type = single_element_type(mesh, element_type)
    n_cells = mesh.elements(element_type).shape[0]
    region = torch.as_tensor(region, device=mesh.points.device)
    if region.shape != (n_cells,):
        raise ValueError(
            f"region has shape {tuple(region.shape)}, expected ({n_cells},) — "
            "one entry per cell (build it from cell_centroids(mesh))"
        )
    eps = _eps_element_data(mesh, eps_r, element_type)["eps"]
    common = dict(points=points, quadrature_order=quadrature_order,
                  element_type=element_type)
    K_all = _stiffness(mesh, eps, **common)
    K_region = _stiffness(mesh, eps * region.to(eps.dtype), **common)
    return (potential @ (K_region @ potential)) / (potential @ (K_all @ potential))


@dataclass
class LineParameters:
    r"""Per-unit-length parameters of a quasi-TEM transmission line.

    All fields are 0-dim tensors carrying autograd history.

    Attributes
    ----------
    C : torch.Tensor
        Capacitance per unit length (F/m), with the dielectric present.
    L : torch.Tensor
        Inductance per unit length (H/m), including any kinetic contribution.
    C_vacuum : torch.Tensor
        Capacitance per unit length of the same geometry in vacuum (F/m).

    The derived quantities :attr:`eps_eff`, :attr:`Z0` and :attr:`v_phase` are
    properties, documented below.
    """

    C: torch.Tensor
    L: torch.Tensor
    C_vacuum: torch.Tensor

    @property
    def eps_eff(self) -> torch.Tensor:
        """Effective permittivity — but note that kinetic inductance also slows the
        wave down, so with ``kinetic_inductance != 0`` use :attr:`~tensormesh.em.LineParameters.v_phase`, not
        :math:`c_0/\\sqrt{\\varepsilon_\\text{eff}}`."""
        return self.C / self.C_vacuum

    @property
    def Z0(self) -> torch.Tensor:
        r"""Characteristic impedance :math:`\sqrt{L/C}` (Ω)."""
        return torch.sqrt(self.L / self.C)

    @property
    def v_phase(self) -> torch.Tensor:
        r"""Phase velocity :math:`1/\sqrt{LC}` (m/s)."""
        return 1.0 / torch.sqrt(self.L * self.C)

    def propagation_constant(self, frequency) -> torch.Tensor:
        r"""Phase constant :math:`\beta = \omega\sqrt{LC}` (rad/m), lossless."""
        omega = 2.0 * np.pi * torch.as_tensor(
            frequency, dtype=self.C.dtype, device=self.C.device)
        return omega * torch.sqrt(self.L * self.C)

    def resonance_frequency(self, length, *, harmonic: int = 1,
                            mode: str = "half") -> torch.Tensor:
        r"""Resonance of a length of this line (Hz).

        A resonator is a length of line whose two ends impose the same or opposite
        boundary conditions on the current:

        * ``mode="half"`` — both ends alike (open/open or short/short). The line is
          a multiple of half a wavelength:
          :math:`f_n = n\,v_p/(2\ell)`.
        * ``mode="quarter"`` — ends unlike (one open, one shorted). The line is an
          odd multiple of a quarter wavelength:
          :math:`f_n = (2n-1)\,v_p/(4\ell)`.

        Parameters
        ----------
        length : float or torch.Tensor
            Physical length :math:`\ell` of the resonator (m). Pass a tensor to
            differentiate with respect to it.
        harmonic : int, optional
            Harmonic index :math:`n \geq 1`; ``1`` is the fundamental. Default ``1``.
        mode : {'half', 'quarter'}, optional
            Boundary-condition pairing, as above. Default ``'half'``.

        Returns
        -------
        torch.Tensor
            0-dim resonance frequency in Hz, differentiable.
        """
        if harmonic < 1:
            raise ValueError(f"harmonic must be >= 1, got {harmonic}")
        ell = torch.as_tensor(length, dtype=self.C.dtype, device=self.C.device)
        if mode == "half":
            return harmonic * self.v_phase / (2.0 * ell)
        if mode == "quarter":
            return (2 * harmonic - 1) * self.v_phase / (4.0 * ell)
        raise ValueError(f"mode must be 'half' or 'quarter', got {mode!r}")

    def __repr__(self) -> str:                                  # pragma: no cover
        return (f"LineParameters(Z0={float(self.Z0):.3f} ohm, "
                f"eps_eff={float(self.eps_eff):.4f}, "
                f"C={float(self.C) * 1e12:.3f} pF/m, "
                f"L={float(self.L) * 1e9:.3f} nH/m, "
                f"v_phase={float(self.v_phase) / c0:.4f} c0)")


def line_parameters(mesh: Mesh,
                    *,
                    signal_mask: torch.Tensor,
                    ground_mask: torch.Tensor,
                    eps_r: Coefficient = 1.0,
                    kinetic_inductance: Coefficient = 0.0,
                    points: Optional[torch.Tensor] = None,
                    quadrature_order: Optional[int] = None,
                    element_type: Optional[str] = None) -> LineParameters:
    r"""Extract :math:`(C, L, Z_0, \varepsilon_\text{eff}, v_p)` from a cross-section.

    Runs two electrostatic solves on the same mesh — dielectric and vacuum — as
    described in the module docstring.

    Parameters
    ----------
    mesh : Mesh
        2D cross-section mesh, with the conductor surfaces resolved as node sets.
    signal_mask, ground_mask : torch.Tensor
        Per-node conductor selectors; see :func:`~tensormesh.em.electrostatic_potential`.
    eps_r : float or torch.Tensor, optional
        Per-cell relative permittivity (or scalar). Default ``1.0``.
    kinetic_inductance : float or torch.Tensor, optional
        Extra series inductance per unit length (H/m) added to the geometric
        :math:`L`. This is how a superconducting line's kinetic inductance enters
        — it raises :math:`Z_0` and slows :math:`v_p` without changing :math:`C`.
        Default ``0.0``.
    points : torch.Tensor, optional
        Node coordinates; defaults to ``mesh.points``. Pass a differentiable warp
        of the geometry to obtain shape derivatives.
    quadrature_order : int, optional
        Overrides the assembler default.
    element_type : str, optional
        Element block ``eps_r`` is sized against.

    Returns
    -------
    LineParameters

    Notes
    -----
    The extraction assumes **perfect, infinitely thin conductors** (the mask sits
    on a node set, not on a body with thickness) and a **closed shield**: whatever
    ``ground_mask`` selects on the outer boundary terminates the field. For an
    open geometry, put the shield far enough away that the result stops moving —
    that convergence check is the 2D analogue of sizing an HFSS airbox.
    """
    common = dict(points=points, quadrature_order=quadrature_order,
                  element_type=element_type)
    C = capacitance_per_length(mesh, signal_mask=signal_mask,
                               ground_mask=ground_mask, eps_r=eps_r, **common)
    C_vac = capacitance_per_length(mesh, signal_mask=signal_mask,
                                   ground_mask=ground_mask, eps_r=1.0, **common)
    L = 1.0 / (c0 ** 2 * C_vac)
    if torch.is_tensor(kinetic_inductance) or kinetic_inductance != 0.0:
        L = L + torch.as_tensor(kinetic_inductance, dtype=C.dtype, device=C.device)
    return LineParameters(C=C, L=L, C_vacuum=C_vac)


def cpw_analytic(trace_width: float, gap: float, eps_r: float
                 ) -> Tuple[float, float, float]:
    r"""Conformal-mapping reference for a coplanar waveguide (Wen, 1969).

    For zero-thickness conductors on a **semi-infinite** substrate with infinite
    lateral ground planes, the CPW is exactly solvable by conformal mapping. Half
    the field lines run in the substrate and half in the air above, so

    .. math::

        \varepsilon_\text{eff} = \frac{1 + \varepsilon_r}{2},
        \qquad
        Z_0 = \frac{30\pi}{\sqrt{\varepsilon_\text{eff}}}\,\frac{K(k')}{K(k)},
        \qquad
        k = \frac{a}{b} = \frac{w}{w + 2s},
        \quad k' = \sqrt{1 - k^2},

    with :math:`K` the complete elliptic integral of the first kind, :math:`w` the
    centre-conductor width and :math:`s` the gap. This is the reference a numerical
    CPW extraction should reproduce as the shield box is pushed to infinity.

    Parameters
    ----------
    trace_width : float
        Centre-conductor width :math:`w` (m).
    gap : float
        Gap :math:`s` between the centre conductor and each ground plane (m).
    eps_r : float
        Substrate relative permittivity.

    Returns
    -------
    eps_eff : float
    Z0 : float
        Characteristic impedance (Ω).
    C : float
        Capacitance per unit length (F/m), :math:`\sqrt{\varepsilon_\text{eff}}/(c_0 Z_0)`.
    """
    from scipy.special import ellipk

    a = 0.5 * trace_width
    b = a + gap
    k = a / b
    eps_eff = 0.5 * (1.0 + eps_r)
    # scipy's ellipk takes the parameter m = k^2
    ratio = ellipk(1.0 - k ** 2) / ellipk(k ** 2)
    Z0 = 30.0 * np.pi / np.sqrt(eps_eff) * ratio
    C = np.sqrt(eps_eff) / (c0 * Z0)
    return float(eps_eff), float(Z0), float(C)
