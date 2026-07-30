r"""Cross-section meshing and multi-conductor extraction for qpdk CPW geometry.

Helpers for the ``qpdk_coupled_resonators`` notebook, kept out of it so the
notebook reads as analysis rather than plumbing. Everything here is built on
:mod:`tensormesh.em`; nothing is specific to this notebook except the geometry
conventions of a coplanar waveguide patterned on a substrate:

* the conductors are **zero-thickness node sets on** :math:`y = 0` (or thin
  rectangles when ``metal_thickness > 0``),
* the substrate fills :math:`y < 0`, vacuum fills :math:`y > 0`,
* the whole thing sits in a grounded box whose half-extent is ``box``.

The mesh size field is **self-similar**, :math:`h(r) = \mathrm{clip}(\alpha r,
h_\min, h_\max)` in the distance to the nearest conductor edge, because the
charge density has an inverse-square-root singularity there and a slow
logarithmic tail beyond — see the ``cpw_resonator`` example.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from tensormesh import Mesh
from tensormesh.em import (Material, capacitance_per_length, cell_centroids,
                           electrostatic_potential, energy_participation,
                           line_parameters, material_field)
from tensormesh.em.constants import c0

__all__ = ["CPWStack", "build_cross_section", "conductor_masks",
           "single_line_parameters", "capacitance_matrix", "CoupledLine",
           "coupled_line_analysis", "notch_response", "notch_frequency"]


@dataclass(frozen=True)
class CPWStack:
    r"""A CPW cross-section and its material stack, in metres.

    Fields
    ------
    trace_width, gap : centre-conductor width :math:`w` and gap :math:`s`.
    eps_r, tan_delta : substrate permittivity and loss tangent.
    metal_thickness : conductor thickness. ``0.0`` models zero-thickness
        conductors (node sets), which is what the closed-form CPW solutions
        assume; a positive value cuts real metal volumes out of the domain.
    box_factor : half-extent of the grounded box, in units of the half-pitch
        :math:`b = w/2 + s`. Push it out until the extraction stops moving.
    mesh_refine : finest element edge, as :math:`b/\text{mesh\_refine}`.
    mesh_grade : element size grows like ``mesh_grade * distance`` from the
        conductor edges.
    order : element order (2 recommended).
    coupling_gap : edge-to-edge gap to a second, parallel line. ``None`` for a
        single line.
    """

    trace_width: float = 10.0e-6
    gap: float = 6.0e-6
    eps_r: float = 11.45
    tan_delta: float = 2.7e-6
    metal_thickness: float = 0.0
    box_factor: float = 45.0
    mesh_refine: float = 220.0
    mesh_grade: float = 0.22
    order: int = 2
    coupling_gap: Optional[float] = None

    @property
    def a(self) -> float:
        """Half the centre-conductor width."""
        return 0.5 * self.trace_width

    @property
    def b(self) -> float:
        """Half-pitch: centre to the inner edge of a ground plane."""
        return self.a + self.gap

    @property
    def box(self) -> float:
        """Grounded-box half-extent."""
        return self.box_factor * self.b

    @property
    def substrate(self) -> Material:
        return Material(eps_r=self.eps_r, tan_delta=self.tan_delta, name="Si")

    def conductor_spans(self) -> List[Tuple[float, float, str]]:
        r"""``(x_lo, x_hi, role)`` for every conductor, left to right.

        ``role`` is ``"signal"``, ``"signal2"`` (the coupled line) or
        ``"ground"``. A coupled pair puts the second line to the **right** of the
        first across ``coupling_gap``, with a ground plane on the far side, so
        the section is ground / line 1 / ground / line 2 / ground.
        """
        a, b, box = self.a, self.b, self.box
        if self.coupling_gap is None:
            return [(-box, -b, "ground"), (-a, a, "signal"), (b, box, "ground")]
        # line 2 sits `coupling_gap` to the right of line 1's outer ground edge
        shift = 2.0 * b + self.coupling_gap
        return [(-box, -b, "ground"),
                (-a, a, "signal"),
                (b, shift - a - self.gap, "ground"),
                (shift - a, shift + a, "signal2"),
                (shift + b, box, "ground")]


def build_cross_section(stack: CPWStack, path: str = "/tmp/qpdk_xsec.msh") -> Mesh:
    """Mesh the cross-section: substrate below ``y = 0``, vacuum above.

    Physical groups are declared and the mesh read with ``reorder=True``: Gmsh's
    second-order node ordering differs from TensorMesh's, and skipping either
    silently assembles the wrong basis on an order-2 mesh.
    """
    import gmsh

    box, t = stack.box, stack.metal_thickness
    spans = stack.conductor_spans()
    # widen the box so a coupled pair stays centred inside it
    x_lo = min(lo for lo, _, _ in spans)
    x_hi = max(hi for _, hi, _ in spans)

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ
        substrate = occ.addRectangle(x_lo, -box, 0, x_hi - x_lo, box)
        vacuum = occ.addRectangle(x_lo, 0, 0, x_hi - x_lo, box)
        if t > 0.0:
            metals = [occ.addRectangle(lo, 0, 0, hi - lo, t) for lo, hi, _ in spans]
            pieces, _ = occ.cut([(2, vacuum)], [(2, m) for m in metals])
        else:
            pieces = [(2, vacuum)]
        fragments, _ = occ.fragment([(2, substrate)], pieces)
        occ.synchronize()
        gmsh.model.addPhysicalGroup(2, [tag for _, tag in fragments], 1, "xsec")

        # size field: fine at every conductor edge, growing self-similarly
        edge_x = sorted({value for lo, hi, _ in spans for value in (lo, hi)
                         if abs(value) < 0.999 * box})
        edge_points = [occ.addPoint(value, 0.0, 0.0) for value in edge_x]
        occ.synchronize()
        h_min = stack.b / stack.mesh_refine
        h_max = box / 6.0
        field = gmsh.model.mesh.field
        distance = field.add("Distance")
        field.setNumbers(distance, "PointsList", edge_points)
        threshold = field.add("Threshold")
        field.setNumber(threshold, "InField", distance)
        field.setNumber(threshold, "SizeMin", h_min)
        field.setNumber(threshold, "SizeMax", h_max)
        field.setNumber(threshold, "DistMin", h_min / stack.mesh_grade)
        field.setNumber(threshold, "DistMax", h_max / stack.mesh_grade)
        field.setAsBackgroundMesh(threshold)
        for option in ("Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature",
                       "Mesh.MeshSizeExtendFromBoundary"):
            gmsh.option.setNumber(option, 0)
        gmsh.option.setNumber("Mesh.ElementOrder", stack.order)
        gmsh.model.mesh.generate(2)
        gmsh.write(path)
    finally:
        gmsh.finalize()
    return Mesh.read(path, reorder=True).double()


def conductor_masks(mesh: Mesh, stack: CPWStack) -> Dict[str, torch.Tensor]:
    r"""Per-node boolean masks keyed by conductor role, plus ``"shield"``.

    A zero-thickness conductor is the node set on the segment of :math:`y = 0` it
    occupies; a finite-thickness one is every node on its surface, which the
    mesh has as a genuine domain boundary.
    """
    x, y = mesh.points[:, 0], mesh.points[:, 1]
    box, t = stack.box, stack.metal_thickness
    tol_x, tol_y = 1e-6 * stack.a, 1e-10 * box
    on_metal_level = (y >= -tol_y) & (y <= t + tol_y)

    masks: Dict[str, torch.Tensor] = {}
    for lo, hi, role in stack.conductor_spans():
        selector = on_metal_level & (x >= lo - tol_x) & (x <= hi + tol_x)
        masks[role] = selector if role not in masks else masks[role] | selector

    x_lo = min(lo for lo, _, _ in stack.conductor_spans())
    x_hi = max(hi for _, hi, _ in stack.conductor_spans())
    masks["shield"] = ((x - x_lo).abs() <= tol_x) | ((x - x_hi).abs() <= tol_x) \
        | ((y + box).abs() <= tol_y) | ((y - box).abs() <= tol_y)
    # the shield and the outermost ground planes are one conductor
    masks["ground"] = masks["ground"] | masks["shield"]
    for role in ("signal", "signal2"):
        if role in masks:
            masks["ground"] = masks["ground"] & ~masks[role]
    return masks


def permittivity(mesh: Mesh, stack: CPWStack,
                 eps_r: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Per-cell relative permittivity: substrate below ``y = 0``, vacuum above."""
    value = stack.eps_r if eps_r is None else eps_r
    below = cell_centroids(mesh)[:, 1] < 0.0
    return material_field(mesh, [(below, Material(eps_r=value))])


def single_line_parameters(mesh: Mesh, stack: CPWStack,
                           eps_r: Optional[torch.Tensor] = None):
    """``LineParameters`` of the single CPW, plus the substrate participation."""
    masks = conductor_masks(mesh, stack)
    eps_cells = permittivity(mesh, stack, eps_r)
    line = line_parameters(mesh, signal_mask=masks["signal"],
                           ground_mask=masks["ground"], eps_r=eps_cells)
    potential, _ = electrostatic_potential(
        mesh, signal_mask=masks["signal"], ground_mask=masks["ground"],
        eps_r=eps_cells)
    participation = energy_participation(
        mesh, potential, eps_r=eps_cells,
        region=cell_centroids(mesh)[:, 1] < 0.0)
    return line, participation


def capacitance_matrix(mesh: Mesh, stack: CPWStack,
                       eps_r: Optional[torch.Tensor] = None) -> torch.Tensor:
    r"""Maxwell capacitance matrix of a two-conductor cross-section (F/m).

    Three electrostatic solves give the whole symmetric :math:`2\times2` matrix,
    using nothing but :func:`~tensormesh.em.capacitance_per_length`:

    .. math::

        C_{11} = 2W(1, 0), \quad C_{22} = 2W(0, 1), \quad
        C_{12} = \tfrac12\big[2W(1,1) - C_{11} - C_{22}\big]

    since :math:`2W = \sum_{ij} C_{ij}V_iV_j`. The off-diagonal is **negative**;
    the line-to-line (mutual) capacitance a circuit model wants is
    :math:`C_m = -C_{12}`.

    Returns
    -------
    torch.Tensor
        ``[2, 2]``, differentiable.
    """
    masks = conductor_masks(mesh, stack)
    if "signal2" not in masks:
        raise ValueError("capacitance_matrix needs a coupled pair — set "
                         "CPWStack.coupling_gap")
    eps_cells = permittivity(mesh, stack, eps_r)
    one, two, ground = masks["signal"], masks["signal2"], masks["ground"]

    def energy_times_two(signal: torch.Tensor,
                         grounded: torch.Tensor) -> torch.Tensor:
        return capacitance_per_length(mesh, signal_mask=signal,
                                      ground_mask=grounded, eps_r=eps_cells)

    c11 = energy_times_two(one, ground | two)
    c22 = energy_times_two(two, ground | one)
    both = energy_times_two(one | two, ground)
    c12 = 0.5 * (both - c11 - c22)
    return torch.stack([torch.stack([c11, c12]), torch.stack([c12, c22])])


@dataclass
class CoupledLine:
    r"""Even/odd-mode description of a symmetric coupled pair.

    All fields are 0-dim tensors carrying autograd history.

    Attributes
    ----------
    C, C_vacuum : ``[2, 2]`` Maxwell capacitance matrices (F/m), with and
        without the substrate.
    C_mutual : line-to-line capacitance :math:`-C_{12}` (F/m).
    """

    C: torch.Tensor
    C_vacuum: torch.Tensor

    @property
    def C_mutual(self) -> torch.Tensor:
        return -self.C[0, 1]

    def _mode(self, sign: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""``(C, L, Z0)`` of the even (``+1``) or odd (``-1``) mode.

        Driving the pair in phase sees :math:`C_{11} + C_{12}` (the mutual
        capacitance carries no charge); driving out of phase sees
        :math:`C_{11} - C_{12}`. The inductance follows from the *vacuum*
        capacitance of the same mode, exactly as for a single line.
        """
        capacitance = self.C[0, 0] + sign * self.C[0, 1]
        vacuum = self.C_vacuum[0, 0] + sign * self.C_vacuum[0, 1]
        inductance = 1.0 / (c0 ** 2 * vacuum)
        return capacitance, inductance, torch.sqrt(inductance / capacitance)

    @property
    def Z_even(self) -> torch.Tensor:
        return self._mode(+1.0)[2]

    @property
    def Z_odd(self) -> torch.Tensor:
        return self._mode(-1.0)[2]

    @property
    def eps_eff_even(self) -> torch.Tensor:
        return (self.C[0, 0] + self.C[0, 1]) / (self.C_vacuum[0, 0] + self.C_vacuum[0, 1])

    @property
    def eps_eff_odd(self) -> torch.Tensor:
        return (self.C[0, 0] - self.C[0, 1]) / (self.C_vacuum[0, 0] - self.C_vacuum[0, 1])

    @property
    def coupling_coefficient(self) -> torch.Tensor:
        r"""Voltage coupling :math:`k = (Z_e - Z_o)/(Z_e + Z_o)`."""
        even, odd = self.Z_even, self.Z_odd
        return (even - odd) / (even + odd)

    def __repr__(self) -> str:                                  # pragma: no cover
        return (f"CoupledLine(Z_even={float(self.Z_even):.3f} ohm, "
                f"Z_odd={float(self.Z_odd):.3f} ohm, "
                f"k={float(self.coupling_coefficient):.5f}, "
                f"C_mutual={float(self.C_mutual) * 1e12:.4f} pF/m)")


def coupled_line_analysis(mesh: Mesh, stack: CPWStack) -> CoupledLine:
    """Capacitance matrices with and without the substrate."""
    return CoupledLine(C=capacitance_matrix(mesh, stack),
                       C_vacuum=capacitance_matrix(
                           mesh, stack,
                           eps_r=torch.ones((), dtype=mesh.dtype)))


def notch_response(frequency: torch.Tensor, *, length: torch.Tensor,
                   v_phase: torch.Tensor, Z_line: torch.Tensor,
                   coupling_capacitance: torch.Tensor,
                   Z_feed: float = 50.0,
                   internal_q: Optional[torch.Tensor] = None) -> torch.Tensor:
    r"""``S21`` of a quarter-wave resonator side-coupled to a feedline.

    The standard hanger/notch configuration: a feedline of impedance ``Z_feed``
    shunted by the coupling capacitance in series with the resonator's input
    impedance. A line **shorted at its far end** presents
    :math:`Z_\text{res} = i Z_\text{line}\tan(\beta\ell)`, which diverges at
    :math:`\beta\ell = \pi/2` — the quarter-wave resonance — so

    .. math::

        S_{21} = \frac{1}{1 + Z_\text{feed}/(2 Z_\text{shunt})},
        \qquad
        Z_\text{shunt} = \frac{1}{i\omega C_c} + i Z_\text{line}\tan(\beta\ell) .

    The notch sits where the shunt reactance cancels,
    :math:`\tan(\beta\ell) = 1/(\omega C_c Z_\text{line})`, i.e. just *below* the
    bare quarter-wave frequency by an amount set by the coupling.

    This is circuit-level post-processing of **FEM-extracted** line parameters,
    not a field solve; it is what turns :math:`(Z_0, v_p, C_m)` into the notch
    an experimentalist measures.

    Parameters
    ----------
    frequency : torch.Tensor
        Sweep in Hz, shape ``[n_f]``.
    length : torch.Tensor
        Resonator length (m).
    v_phase : torch.Tensor
        Phase velocity (m/s), from the cross-section extraction.
    Z_line : torch.Tensor
        Resonator characteristic impedance (Ω).
    coupling_capacitance : torch.Tensor
        Total coupling capacitance to the feedline (F), e.g.
        ``C_mutual * coupling_length``.
    Z_feed : float, optional
        Feedline impedance (Ω). Default ``50.0``.
    internal_q : torch.Tensor, optional
        Internal quality factor; adds the matching loss per unit length so the
        notch has finite depth. ``None`` leaves the resonator lossless (and the
        notch infinitely deep at resonance).

    Returns
    -------
    torch.Tensor
        Complex ``S21``, shape ``[n_f]``, differentiable.
    """
    omega = 2.0 * torch.pi * frequency.to(torch.complex128)
    beta = omega / v_phase.to(torch.complex128)
    if internal_q is not None:
        # a distributed loss that yields the requested unloaded Q
        beta = beta * (1.0 - 0.5j / internal_q.to(torch.complex128))
    z_res = 1j * Z_line.to(torch.complex128) * torch.tan(beta * length)
    z_shunt = 1.0 / (1j * omega * coupling_capacitance.to(torch.complex128)) + z_res
    return 1.0 / (1.0 + Z_feed / (2.0 * z_shunt))


def notch_frequency(*, length: torch.Tensor, v_phase: torch.Tensor,
                    Z_line: torch.Tensor, coupling_capacitance: torch.Tensor,
                    harmonic: int = 1, n_bisect: int = 80) -> float:
    r"""Frequency of the ``harmonic``-th notch of :func:`notch_response` (Hz).

    Solves :math:`Z_\text{line}\tan(\beta\ell) = 1/(\omega C_c)` for the notch
    just below the bare resonance. Used to centre a sweep window: a weakly
    coupled resonator's notch can be kilohertz wide on a gigahertz carrier, so a
    blind linear sweep steps straight over it.

    The root is bracketed in the **phase** :math:`u = \beta\ell` rather than in
    frequency, because that makes the bracket exact for any coupling. On
    :math:`u \in ((n-1)\pi,\, (n-1)\pi + \pi/2)` the reactance
    :math:`Z_\text{line}\tan u - \ell/(u C_c v_p)` rises monotonically from
    :math:`-\infty` to :math:`+\infty`, so there is exactly one sign change and
    bisection cannot miss it. A frequency-space window, by contrast, has to guess
    how far below the bare resonance to look, and strong coupling pulls the notch
    arbitrarily far down.
    """
    base = (harmonic - 1) * np.pi
    scale = float(length) / (float(coupling_capacitance) * float(v_phase))

    def reactance(u: float) -> float:
        return float(Z_line) * np.tan(u) - scale / u

    lo, hi = base + 1e-12, base + 0.5 * np.pi - 1e-12
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        if reactance(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    u = 0.5 * (lo + hi)
    return u * float(v_phase) / (2.0 * np.pi * float(length))
