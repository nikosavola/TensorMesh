r"""Coplanar-waveguide resonator frequency on TensorMesh — differentiable quasi-TEM.

A superconducting CPW resonator is a length of coplanar waveguide — a centre trace
of width ``w`` flanked by two ground planes across gaps ``s``, patterned on a
silicon or sapphire substrate — that is a half wavelength long at its fundamental
mode.  The design problem is a two-parameter one: ``(w, s)`` set the characteristic
impedance (you want 50 Ω), and the length sets the frequency (you want, say,
7.5 GHz).

Meshing the whole thing in 3D is hopeless: an 8 mm resonator with 5 µm gaps spans
three decades of length scale, and the field near a conductor edge has an inverse
square-root singularity on top of that.  What HFSS-style tooling actually does for
a structure like this — and what this example does — is exploit the fact that the
mode is **quasi-TEM**: its cross-sectional fields are those of a 2D electrostatic
problem, so a 2D solve gives the per-unit-length ``C`` and ``L``, and hence
:math:`\varepsilon_\text{eff}`, :math:`Z_0`, and the resonance
:math:`f_n = n\,v_p/(2\ell)`.

Everything runs through :mod:`tensormesh.em`, and everything stays
differentiable.  Four things get demonstrated, in order:

1. **Validation.** :math:`\varepsilon_\text{eff}` and :math:`Z_0` against Wen's
   conformal-mapping solution, which is *exact* for zero-thickness conductors on a
   semi-infinite substrate (:func:`~tensormesh.em.cpw_analytic`). Order-2
   triangles on a self-similarly graded mesh land within ~0.1 % of it.
2. **The resonance frequency** of a given length, plus the substrate
   energy-participation ratio that converts the material loss tangent into an
   internal ``Q``.
3. **Exact gradients.** ``df/dw``, ``df/ds``, ``df/d(eps_r)``, ``df/d(length)``
   by one ``backward()`` call, checked against central finite differences. The
   geometric derivatives flow through a differentiable piecewise-linear warp of
   the node coordinates, so they are true shape derivatives of the FEM solution —
   no re-meshing per parameter.
4. **Gradient-based design.** Newton's method on the autograd derivative solves
   ``Z0(gap) = 50 ohm`` in a handful of solves.

Workflow:  gmsh cross-section -> warp (differentiable) -> two electrostatic solves
           -> (C, L, Z0, eps_eff) -> f_resonance -> backward()

Run (env with torch + tensormesh + gmsh + scipy + matplotlib):
    python examples/maxwell/cpw_resonator/cpw_resonator.py
    python examples/maxwell/cpw_resonator/cpw_resonator.py --convergence
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(ROOT))

from tensormesh import Mesh
from tensormesh.em import (Material, cell_centroids, cpw_analytic,
                           electrostatic_potential, energy_participation,
                           line_parameters, material_field)
from tensormesh.em.transmission_line import LineParameters

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- #
# Problem definition
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CPW:
    r"""Coplanar-waveguide resonator geometry and materials (SI, metres).

    Fields
    ------
    trace_width : centre-conductor width ``w``.
    gap : gap ``s`` between the centre conductor and each ground plane.
    eps_r : substrate relative permittivity (11.45 = high-resistivity Si at mK).
    tan_delta : substrate loss tangent, used only for the internal-Q estimate.
    length : physical resonator length.
    harmonic, mode : which resonance — see
        :meth:`~tensormesh.em.LineParameters.resonance_frequency`.
    box_factor : half-width of the shield box, in units of the half-pitch ``b``.
        The substrate depth and air height use the same factor. 60 is plenty:
        the extraction stops moving above ~20.
    mesh_refine : smallest element edge at a conductor edge, as ``b/mesh_refine``.
    mesh_grade : element size grows like ``mesh_grade * distance`` away from the
        conductor edges — a self-similar grading, which is what a field with a
        power-law singularity at a corner and a slow logarithmic tail needs.
    order : geometric/basis order of the mesh. **Use 2**; order 1 leaves ~0.6 %
        on :math:`Z_0` at the same node count.
    """

    trace_width: float = 10.0e-6
    gap: float = 5.0e-6
    eps_r: float = 11.45
    tan_delta: float = 1.0e-6
    length: float = 8.0e-3
    harmonic: int = 1
    mode: str = "half"
    box_factor: float = 60.0
    mesh_refine: float = 300.0
    mesh_grade: float = 0.2
    order: int = 2

    @property
    def a(self) -> float:
        """Half the centre-conductor width (m)."""
        return 0.5 * self.trace_width

    @property
    def b(self) -> float:
        """Half-pitch: centre to the inner edge of a ground plane (m)."""
        return self.a + self.gap

    @property
    def box(self) -> float:
        """Shield-box half-width, substrate depth and air height (m)."""
        return self.box_factor * self.b

    @property
    def substrate(self) -> Material:
        """The substrate material."""
        return Material(eps_r=self.eps_r, tan_delta=self.tan_delta, name="substrate")


# --------------------------------------------------------------------------- #
# 1. Cross-section mesh
# --------------------------------------------------------------------------- #
def build_mesh(cpw: CPW, msh_path: Optional[str] = None) -> Mesh:
    r"""Mesh the CPW cross-section: substrate below ``y = 0``, air above.

    The conductors are modelled as **zero-thickness** node sets on the ``y = 0``
    interface, which is how the analytic reference is posed too. The interface is
    built as five *shared* line segments — left ground, left gap, trace, right
    gap, right ground — so both surfaces mesh conformally onto it and there are
    nodes exactly at :math:`\pm a` and :math:`\pm b`. That exactness is what lets
    the conductor masks be selected geometrically, and what keeps the
    differentiable warp below conforming to the geometry.

    Physical groups are declared (and the mesh read with ``reorder=True``) because
    Gmsh's second-order node ordering differs from TensorMesh's internal one; skip
    either and an order-2 mesh silently assembles the wrong basis.
    """
    import gmsh

    a, b, box = cpw.a, cpw.b, cpw.box
    h_min = b / cpw.mesh_refine
    h_max = box / 10.0
    if msh_path is None:
        msh_path = str(HERE / "_cpw_cross_section.msh")

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        geo = gmsh.model.geo

        # y = 0 interface, left to right, split at the four conductor edges
        p_left = geo.addPoint(-box, 0, 0)
        p_gl = geo.addPoint(-b, 0, 0)
        p_tl = geo.addPoint(-a, 0, 0)
        p_tr = geo.addPoint(a, 0, 0)
        p_gr = geo.addPoint(b, 0, 0)
        p_right = geo.addPoint(box, 0, 0)
        p_bl = geo.addPoint(-box, -box, 0)
        p_br = geo.addPoint(box, -box, 0)
        p_tr_air = geo.addPoint(box, box, 0)
        p_tl_air = geo.addPoint(-box, box, 0)

        interface = [geo.addLine(p_left, p_gl), geo.addLine(p_gl, p_tl),
                     geo.addLine(p_tl, p_tr), geo.addLine(p_tr, p_gr),
                     geo.addLine(p_gr, p_right)]
        sub_right = geo.addLine(p_right, p_br)
        sub_bottom = geo.addLine(p_br, p_bl)
        sub_left = geo.addLine(p_bl, p_left)
        air_right = geo.addLine(p_right, p_tr_air)
        air_top = geo.addLine(p_tr_air, p_tl_air)
        air_left = geo.addLine(p_tl_air, p_left)

        substrate = geo.addPlaneSurface([geo.addCurveLoop(
            interface + [sub_right, sub_bottom, sub_left])])
        air = geo.addPlaneSurface([geo.addCurveLoop(
            [-air_left, -air_top, -air_right] + [-line for line in reversed(interface)])])
        geo.synchronize()
        gmsh.model.addPhysicalGroup(2, [substrate], 1, "substrate")
        gmsh.model.addPhysicalGroup(2, [air], 2, "air")

        # self-similar size field:  h(r) = clip(grade * r, h_min, h_max)
        field = gmsh.model.mesh.field
        distance = field.add("Distance")
        field.setNumbers(distance, "PointsList", [p_gl, p_tl, p_tr, p_gr])
        threshold = field.add("Threshold")
        field.setNumber(threshold, "InField", distance)
        field.setNumber(threshold, "SizeMin", h_min)
        field.setNumber(threshold, "SizeMax", h_max)
        field.setNumber(threshold, "DistMin", h_min / cpw.mesh_grade)
        field.setNumber(threshold, "DistMax", h_max / cpw.mesh_grade)
        field.setAsBackgroundMesh(threshold)
        for option in ("Mesh.MeshSizeFromPoints", "Mesh.MeshSizeFromCurvature",
                       "Mesh.MeshSizeExtendFromBoundary"):
            gmsh.option.setNumber(option, 0)

        gmsh.option.setNumber("Mesh.ElementOrder", cpw.order)
        gmsh.model.mesh.generate(2)
        gmsh.write(msh_path)
    finally:
        gmsh.finalize()
    return Mesh.read(msh_path, reorder=True).double()


def conductor_masks(mesh: Mesh, cpw: CPW) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Node masks for the driven trace and for everything held at ground.

    Ground is the two coplanar ground planes *plus* the shield box — the box has
    to terminate the field somewhere, and grounding it is the 2D analogue of an
    HFSS radiation box drawn far enough out that it stops mattering.
    """
    x, y = mesh.points[:, 0], mesh.points[:, 1]
    a, b, box = cpw.a, cpw.b, cpw.box
    tol_x = 1e-6 * a
    tol_y = 1e-12 * box

    on_interface = y.abs() <= tol_y
    signal = on_interface & (x.abs() <= a + tol_x)
    coplanar_ground = on_interface & (x.abs() >= b - tol_x)
    shield = ((x.abs() >= box - tol_x)
              | ((y + box).abs() <= tol_y)
              | ((y - box).abs() <= tol_y))
    return signal, (coplanar_ground | shield) & ~signal


# --------------------------------------------------------------------------- #
# 2. Differentiable geometry: a piecewise-linear warp of the cross-section
# --------------------------------------------------------------------------- #
def warp(points: torch.Tensor, cpw: CPW,
         a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    r"""Move the conductor edges to ``(a, b)`` by stretching ``x``, differentiably.

    The map is piecewise linear and odd in :math:`x`, with breakpoints at the
    nominal edges :math:`a_0, b_0` of the mesh:

    .. math::

        |x| \in [0, a_0] \mapsto |x|\,\frac{a}{a_0}, \qquad
        [a_0, b_0] \mapsto a + (|x| - a_0)\frac{b - a}{b_0 - a_0}, \qquad
        [b_0, W] \mapsto b + (|x| - b_0)\frac{W - b}{W - b_0}

    and :math:`y` untouched. Two properties make this the right parameterisation:
    it is **continuous and monotone**, so no element inverts; and it maps the
    nominal conductor edges *exactly* onto the new ones, so the warped mesh still
    conforms to the geometry it is supposed to represent — the node sets returned
    by :func:`conductor_masks` remain the trace and the ground planes.

    Because the whole map is torch arithmetic, ``d(anything)/da`` and
    ``d(anything)/db`` are exact shape derivatives of the FEM solution, obtained
    without re-meshing.
    """
    a0, b0, box = cpw.a, cpw.b, cpw.box
    x, y = points[:, 0], points[:, 1]
    r = x.abs()

    inner = r * (a / a0)
    middle = a + (r - a0) * (b - a) / (b0 - a0)
    outer = b + (r - b0) * (box - b) / (box - b0)

    warped = torch.where(r <= a0, inner, torch.where(r <= b0, middle, outer))
    return torch.stack((torch.sign(x) * warped, y), dim=1)


# --------------------------------------------------------------------------- #
# 3. Extraction
# --------------------------------------------------------------------------- #
def extract(mesh: Mesh, cpw: CPW,
            *,
            a: Optional[torch.Tensor] = None,
            b: Optional[torch.Tensor] = None,
            eps_r: Optional[torch.Tensor] = None,
            ) -> Tuple[LineParameters, torch.Tensor, torch.Tensor]:
    r"""Per-unit-length parameters of the warped cross-section.

    Parameters
    ----------
    mesh : Mesh
        The nominal cross-section mesh from :func:`build_mesh`.
    cpw : CPW
        Nominal geometry (supplies the warp breakpoints and the masks).
    a, b : torch.Tensor, optional
        Half trace width and half pitch to evaluate at; default the nominal
        values. Pass ``requires_grad`` tensors for shape derivatives.
    eps_r : torch.Tensor, optional
        Substrate permittivity; default ``cpw.eps_r``.

    Returns
    -------
    line : LineParameters
    substrate_participation : torch.Tensor
        Fraction of the electric energy stored in the substrate.
    points : torch.Tensor
        The warped node coordinates actually used.
    """
    dtype, device = mesh.points.dtype, mesh.points.device

    def as_param(value, default):
        if value is None:
            return torch.as_tensor(default, dtype=dtype, device=device)
        return value

    a_t = as_param(a, cpw.a)
    b_t = as_param(b, cpw.b)
    eps_t = as_param(eps_r, cpw.eps_r)

    points = warp(mesh.points, cpw, a_t, b_t)
    signal, ground = conductor_masks(mesh, cpw)

    # cells are classified on the *nominal* mesh: the warp only moves x, so a
    # cell never crosses y = 0 and the substrate/air split is warp-invariant.
    in_substrate = cell_centroids(mesh)[:, 1] < 0.0
    eps_cells = material_field(
        mesh, [(in_substrate, Material(eps_r=eps_t))])

    line = line_parameters(mesh, signal_mask=signal, ground_mask=ground,
                           eps_r=eps_cells, points=points)
    potential, _ = electrostatic_potential(
        mesh, signal_mask=signal, ground_mask=ground, eps_r=eps_cells,
        points=points)
    participation = energy_participation(
        mesh, potential, eps_r=eps_cells, region=in_substrate, points=points)
    return line, participation, points


def resonance(mesh: Mesh, cpw: CPW, **kwargs) -> Dict[str, torch.Tensor]:
    """Extraction plus the resonance frequency and internal Q of a length of line."""
    length = kwargs.pop("length", None)
    line, participation, _ = extract(mesh, cpw, **kwargs)
    ell = cpw.length if length is None else length
    frequency = line.resonance_frequency(
        ell, harmonic=cpw.harmonic, mode=cpw.mode)
    return dict(line=line, frequency=frequency, participation=participation,
                Q_internal=1.0 / (participation * cpw.tan_delta))


# --------------------------------------------------------------------------- #
# 4. Validation against the conformal-mapping solution
# --------------------------------------------------------------------------- #
def report_validation(cpw: CPW, line: LineParameters) -> Dict[str, float]:
    """Print the FEM extraction beside Wen's exact CPW solution."""
    eps_eff_a, Z0_a, C_a = cpw_analytic(cpw.trace_width, cpw.gap, cpw.eps_r)
    rows = [
        ("eps_eff", float(line.eps_eff), eps_eff_a, ""),
        ("Z0", float(line.Z0), Z0_a, "ohm"),
        ("C", float(line.C) * 1e12, C_a * 1e12, "pF/m"),
        ("L", float(line.L) * 1e9, C_a * Z0_a ** 2 * 1e9, "nH/m"),
    ]
    print(f"\n{'quantity':>10} {'FEM':>14} {'conformal map':>15} {'error':>10}")
    print("  " + "-" * 51)
    errors = {}
    for name, fem, exact, unit in rows:
        err = 100.0 * (fem - exact) / exact
        errors[name] = err
        print(f"{name:>10} {fem:14.5f} {exact:15.5f} {err:+9.3f} %   {unit}")
    print("  Wen's conformal-mapping solution is exact for zero-thickness "
          "conductors\n  on a semi-infinite substrate, which is the limit this "
          "model approaches\n  as the shield box grows.")
    return errors


def convergence_study(cpw: CPW, refinements=(20, 50, 150, 400, 1000)) -> None:
    """Show ``eps_eff`` and ``Z0`` converging as the conductor edges are resolved."""
    eps_eff_a, Z0_a, _ = cpw_analytic(cpw.trace_width, cpw.gap, cpw.eps_r)
    print(f"\nmesh convergence (order {cpw.order}, box = {cpw.box_factor:g} b)")
    print(f"{'h_min':>12} {'nodes':>8} {'eps_eff':>12} {'err':>9} "
          f"{'Z0 [ohm]':>10} {'err':>9}")
    print("  " + "-" * 62)
    for refine in refinements:
        probe = replace(cpw, mesh_refine=float(refine))
        mesh = build_mesh(probe, msh_path=str(HERE / "_cpw_convergence.msh"))
        line, _, _ = extract(mesh, probe)
        print(f"{'b/' + str(refine):>12} {mesh.n_points:8d} "
              f"{float(line.eps_eff):12.5f} "
              f"{100 * (float(line.eps_eff) - eps_eff_a) / eps_eff_a:+8.4f}% "
              f"{float(line.Z0):10.4f} "
              f"{100 * (float(line.Z0) - Z0_a) / Z0_a:+8.4f}%", flush=True)


# --------------------------------------------------------------------------- #
# 5. Exact gradients, checked against finite differences
# --------------------------------------------------------------------------- #
def sensitivities(mesh: Mesh, cpw: CPW) -> Dict[str, Dict[str, float]]:
    r"""``df/dp`` by autograd for ``p in {w, s, eps_r, length}``, versus central FD.

    The finite-difference check re-evaluates the *same* mesh through the warp, so
    it isolates the derivative of the discrete problem — exactly what autograd
    returns — rather than mixing in a re-meshing difference.

    Results are also reported as **logarithmic** sensitivities
    :math:`\partial\ln f/\partial\ln p`, which for an ideal CPW have closed forms
    worth checking against:

    * ``length``: exactly :math:`-1`, since :math:`f \propto 1/\ell`.
    * ``eps_r``: :math:`-\tfrac12\,\varepsilon_r/(1 + \varepsilon_r)`, from
      :math:`f \propto \varepsilon_\text{eff}^{-1/2}` with
      :math:`\varepsilon_\text{eff} = (1+\varepsilon_r)/2`.
    * ``trace_width`` and ``gap``: exactly **zero**. This is the structural fact
      that makes CPW design tractable — on a semi-infinite substrate
      :math:`\varepsilon_\text{eff}` depends on neither :math:`w` nor :math:`s`,
      only on their *ratio* through :math:`Z_0`. So the cross-section sets the
      impedance and the length sets the frequency, independently. What survives
      here is the residual from the finite shield box, ~1e-6.
    """
    a0 = torch.tensor(cpw.a, dtype=torch.float64, requires_grad=True)
    b0 = torch.tensor(cpw.b, dtype=torch.float64, requires_grad=True)
    eps0_ = torch.tensor(cpw.eps_r, dtype=torch.float64, requires_grad=True)
    ell0 = torch.tensor(cpw.length, dtype=torch.float64, requires_grad=True)

    result = resonance(mesh, cpw, a=a0, b=b0, eps_r=eps0_, length=ell0)
    frequency = result["frequency"]
    frequency.backward()

    # w = 2a at fixed gap  ->  db/dw = da/dw = 1/2;  s = b - a at fixed w -> db/ds = 1
    grad = {
        "trace_width": 0.5 * (float(a0.grad) + float(b0.grad)),
        "gap": float(b0.grad),
        "eps_r": float(eps0_.grad),
        "length": float(ell0.grad),
    }

    def evaluate(**over) -> float:
        w = over.get("trace_width", cpw.trace_width)
        s = over.get("gap", cpw.gap)
        a = torch.tensor(0.5 * w, dtype=torch.float64)
        b = torch.tensor(0.5 * w + s, dtype=torch.float64)
        return float(resonance(
            mesh, cpw, a=a, b=b,
            eps_r=torch.tensor(over.get("eps_r", cpw.eps_r), dtype=torch.float64),
            length=torch.tensor(over.get("length", cpw.length),
                                dtype=torch.float64))["frequency"])

    steps = {"trace_width": cpw.trace_width * 1e-4, "gap": cpw.gap * 1e-4,
             "eps_r": cpw.eps_r * 1e-5, "length": cpw.length * 1e-5}
    nominal = {"trace_width": cpw.trace_width, "gap": cpw.gap,
               "eps_r": cpw.eps_r, "length": cpw.length}

    f0 = float(frequency.detach())
    exact_log = {
        "trace_width": 0.0,
        "gap": 0.0,
        "eps_r": -0.5 * cpw.eps_r / (1.0 + cpw.eps_r),
        "length": -1.0,
    }

    print(f"\nsensitivity of f_{cpw.harmonic} = {f0 / 1e9:.6f} GHz")
    print(f"{'parameter':>12} {'df/dp (autograd)':>18} {'df/dp (central FD)':>20} "
          f"{'rel diff':>10}")
    print("  " + "-" * 62)
    out: Dict[str, Dict[str, float]] = {}
    for name, step in steps.items():
        plus = evaluate(**{name: nominal[name] + step})
        minus = evaluate(**{name: nominal[name] - step})
        fd = (plus - minus) / (2.0 * step)
        rel = abs(grad[name] - fd) / max(abs(fd), 1e-300)
        out[name] = dict(autograd=grad[name], fd=fd, rel_diff=rel,
                         log_sensitivity=grad[name] * nominal[name] / f0,
                         log_exact=exact_log[name])
        print(f"{name:>12} {grad[name]:18.6e} {fd:20.6e} {rel:10.2e}")

    print("\n  as dimensionless log-sensitivities  dln(f)/dln(p):")
    print(f"{'parameter':>12} {'FEM':>14} {'exact (ideal CPW)':>20}")
    print("  " + "-" * 46)
    for name in ("length", "eps_r", "trace_width", "gap"):
        print(f"{name:>12} {out[name]['log_sensitivity']:14.6f} "
              f"{exact_log[name]:20.6f}")
    print("  w and s are exactly zero for an ideal CPW: eps_eff = (1+eps_r)/2 is\n"
          "  independent of the cross-section, so (w, s) sets Z0 and the length\n"
          "  sets f, independently. What is left here is the finite shield box.")
    return out


# --------------------------------------------------------------------------- #
# 6. Gradient-based design: hit a target impedance
# --------------------------------------------------------------------------- #
def design_for_impedance(mesh: Mesh, cpw: CPW, target_Z0: float = 50.0,
                         *, tol: float = 1e-4, max_iter: int = 8) -> Dict:
    r"""Solve :math:`Z_0(s) = Z_\text{target}` for the gap by Newton's method.

    One extraction per iteration supplies both the residual and its exact
    derivative, so this converges in a couple of steps — the payoff of keeping the
    solve differentiable instead of finite-differencing a black box.
    """
    gap = torch.tensor(cpw.gap, dtype=torch.float64)
    a = torch.tensor(cpw.a, dtype=torch.float64)
    history = []
    print(f"\ngradient-based design: gap for Z0 = {target_Z0:g} ohm "
          f"at w = {cpw.trace_width * 1e6:g} um")
    print(f"{'iter':>5} {'gap [um]':>12} {'Z0 [ohm]':>12} {'residual':>12}")
    print("  " + "-" * 44)
    for iteration in range(max_iter):
        gap = gap.detach().requires_grad_(True)
        line, _, _ = extract(mesh, cpw, a=a, b=a + gap)
        Z0 = line.Z0
        residual = Z0 - target_Z0
        gap_now, Z0_now = float(gap.detach()), float(Z0.detach())
        history.append((gap_now, Z0_now))
        print(f"{iteration:5d} {gap_now * 1e6:12.5f} {Z0_now:12.5f} "
              f"{Z0_now - target_Z0:+12.3e}", flush=True)
        if abs(Z0_now - target_Z0) < tol:
            break
        (dZ0_dgap,) = torch.autograd.grad(Z0, gap)
        gap = gap.detach() - residual.detach() / dZ0_dgap

    final_gap = float(gap.detach())
    _, Z0_check, _ = cpw_analytic(cpw.trace_width, final_gap, cpw.eps_r)
    print(f"  converged gap = {final_gap * 1e6:.4f} um; the conformal map gives "
          f"Z0 = {Z0_check:.4f} ohm there\n  — off target by "
          f"{100 * (Z0_check - target_Z0) / target_Z0:+.3f} %, which is just the "
          f"FEM bias measured above,\n  not a failure of the Newton solve "
          f"(its own residual is {abs(history[-1][1] - target_Z0):.1e} ohm)")
    return dict(gap=final_gap, history=history)


# --------------------------------------------------------------------------- #
# 7. Figure
# --------------------------------------------------------------------------- #
def plot_cross_section(mesh: Mesh, cpw: CPW, points: torch.Tensor,
                       sens: Dict[str, Dict[str, float]],
                       save_path: str) -> None:
    """Potential + field magnitude near the conductors, and the sensitivity bars."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation

    signal, ground = conductor_masks(mesh, cpw)
    in_substrate = cell_centroids(mesh)[:, 1] < 0.0
    eps_cells = material_field(
        mesh, [(in_substrate, Material(eps_r=cpw.eps_r))])
    potential, _ = electrostatic_potential(
        mesh, signal_mask=signal, ground_mask=ground, eps_r=eps_cells,
        points=points)

    xy = points.detach().cpu().numpy() * 1e6
    tris = mesh.elements()[:, :3].cpu().numpy()
    tri = Triangulation(xy[:, 0], xy[:, 1], triangles=tris)
    phi = potential.detach().cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6),
                             gridspec_kw={"width_ratios": [1.35, 1]})

    ax = axes[0]
    limit = 2.2 * cpw.b * 1e6
    tc = ax.tripcolor(tri, phi, shading="gouraud", cmap="magma",
                      vmin=0.0, vmax=1.0, rasterized=True)
    ax.tricontour(tri, phi, levels=np.linspace(0.05, 0.95, 15),
                  colors="w", linewidths=0.4, alpha=0.55)
    ax.axhline(0.0, color="0.35", lw=0.6, ls=":")
    for sign in (-1, 1):
        ax.plot([sign * cpw.b * 1e6, sign * limit], [0, 0], color="#3ba3ec", lw=3.4,
                solid_capstyle="butt")
    ax.plot([-cpw.a * 1e6, cpw.a * 1e6], [0, 0], color="#ffd166", lw=3.4,
            solid_capstyle="butt")
    ax.text(0.0, -0.34 * limit, f"$\\varepsilon_r = {cpw.eps_r:g}$",
            ha="center", color="w", fontsize=10)
    ax.text(0.0, 0.34 * limit, "air", ha="center", color="w", fontsize=10)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_title(f"CPW cross-section: potential  "
                 f"(w = {cpw.trace_width * 1e6:g} µm, s = {cpw.gap * 1e6:g} µm)",
                 fontsize=11)
    fig.colorbar(tc, ax=ax, label="$\\varphi$ (V)", fraction=0.046)

    ax = axes[1]
    names = ["length", "eps_r", "gap", "trace_width"]
    labels = ["length $\\ell$", "$\\varepsilon_r$", "gap $s$", "trace width $w$"]
    values = [sens[n]["log_sensitivity"] for n in names]
    exact = [sens[n]["log_exact"] for n in names]
    y = np.arange(len(names))
    ax.barh(y, values, color="#5c7cfa", height=0.5, label="autograd (FEM)")
    ax.plot(exact, y, "d", color="#f08c00", ms=9, mec="0.15", mew=0.6,
            label="exact (ideal CPW)", zorder=5)
    for row, value in zip(y, values):
        if abs(value) < 1e-3:                       # sits on the axis: label right
            ax.text(0.06, row, f"{value:+.1e}", va="center", ha="left",
                    fontsize=9, color="0.15")
        else:
            ax.text(value - 0.03, row, f"{value:.4f}", va="center", ha="right",
                    fontsize=9, color="0.15")
    ax.set_yticks(y, labels)
    ax.axvline(0.0, color="0.3", lw=0.8)
    ax.set_xlim(-1.22, 0.42)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlabel("$\\partial \\ln f / \\partial \\ln p$")
    ax.set_title("autograd sensitivities of the resonance", fontsize=11)
    ax.legend(loc="upper left", fontsize=9, framealpha=0.9)
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(save_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved {save_path}", flush=True)


# --------------------------------------------------------------------------- #
# 8. run_demo / main
# --------------------------------------------------------------------------- #
def run_demo(*, cpw: Optional[CPW] = None, make_plot: bool = True,
             convergence: bool = False, design: bool = True,
             field_path: Optional[str] = None) -> Dict:
    """Full walkthrough: validate, resonate, differentiate, design."""
    torch.set_default_dtype(torch.float64)
    cpw = cpw or CPW()

    mesh = build_mesh(cpw)
    print(f"cross-section mesh: {mesh.n_points} nodes, "
          f"{mesh.elements().shape[0]} {mesh.default_element_type} cells; "
          f"shield box {cpw.box * 1e6:.0f} µm, finest edge "
          f"{cpw.b / cpw.mesh_refine * 1e9:.1f} nm", flush=True)

    result = resonance(mesh, cpw)
    line = result["line"]
    errors = report_validation(cpw, line)

    label = {"half": "λ/2", "quarter": "λ/4"}[cpw.mode]
    print(f"\nresonator: {label}, length {cpw.length * 1e3:g} mm, "
          f"harmonic n = {cpw.harmonic}")
    print(f"  phase velocity   v_p = {float(line.v_phase) / 2.99792458e8:.5f} c0")
    print(f"  resonance        f_{cpw.harmonic} = "
          f"{float(result['frequency']) / 1e9:.6f} GHz")
    print(f"  substrate energy participation  p = "
          f"{float(result['participation']):.4f}")
    print(f"  internal Q from tan_delta = {cpw.tan_delta:g}:  "
          f"Q_i = {float(result['Q_internal']):.3e}")

    if convergence:
        convergence_study(cpw)

    sens = sensitivities(mesh, cpw)

    design_result = None
    if design:
        design_result = design_for_impedance(mesh, cpw)

    if make_plot:
        _, _, points = extract(mesh, cpw)
        plot_cross_section(mesh, cpw, points, sens,
                           field_path or str(HERE / "cpw_resonator.png"))

    return dict(mesh=mesh, errors=errors, sensitivities=sens,
                design=design_result, **result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-width-um", type=float, default=10.0)
    parser.add_argument("--gap-um", type=float, default=5.0)
    parser.add_argument("--eps-r", type=float, default=11.45,
                        help="substrate permittivity (11.45 = Si, 10.06 = sapphire)")
    parser.add_argument("--tan-delta", type=float, default=1e-6)
    parser.add_argument("--length-mm", type=float, default=8.0)
    parser.add_argument("--harmonic", type=int, default=1)
    parser.add_argument("--mode", choices=("half", "quarter"), default="half")
    parser.add_argument("--order", type=int, default=2, choices=(1, 2))
    parser.add_argument("--mesh-refine", type=float, default=300.0)
    parser.add_argument("--box-factor", type=float, default=60.0)
    parser.add_argument("--convergence", action="store_true",
                        help="also run the mesh-convergence study")
    parser.add_argument("--no-design", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    cpw = CPW(trace_width=args.trace_width_um * 1e-6, gap=args.gap_um * 1e-6,
              eps_r=args.eps_r, tan_delta=args.tan_delta,
              length=args.length_mm * 1e-3, harmonic=args.harmonic,
              mode=args.mode, order=args.order,
              mesh_refine=args.mesh_refine, box_factor=args.box_factor)
    run_demo(cpw=cpw, make_plot=not args.no_plot, convergence=args.convergence,
             design=not args.no_design, field_path=args.output)


if __name__ == "__main__":
    main()
