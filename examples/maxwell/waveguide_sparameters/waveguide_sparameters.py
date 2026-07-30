r"""Driven N-port S-parameters on TensorMesh — HFSS "Driven Terminal".

Excites each port of a structure in turn, solves the time-harmonic vector wave
equation, and reads off the scattering matrix — for any number of ports, over a
frequency sweep, differentiably.

The structures here are rectangular waveguide (WR-90, 22.86 x 10.16 mm, X-band)
because that is where exact references live:

1. **A straight section, 2 ports.** :math:`S_{21} = e^{-i\beta L}` and
   :math:`S_{11} = 0` *exactly*, with :math:`\beta` the analytic TE\ :sub:`10`
   propagation constant. This pins magnitude, phase, and the whole normalisation
   chain at once, and the error converges under refinement.
2. **A shorted section, 1 port.** :math:`S_{11} = -e^{-2i\beta L}` exactly.
   A one-port check that the reflected phase reference is at the port plane.
3. **A tee junction, 3 ports.** No closed form, so it is validated on the
   properties any correct multiport must have: reciprocity
   (:math:`\mathbf S = \mathbf S^\top`), passivity, power conservation for a
   lossless structure, and the geometric symmetry :math:`S_{11}=S_{22}`,
   :math:`S_{31}=S_{32}`. Exported as Touchstone ``.s3p``.

The fourth section is the one worth reading even if you never touch waveguide.
A first-order port condition is matched to **one** mode, so higher-order modes
generated at a discontinuity are terminated wrongly if they reach a port before
decaying. That shows up as apparent loss in an ideal lossless model — and it does
*not* go away under mesh refinement, which makes it easy to misdiagnose.
:func:`port_setback_study` sweeps the port-to-junction distance in units of the
evanescent decay length and shows the power error falling from 2e-2 to 7e-5,
where it hits the discretisation floor.

Finally, gradients: :math:`\partial\angle S_{21}/\partial L = -\beta` and
:math:`\partial\angle S_{21}/\partial\varepsilon_r = -Lk_0^2/(2\beta)` are both
closed forms, and autograd through the complex solve reproduces them.

Workflow:  gmsh box/fuse -> TE10 ports -> assemble once -> one factorisation per
           frequency, all ports as one block RHS -> modal projection -> S

Run (env with torch + tensormesh + gmsh + scipy + matplotlib):
    python examples/maxwell/waveguide_sparameters/waveguide_sparameters.py
    python examples/maxwell/waveguide_sparameters/waveguide_sparameters.py --convergence
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(ROOT))

from tensormesh import Mesh
from tensormesh.em import (Material, SParameters, driven_terminal,
                           evanescent_decay_length, material_field,
                           rectangular_cutoff_frequency, rectangular_te10_port,
                           te10_propagation_constant)

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Guide:
    r"""A rectangular waveguide and the band to analyse it over.

    Fields
    ------
    width, height : cross-section :math:`a \times b` (m). WR-90 by default, whose
        TE\ :sub:`10` cutoff is 6.56 GHz and whose TE\ :sub:`20` cutoff — the top
        of the single-mode band — is 13.11 GHz.
    f_min, f_max, n_freq : the sweep. Kept below TE\ :sub:`20` cutoff so one
        :class:`~tensormesh.em.TerminalPort` per port is the whole story.
    mesh_size : target element edge (m). Resolve the *guide* wavelength: about 10
        second-order elements per :math:`\lambda_g` gives ~0.1 % phase error, and
        :math:`\lambda_g` is longer than :math:`\lambda_0`, not shorter.
    order : element order. **2** — see :mod:`tensormesh.em.curlcurl`.
    penalty : divergence-penalty weight.
    """

    width: float = 22.86e-3
    height: float = 10.16e-3
    f_min: float = 8.5e9
    f_max: float = 11.5e9
    n_freq: int = 13
    mesh_size: float = 4.5e-3
    order: int = 2
    penalty: float = 1.0

    @property
    def frequency(self) -> torch.Tensor:
        """The sweep, shape ``[n_freq]``."""
        return torch.linspace(self.f_min, self.f_max, self.n_freq,
                              dtype=torch.float64)

    @property
    def cutoff(self) -> float:
        """TE10 cutoff (Hz)."""
        return float(rectangular_cutoff_frequency(self.width, self.height, 1, 0))

    @property
    def cutoff_te20(self) -> float:
        """TE20 cutoff (Hz) — the single-mode band edge."""
        return float(rectangular_cutoff_frequency(self.width, self.height, 2, 0))

    @property
    def decay_length(self) -> float:
        """Worst-case (top-of-band) evanescent decay length of TE20 (m)."""
        return float(evanescent_decay_length(self.width, self.height, self.f_max))

    def guide_wavelength(self, frequency: float) -> float:
        """:math:`\\lambda_g = 2\\pi/\\beta` (m)."""
        beta = te10_propagation_constant(self.width, torch.tensor([frequency]))
        return float(2 * np.pi / beta[0].real)


# --------------------------------------------------------------------------- #
# 1. Meshes
# --------------------------------------------------------------------------- #
def _finish(gmsh, volumes, h: int, order: int, path: str) -> Mesh:
    """Common gmsh tail: physical group, uniform size, order, read back."""
    gmsh.model.occ.synchronize()
    gmsh.model.addPhysicalGroup(3, volumes, 1, "air")
    for option in ("Mesh.MeshSizeMin", "Mesh.MeshSizeMax"):
        gmsh.option.setNumber(option, h)
    gmsh.option.setNumber("Mesh.ElementOrder", order)
    gmsh.model.mesh.generate(3)
    gmsh.write(path)
    return path


def build_straight(guide: Guide, length: float,
                   mesh_size: Optional[float] = None,
                   path: Optional[str] = None) -> Mesh:
    """A plain box of guide, ``length`` long along z.

    Physical groups are declared and the mesh read with ``reorder=True``: Gmsh's
    second-order node ordering differs from TensorMesh's, and skipping either
    silently assembles the wrong basis on an order-2 mesh.
    """
    import gmsh

    path = path or str(HERE / "_straight.msh")
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        volume = gmsh.model.occ.addBox(0, 0, 0, guide.width, guide.height, length)
        _finish(gmsh, [volume], mesh_size or guide.mesh_size, guide.order, path)
    finally:
        gmsh.finalize()
    return Mesh.read(path, reorder=True).double()


def build_tee(guide: Guide, main_length: float, branch_length: float,
              mesh_size: Optional[float] = None,
              path: Optional[str] = None) -> Tuple[Mesh, float]:
    r"""A tee: main guide along z, branch leaving in +x from the middle.

    The branch has the same cross-section as the main guide, but rotated — its
    broad wall runs along **z**, so its TE\ :sub:`10` varies along z while the
    main guide's varies along x. That is why the two need different
    ``transverse_axis`` values in :func:`tee_ports`.

    Returns
    -------
    mesh : Mesh
    branch_origin : float
        ``z`` where the branch aperture starts, needed to phase the branch mode.
    """
    import gmsh

    path = path or str(HERE / "_tee.msh")
    branch_origin = 0.5 * (main_length - guide.width)
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ
        main = occ.addBox(0, 0, 0, guide.width, guide.height, main_length)
        branch = occ.addBox(guide.width, 0, branch_origin,
                            branch_length, guide.height, guide.width)
        fused, _ = occ.fuse([(3, main)], [(3, branch)])
        _finish(gmsh, [tag for _, tag in fused],
                mesh_size or guide.mesh_size, guide.order, path)
    finally:
        gmsh.finalize()
    return Mesh.read(path, reorder=True).double(), branch_origin


# --------------------------------------------------------------------------- #
# 2. Ports
# --------------------------------------------------------------------------- #
def straight_ports(mesh: Mesh, guide: Guide, length: float,
                   *, points: Optional[torch.Tensor] = None,
                   width: Optional[torch.Tensor] = None,
                   both: bool = True) -> List:
    """TE10 ports on the two z-faces (or just the input face if ``both=False``)."""
    reference = mesh.points[:, 2]
    tol = 1e-9 * max(length, guide.width)
    a = guide.width if width is None else width
    faces = [(reference.abs() < tol, "in")]
    if both:
        faces.append(((reference - length).abs() < tol, "out"))
    return [rectangular_te10_port(mesh, mask, width=a, transverse_axis=0,
                                  polarization_axis=1, name=name, points=points)
            for mask, name in faces]


def tee_ports(mesh: Mesh, guide: Guide, main_length: float,
              branch_length: float, branch_origin: float) -> List:
    """The three TE10 ports of the tee, in the order P1 (in), P2 (through), P3 (branch)."""
    x, z = mesh.points[:, 0], mesh.points[:, 2]
    tol = 1e-9 * main_length
    return [
        rectangular_te10_port(mesh, z.abs() < tol, width=guide.width,
                              transverse_axis=0, polarization_axis=1, name="P1"),
        rectangular_te10_port(mesh, (z - main_length).abs() < tol,
                              width=guide.width, transverse_axis=0,
                              polarization_axis=1, name="P2"),
        # the branch face is normal to x; its broad wall runs along z
        rectangular_te10_port(mesh, (x - (guide.width + branch_length)).abs() < tol,
                              width=guide.width, transverse_axis=2,
                              polarization_axis=1, origin=branch_origin,
                              name="P3"),
    ]


# --------------------------------------------------------------------------- #
# 3. Two-port straight section against the exact answer
# --------------------------------------------------------------------------- #
def validate_straight(guide: Guide, length: float = 40e-3) -> Dict:
    r"""Compare a straight section to :math:`S_{11}=0`, :math:`S_{21}=e^{-i\beta L}`."""
    mesh = build_straight(guide, length)
    ports = straight_ports(mesh, guide, length)
    frequency = torch.tensor([guide.f_min,
                              0.5 * (guide.f_min + guide.f_max),
                              guide.f_max], dtype=torch.float64)
    sp = driven_terminal(mesh, ports, frequency, penalty=guide.penalty)
    beta = te10_propagation_constant(guide.width, frequency)

    print(f"\nstraight section, {length * 1e3:g} mm, {mesh.n_points} nodes")
    print(f"{'f [GHz]':>9} {'|S11|':>11} {'|S21|':>10} {'phase err':>12} "
          f"{'of beta*L':>11} {'recip':>10}")
    print("  " + "-" * 68)
    rows = []
    for k in range(len(frequency)):
        exact = torch.exp(-1j * beta[k] * length)
        s21 = sp.S[k, 1, 0].detach()
        phase_error = float(torch.angle(s21 / exact))
        electrical = float(beta[k].real) * length
        rows.append(dict(frequency=float(frequency[k]),
                         s11=float(sp.S[k, 0, 0].detach().abs()),
                         s21=float(s21.abs()),
                         phase_error=phase_error,
                         relative=phase_error / electrical))
        print(f"{float(frequency[k]) / 1e9:9.3f} {rows[-1]['s11']:11.3e} "
              f"{rows[-1]['s21']:10.6f} {phase_error:+12.2e} "
              f"{100 * rows[-1]['relative']:+10.3f}% "
              f"{float(sp.reciprocity_error()[k]):10.1e}")
    print("  |S11| should be 0 and |S21| exactly 1: the section is matched and "
          "lossless.\n  Reciprocity is symmetric to machine precision because "
          "the operator is.")
    return dict(mesh=mesh, sp=sp, rows=rows, length=length)


def convergence_straight(guide: Guide, length: float = 40e-3,
                         sizes: Sequence[float] = (6e-3, 4.5e-3, 3.5e-3, 2.8e-3)
                         ) -> None:
    """Refine the mesh and watch the reflection floor and phase error fall."""
    frequency = torch.tensor([0.5 * (guide.f_min + guide.f_max)],
                             dtype=torch.float64)
    beta = te10_propagation_constant(guide.width, frequency)
    exact = torch.exp(-1j * beta[0] * length)
    lam_g = guide.guide_wavelength(float(frequency[0]))
    print(f"\nmesh convergence at {float(frequency[0]) / 1e9:g} GHz "
          f"(lambda_g = {lam_g * 1e3:.1f} mm)")
    print(f"{'h [mm]':>8} {'elem/lam_g':>11} {'nodes':>8} {'|S11|':>11} "
          f"{'1-|S21|':>11} {'phase err':>12}")
    print("  " + "-" * 66)
    for h in sizes:
        mesh = build_straight(guide, length, mesh_size=h,
                              path=str(HERE / "_convergence.msh"))
        sp = driven_terminal(mesh, straight_ports(mesh, guide, length),
                             frequency, penalty=guide.penalty)
        s21 = sp.S[0, 1, 0].detach()
        print(f"{h * 1e3:8.2f} {lam_g / h:11.1f} {mesh.n_points:8d} "
              f"{float(sp.S[0, 0, 0].detach().abs()):11.3e} "
              f"{1 - float(s21.abs()):11.3e} "
              f"{float(torch.angle(s21 / exact)):+12.2e}", flush=True)


# --------------------------------------------------------------------------- #
# 4. One-port shorted section
# --------------------------------------------------------------------------- #
def validate_short(guide: Guide, length: float = 30e-3) -> Dict:
    r"""A guide shorted by a PEC end wall: :math:`S_{11} = -e^{-2i\beta L}` exactly.

    Nothing extra is needed to make the far end a short — every boundary facet
    that is not part of a port is a perfect conductor by default, so declaring
    only the input port leaves the other end shorted.
    """
    mesh = build_straight(guide, length, path=str(HERE / "_short.msh"))
    ports = straight_ports(mesh, guide, length, both=False)
    frequency = torch.tensor([guide.f_min, guide.f_max], dtype=torch.float64)
    sp = driven_terminal(mesh, ports, frequency, penalty=guide.penalty)
    beta = te10_propagation_constant(guide.width, frequency)

    print(f"\nshorted section, {length * 1e3:g} mm, 1 port, {mesh.n_points} nodes")
    print(f"{'f [GHz]':>9} {'|S11|':>10} {'exact':>8} {'phase err':>12} {'|err|':>11}")
    print("  " + "-" * 54)
    for k in range(len(frequency)):
        exact = -torch.exp(-2j * beta[k] * length)
        s11 = sp.S[k, 0, 0].detach()
        print(f"{float(frequency[k]) / 1e9:9.3f} {float(s11.abs()):10.6f} "
              f"{1.0:8.1f} {float(torch.angle(s11 / exact)):+12.2e} "
              f"{float((s11 - exact).abs()):11.3e}")
    print("  A total short reflects everything: |S11| = 1 to solver accuracy, and "
          "the\n  phase is the round trip 2*beta*L plus the sign flip at the wall.")
    return dict(mesh=mesh, sp=sp)


# --------------------------------------------------------------------------- #
# 5. Three-port tee over the band
# --------------------------------------------------------------------------- #
def tee_sweep(guide: Guide, main_length: float = 100e-3,
              branch_length: float = 40e-3,
              *, touchstone: bool = True) -> Dict:
    """Solve the 3-port tee over the band and check every property it must have."""
    mesh, branch_origin = build_tee(guide, main_length, branch_length)
    ports = tee_ports(mesh, guide, main_length, branch_length, branch_origin)
    frequency = guide.frequency

    setback = 0.5 * (main_length - guide.width)
    print(f"\ntee junction: main {main_length * 1e3:g} mm, branch "
          f"{branch_length * 1e3:g} mm, {mesh.n_points} nodes")
    print(f"  ports sit {setback * 1e3:.1f} mm / {branch_length * 1e3:.1f} mm from "
          f"the junction = {setback / guide.decay_length:.1f} / "
          f"{branch_length / guide.decay_length:.1f} evanescent decay lengths "
          f"({guide.decay_length * 1e3:.2f} mm at {guide.f_max / 1e9:g} GHz)")
    sp = driven_terminal(mesh, ports, frequency, penalty=guide.penalty)

    S = sp.S.detach()
    print(f"\n{'f [GHz]':>9} {'|S11| dB':>10} {'|S21| dB':>10} {'|S31| dB':>10} "
          f"{'sum|Si1|^2':>11} {'recip':>9} {'S11-S22':>10} {'S31-S32':>10}")
    print("  " + "-" * 84)
    db = sp.db().detach()
    for k in range(len(frequency)):
        power = float((S[k, :, 0].abs() ** 2).sum())
        print(f"{float(frequency[k]) / 1e9:9.3f} {float(db[k, 0, 0]):10.3f} "
              f"{float(db[k, 1, 0]):10.3f} {float(db[k, 2, 0]):10.3f} "
              f"{power:11.6f} {float(sp.reciprocity_error()[k]):9.1e} "
              f"{float((S[k, 0, 0] - S[k, 1, 1]).abs()):10.1e} "
              f"{float((S[k, 2, 0] - S[k, 2, 1]).abs()):10.1e}")
    print(f"  reciprocity: max {float(sp.reciprocity_error().max()):.1e}   "
          f"passivity: max {float(sp.passivity().max()):.6f} (must be <= 1)   "
          f"power: max deviation {float((sp.unitarity_error()).max()):.1e}")
    print("  S11 = S22 and S31 = S32 are forced by the geometric symmetry of the "
          "tee\n  about its mid-plane; nothing in the solver knows that, so they "
          "are a real test.")

    path = None
    if touchstone:
        # Touchstone carries one reference impedance, and a waveguide port's wave
        # impedance is frequency dependent — renormalise to 50 ohm first, which is
        # exactly what a Driven Terminal setup reports.
        path = sp.renormalize(50.0).write_touchstone(
            str(HERE / "waveguide_tee.s3p"),
            comment="WR-90 tee junction, TensorMesh driven_terminal")
        print(f"\n  wrote {path}")
        wave_impedance = float(sp.port_impedance[sp.n_freq // 2, 0])
        print(f"  Note the renormalised numbers look badly mismatched: a WR-90 "
              f"TE10 port has a\n  wave impedance of ~{wave_impedance:.0f} ohm "
              "mid-band, so re-referencing it to 50 ohm is a\n  real impedance "
              "step, not a solver artefact. Compare S-parameters at the port's "
              "own\n  wave impedance (the un-renormalised `sp`) unless a 50 ohm "
              "reference is what you want.")
    return dict(mesh=mesh, sp=sp, touchstone=path,
                main_length=main_length, branch_length=branch_length)


# --------------------------------------------------------------------------- #
# 6. The port-setback study — why an ideal model can look lossy
# --------------------------------------------------------------------------- #
def port_setback_study(guide: Guide,
                       setbacks: Sequence[float] = (1.5, 3.0, 5.0, 7.0)) -> Dict:
    r"""Power-conservation error versus port distance from the junction.

    A first-order port condition terminates **one** mode. A junction also radiates
    higher-order modes; below cutoff they decay as :math:`e^{-\alpha\ell}`, but if
    a port is close enough that they still have amplitude there, the port absorbs
    them with the wrong coefficient. The symptom is a lossless structure that
    fails to conserve power — and because it is a *modelling* error, refining the
    mesh does not touch it.

    Sweeping the setback in units of the decay length separates the two: the error
    falls like :math:`e^{-2\alpha\ell}` (power goes as amplitude squared) while the
    S-parameters themselves stay put.
    """
    decay = guide.decay_length
    frequency = torch.tensor([guide.f_max], dtype=torch.float64)
    print(f"\nport setback study at {guide.f_max / 1e9:g} GHz "
          f"(TE20 decay length {decay * 1e3:.2f} mm)")
    print(f"{'setback':>9} {'main [mm]':>10} {'branch [mm]':>12} {'nodes':>8} "
          f"{'power err':>11} {'|S21|':>9} {'|S31|':>9}")
    print("  " + "-" * 74)
    rows = []
    for factor in setbacks:
        branch_length = factor * decay
        main_length = 2.0 * factor * decay + guide.width
        mesh, origin = build_tee(guide, main_length, branch_length,
                                 path=str(HERE / "_setback.msh"))
        ports = tee_ports(mesh, guide, main_length, branch_length, origin)
        sp = driven_terminal(mesh, ports, frequency, penalty=guide.penalty)
        S = sp.S[0].detach()
        error = abs(float((S[:, 0].abs() ** 2).sum()) - 1.0)
        rows.append(dict(setback=factor, error=error,
                         s21=float(S[1, 0].abs()), s31=float(S[2, 0].abs()),
                         nodes=mesh.n_points))
        print(f"{factor:9.1f} {main_length * 1e3:10.1f} {branch_length * 1e3:12.1f} "
              f"{mesh.n_points:8d} {error:11.2e} {rows[-1]['s21']:9.5f} "
              f"{rows[-1]['s31']:9.5f}", flush=True)
    floor = min(row["error"] for row in rows)
    print("  The transmission magnitudes barely move while the power error drops "
          "by orders\n  of magnitude — the setback fixes the *bookkeeping*, not "
          "the physics. The\n  fall stops once it reaches the discretisation "
          f"floor (~{floor:.0e} at this mesh\n  size); past that, refine the mesh "
          "rather than lengthening the arms. Use\n  "
          "SParameters.unitarity_error() as the standing check on a lossless "
          "model.")
    return dict(rows=rows, decay_length=decay, floor=floor)


# --------------------------------------------------------------------------- #
# 7. Gradients
# --------------------------------------------------------------------------- #
def sensitivities(guide: Guide, length: float = 40e-3) -> Dict:
    r"""``d(angle S21)/dL`` and ``d(angle S21)/d(eps_r)`` against closed forms.

    Since :math:`\angle S_{21} = -\beta L` with
    :math:`\beta = \sqrt{k_0^2\varepsilon_r - (\pi/a)^2}`,

    .. math::

        \frac{\partial \angle S_{21}}{\partial L} = -\beta ,
        \qquad
        \frac{\partial \angle S_{21}}{\partial \varepsilon_r}
            = -\frac{L k_0^2}{2\beta} .

    The length derivative is taken through a differentiable **stretch of the node
    coordinates**, so it is a true shape derivative of the discrete problem — no
    re-meshing. The finite-difference check re-evaluates the same mesh through the
    same stretch, isolating exactly what autograd returns.
    """
    mesh = build_straight(guide, length, path=str(HERE / "_sensitivity.msh"))
    frequency = torch.tensor([0.5 * (guide.f_min + guide.f_max)],
                             dtype=torch.float64)
    k0 = float(2 * np.pi * frequency[0] / 299_792_458.0)
    beta = float(te10_propagation_constant(guide.width, frequency)[0].real)

    def phase(stretch=None, eps_r=None) -> torch.Tensor:
        """angle(S21) with a live autograd graph in `stretch` and `eps_r`."""
        points = mesh.points
        if stretch is not None:
            points = torch.stack((points[:, 0], points[:, 1],
                                  points[:, 2] * stretch), dim=1)
        ports = straight_ports(mesh, guide, length, points=points)
        keywords = {}
        if eps_r is not None:
            keywords["eps_r"] = material_field(mesh, [], Material(eps_r=eps_r))
        sp = driven_terminal(mesh, ports, frequency, points=points,
                             penalty=guide.penalty, **keywords)
        return torch.angle(sp.S[0, 1, 0])

    out: Dict[str, Dict[str, float]] = {}
    print(f"\nsensitivities of angle(S21) at {float(frequency[0]) / 1e9:g} GHz")
    print(f"{'parameter':>12} {'autograd':>14} {'central FD':>14} "
          f"{'closed form':>14} {'vs FD':>9} {'vs exact':>10}")
    print("  " + "-" * 78)

    for name, nominal, exact, builder in (
            ("length", 1.0, -beta * length,
             lambda v: phase(stretch=v)),
            ("eps_r", 1.0, -length * k0 ** 2 / (2 * beta),
             lambda v: phase(eps_r=v)),
    ):
        variable = torch.tensor(nominal, dtype=torch.float64, requires_grad=True)
        (gradient,) = torch.autograd.grad(builder(variable), variable)
        step = 1e-5 * nominal
        forward = float(builder(torch.tensor(nominal + step, dtype=torch.float64)))
        backward = float(builder(torch.tensor(nominal - step, dtype=torch.float64)))
        fd = (forward - backward) / (2 * step)
        out[name] = dict(autograd=float(gradient), fd=fd, exact=exact)
        print(f"{name:>12} {float(gradient):14.6f} {fd:14.6f} {exact:14.6f} "
              f"{abs(float(gradient) - fd) / abs(fd):9.1e} "
              f"{abs(float(gradient) - exact) / abs(exact):10.1e}")
    print("  Agreement with FD is the autograd chain through the complex solve; "
          "the gap\n  to the closed form is the discretisation error in beta at "
          "this mesh size.")
    return out


# --------------------------------------------------------------------------- #
# 8. Figure
# --------------------------------------------------------------------------- #
def plot_summary(guide: Guide, tee: Dict, setback: Dict, save_path: str) -> None:
    """Tee response over the band, and the port-setback convergence."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sp: SParameters = tee["sp"]
    frequency = sp.frequency.detach().cpu().numpy() / 1e9
    db = sp.db().detach().cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.5))

    ax = axes[0]
    style = [((0, 0), "$|S_{11}|$ reflection", "#ef476f", "-"),
             ((1, 0), "$|S_{21}|$ through", "#118ab2", "-"),
             ((2, 0), "$|S_{31}|$ branch", "#06d6a0", "-"),
             ((2, 2), "$|S_{33}|$ branch refl.", "#8d6cab", "--")]
    for (i, j), label, colour, dash in style:
        ax.plot(frequency, db[:, i, j], dash, color=colour, lw=2, label=label)
    ax.axhline(10 * np.log10(0.5), color="0.55", lw=0.9, ls=":",
               label="equal split (-3 dB)")
    ax.set_xlabel("frequency (GHz)")
    ax.set_ylabel("magnitude (dB)")
    ax.set_title(f"WR-90 tee, 3-port S-parameters ({sp.n_ports} ports, "
                 f"{sp.n_freq} pts)", fontsize=11)
    ax.legend(fontsize=8.5, loc="lower left", ncols=2)
    ax.grid(alpha=0.25)

    ax = axes[1]
    factors = np.array([row["setback"] for row in setback["rows"]])
    errors = np.array([row["error"] for row in setback["rows"]])
    ax.semilogy(factors, errors, "o-", color="#f08c00", lw=2, ms=7,
                label="power-conservation error")
    reference = errors[0] * np.exp(-2.0 * (factors - factors[0]))
    ax.semilogy(factors, reference, "--", color="0.45", lw=1.4,
                label=r"$e^{-2\alpha\ell}$ trend")
    ax.axhline(setback["floor"], color="#118ab2", lw=1.2, ls=":",
               label="discretisation floor")
    for factor, error in zip(factors, errors):
        ax.annotate(f"{error:.0e}", (factor, error), textcoords="offset points",
                    xytext=(6, 6), fontsize=8, color="0.25")
    ax.set_xlabel(r"port setback / evanescent decay length $1/\alpha$")
    ax.set_ylabel(r"$\left|\sum_i |S_{i1}|^2 - 1\right|$")
    ax.set_title("Single-mode ports need room for higher modes to die",
                 fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25, which="both")

    fig.tight_layout()
    fig.savefig(save_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nsaved {save_path}")


# --------------------------------------------------------------------------- #
# 9. run_demo / main
# --------------------------------------------------------------------------- #
def run_demo(*, guide: Optional[Guide] = None, make_plot: bool = True,
             convergence: bool = False, setback: bool = True,
             gradients: bool = True, touchstone: bool = True,
             field_path: Optional[str] = None) -> Dict:
    """Validate, sweep the tee, study the setback, and check the gradients."""
    torch.set_default_dtype(torch.float64)
    guide = guide or Guide()

    print(f"WR-90-style guide {guide.width * 1e3:g} x {guide.height * 1e3:g} mm: "
          f"TE10 cutoff {guide.cutoff / 1e9:.3f} GHz, TE20 cutoff "
          f"{guide.cutoff_te20 / 1e9:.3f} GHz")
    print(f"sweep {guide.f_min / 1e9:g}-{guide.f_max / 1e9:g} GHz "
          f"({guide.n_freq} pts), single-mode throughout; order "
          f"{guide.order} mesh at h = {guide.mesh_size * 1e3:g} mm "
          f"= {guide.guide_wavelength(guide.f_max) / guide.mesh_size:.1f} "
          f"elements per lambda_g at the top of the band", flush=True)

    straight = validate_straight(guide)
    if convergence:
        convergence_straight(guide)
    short = validate_short(guide)
    tee = tee_sweep(guide, touchstone=touchstone)
    setback_result = port_setback_study(guide) if setback else None
    gradient_result = sensitivities(guide) if gradients else None

    if make_plot and setback_result is not None:
        plot_summary(guide, tee, setback_result,
                     field_path or str(HERE / "waveguide_sparameters.png"))

    return dict(guide=guide, straight=straight, short=short, tee=tee,
                setback=setback_result, gradients=gradient_result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width-mm", type=float, default=22.86)
    parser.add_argument("--height-mm", type=float, default=10.16)
    parser.add_argument("--f-min-ghz", type=float, default=8.5)
    parser.add_argument("--f-max-ghz", type=float, default=11.5)
    parser.add_argument("--n-freq", type=int, default=13)
    parser.add_argument("--mesh-size-mm", type=float, default=4.5)
    parser.add_argument("--order", type=int, default=2, choices=(1, 2))
    parser.add_argument("--penalty", type=float, default=1.0)
    parser.add_argument("--convergence", action="store_true",
                        help="also run the mesh-convergence study")
    parser.add_argument("--no-setback", action="store_true")
    parser.add_argument("--no-gradients", action="store_true")
    parser.add_argument("--no-touchstone", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    guide = Guide(width=args.width_mm * 1e-3, height=args.height_mm * 1e-3,
                  f_min=args.f_min_ghz * 1e9, f_max=args.f_max_ghz * 1e9,
                  n_freq=args.n_freq, mesh_size=args.mesh_size_mm * 1e-3,
                  order=args.order, penalty=args.penalty)
    run_demo(guide=guide, make_plot=not args.no_plot,
             convergence=args.convergence, setback=not args.no_setback,
             gradients=not args.no_gradients,
             touchstone=not args.no_touchstone, field_path=args.output)


if __name__ == "__main__":
    main()
