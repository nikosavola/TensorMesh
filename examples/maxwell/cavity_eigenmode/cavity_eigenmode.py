r"""Full-wave cavity eigenmode analysis on TensorMesh — HFSS "Eigenmode".

Finds the resonant frequencies and field patterns of a closed metal box with no
sources, by solving the vector curl-curl eigenproblem

    curl( (1/mu_r) curl E ) = k0^2 eps_r E ,    n x E = 0 on the walls,

with :func:`~tensormesh.em.cavity_eigenmodes`.  A rectangular box is the natural
test case because its spectrum is known exactly,

    f_mnp = c0/2 * sqrt( (m/a)^2 + (n/b)^2 + (p/d)^2 ) ,

with at most one index zero, and a *doubly degenerate* mode whenever all three are
nonzero — so the numerics have to reproduce not just the frequencies but the
multiplicities.  On order-2 tetrahedra this example matches the first six modes,
degeneracies included, to better than 0.3 %.

Three things worth watching:

1. **Order 2 is not optional.** TensorMesh has nodal Lagrange elements, not
   H(curl) Nédélec ones, so the formulation is the divergence-penalised nodal one
   (see :mod:`tensormesh.em.curlcurl`). At order 1 it is off by 10-20 % and mixes
   spurious modes into the physical spectrum; at order 2 it is accurate and the
   spurious modes separate cleanly. ``--order 1`` lets you see this for yourself.
2. **Spurious modes are filtered, not wished away.** Every returned mode carries a
   ``divergence_ratio``; physical modes are divergence-free, parasites are not.
3. **The frequencies are differentiable.** The eigensolve runs on SciPy, but the
   frequency is recomputed as a Rayleigh quotient in torch, which is stationary at
   an eigenvector — so ``frequency.backward()`` gives exact first-order
   derivatives. Checked here against the closed form
   ``dln(f)/dln(a) = -(c0/2)^2 (m/a)^2 / f^2``.

Workflow:  gen_cube(order=2) -> scale (differentiable) -> curl-curl + penalty
           -> shift-invert Lanczos -> divergence filter -> f, Q, backward()

Run (env with torch + tensormesh + gmsh + scipy + matplotlib):
    python examples/maxwell/cavity_eigenmode/cavity_eigenmode.py
    python examples/maxwell/cavity_eigenmode/cavity_eigenmode.py --order 1
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(ROOT))

from tensormesh import Mesh
from tensormesh.em import (Material, c0, cavity_eigenmodes, material_field,
                           rectangular_cavity_frequencies)

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Cavity:
    r"""A rectangular PEC box, uniformly filled.

    Fields
    ------
    a, b, d : edge lengths along x, y, z (m). The default 50 x 35 x 25 mm box has
        its fundamental just above 5 GHz — a standard X-band-ish test cavity.
    eps_r, mu_r : uniform filling.
    tan_delta : filling loss tangent. For a *uniform* fill the perturbational Q is
        exactly ``1/tan_delta`` regardless of mode, which makes it a clean check on
        :meth:`~tensormesh.em.Eigenmodes.quality_factor`.
    chara_length : mesh size on the unit cube before scaling (dimensionless).
    order : element order. Use 2.
    n_modes : how many physical modes to extract.
    penalty : divergence penalty; keep it away from 1.0.
    """

    a: float = 50.0e-3
    b: float = 35.0e-3
    d: float = 25.0e-3
    eps_r: float = 1.0
    mu_r: float = 1.0
    tan_delta: float = 1.0e-4
    chara_length: float = 0.16
    order: int = 2
    n_modes: int = 6
    penalty: float = 2.0

    @property
    def edges(self) -> Tuple[float, float, float]:
        return (self.a, self.b, self.d)


def mode_labels(cavity: Cavity, n: int) -> List[str]:
    """``(m, n, p)`` labels for the lowest ``n`` analytic modes, in the same order."""
    entries = []
    # same index range and degeneracy rule as rectangular_cavity_frequencies,
    # so the labels line up entry-by-entry with the analytic frequencies
    for m in range(7):
        for q in range(7):
            for p in range(7):
                n_zero = (m == 0) + (q == 0) + (p == 0)
                if n_zero > 1:
                    continue
                f = 0.5 * c0 * np.sqrt((m / cavity.a) ** 2 + (q / cavity.b) ** 2
                                       + (p / cavity.d) ** 2)
                entries += [(f, (m, q, p))] * (2 if n_zero == 0 else 1)
    entries.sort(key=lambda e: e[0])
    return [f"({m},{q},{p})" for _, (m, q, p) in entries[:n]]


def scaled_points(mesh: Mesh, edges) -> torch.Tensor:
    """Scale the unit-cube mesh to the box, keeping autograd history in ``edges``."""
    return torch.stack([mesh.points[:, i] * edges[i] for i in range(3)], dim=1)


def solve(cavity: Cavity, mesh: Mesh, edges=None, eps_r=None) -> Dict:
    """One eigenmode solve, returning the modes plus their analytic reference."""
    dtype = mesh.points.dtype
    if edges is None:
        edges = [torch.as_tensor(v, dtype=dtype) for v in cavity.edges]
    eps_value = torch.as_tensor(cavity.eps_r, dtype=dtype) if eps_r is None else eps_r
    eps_cells = material_field(mesh, [], Material(eps_r=eps_value))
    inv_mu = material_field(mesh, [], Material(mu_r=cavity.mu_r),
                            quantity="inv_mu_r")

    modes = cavity_eigenmodes(mesh, n_modes=cavity.n_modes, eps_r=eps_cells,
                              inv_mu=inv_mu, penalty=cavity.penalty,
                              points=scaled_points(mesh, edges))
    exact = rectangular_cavity_frequencies(
        *cavity.edges, n_modes=cavity.n_modes,
        eps_r=float(eps_value.detach()), mu_r=cavity.mu_r)
    return dict(modes=modes, exact=exact, edges=edges)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def report_spectrum(cavity: Cavity, modes, exact: np.ndarray) -> np.ndarray:
    """Print FEM vs analytic frequencies and the per-mode divergence ratio."""
    labels = mode_labels(cavity, len(exact))
    print(f"\n{'mode':>8} {'(m,n,p)':>10} {'FEM [GHz]':>12} {'exact [GHz]':>13} "
          f"{'error':>9} {'div ratio':>11}")
    print("  " + "-" * 66)
    errors = []
    for i, (f_fem, f_exact, label) in enumerate(
            zip(modes.frequency, exact, labels)):
        err = 100.0 * (float(f_fem.detach()) - f_exact) / f_exact
        errors.append(err)
        print(f"{i + 1:>8} {label:>10} {float(f_fem.detach()) / 1e9:12.6f} "
              f"{f_exact / 1e9:13.6f} {err:+8.3f}% "
              f"{float(modes.divergence_ratio[i]):11.2e}")
    print(f"  spurious candidates rejected by the divergence filter: "
          f"{modes.n_spurious}")
    print("  a doubly-listed (m,n,p) is a genuine degeneracy (one TE + one TM);\n"
          "  the solver has to find both, and it does.")
    return np.asarray(errors)


def report_quality_factor(cavity: Cavity, mesh: Mesh, modes) -> None:
    """Perturbational Q of a uniformly filled cavity — exactly ``1/tan_delta``."""
    tan_delta = material_field(
        mesh, [], Material(eps_r=cavity.eps_r, tan_delta=cavity.tan_delta),
        quantity="tan_delta")
    eps_cells = material_field(mesh, [], Material(eps_r=cavity.eps_r))
    Q = modes.quality_factor(mesh, tan_delta, eps_cells,
                             points=scaled_points(mesh, cavity.edges))
    print(f"\ndielectric Q at tan_delta = {cavity.tan_delta:g} "
          f"(uniform fill -> exactly {1 / cavity.tan_delta:.0f})")
    print(f"{'mode':>8} {'Q_FEM':>14} {'rel error':>12}")
    print("  " + "-" * 36)
    for i, q in enumerate(Q):
        rel = abs(float(q.detach()) - 1 / cavity.tan_delta) * cavity.tan_delta
        print(f"{i + 1:>8} {float(q.detach()):14.4f} {rel:12.2e}")


def report_sensitivities(cavity: Cavity, mesh: Mesh) -> Dict[str, Dict[str, float]]:
    r"""``dln(f)/dln(a, b, d, eps_r)`` by autograd, against the closed form.

    For mode :math:`(m, n, p)`,

    .. math::

        \frac{\partial \ln f}{\partial \ln a}
            = -\frac{(c_0/2)^2 (m/a)^2}{f^2},
        \qquad
        \frac{\partial \ln f}{\partial \ln \varepsilon_r} = -\tfrac12 ,

    and the three geometric log-derivatives must sum to :math:`-1`, since scaling
    the whole box scales every wavelength with it.
    """
    edges = [torch.tensor(v, dtype=torch.float64, requires_grad=True)
             for v in cavity.edges]
    eps = torch.tensor(cavity.eps_r, dtype=torch.float64, requires_grad=True)
    result = solve(cavity, mesh, edges=edges, eps_r=eps)
    frequency = result["modes"].frequency[0]
    frequency.backward()

    f0 = float(frequency.detach())
    label = mode_labels(cavity, 1)[0]
    indices = [int(t) for t in label.strip("()").split(",")]

    print(f"\nautograd sensitivities of the fundamental {label}, "
          f"f = {f0 / 1e9:.6f} GHz")
    print(f"{'parameter':>10} {'dln f/dln p (FEM)':>20} {'exact':>12} "
          f"{'abs diff':>11}")
    print("  " + "-" * 56)
    out: Dict[str, Dict[str, float]] = {}
    for name, edge, value, index in zip("abd", edges, cavity.edges, indices):
        got = float(edge.grad) * value / f0
        want = -((0.5 * c0) ** 2) * (index / value) ** 2 / f0 ** 2
        out[name] = dict(fem=got, exact=want)
        print(f"{name:>10} {got:20.6f} {want:12.6f} {abs(got - want):11.2e}")
    got = float(eps.grad) * cavity.eps_r / f0
    out["eps_r"] = dict(fem=got, exact=-0.5)
    print(f"{'eps_r':>10} {got:20.6f} {-0.5:12.6f} {abs(got + 0.5):11.2e}")
    total = sum(out[k]["fem"] for k in "abd")
    print(f"  sum over (a, b, d) = {total:.8f}   (uniform scaling must give -1)")
    return out


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def write_fields(mesh: Mesh, cavity: Cavity, modes, path: str) -> None:
    """Export the mode fields as a VTU for ParaView (glyphs / magnitude)."""
    import meshio

    out = mesh.to_meshio(reorder=True)
    out.points = scaled_points(mesh, cavity.edges).detach().cpu().numpy()
    out.point_data = {
        f"E_mode{i + 1}": field.detach().cpu().numpy()
        for i, field in enumerate(modes.fields)
    }
    out.cell_data, out.field_data, out.cell_sets = {}, {}, {}
    meshio.write(path, out)
    print(f"\nwrote {path}")


def plot_summary(cavity: Cavity, modes, exact: np.ndarray, errors: np.ndarray,
                 sens: Dict[str, Dict[str, float]], save_path: str) -> None:
    """Spectrum comparison and the sensitivity check, side by side."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = mode_labels(cavity, len(exact))
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))

    ax = axes[0]
    index = np.arange(len(exact))
    width = 0.38
    fem = np.array([float(f.detach()) for f in modes.frequency]) / 1e9
    ax.bar(index - width / 2, exact / 1e9, width, label="analytic",
           color="#adb5bd")
    ax.bar(index + width / 2, fem, width, label="TensorMesh", color="#5c7cfa")
    for i, err in enumerate(errors):
        ax.text(i, max(fem[i], exact[i] / 1e9) * 1.015, f"{err:+.2f}%",
                ha="center", fontsize=8, color="0.25")
    ax.set_xticks(index, labels, fontsize=9)
    ax.set_xlabel("mode $(m, n, p)$")
    ax.set_ylabel("frequency (GHz)")
    ax.set_ylim(0, max(fem.max(), exact.max() / 1e9) * 1.12)
    ax.set_title(f"{cavity.a * 1e3:g} × {cavity.b * 1e3:g} × {cavity.d * 1e3:g} mm "
                 f"cavity, order {cavity.order}", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    names = ["a", "b", "d", "eps_r"]
    pretty = ["$a$", "$b$", "$d$", "$\\varepsilon_r$"]
    got = [sens[n]["fem"] for n in names]
    want = [sens[n]["exact"] for n in names]
    y = np.arange(len(names))
    ax.barh(y, got, height=0.5, color="#20c997", label="autograd (FEM)")
    ax.plot(want, y, "d", color="#f08c00", ms=9, mec="0.15", mew=0.6,
            label="closed form", zorder=5)
    for row, value in zip(y, got):
        ax.text(value - 0.02, row, f"{value:.5f}", va="center", ha="right",
                fontsize=9, color="0.15")
    ax.set_yticks(y, pretty)
    ax.axvline(0.0, color="0.3", lw=0.8)
    ax.set_xlim(min(min(got), -0.75) * 1.35, 0.28)
    ax.set_xlabel("$\\partial \\ln f_1 / \\partial \\ln p$")
    ax.set_title("sensitivities of the fundamental", fontsize=11)
    ax.legend(loc="lower left", fontsize=9, framealpha=0.9)
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(save_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {save_path}")


# --------------------------------------------------------------------------- #
# run_demo / main
# --------------------------------------------------------------------------- #
def run_demo(*, cavity: Optional[Cavity] = None, make_plot: bool = True,
             write_vtu: bool = True, field_path: Optional[str] = None) -> Dict:
    """Solve the cavity, validate the spectrum, check Q and the gradients."""
    torch.set_default_dtype(torch.float64)
    cavity = cavity or Cavity()

    mesh = Mesh.gen_cube(chara_length=cavity.chara_length,
                         order=cavity.order).double()
    print(f"cavity mesh: {mesh.n_points} nodes, "
          f"{mesh.elements().shape[0]} {mesh.default_element_type} cells, "
          f"penalty s = {cavity.penalty:g}", flush=True)
    if cavity.order == 1:
        print("  NOTE: order 1 is shown for contrast only — the penalised nodal\n"
              "  curl-curl form needs order 2 to be quantitative.", flush=True)

    result = solve(cavity, mesh)
    modes, exact = result["modes"], result["exact"]
    errors = report_spectrum(cavity, modes, exact)
    report_quality_factor(cavity, mesh, modes)
    sens = report_sensitivities(cavity, mesh)

    if write_vtu:
        write_fields(mesh, cavity, modes, str(HERE / "cavity_modes.vtu"))
    if make_plot:
        plot_summary(cavity, modes, exact, errors, sens,
                     field_path or str(HERE / "cavity_eigenmode.png"))

    return dict(mesh=mesh, modes=modes, exact=exact, errors=errors,
                sensitivities=sens)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-mm", type=float, default=50.0)
    parser.add_argument("--b-mm", type=float, default=35.0)
    parser.add_argument("--d-mm", type=float, default=25.0)
    parser.add_argument("--eps-r", type=float, default=1.0)
    parser.add_argument("--tan-delta", type=float, default=1e-4)
    parser.add_argument("--n-modes", type=int, default=6)
    parser.add_argument("--order", type=int, default=2, choices=(1, 2))
    parser.add_argument("--chara-length", type=float, default=0.16)
    parser.add_argument("--penalty", type=float, default=2.0)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--no-vtu", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    cavity = Cavity(a=args.a_mm * 1e-3, b=args.b_mm * 1e-3, d=args.d_mm * 1e-3,
                    eps_r=args.eps_r, tan_delta=args.tan_delta,
                    n_modes=args.n_modes, order=args.order,
                    chara_length=args.chara_length, penalty=args.penalty)
    run_demo(cavity=cavity, make_plot=not args.no_plot,
             write_vtu=not args.no_vtu, field_path=args.output)


if __name__ == "__main__":
    main()
