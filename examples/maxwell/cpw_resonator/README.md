# Coplanar-Waveguide Resonator — Differentiable Quasi-TEM Extraction

A superconducting CPW resonator is a length of coplanar waveguide — a centre
trace of width \(w\) flanked by two ground planes across gaps \(s\), patterned
on a silicon or sapphire substrate — that is a half wavelength long at its
fundamental mode. This example extracts its per-unit-length parameters, its
resonance frequency, its internal \(Q\), and the **exact gradients** of all of
them, from a 2D cross-section.

```bash
python examples/maxwell/cpw_resonator/cpw_resonator.py
python examples/maxwell/cpw_resonator/cpw_resonator.py --convergence
python examples/maxwell/cpw_resonator/cpw_resonator.py --eps-r 10.06 --gap-um 6
```

## Why a 2D cross-section

An 8 mm resonator with 5 µm gaps spans three decades of length scale, and the
field at a conductor edge has an inverse-square-root singularity on top of that.
Meshing the whole structure in 3D is not the right tool.

What it *is* is a **quasi-TEM** line: below the onset of higher-order modes the
fundamental's cross-sectional fields are those of a 2D electrostatic problem. So
one solves

$$
\nabla\cdot(\varepsilon_r\nabla\varphi) = 0,
\qquad
\varphi = 1 \text{ on the trace},
\quad
\varphi = 0 \text{ on the grounds},
$$

and reads the capacitance per unit length off the stored energy,

$$
C = \frac{2W}{V^2} = \boldsymbol\varphi^\top \mathbf K_\varepsilon\,\boldsymbol\varphi .
$$

The magnetic problem of a quasi-TEM line has the *same* field pattern as the
**vacuum** electric problem, so the inductance follows from a second solve with
the dielectric removed — no separate magnetostatic solve:

$$
L = \frac{1}{c_0^2\,C_\text{vac}},
\qquad
\varepsilon_\text{eff} = \frac{C}{C_\text{vac}},
\qquad
Z_0 = \sqrt{L/C},
\qquad
v_p = \frac{1}{\sqrt{LC}},
$$

and the half-wave resonance of a length \(\ell\) is \(f_n = n\,v_p/(2\ell)\).

## Geometry and mesh

The cross-section is a substrate below \(y = 0\) and air above, both truncated by
a grounded shield box. The conductors are **zero-thickness** node sets on the
\(y = 0\) interface, which is also how the analytic reference is posed.

Two meshing details do the heavy lifting:

- The interface is built from **five shared line segments** — left ground, left
  gap, trace, right gap, right ground — so both surfaces mesh conformally onto it
  and there are nodes exactly at \(\pm a\) and \(\pm b = \pm(a + s)\).
- The size field is **self-similar**, \(h(r) = \mathrm{clip}(\alpha r, h_\min,
  h_\max)\) with \(r\) the distance to the nearest conductor edge. A field with a
  power-law singularity at a corner and a slow logarithmic tail needs the element
  size to track the distance over the whole range; a single fixed refinement band
  either misses the edge or floods the box.

Physical groups are declared and the mesh is read with `reorder=True`, because
Gmsh's second-order node ordering differs from TensorMesh's internal one. Skip
either and an order-2 mesh silently assembles the wrong basis.

## Validation

Wen's conformal-mapping solution is *exact* for zero-thickness conductors on a
semi-infinite substrate. Half the field lines run in the substrate and half in
the air, so

$$
\varepsilon_\text{eff} = \frac{1 + \varepsilon_r}{2},
\qquad
Z_0 = \frac{30\pi}{\sqrt{\varepsilon_\text{eff}}}\,\frac{K(k')}{K(k)},
\qquad
k = \frac{w}{w + 2s},
\quad k' = \sqrt{1 - k^2},
$$

available as `tensormesh.em.cpw_analytic`. At the defaults (10 µm trace, 5 µm
gaps, \(\varepsilon_r = 11.45\), order-2 mesh, 18 k nodes, ~1 s):

| quantity | FEM | conformal map | error |
| --- | --- | --- | --- |
| \(\varepsilon_\text{eff}\) | 6.22498 | 6.22500 | −0.0004 % |
| \(Z_0\) | 48.260 Ω | 48.324 Ω | −0.132 % |
| \(C\) | 172.448 pF/m | 172.222 pF/m | +0.132 % |
| \(L\) | 401.640 nH/m | 402.170 nH/m | −0.132 % |

`--convergence` shows both quantities tightening monotonically as the conductor
edges are resolved. Note that \(\varepsilon_\text{eff}\) — the quantity that sets
the frequency — is converged from the coarsest mesh, while \(Z_0\) carries the
edge-singularity error; the resonance frequency is therefore the *better*
converged output, not the worse one.

The resulting resonator, at 8 mm:

```
resonator: λ/2, length 8 mm, harmonic n = 1
  phase velocity   v_p = 0.40080 c0
  resonance        f_1 = 7.509860 GHz
  substrate energy participation  p = 0.9197
  internal Q from tan_delta = 1e-06:  Q_i = 1.087e+06
```

The **energy-participation ratio** \(p\) is the fraction of the electric energy
stored in the substrate; it converts a material loss tangent into a resonator
loss, \(1/Q = \sum_i p_i \tan\delta_i\). It is the number superconducting-circuit
designers run a commercial field solver to get.

## Differentiability

Geometric parameters enter through a differentiable **piecewise-linear warp** of
the node coordinates, which moves the conductor edges from their nominal
positions \((a_0, b_0)\) to \((a, b)\):

$$
|x| \in [0, a_0] \mapsto |x|\frac{a}{a_0},
\quad
[a_0, b_0] \mapsto a + (|x| - a_0)\frac{b-a}{b_0-a_0},
\quad
[b_0, W] \mapsto b + (|x| - b_0)\frac{W-b}{W-b_0},
$$

odd in \(x\), with \(y\) untouched. It is continuous and monotone (no element
inverts) and maps the nominal edges *exactly* onto the new ones, so the warped
mesh still conforms to the geometry it represents. Because it is plain torch
arithmetic, `f.backward()` gives true shape derivatives of the FEM solution — no
re-meshing per parameter.

Four sensitivities come out of one backward pass, and all four have closed forms
to check against:

| parameter | \(\partial\ln f/\partial\ln p\) (FEM) | exact |
| --- | --- | --- |
| length \(\ell\) | −1.000000 | −1 |
| \(\varepsilon_r\) | −0.459839 | \(-\tfrac12\varepsilon_r/(1+\varepsilon_r)\) = −0.459839 |
| trace width \(w\) | −2 × 10⁻⁶ | 0 |
| gap \(s\) | −1 × 10⁻⁶ | 0 |

The zeros are the structural fact that makes CPW design tractable: on a
semi-infinite substrate \(\varepsilon_\text{eff}\) depends on neither \(w\) nor
\(s\), only on their ratio through \(Z_0\). So the cross-section sets the
impedance and the length sets the frequency, **independently**. What survives in
the FEM numbers is the residual from the finite shield box.

The script also checks every derivative against a central finite difference
evaluated through the same warp, agreeing to 1 × 10⁻¹⁰ for the material and
length derivatives and 3 × 10⁻⁵ for the shape ones.

## Gradient-based design

Because \(Z_0(s)\) is differentiable, solving \(Z_0(s) = 50\ \Omega\) is Newton's
method with one extraction per iteration:

```
 iter     gap [um]     Z0 [ohm]     residual
    0      5.00000     48.26021   -1.740e+00
    1      5.62573     49.93094   -6.906e-02
    2      5.65265     49.99989   -1.131e-04
    3      5.65269     50.00000   -3.043e-10
```

Four solves, quadratic convergence, no finite-difference probing of a black box.

## Output

`cpw_resonator.png` — the cross-section potential with equipotential contours
(the field crowding into the high-permittivity substrate is visible), beside the
autograd sensitivities against their closed forms.

## Limitations

- **Zero-thickness conductors.** Real films are 100–200 nm thick, which lowers
  \(Z_0\) by a percent or two. Modelling it needs the conductor drawn as a body.
- **Quasi-TEM.** Valid below the onset of higher-order and substrate modes; for a
  µm-scale CPW that is far above any resonator frequency of interest.
- **Kinetic inductance** is available as a lumped per-unit-length addition
  (`line_parameters(..., kinetic_inductance=...)`), not derived from a
  superconducting surface-impedance model.
