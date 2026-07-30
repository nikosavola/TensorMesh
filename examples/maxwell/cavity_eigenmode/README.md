# Full-Wave Cavity Eigenmode Analysis

Resonant frequencies, field patterns, and quality factors of a closed metal box
with no sources — the HFSS "Eigenmode" solution type — by solving the vector
curl-curl eigenproblem

$$
\nabla\times\!\left(\frac{1}{\mu_r}\nabla\times\mathbf E\right)
= k_0^2\,\varepsilon_r\,\mathbf E,
\qquad
\mathbf n\times\mathbf E = 0 \ \text{on the walls},
\qquad
f = \frac{c_0 k_0}{2\pi}.
$$

```bash
python examples/maxwell/cavity_eigenmode/cavity_eigenmode.py
python examples/maxwell/cavity_eigenmode/cavity_eigenmode.py --order 1   # see why order 2
python examples/maxwell/cavity_eigenmode/cavity_eigenmode.py --eps-r 4 --n-modes 8
```

## The formulation, and why it needs a penalty

TensorMesh ships continuous **nodal Lagrange** elements; H(curl)-conforming
Nédélec elements are roadmap item 5. A naive nodal discretisation of
\((\nabla\times\cdot,\nabla\times\cdot)\) has an enormous null space — every
gradient field is curl-free — and its spurious "vector-parasite" modes sit right
on top of the physical spectrum.

The classical remedy, used here, is to **regularise with a divergence penalty**:

$$
a(\mathbf E, \mathbf v) =
\int_\Omega \frac{1}{\mu_r}(\nabla\times\mathbf E)\cdot(\nabla\times\mathbf v)
\;+\; s\int_\Omega (\nabla\cdot\mathbf E)(\nabla\cdot\mathbf v)\,\mathrm d\Omega .
$$

Physical fields are divergence-free, so the penalty leaves them alone; the
gradient fields are not, and get pushed to \(s\lambda_\Delta\) — away from the
physical eigenvalues whenever \(s \neq 1\). That is why the default is
`penalty=2.0`: at \(s = 1\) the parasites land *exactly* on the physical
eigenvalues of a rectangular box, degenerate with them.

Whatever survives is then sorted by its **divergence content**,

$$
r = \frac{\mathbf E^\top \mathbf S \mathbf E}{\mathbf E^\top \mathbf K \mathbf E},
$$

which is small for a real mode and \(O(1)\) for a parasite. Every returned mode
carries its ratio, so the filter is auditable rather than a black box.

## Order 2 is not optional

| element order | error on the fundamental |
| --- | --- |
| 1 | 10–20 %, with spurious modes interleaved into the spectrum |
| 2 | < 0.3 %, degeneracies resolved, no spurious modes in range |

`--order 1` reproduces the bad case on purpose. A test
(`tests/em/test_eigenmode.py::test_order1_is_much_worse_than_order2`) pins this so
the order-2 guidance cannot quietly become stale.

## Validation

A rectangular box has an exactly known spectrum,

$$
f_{mnp} = \frac{c_0}{2\sqrt{\varepsilon_r\mu_r}}
          \sqrt{(m/a)^2 + (n/b)^2 + (p/d)^2},
$$

with at most one index zero, and a **doubly degenerate** mode (one TE, one TM)
whenever all three are nonzero — so the numerics must reproduce the
multiplicities, not just the frequencies. Available as
`tensormesh.em.rectangular_cavity_frequencies`.

On the default 50 × 35 × 25 mm box, order-2 tetrahedra, 2832 nodes:

```
    mode    (m,n,p)    FEM [GHz]   exact [GHz]     error   div ratio
       1    (1,1,0)     5.229966      5.227762   +0.042%    1.41e-04
       2    (1,0,1)     6.705678      6.703563   +0.032%    5.50e-05
       3    (0,1,1)     7.370225      7.368321   +0.026%    1.97e-05
       4    (2,1,0)     7.385645      7.368321   +0.235%    6.47e-04
       5    (1,1,1)     7.960087      7.954854   +0.066%    8.35e-05
       6    (1,1,1)     7.960405      7.954854   +0.070%    1.54e-04
  spurious candidates rejected by the divergence filter: 0
```

Modes 3 and 4 are the accidentally degenerate \((0,1,1)\) and \((2,1,0)\); modes 5
and 6 are the genuine \((1,1,1)\) doublet. Both pairs are found.

The **quality factor** is perturbational — the lossless mode shape with the loss
integrated over it, \(1/Q = \int\varepsilon_r\tan\delta|\mathbf E|^2 /
\int\varepsilon_r|\mathbf E|^2\). For a uniform fill that must come out to exactly
\(1/\tan\delta\) for every mode, and it does, to machine precision.

## Differentiability

The eigensolve runs on SciPy's shift-invert Lanczos (torch has no sparse
shift-invert eigensolver), so the eigenvectors come back as plain arrays. The
**frequency**, though, is recomputed in torch as the Rayleigh quotient

$$
k_0^2 = \frac{\mathbf E^\top \mathbf A\,\mathbf E}{\mathbf E^\top \mathbf M\,\mathbf E}
$$

with \(\mathbf E\) held fixed. Because the Rayleigh quotient is *stationary* at an
eigenvector, its derivative with the eigenvector frozen is exactly the derivative
of the eigenvalue — first-order perturbation theory — so no differentiation of the
eigensolver is required, and `frequency.backward()` is correct.

Checked against closed forms:

| parameter | \(\partial\ln f_1/\partial\ln p\) (FEM) | exact |
| --- | --- | --- |
| \(a\) | −0.328766 | −0.328582 |
| \(b\) | −0.670929 | −0.670575 |
| \(d\) | −0.000305 | 0 |
| \(\varepsilon_r\) | −0.500000 | −0.5 |

with \(\partial\ln f/\partial\ln a = -(c_0/2)^2 (m/a)^2/f^2\), and the three
geometric derivatives summing to **−1.00000000**: scaling the whole box scales
every wavelength with it, and that identity is satisfied to 8 decimals even though
the individual derivatives carry discretisation error.

## Output

- `cavity_eigenmode.png` — FEM vs analytic spectrum, and the sensitivity check.
- `cavity_modes.vtu` — the mode fields \(\mathbf E\) as point data. Open in
  ParaView and glyph `E_mode1` to see the \((1,1,0)\) pattern.

## Limitations

- **Axis-aligned PEC only.** `pec_mask` reduces \(\mathbf n\times\mathbf E = 0\)
  to a per-component Dirichlet mask, which is only valid on axis-aligned walls; a
  curved conductor raises `NotImplementedError` rather than silently solving the
  wrong problem. A general PEC surface needs rotated (constraint-operator)
  condensation.
- **No conductor loss.** \(Q\) accounts for dielectric loss only; wall loss needs
  a surface-impedance boundary.
- **Nodal, not Nédélec.** The divergence penalty plus a filter is a workaround for
  the missing H(curl) space, and it costs the order-2 requirement.
