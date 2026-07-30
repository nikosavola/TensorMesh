# Driven N-Port S-Parameters — HFSS "Driven Terminal"

Excites each port of a structure in turn, solves the time-harmonic vector wave
equation, and reads off the scattering matrix — for **any number of ports**, over
a frequency sweep, differentiably.

```bash
python examples/maxwell/waveguide_sparameters/waveguide_sparameters.py
python examples/maxwell/waveguide_sparameters/waveguide_sparameters.py --convergence
python examples/maxwell/waveguide_sparameters/waveguide_sparameters.py --f-max-ghz 12 --n-freq 25
```

## The system

With the divergence-penalised curl-curl operator and a first-order modal port
condition on each port face, the problem at wavenumber \(k_0\) is

$$
\underbrace{\Big[\mathbf K_{\nabla\times}
                + s\,\mathbf S_{\nabla\cdot}
                - k_0^2\,\mathbf M_\varepsilon
                + \sum_p i k_0\frac{\eta_0}{Z_p}\mathbf B_p\Big]}_{\mathbf A(k_0)}
\mathbf x_j
= 2 i k_0\frac{\eta_0}{Z_j}\,\mathbf B_j\,\mathbf e_j ,
$$

where \(\mathbf B_p = \oint_{\Gamma_p}(\hat n\times u)\cdot(\hat n\times v)\,dS\)
is the port's tangential boundary matrix and \(\mathbf e_j\) is port \(j\)'s mode
profile. \(\mathbf A\) is complex **symmetric** (not Hermitian), which is why the
resulting S-matrix comes out reciprocal to machine precision rather than to
solver accuracy.

Because the port form factorises as \(\mathbf B_p = B^{\text{scalar}}_p \otimes
(\mathbf I - \hat n\hat n^\top)\) for a **planar** face, it needs only the
existing scalar boundary-mass assembler — and planarity is checked, not assumed.

Exciting port \(j\) with unit field amplitude, the outgoing amplitude at port
\(i\) is the modal overlap, and the power-normalised entry is

$$
a_{ij} = \frac{\langle \mathbf e_i, \mathbf B_i \mathbf x_j\rangle}
              {\langle \mathbf e_i, \mathbf B_i \mathbf e_i\rangle},
\qquad
S_{ij} = (a_{ij} - \delta_{ij})\sqrt{\frac{N_i/Z_i}{N_j/Z_j}},
\qquad
N_i = \oint_{\Gamma_i}|\mathbf e_i|^2\,dS .
$$

Only the port terms and the \(k_0^2\) weight depend on frequency, so
\(\mathbf K, \mathbf S, \mathbf M\) and every \(\mathbf B_p\) are assembled
**once** for the whole sweep, and each frequency costs one factorisation shared
by all port excitations (the right-hand sides go in as one block).

## Validation

Rectangular waveguide (WR-90, 22.86 × 10.16 mm) is used because that is where
exact references live.

**A straight section, 2 ports** — \(S_{11} = 0\) and \(S_{21} = e^{-i\beta L}\)
*exactly*. This pins magnitude, phase, and the whole normalisation chain at once:

| f (GHz) | \|S₁₁\| | \|S₂₁\| | phase error | of βL | reciprocity |
| --- | --- | --- | --- | --- | --- |
| 8.5 | 3.2e-04 | 0.999995 | +4.9e-03 | +0.109 % | 2e-16 |
| 10.0 | 5.0e-04 | 0.999985 | +8.8e-03 | +0.139 % | 8e-16 |
| 11.5 | 7.0e-04 | 0.999967 | +1.5e-02 | +0.191 % | 2e-16 |

and `--convergence` shows it converging cleanly:

| h (mm) | elem/λ_g | nodes | \|S₁₁\| | 1−\|S₂₁\| | phase error |
| --- | --- | --- | --- | --- | --- |
| 6.00 | 6.6 | 724 | 1.9e-04 | 9.3e-05 | +2.05e-02 |
| 4.50 | 8.8 | 1451 | 3.8e-04 | 1.5e-05 | +8.49e-03 |
| 3.50 | 11.3 | 2660 | 7.6e-05 | 7.0e-06 | +3.40e-03 |
| 2.80 | 14.2 | 4628 | 2.5e-05 | 1.9e-06 | +1.37e-03 |

**A shorted section, 1 port** — \(S_{11} = -e^{-2i\beta L}\) exactly. Nothing
extra is needed to make the far end a short: every boundary facet that is not
part of a port is a perfect conductor by default. \(|S_{11}| = 0.999997\).

**A tee junction, 3 ports** — no closed form, so it is checked on the properties
any correct multiport must have. Over 8.5–11.5 GHz: reciprocity ≤ 1.8e-15,
passivity 0.999998 (must be ≤ 1), power conservation to 1.5e-4, and the
geometric symmetries \(S_{11}=S_{22}\), \(S_{31}=S_{32}\) — which nothing in the
solver knows about — to ~1e-3. Exported as Touchstone `.s3p`.

## Single-mode ports need room — the part worth reading

A first-order port condition terminates **one** mode. A junction also radiates
higher-order modes; below cutoff they decay as \(e^{-\alpha\ell}\), but if a port
is close enough that they still have amplitude there, the port absorbs them with
the wrong coefficient. The symptom is a lossless structure that fails to conserve
power — and because it is a *modelling* error, **refining the mesh does not touch
it**:

| mesh | nodes | penalty | power error | \|S₂₁\| |
| --- | --- | --- | --- | --- |
| h = 3.2 mm | 6023 | 0 / 1 | 5.58e-02 / 5.50e-02 | 0.83691 / 0.83701 |
| h = 2.6 mm | 8769 | 0 / 1 | 5.58e-02 / 5.53e-02 | 0.83701 / 0.83711 |
| h = 2.1 mm | 15939 | 0 / 1 | 5.57e-02 / 5.54e-02 | 0.83718 / 0.83721 |

Flat in both the mesh size and the penalty. What actually fixes it is *distance*:

| setback / (1/α) | main (mm) | branch (mm) | power error |
| --- | --- | --- | --- |
| 1.5 | 45.6 | 11.4 | 2.4e-02 |
| 3.0 | 68.3 | 22.7 | 1.3e-03 |
| 5.0 | 98.6 | 37.8 | 7.2e-05 |
| 7.0 | 128.8 | 53.0 | 7.7e-05 |

The transmission magnitudes barely move (0.8645 → 0.8727) while the power error
drops by three orders of magnitude: the setback fixes the **bookkeeping**, not the
physics. The fall stops at the discretisation floor, past which refining the mesh
is the right move rather than lengthening the arms.

`evanescent_decay_length(a, b, f)` gives \(1/\alpha\) so this can be sized up
front — use the **top** of the sweep, where the decay length is longest — and
`SParameters.unitarity_error()` is the standing check on any lossless model.

## Differentiability

Two closed forms, since \(\angle S_{21} = -\beta L\) with
\(\beta = \sqrt{k_0^2\varepsilon_r - (\pi/a)^2}\):

| parameter | autograd | central FD | closed form | vs FD | vs exact |
| --- | --- | --- | --- | --- | --- |
| length | −6.302050 | −6.302050 | −6.329530 | 1.1e-11 | 4.3e-03 |
| \(\varepsilon_r\) | −5.535075 | −5.535075 | −5.551839 | 6.3e-11 | 3.0e-03 |

Agreement with FD at 1e-11 is the autograd chain through the **complex** sparse
solve; the residual gap to the closed form is the discretisation error in \(\beta\)
at this mesh size. The length derivative goes through a differentiable stretch of
the node coordinates, so it is a true shape derivative — no re-meshing.

Any scalar built from the S-matrix works as an objective: `sp.db()[k, 1, 0]` is
insertion loss in dB and is differentiable back to the geometry and materials.

## Output

- `waveguide_sparameters.png` — the tee's 3-port response over the band, and the
  port-setback convergence.
- `waveguide_tee.s3p` — Touchstone, renormalised to 50 Ω.

One caveat on that file: a WR-90 TE₁₀ port has a wave impedance of ~500 Ω
mid-band, so re-referencing to 50 Ω is a real impedance step and makes everything
look badly mismatched. That is physics, not a solver artefact — compare
S-parameters at the port's own wave impedance unless a 50 Ω reference is
specifically what you want. Touchstone v1.0 carries a single reference impedance,
which is why the renormalisation is required before writing.

## Limitations

- **One propagating mode per port**, and its profile must be supplied. There is
  no automatic 2D port eigensolve; a port carrying two propagating modes needs
  two `TerminalPort` objects with orthogonal profiles. Staying below the
  second mode's cutoff (`rectangular_cutoff_frequency(a, b, 2, 0)`) keeps this
  honest.
- **No multi-terminal decomposition** of a multiconductor port into per-conductor
  terminal voltages and currents.
- **Planar ports only** — checked, with a clear error otherwise.
- **Axis-aligned PEC walls** only, as elsewhere in `tensormesh.em`.
- **No conductor loss.** Walls are perfect conductors; dielectric loss works via
  a complex `eps_r`. A surface-impedance boundary is not implemented.
- **Order-2 meshes** for the vector solver, and resolve the *guide* wavelength
  \(\lambda_g\) (which is longer than \(\lambda_0\), not shorter).
