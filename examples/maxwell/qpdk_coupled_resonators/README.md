# Coupled CPW Resonators from `quantum-rf-pdk`

A notebook that takes a **real layout cell** from
[gdsfactory/quantum-rf-pdk](https://github.com/gdsfactory/quantum-rf-pdk) — the
`resonator_coupled` quarter-wave coplanar-waveguide resonator side-coupled to a
feedline — and simulates it with `tensormesh.em`, using both solution types an
HFSS user would reach for: **eigenmode** and **driven terminal**.

```bash
jupyter lab examples/maxwell/qpdk_coupled_resonators/qpdk_coupled_resonators.ipynb
```

- [`qpdk_coupled_resonators.ipynb`](qpdk_coupled_resonators.ipynb) — the analysis.
- [`qpdk_cpw.py`](qpdk_cpw.py) — cross-section meshing and multi-conductor
  extraction, kept out of the notebook so it reads as physics rather than
  plumbing. Nothing in it is notebook-specific except the CPW stack conventions.

The PDK ships its own HFSS notebooks (`hfss_eigenmode_resonator.ipynb`,
`hfss_q2d_cpw_impedance.ipynb`), so every number here has a reference: the PDK's
analytic `cpw_parameters` and `resonator_frequency` models, and Wen's
conformal-mapping CPW solution.

## What it shows

| section | solver | validated against |
| --- | --- | --- |
| 2 | geometry extraction | the PDK cell itself |
| 3 | quasi-TEM cross-section | Wen conformal mapping (0.002 % on `eps_eff`) |
| 4 | quasi-TEM, finite metal thickness | the PDK's Gupta thickness correction |
| 5 | resonator frequency + autograd sensitivities | the PDK's `resonator_frequency` model, closed forms |
| 6 | coupled-pair capacitance matrix | reciprocity, gap scaling, autograd vs finite differences |
| 7 | driven-terminal S-parameters | circuit-level, from FEM-extracted parameters |
| 8 | 3D full-wave eigenmode | **exact** on a TEM line; **does not yet work** on this CPW |

## Headline results

From the PDK's own cell (10 µm trace, 6 µm gaps, 200 nm metal on silicon
`eps_r = 11.45`, 4 mm long, 20 µm coupling gap over 200 µm):

| quantity | TensorMesh | reference | error |
| --- | --- | --- | --- |
| `eps_eff` | 6.22486 | 6.22500 (Wen, exact) | −0.002 % |
| `Z0` | 50.8715 Ω | 50.9375 Ω (Wen, exact) | −0.129 % |
| `C` | 163.595 pF/m | 163.385 pF/m | +0.129 % |
| quarter-wave `f₁` | 7.5099 GHz | 7.6081 GHz (PDK model) | −1.291 % |

The `f₁` gap is fully accounted for: the PDK model uses its thickness-corrected
`eps_eff = 6.065` while these are the zero-thickness numbers. A 13757-node,
6854-cell `triangle6` cross-section gets there in ~2 s.

**Coupled pair**, at the PDK's 20 µm gap (21113 nodes, three electrostatic
solves):

```
Maxwell capacitance matrix (pF/m)      CoupledLine
    163.3481    -5.0676                  Z_even = 52.580 ohm
     -5.0676   163.2221                  Z_odd  = 49.416 ohm
                                         k      = 0.03102
symmetry |C12 - C21| = 0.00e+00          C_m    = 5.0676 pF/m
```

`C_m` falls 9.52 → 1.82 pF/m as the gap opens 10 → 45 µm. Because a CPW pair
couples through `Z0` rather than through a velocity difference, the even and odd
modes share the same `eps_eff` to four figures — which is the correct behaviour
and a useful sanity check on the three-solve energy bookkeeping.

**The hanger notch**, from those extracted parameters: 7.4983160 GHz, pulled
−1546 ppm below the bare `f₁` by the 1.014 fF coupling, −7.92 dB deep, loaded
Q 3.36e5 against an internal Q of 4.03e5 set by the 0.9197 substrate energy
participation. Exported as Touchstone `.s2p`.

## Two things worth reading

### The PDK's thickness correction, half-confirmed

`cpw_parameters` applies a semi-empirical conductor-thickness correction (Gupta
*et al.* §7.3) because the metal is 200 nm thick. Cutting real 200 nm metal
volumes out of the mesh — so the conductor surfaces become genuine domain
boundaries — tests it directly:

| model | `eps_eff` | `Z0` (Ω) |
| --- | --- | --- |
| Wen, zero thickness (exact) | 6.2250 | 50.9375 |
| TensorMesh, zero thickness | 6.2249 | 50.8715 |
| PDK `cpw_parameters` (+ Gupta corr.) | 6.0652 | 49.3128 |
| TensorMesh, 200 nm metal | 6.0274 | 50.1882 |

The `eps_eff` shift agrees (PDK −2.57 %, FEM −3.17 %). The `Z0` shift has the
right sign but the closed form makes it about **twice as large** as the field
solver does — worth knowing before trusting either to better than a couple of
percent.

### Section 8 is a negative result, reported with its evidence

`cavity_eigenmodes` is validated to <0.25 % on a hollow rectangular cavity
(see [`../cavity_eigenmode/`](../cavity_eigenmode/)). It does **not** find the
quasi-TEM branch of this coplanar cross-section, and the notebook shows exactly
where the line falls.

**It is exact for a TEM line whose conductors bound the domain.** On a
parallel-plate resonator the exact standing wave's Rayleigh quotient is
`k0²` to 1e-5, and at `penalty=50` the solver returns it as the *lowest* mode
with a divergence ratio of 6.9e-8 and harmonics at `n²`. At the default
`penalty=2` the same mode is present at `k0²/k² = 1.0000` but **buried** among
gradient parasites with `O(1)` divergence ratios on both sides of it — so a
shift-invert solve spends its Krylov budget on them and a run with too few
candidates can return nothing physical. Hence a rule worth carrying away:
**TEM-carrying geometries want `penalty ~ 50`, not the default 2**, because a
closed cavity's parasites are naturally pushed up while an open- or
magnetic-walled structure's are not.

That fix is still not enough for a **coplanar** cross-section. Four independent
variations were run on a shielded 600 µm CPW section whose 2D-extracted `v_p`
predicts a 100 GHz half-wave fundamental:

| model | penalty | lowest mode found | vs. `v_p/2ℓ` |
| --- | --- | --- | --- |
| zero-thickness metal sheets | 2 | 1471 GHz | ×14.7 |
| zero-thickness metal sheets | 50 | 968 GHz | ×9.7 |
| 1 µm thick metal (real boundaries) | 50 | 1258 GHz | ×12.6 |
| homogeneous fill (no dielectric interface) | 1 | — | ×10.1 |

In every case the modes found are the **shield-box waveguide modes** (for the
60 µm box, a measured 2511 GHz against an analytic TE₁₀ cutoff of 2498 GHz) and
the quasi-TEM branch is simply **absent** from the discrete spectrum. Mesh,
penalty, metal thickness and dielectric interface were each varied on their own
and none recovers it.

So the boundary is:

- **works** — hollow waveguide and cavity modes (<0.25 %), and TEM lines whose
  conductors bound the domain (exact);
- **does not work yet** — the quasi-TEM branch of a coplanar, multi-conductor
  cross-section.

The fix is roadmap item 5, **H(curl) Nédélec edge elements**, which enforce
tangential continuity only and so permit the normal-field jump a coplanar
conductor edge demands. Until then the 2D quasi-TEM route is the right tool for
this geometry — and it is both more accurate and thousands of times cheaper.

## Differentiability

Every sensitivity comes from one backward pass, through the mesh coordinates and
the material field into the electrostatic solves:

| derivative | autograd | reference | agreement |
| --- | --- | --- | --- |
| `dln f₁ / dln length` | −1.000000 | −1 (exact) | exact |
| `dln f₁ / dln eps_r` | −0.459837 | −0.459839 (closed form) | 4e-6 |
| `dC_m / d eps_r` | +0.407037 pF/m | +0.407037 (central FD) | 1.2e-7 |

The last one flows through **all three** electrostatic solves and the energy
differences that build the capacitance matrix, so it exercises the whole chain.

## Environment

`qpdk` requires Python ≥ 3.12. On 3.11 it installs with

```bash
pip install gdsfactory==9.45.0 doroutes==0.3.0 'jax[cpu]' sax jaxellip 'pydantic<2.13'
pip install -e . --no-deps --ignore-requires-python   # in a quantum-rf-pdk clone
```

If `qpdk` is not importable the notebook falls back to its published
cross-section parameters and **every simulation section still runs** — only the
layout plot and the PDK's own analytic models are skipped.
[`../../../tests/em/test_qpdk_helpers.py`](../../../tests/em/test_qpdk_helpers.py)
covers `qpdk_cpw.py` on that fallback path, so the physics is tested without the
optional dependency.

## Limitations

- **Quasi-TEM.** Assumes the cross-section is small against a wavelength (true
  here by three orders of magnitude) and ignores radiation, meander bends and the
  resonator's open-end capacitance.
- **Perfect conductors.** The loss model is dielectric only, via the
  participation ratio; no surface impedance, no kinetic inductance in this
  notebook (`line_parameters` accepts it).
- **The notch is circuit-level** post-processing of FEM-extracted `(Z0, v_p, C_m)`,
  not a 3D driven solve of the coupler — see section 8 for why.
- **2D cross-sections are `triangle6`**; the 3D vector solver needs order-2
  meshes throughout.
