High-Frequency Electromagnetics
===============================

Two frequency-domain solution types, mirroring the two an HFSS user reaches
for most often, both built on :mod:`tensormesh.em` and both **differentiable
end to end**:

* **Eigenmode** — the resonances of a closed structure, from the vector
  curl-curl eigenproblem
  (``examples/maxwell/cavity_eigenmode/cavity_eigenmode.py``).
* **Quasi-TEM cross-section** — the per-unit-length parameters of a planar
  transmission line and the resonance of a length of it
  (``examples/maxwell/cpw_resonator/cpw_resonator.py``).

.. note::

   TensorMesh ships continuous **nodal Lagrange** elements; the
   H(curl)-conforming Nédélec edge elements that the curl-curl operator
   naturally lives on are :doc:`roadmap </index>` item 5. The 3D vector
   solver here therefore takes the same pragmatic route as the
   :doc:`magnetostatics example <maxwell>`: nodal spaces plus a **divergence
   penalty**, with the spurious modes that formulation admits filtered by
   their divergence content. It reproduces a rectangular cavity's analytic
   spectrum to well under 1 % — but only on **order-2** meshes.

   Driven-modal S-parameter extraction with wave ports is not implemented.
   The scalar port and absorbing-boundary operators in
   :mod:`tensormesh.operator` cover the Helmholtz (acoustic, 2D TE/TM) case —
   see :doc:`open_domain_wave`.


Eigenmode: a rectangular cavity
-------------------------------

The time-harmonic electric-field wave equation in a closed, source-free
structure is an eigenproblem for the free-space wavenumber
:math:`k_0 = \omega/c_0`:

.. math::

   \nabla\times\!\left(\frac{1}{\mu_r}\nabla\times\mathbf E\right)
   = k_0^2\,\varepsilon_r\,\mathbf E ,
   \qquad
   \mathbf n\times\mathbf E = 0 \ \text{on the PEC walls},
   \qquad
   f = \frac{c_0 k_0}{2\pi} .

Discretised on nodal Lagrange elements this operator has an enormous null
space — every gradient field is curl-free — so the discrete problem is
**regularised with a divergence penalty**:

.. math::

   a(\mathbf E, \mathbf v) =
     \int_\Omega \frac{1}{\mu_r}(\nabla\times\mathbf E)\cdot(\nabla\times\mathbf v)
     \;+\; s \int_\Omega (\nabla\cdot\mathbf E)(\nabla\cdot\mathbf v)\,\mathrm d\Omega .

Physical fields are divergence-free, so the penalty leaves them untouched;
the gradient fields are not, and move to :math:`s\lambda_\Delta` — off the
physical eigenvalues whenever :math:`s \neq 1`. Hence the default
``penalty=2.0``: at :math:`s = 1` the parasites land *exactly* on the
physical eigenvalues of a box. What survives is then sorted by its
divergence content
:math:`r = \mathbf E^\top\mathbf S\mathbf E / \mathbf E^\top\mathbf K\mathbf E`,
returned per mode so the filter is auditable.

.. code-block:: python

   from tensormesh import Mesh
   from tensormesh.em import cavity_eigenmodes, rectangular_cavity_frequencies

   mesh  = Mesh.gen_cube(chara_length=0.16, order=2).double()   # order 2!
   points = torch.stack([mesh.points[:, i] * edge[i] for i in range(3)], dim=1)
   modes = cavity_eigenmodes(mesh, n_modes=6, points=points)
   print(modes.frequency / 1e9)                                 # GHz

A rectangular box has an exactly known spectrum,

.. math::

   f_{mnp} = \frac{c_0}{2\sqrt{\varepsilon_r\mu_r}}
             \sqrt{(m/a)^2 + (n/b)^2 + (p/d)^2},

with at most one index zero, and a **doubly degenerate** mode (one TE, one
TM) whenever all three are nonzero — so the numerics have to reproduce the
multiplicities, not just the frequencies. On a 50 × 35 × 25 mm box with 2832
order-2 nodes:

.. list-table::
   :header-rows: 1
   :widths: 14 18 18 12 16

   * - :math:`(m,n,p)`
     - FEM (GHz)
     - exact (GHz)
     - error
     - div. ratio
   * - (1,1,0)
     - 5.229966
     - 5.227762
     - +0.042 %
     - 1.4e-04
   * - (1,0,1)
     - 6.705678
     - 6.703563
     - +0.032 %
     - 5.5e-05
   * - (0,1,1)
     - 7.370225
     - 7.368321
     - +0.026 %
     - 2.0e-05
   * - (2,1,0)
     - 7.385645
     - 7.368321
     - +0.235 %
     - 6.5e-04
   * - (1,1,1)
     - 7.960087
     - 7.954854
     - +0.066 %
     - 8.4e-05
   * - (1,1,1)
     - 7.960405
     - 7.954854
     - +0.070 %
     - 1.5e-04

Both the accidental degeneracy (rows 3–4) and the genuine :math:`(1,1,1)`
doublet (rows 5–6) are found, with no spurious mode surviving the filter.

At **order 1** the same formulation is off by 10–20 % and interleaves spurious
modes into the physical spectrum. This is not a tuning issue; it is why
``cavity_eigenmodes`` documents order 2 as a requirement.

The quality factor is perturbational — the lossless mode shape with the loss
integrated over it,

.. math::

   \frac{1}{Q} = \frac{\int \varepsilon_r \tan\delta\,|\mathbf E|^2}
                      {\int \varepsilon_r\,|\mathbf E|^2},

an energy-weighted average of the local loss tangent. For a uniform fill it
comes out to exactly :math:`1/\tan\delta` for every mode.


Quasi-TEM: a coplanar-waveguide resonator
-----------------------------------------

A superconducting CPW resonator is a length of coplanar waveguide — centre
trace of width :math:`w`, ground planes across gaps :math:`s`, on a silicon
or sapphire substrate — half a wavelength long at its fundamental. An 8 mm
resonator with 5 µm gaps spans three decades of length scale, and the field
at a conductor edge has an inverse-square-root singularity on top of that: 3D
meshing is the wrong tool.

It is instead a **quasi-TEM** line, whose cross-sectional fields are those of
a 2D electrostatic problem. Solve it twice on the same mesh — once with the
dielectric, once with everything replaced by vacuum — and read the
capacitance per unit length off the stored energy:

.. math::

   \nabla\cdot(\varepsilon_r \nabla \varphi) = 0, \qquad
   C = \frac{2W}{V^2} = \boldsymbol\varphi^\top \mathbf K_\varepsilon\,\boldsymbol\varphi .

The magnetic problem of a quasi-TEM line has the *same* field pattern as the
vacuum electric problem, so the inductance needs no separate magnetostatic
solve:

.. math::

   L = \frac{1}{c_0^2\,C_\text{vac}},
   \qquad
   \varepsilon_\text{eff} = \frac{C}{C_\text{vac}},
   \qquad
   Z_0 = \sqrt{L/C},
   \qquad
   v_p = \frac{1}{\sqrt{LC}},

and the half-wave resonance of a length :math:`\ell` is
:math:`f_n = n\,v_p/(2\ell)`.

.. code-block:: python

   from tensormesh.em import line_parameters, cpw_analytic

   line = line_parameters(mesh, signal_mask=trace, ground_mask=ground,
                          eps_r=eps_cells)
   print(line)                       # Z0, eps_eff, C, L, v_phase
   f0 = line.resonance_frequency(length=8e-3, mode="half")

Two modelling details carry the accuracy. Materials are assigned **per cell**
(:func:`~tensormesh.em.material_field`), so the permittivity jump at the
substrate surface stays a jump instead of being smeared over a layer of
nodes. And the mesh size field is **self-similar**,
:math:`h(r) = \mathrm{clip}(\alpha r, h_\text{min}, h_\text{max})` in the
distance :math:`r` to the nearest conductor edge — a field with a power-law
singularity at a corner and a slow logarithmic tail needs the element size to
track the distance over the whole range.

Wen's conformal-mapping solution (:func:`~tensormesh.em.cpw_analytic`) is
exact for zero-thickness conductors on a semi-infinite substrate:
:math:`\varepsilon_\text{eff} = (1+\varepsilon_r)/2` and
:math:`Z_0 = (30\pi/\sqrt{\varepsilon_\text{eff}})\,K(k')/K(k)` with
:math:`k = w/(w+2s)`. At 10 µm trace, 5 µm gaps,
:math:`\varepsilon_r = 11.45`, order 2, 18 k nodes, about a second:

.. list-table::
   :header-rows: 1
   :widths: 22 22 24 16

   * - quantity
     - FEM
     - conformal map
     - error
   * - :math:`\varepsilon_\text{eff}`
     - 6.22498
     - 6.22500
     - −0.0004 %
   * - :math:`Z_0`
     - 48.260 Ω
     - 48.324 Ω
     - −0.132 %
   * - :math:`C`
     - 172.448 pF/m
     - 172.222 pF/m
     - +0.132 %
   * - :math:`L`
     - 401.640 nH/m
     - 402.170 nH/m
     - −0.132 %

:math:`\varepsilon_\text{eff}` — the quantity that sets the frequency — is
converged from the coarsest mesh, while :math:`Z_0` carries the
edge-singularity error. The resonance frequency is therefore the better
converged output, not the worse one: 7.509860 GHz at 8 mm.

:func:`~tensormesh.em.energy_participation` gives the fraction of the
electric energy stored in a chosen region — 0.9197 in the substrate here.
That converts a material loss tangent into a resonator loss,
:math:`1/Q = \sum_i p_i \tan\delta_i`, and is the number
superconducting-circuit designers run a commercial field solver to get.


Differentiability
-----------------

Both examples get exact gradients from one ``backward()`` call, and both
check them against closed forms.

**Eigenmodes.** The eigensolve runs on SciPy's shift-invert Lanczos (torch has
no sparse shift-invert eigensolver), but the frequency is recomputed in torch
as the Rayleigh quotient

.. math::

   k_0^2 = \frac{\mathbf E^\top \mathbf A\,\mathbf E}
                {\mathbf E^\top \mathbf M\,\mathbf E}

with :math:`\mathbf E` held fixed. The Rayleigh quotient is *stationary* at an
eigenvector, so its derivative with the eigenvector frozen is exactly the
derivative of the eigenvalue — first-order perturbation theory. No
differentiation of the eigensolver is needed. The three geometric
log-derivatives of any cavity resonance sum to **−1.00000000** (scaling the
box scales every wavelength) even though each carries discretisation error,
and :math:`\partial\ln f/\partial\ln\varepsilon_r = -1/2` comes out exact.

**Transmission lines.** Geometric parameters enter through a differentiable
piecewise-linear **warp** of the node coordinates that moves the conductor
edges from their nominal positions to new ones. It is continuous and monotone
(no element inverts) and maps the nominal edges *exactly* onto the new ones,
so the warped mesh still conforms to the geometry it represents — giving true
shape derivatives with no re-meshing per parameter:

.. list-table::
   :header-rows: 1
   :widths: 26 26 26

   * - parameter
     - :math:`\partial\ln f/\partial\ln p` (FEM)
     - exact (ideal CPW)
   * - length :math:`\ell`
     - −1.000000
     - −1
   * - :math:`\varepsilon_r`
     - −0.459839
     - −0.459839
   * - trace width :math:`w`
     - −2e-06
     - 0
   * - gap :math:`s`
     - −1e-06
     - 0

The two zeros are the structural fact that makes CPW design tractable: on a
semi-infinite substrate :math:`\varepsilon_\text{eff}` depends on neither
:math:`w` nor :math:`s`, only on their ratio through :math:`Z_0`. So the
cross-section sets the impedance and the length sets the frequency,
independently — and the FEM recovers that decoupling to one part in
:math:`10^6`, the residual coming from the finite shield box.

Because :math:`Z_0(s)` is differentiable, hitting a target impedance is
Newton's method with one extraction per iteration:

.. code-block:: text

    iter     gap [um]     Z0 [ohm]     residual
       0      5.00000     48.26021   -1.740e+00
       1      5.62573     49.93094   -6.906e-02
       2      5.65265     49.99989   -1.131e-04
       3      5.65269     50.00000   -3.043e-10

Four solves, quadratic convergence, no finite-difference probing of a black
box. The same derivative would drive a full inverse-design loop.


Running the examples
--------------------

.. code-block:: bash

   python examples/maxwell/cpw_resonator/cpw_resonator.py
   python examples/maxwell/cpw_resonator/cpw_resonator.py --convergence
   python examples/maxwell/cavity_eigenmode/cavity_eigenmode.py
   python examples/maxwell/cavity_eigenmode/cavity_eigenmode.py --order 1

The CPW script writes ``cpw_resonator.png`` (cross-section potential and the
sensitivity check); the cavity script writes ``cavity_eigenmode.png`` and a
``cavity_modes.vtu`` with the mode fields for ParaView.


Limitations
-----------

* **Axis-aligned PEC only.** :func:`~tensormesh.em.pec_mask` reduces
  :math:`\mathbf n\times\mathbf E = 0` to a per-component Dirichlet mask,
  valid only on axis-aligned walls; a curved conductor raises
  ``NotImplementedError`` rather than silently solving the wrong problem.
* **Order-2 meshes for the 3D vector solver**, as above.
* **Zero-thickness conductors** in the quasi-TEM extraction — real films are
  100–200 nm thick, worth a percent or two on :math:`Z_0`.
* **Dielectric loss only.** Conductor loss needs a surface-impedance
  boundary; kinetic inductance is available as a lumped per-unit-length
  addition, not from a superconducting surface-impedance model.
