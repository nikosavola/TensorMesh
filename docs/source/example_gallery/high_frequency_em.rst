High-Frequency Electromagnetics
===============================

Three frequency-domain solution types, mirroring the ones an HFSS user reaches
for most often, all built on :mod:`tensormesh.em` and all **differentiable end
to end**:

* **Eigenmode** — the resonances of a closed structure, from the vector
  curl-curl eigenproblem
  (``examples/maxwell/cavity_eigenmode/cavity_eigenmode.py``).
* **Driven terminal** — the scattering matrix of an :math:`n`-port structure over
  a frequency sweep
  (``examples/maxwell/waveguide_sparameters/waveguide_sparameters.py``).
* **Quasi-TEM cross-section** — the per-unit-length parameters of a planar
  transmission line and the resonance of a length of it
  (``examples/maxwell/cpw_resonator/cpw_resonator.py``).

Plus one end-to-end case study that puts them together on a **real PDK layout**
— a ``resonator_coupled`` cell from `quantum-rf-pdk
<https://github.com/gdsfactory/quantum-rf-pdk>`__ — in
``examples/maxwell/qpdk_coupled_resonators/qpdk_coupled_resonators.ipynb``.

.. note::

   TensorMesh ships continuous **nodal Lagrange** elements; the
   H(curl)-conforming Nédélec edge elements that the curl-curl operator
   naturally lives on are :doc:`roadmap </index>` item 5. The 3D vector
   solver here therefore takes the same pragmatic route as the
   :doc:`magnetostatics example <maxwell>`: nodal spaces plus a **divergence
   penalty**, with the spurious modes that formulation admits filtered by
   their divergence content. It reproduces a rectangular cavity's analytic
   spectrum to well under 1 % — but only on **order-2** meshes.

   The driven solver takes **one propagating mode per port**, whose profile you
   supply; there is no automatic 2D port eigensolve and no multi-terminal
   decomposition of a multiconductor port. For the scalar (acoustic, 2D TE/TM)
   analogue see the port operators in :mod:`tensormesh.operator` and
   :doc:`open_domain_wave`.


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


Driven terminal: N-port S-parameters
------------------------------------

:func:`~tensormesh.em.driven_terminal` excites each port in turn and reads the
scattering matrix off the port faces. Any number of ports, any sweep:

.. code-block:: python

   from tensormesh.em import driven_terminal, rectangular_te10_port

   ports = [rectangular_te10_port(mesh, face_1, width=a, transverse_axis=0,
                                  polarization_axis=1, name="P1"),
            rectangular_te10_port(mesh, face_2, width=a, transverse_axis=0,
                                  polarization_axis=1, name="P2"),
            rectangular_te10_port(mesh, face_3, width=a, transverse_axis=2,
                                  polarization_axis=1, origin=z0, name="P3")]
   sp = driven_terminal(mesh, ports, torch.linspace(8.5e9, 11.5e9, 13))
   print(sp.db()[:, 1, 0])                      # insertion loss, dB
   sp.renormalize(50.0).write_touchstone("tee.s3p")

With the port condition of :mod:`tensormesh.em.ports` added to the penalised
curl-curl operator, the system at wavenumber :math:`k_0` is

.. math::

   \Big[\mathbf K_{\nabla\times} + s\,\mathbf S_{\nabla\cdot}
        - k_0^2\,\mathbf M_\varepsilon
        + \sum_p i k_0\tfrac{\eta_0}{Z_p}\mathbf B_p\Big]\mathbf x_j
   = 2 i k_0\tfrac{\eta_0}{Z_j}\,\mathbf B_j\,\mathbf e_j ,

with :math:`\mathbf B_p = \oint_{\Gamma_p}(\hat n\times u)\cdot(\hat n\times v)`
the port's tangential boundary matrix. That form **factorises** for a planar face
as the scalar boundary-mass matrix tensored with
:math:`\mathbf I - \hat n\hat n^\top`, which is why no new vector facet assembler
was needed — and why ports must be planar, a condition that is checked rather
than assumed. The operator is complex *symmetric*, so the resulting S-matrix
comes out reciprocal to **machine precision**, not merely to solver accuracy.

Only the port terms and the :math:`k_0^2` weight depend on frequency, so every
matrix is assembled once for the whole sweep and each frequency costs one
factorisation shared by all port excitations.

Exciting port :math:`j` with unit field amplitude, the outgoing amplitude at port
:math:`i` is the modal overlap, and the power-normalised entry is

.. math::

   a_{ij} = \frac{\langle\mathbf e_i, \mathbf B_i\mathbf x_j\rangle}
                 {\langle\mathbf e_i, \mathbf B_i\mathbf e_i\rangle},
   \qquad
   S_{ij} = (a_{ij} - \delta_{ij})\sqrt{\frac{N_i/Z_i}{N_j/Z_j}} ,
   \qquad N_i = \oint_{\Gamma_i}|\mathbf e_i|^2 .

The result is referenced to each port's own wave impedance;
:meth:`~tensormesh.em.SParameters.renormalize` re-references it to 50 Ω, which is
what HFSS reports for a Driven Terminal setup.
:class:`~tensormesh.em.SParameters` also provides the Z and Y matrices, the
reciprocity / passivity / unitarity diagnostics, and Touchstone ``.sNp`` export.

**Validation.** Rectangular waveguide is where the exact references live. A
matched straight section must give :math:`S_{11}=0` and
:math:`S_{21}=e^{-i\beta L}`:

.. list-table::
   :header-rows: 1
   :widths: 12 14 14 16 14 14

   * - f (GHz)
     - :math:`|S_{11}|`
     - :math:`|S_{21}|`
     - phase error
     - of :math:`\beta L`
     - reciprocity
   * - 8.5
     - 3.2e-04
     - 0.999995
     - +4.9e-03
     - +0.109 %
     - 2e-16
   * - 10.0
     - 5.0e-04
     - 0.999985
     - +8.8e-03
     - +0.139 %
     - 8e-16
   * - 11.5
     - 7.0e-04
     - 0.999967
     - +1.5e-02
     - +0.191 %
     - 2e-16

A PEC-shorted section gives :math:`S_{11}=-e^{-2i\beta L}` with
:math:`|S_{11}|=0.999997` — and needs no extra setup, since every boundary facet
that is not part of a port is a perfect conductor by default. A 3-port tee has no
closed form, so it is checked on what any correct multiport must satisfy:
reciprocity ≤ 1.8e-15, passivity 0.999998, power conservation to 1.5e-4, and the
geometric symmetries :math:`S_{11}=S_{22}`, :math:`S_{31}=S_{32}` to ~1e-3.

.. warning::

   **Single-mode ports need room.** A first-order port condition terminates *one*
   mode. A discontinuity also radiates higher-order modes; below cutoff they decay
   as :math:`e^{-\alpha\ell}`, but a port close enough to still see them absorbs
   them with the wrong coefficient. The symptom is a lossless structure that fails
   to conserve power — and it is a **modelling** error, so refining the mesh does
   not touch it:

   .. list-table::
      :header-rows: 1
      :widths: 22 14 20 20

      * - setback / :math:`(1/\alpha)`
        - nodes
        - power error
        - :math:`|S_{21}|`
      * - 1.5
        - 2405
        - 2.4e-02
        - 0.86452
      * - 3.0
        - 3689
        - 1.3e-03
        - 0.87243
      * - 5.0
        - 4565
        - 7.2e-05
        - 0.87267
      * - 7.0
        - 5672
        - 7.7e-05
        - 0.87227

   The transmission magnitude barely moves while the error drops three orders of
   magnitude: the setback fixes the *bookkeeping*. Size it with
   :func:`~tensormesh.em.evanescent_decay_length` (at the **top** of the sweep,
   where the decay length is longest) and keep
   :meth:`~tensormesh.em.SParameters.unitarity_error` as the standing check. The
   fall stops at the discretisation floor, past which refine the mesh instead.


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


A real PDK layout: coupled resonators from ``quantum-rf-pdk``
--------------------------------------------------------------

The notebook
``examples/maxwell/qpdk_coupled_resonators/qpdk_coupled_resonators.ipynb`` takes
the ``resonator_coupled`` cell straight from `quantum-rf-pdk
<https://github.com/gdsfactory/quantum-rf-pdk>`__ — a 4 mm quarter-wave CPW
resonator side-coupled to a feedline over 200 µm at a 20 µm gap — and runs it
through the machinery above. The PDK ships its own HFSS notebooks and analytic
``cpw_parameters`` / ``resonator_frequency`` models, so every number has a
reference.

Two things it adds beyond a single line.

**A multi-conductor capacitance matrix.** Three electrostatic solves on the same
coupled cross-section (both conductors driven together, then each alone) give the
Maxwell matrix, and from it the even/odd impedances and the coupling coefficient:

.. math::

   Z_\text{even/odd} = \sqrt{L_\text{even/odd}/C_\text{even/odd}},
   \qquad
   k = \frac{Z_\text{even} - Z_\text{odd}}{Z_\text{even} + Z_\text{odd}} .

At the PDK's 20 µm gap, on 21 k nodes: :math:`C = \begin{pmatrix} 163.348 &
-5.068 \\ -5.068 & 163.222\end{pmatrix}` pF/m symmetric to *exactly* zero,
:math:`Z_\text{even} = 52.580`, :math:`Z_\text{odd} = 49.416` Ω, :math:`k =
0.031`. The two modes share an :math:`\varepsilon_\text{eff}` to four figures,
because a CPW pair couples through :math:`Z_0` rather than through a velocity
difference. ``dC_m/d\varepsilon_r`` by autograd matches central differences to
1.2e-07 — through all three solves and the energy differences between them.

**A check on the PDK's own thickness correction.** ``cpw_parameters`` applies a
semi-empirical Gupta correction for the 200 nm metal. Cutting real 200 nm metal
volumes out of the mesh, so the conductor surfaces become genuine boundaries,
tests it: the :math:`\varepsilon_\text{eff}` shift agrees (−2.57 % predicted vs
−3.17 % measured), while the :math:`Z_0` shift has the right sign but is about
**twice as large** in the closed form as in the field solver.

.. warning::

   **The 3D eigenmode path does not yet reach a coplanar line**, and section 8 of
   the notebook reports that with its evidence rather than omitting it.

   It *is* exact for a TEM line whose conductors bound the domain: on a
   parallel-plate resonator the exact standing wave's Rayleigh quotient is
   :math:`k_0^2` to 1e-5, and the solver returns it as the lowest mode with a
   divergence ratio of 6.9e-08 and harmonics at :math:`n^2`. But that needs
   ``penalty≈50``; at the default 2 the mode is present at
   :math:`k_0^2/k^2 = 1.0000` and **buried** among gradient parasites with
   :math:`O(1)` divergence ratios on both sides of it, so a shift-invert solve
   spends its Krylov budget on them. Hence a rule worth carrying:
   **TEM-carrying geometries want** :math:`s\sim 50`, **not the default 2** — a
   closed cavity's parasites are naturally pushed up, an open- or
   magnetic-walled structure's are not.

   That is still not enough for a *coplanar* cross-section. On a shielded 600 µm
   CPW section whose 2D-extracted :math:`v_p` predicts a 100 GHz half-wave
   fundamental, the lowest mode found is 9.7–14.7× too high across four
   independent variations (penalty 2 and 50, 1 µm thick metal with real
   boundaries, and a homogeneous fill with no dielectric interface). In every case
   what is found are the **shield-box waveguide modes** — for the 60 µm box, 2511
   GHz measured against a 2498 GHz analytic TE₁₀ cutoff — and the quasi-TEM
   branch is simply *absent* from the discrete spectrum. It is not a mesh,
   penalty, thickness or interface artefact; the fix is :doc:`roadmap </index>`
   item 5, H(curl) Nédélec elements, which enforce tangential continuity only and
   so permit the normal-field jump a coplanar conductor edge demands. Until then
   the 2D quasi-TEM route is the correct tool here, and it is both more accurate
   and thousands of times cheaper.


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

**Driven S-parameters.** Autograd runs through the **complex** sparse solve, so
any scalar built from the S-matrix is an objective. Two closed forms make the
check exact — :math:`\partial\angle S_{21}/\partial L = -\beta` and
:math:`\partial\angle S_{21}/\partial\varepsilon_r = -Lk_0^2/(2\beta)`:

.. list-table::
   :header-rows: 1
   :widths: 16 18 18 18 12 14

   * - parameter
     - autograd
     - central FD
     - closed form
     - vs FD
     - vs exact
   * - length
     - −6.302050
     - −6.302050
     - −6.329530
     - 1.1e-11
     - 4.3e-03
   * - :math:`\varepsilon_r`
     - −5.535075
     - −5.535075
     - −5.551839
     - 6.3e-11
     - 3.0e-03

The 1e-11 agreement with finite differences is the autograd chain itself; the
residual gap to the closed form is the discretisation error in :math:`\beta`. The
length derivative goes through a differentiable stretch of the node coordinates,
so it is a true shape derivative with no re-meshing.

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
   python examples/maxwell/waveguide_sparameters/waveguide_sparameters.py
   python examples/maxwell/waveguide_sparameters/waveguide_sparameters.py --convergence
   jupyter lab examples/maxwell/qpdk_coupled_resonators/qpdk_coupled_resonators.ipynb

The CPW script writes ``cpw_resonator.png`` (cross-section potential and the
sensitivity check); the cavity script writes ``cavity_eigenmode.png`` and a
``cavity_modes.vtu`` with the mode fields for ParaView; the driven script writes
``waveguide_sparameters.png`` and a Touchstone ``waveguide_tee.s3p``.

The notebook needs ``qpdk`` (Python ≥ 3.12) for the layout and the PDK's analytic
models; without it, it falls back to the published cross-section parameters and
every simulation section still runs.


Limitations
-----------

* **Axis-aligned PEC only.** :func:`~tensormesh.em.pec_mask` reduces
  :math:`\mathbf n\times\mathbf E = 0` to a per-component Dirichlet mask,
  valid only on axis-aligned walls; a curved conductor raises
  ``NotImplementedError`` rather than silently solving the wrong problem.
* **Order-2 meshes for the 3D vector solver**, as above.
* **No quasi-TEM branch in the 3D eigenmode spectrum** of a coplanar,
  multi-conductor cross-section, as above; and TEM-carrying geometries need a much
  larger ``penalty`` (:math:`s\sim 50`) than a hollow cavity's default 2.
* **Zero-thickness conductors** in the quasi-TEM extraction — real films are
  100–200 nm thick, worth a percent or two on :math:`Z_0`.
* **Dielectric loss only.** Conductor loss needs a surface-impedance
  boundary; kinetic inductance is available as a lumped per-unit-length
  addition, not from a superconducting surface-impedance model.
* **One propagating mode per port** in the driven solver, with the profile
  supplied by the caller; ports must be planar, and a multiconductor port is not
  decomposed into per-conductor terminals.
