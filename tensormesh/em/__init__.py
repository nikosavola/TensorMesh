r"""Frequency-domain electromagnetics — an HFSS-style workflow on TensorMesh.

Two solution types, mirroring the two an HFSS user reaches for most:

**Eigenmode** — the resonances of a closed structure, with no sources. Solves the
penalised vector curl-curl eigenproblem on nodal Lagrange elements
(:mod:`~tensormesh.em.curlcurl`, :mod:`~tensormesh.em.eigenmode`) and filters out
the spurious modes that formulation admits::

    mesh  = Mesh.gen_cube(chara_length=0.12, order=2).double()   # order 2!
    modes = cavity_eigenmodes(mesh, n_modes=4)
    print(modes.frequency / 1e9)                                 # GHz

**Quasi-TEM cross-section** — the per-unit-length parameters of a planar
transmission line, and the resonance of a length of it
(:mod:`~tensormesh.em.transmission_line`). This is the tractable route to a
structure whose length and feature size differ by three orders of magnitude,
such as a coplanar-waveguide resonator::

    line = line_parameters(mesh, signal_mask=trace, ground_mask=gnd, eps_r=eps_cells)
    f0   = line.resonance_frequency(length=8e-3, mode="half")

Materials (:mod:`~tensormesh.em.materials`) are assigned **per cell**, so a
dielectric interface stays a sharp jump, and every material value may be a
:class:`torch.Tensor` — which is what makes the whole pipeline differentiable:
``f0.backward()`` yields sensitivities with respect to permittivity, node
coordinates, or resonator length in one pass.

What is *not* here: TensorMesh ships continuous nodal Lagrange elements, so the
3D vector solvers use a divergence-penalised nodal formulation rather than
H(curl)-conforming Nédélec elements (roadmap item 5). It reproduces a rectangular
cavity's analytic spectrum to well under 1 % on order-2 meshes, but it needs
those order-2 meshes and a spurious-mode filter to do it. Driven-modal
S-parameter extraction with wave ports is likewise not implemented; the scalar
port / absorbing-boundary operators in :mod:`tensormesh.operator` cover the
Helmholtz (acoustic, 2D TE/TM) case.
"""
from .constants import c0, eps0, eta0, mu0
from .curlcurl import (CurlCurlElementAssembler, DivergenceElementAssembler,
                       VectorMassElementAssembler, boundary_facet_normals,
                       curl_curl_matrix, curl_operator, divergence_matrix,
                       pec_mask, vector_mass_matrix)
from .eigenmode import (Eigenmodes, cavity_eigenmodes,
                        rectangular_cavity_frequencies)
from .materials import (ALUMINA, FR4, FUSED_SILICA, PTFE, SAPPHIRE, SILICON,
                        VACUUM, Material, cell_centroids, material_field)
from .driven import driven_terminal
from .ports import (TerminalPort, evanescent_decay_length, fold_onto_layout,
                    planar_port_normal, port_operator,
                    rectangular_cutoff_frequency, rectangular_te10_port,
                    tangential_projection, te10_propagation_constant,
                    te10_wave_impedance)
from .sparameters import SParameters
from .transmission_line import (DielectricLaplaceElementAssembler,
                                LineParameters, capacitance_per_length,
                                cpw_analytic, electrostatic_potential,
                                energy_participation, line_parameters)

__all__ = [
    # constants
    "c0", "eps0", "mu0", "eta0",
    # materials
    "Material", "material_field", "cell_centroids",
    "VACUUM", "SILICON", "SAPPHIRE", "FUSED_SILICA", "ALUMINA", "FR4", "PTFE",
    # vector curl-curl operators
    "curl_operator", "CurlCurlElementAssembler", "VectorMassElementAssembler",
    "DivergenceElementAssembler", "curl_curl_matrix", "vector_mass_matrix",
    "divergence_matrix", "boundary_facet_normals", "pec_mask",
    # eigenmode analysis
    "Eigenmodes", "cavity_eigenmodes", "rectangular_cavity_frequencies",
    # driven N-port analysis
    "driven_terminal", "SParameters", "TerminalPort", "port_operator",
    "planar_port_normal", "tangential_projection", "fold_onto_layout",
    "rectangular_te10_port", "te10_propagation_constant",
    "te10_wave_impedance", "rectangular_cutoff_frequency",
    "evanescent_decay_length",
    # quasi-TEM transmission lines
    "DielectricLaplaceElementAssembler", "LineParameters",
    "electrostatic_potential", "capacitance_per_length", "energy_participation",
    "line_parameters", "cpw_analytic",
]
