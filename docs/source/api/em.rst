tensormesh.em
=============

.. py:module:: tensormesh.em

.. automodule:: tensormesh.em
    :no-index:

Constants
---------

.. autodata:: tensormesh.em.constants.c0
.. autodata:: tensormesh.em.constants.mu0
.. autodata:: tensormesh.em.constants.eps0
.. autodata:: tensormesh.em.constants.eta0

Materials
---------

.. py:module:: tensormesh.em.materials

.. automodule:: tensormesh.em.materials
    :no-index:

.. autoclass:: tensormesh.em.Material
    :members:

.. autofunction:: tensormesh.em.material_field

.. autofunction:: tensormesh.em.cell_centroids

Stock materials, ready to drop into a region list:

.. autodata:: tensormesh.em.materials.VACUUM
.. autodata:: tensormesh.em.materials.SILICON
.. autodata:: tensormesh.em.materials.SAPPHIRE
.. autodata:: tensormesh.em.materials.FUSED_SILICA
.. autodata:: tensormesh.em.materials.ALUMINA
.. autodata:: tensormesh.em.materials.FR4
.. autodata:: tensormesh.em.materials.PTFE

Vector curl-curl operators
--------------------------

.. py:module:: tensormesh.em.curlcurl

.. automodule:: tensormesh.em.curlcurl
    :no-index:

.. autofunction:: tensormesh.em.curl_operator

.. autofunction:: tensormesh.em.curl_curl_matrix

.. autofunction:: tensormesh.em.vector_mass_matrix

.. autofunction:: tensormesh.em.divergence_matrix

.. autofunction:: tensormesh.em.pec_mask

.. autofunction:: tensormesh.em.boundary_facet_normals

.. autoclass:: tensormesh.em.CurlCurlElementAssembler
    :members:
    :show-inheritance:

.. autoclass:: tensormesh.em.VectorMassElementAssembler
    :members:
    :show-inheritance:

.. autoclass:: tensormesh.em.DivergenceElementAssembler
    :members:
    :show-inheritance:

Eigenmode analysis
------------------

.. py:module:: tensormesh.em.eigenmode

.. automodule:: tensormesh.em.eigenmode
    :no-index:

.. autofunction:: tensormesh.em.cavity_eigenmodes

.. autoclass:: tensormesh.em.Eigenmodes
    :members:
    :exclude-members: frequency, k0, fields, divergence_ratio, n_spurious

.. autofunction:: tensormesh.em.rectangular_cavity_frequencies

Quasi-TEM transmission lines
----------------------------

.. py:module:: tensormesh.em.transmission_line

.. automodule:: tensormesh.em.transmission_line
    :no-index:

.. autofunction:: tensormesh.em.line_parameters

.. autoclass:: tensormesh.em.LineParameters
    :members:
    :exclude-members: C, L, C_vacuum

.. autofunction:: tensormesh.em.capacitance_per_length

.. autofunction:: tensormesh.em.electrostatic_potential

.. autofunction:: tensormesh.em.energy_participation

.. autofunction:: tensormesh.em.cpw_analytic

.. autoclass:: tensormesh.em.DielectricLaplaceElementAssembler
    :members:
    :show-inheritance:

Driven N-port analysis
----------------------

.. py:module:: tensormesh.em.driven

.. automodule:: tensormesh.em.driven
    :no-index:

.. autofunction:: tensormesh.em.driven_terminal

Ports
~~~~~

.. py:module:: tensormesh.em.ports

.. automodule:: tensormesh.em.ports
    :no-index:

.. autoclass:: tensormesh.em.TerminalPort
    :members:
    :exclude-members: boundary_mask, mode, wave_impedance, name

.. autofunction:: tensormesh.em.rectangular_te10_port

.. autofunction:: tensormesh.em.port_operator

.. autofunction:: tensormesh.em.planar_port_normal

.. autofunction:: tensormesh.em.tangential_projection

.. autofunction:: tensormesh.em.fold_onto_layout

Rectangular-waveguide analytics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: tensormesh.em.te10_propagation_constant

.. autofunction:: tensormesh.em.te10_wave_impedance

.. autofunction:: tensormesh.em.rectangular_cutoff_frequency

.. autofunction:: tensormesh.em.evanescent_decay_length

Scattering parameters
~~~~~~~~~~~~~~~~~~~~~

.. py:module:: tensormesh.em.sparameters

.. automodule:: tensormesh.em.sparameters
    :no-index:

.. autoclass:: tensormesh.em.SParameters
    :members:
    :exclude-members: frequency, S, port_impedance, port_names
