r"""Driven N-port analysis — the HFSS "Driven Terminal" solution type.

Excites each port in turn, solves the time-harmonic vector wave equation, and
reads the scattering matrix off the port faces. Any number of ports, any number
of frequencies, differentiable throughout.

The system
----------
With the penalised curl-curl operator of :mod:`tensormesh.em.curlcurl` and the
first-order modal port condition of :mod:`tensormesh.em.ports`, the discrete
problem at wavenumber :math:`k_0` is

.. math::

    \underbrace{\Big[\mathbf K_{\nabla\times}
                    + s\,\mathbf S_{\nabla\cdot}
                    - k_0^2\,\mathbf M_\varepsilon
                    + \sum_p i k_0\frac{\eta_0}{Z_p}\mathbf B_p\Big]}_{\mathbf A(k_0)}
    \mathbf x_j
    = 2 i k_0\frac{\eta_0}{Z_j}\,\mathbf B_j\,\mathbf e_j .

:math:`\mathbf A` is complex symmetric (not Hermitian) and, unlike the eigenvalue
problem, non-singular away from resonance — the mass term lifts the curl-curl
null space. The divergence penalty is still worth keeping: the exact solution is
divergence-free in each homogeneous region, so the term is *consistent* (it
vanishes on the true field) while suppressing the gradient-field content that a
nodal discretisation would otherwise let the source excite. Dropping it costs
about a factor of 20 in the reflection floor of a matched straight guide.

Only :math:`\mathbf A`'s port terms and the :math:`k_0^2` weight change with
frequency, so :math:`\mathbf K`, :math:`\mathbf S`, :math:`\mathbf M` and every
:math:`\mathbf B_p` are assembled **once** for the whole sweep, and each
frequency costs one factorisation shared by all port excitations (the
right-hand sides are solved as one block).

Scattering parameters
---------------------
Exciting port :math:`j` with unit *field* amplitude, the outgoing amplitude at
port :math:`i` is the modal overlap

.. math::

    a_{ij} = \frac{\langle \mathbf e_i,\,\mathbf B_i\,\mathbf x_j\rangle}
                  {\langle \mathbf e_i,\,\mathbf B_i\,\mathbf e_i\rangle} ,
    \qquad
    N_i \equiv \langle \mathbf e_i, \mathbf B_i \mathbf e_i\rangle
             = \oint_{\Gamma_i}|\mathbf e_i|^2\,\mathrm dS ,

and, since a field amplitude :math:`A` at port :math:`i` carries power
:math:`|A|^2 N_i/(2Z_i)`, the power-normalised scattering matrix is

.. math::

    S_{ij} = \big(a_{ij} - \delta_{ij}\big)\,
             \sqrt{\frac{N_i/Z_i}{N_j/Z_j}} .

The result is normalised to each port's own wave impedance; call
:meth:`~tensormesh.em.SParameters.renormalize` to re-reference it to 50 Ω, which
is what HFSS reports for a Driven Terminal setup.

Scope
-----
One propagating mode per port, and the port's mode profile must be supplied (see
:class:`~tensormesh.em.TerminalPort` and
:func:`~tensormesh.em.rectangular_te10_port`). There is no automatic 2D port
eigensolve, no multi-terminal decomposition of a multiconductor port, and no
higher-mode de-embedding: a port carrying two propagating modes needs two
:class:`~tensormesh.em.TerminalPort` objects with orthogonal profiles. Conductor loss needs a
surface-impedance boundary, which is also not implemented — walls are perfect
conductors.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch

from ..mesh import Mesh
from ..operator import Condenser
from ..sparse import SparseMatrix
from .constants import c0, eta0
from .curlcurl import (Coefficient, curl_curl_matrix, divergence_matrix,
                       pec_mask, single_element_type, vector_mass_matrix)
from .ports import TerminalPort, fold_onto_layout, port_operator
from .sparameters import SParameters

__all__ = ["driven_terminal"]


def _as_frequency_tensor(frequency, dtype, device) -> torch.Tensor:
    tensor = frequency if torch.is_tensor(frequency) else torch.as_tensor(
        frequency, dtype=dtype, device=device)
    tensor = tensor.to(device=device)
    if tensor.ndim == 0:
        tensor = tensor.reshape(1)
    if tensor.ndim != 1:
        raise ValueError(
            f"frequency must be a scalar or 1D sweep, got shape "
            f"{tuple(tensor.shape)}")
    if bool((tensor <= 0).any()):
        raise ValueError("frequencies must be positive")
    return tensor


def driven_terminal(mesh: Mesh,
                    ports: Sequence[TerminalPort],
                    frequency,
                    *,
                    eps_r: Coefficient = 1.0,
                    inv_mu: Coefficient = 1.0,
                    dirichlet_mask: Optional[torch.Tensor] = None,
                    penalty: float = 1.0,
                    reference_impedance=None,
                    points: Optional[torch.Tensor] = None,
                    quadrature_order: Optional[int] = None,
                    element_type: Optional[str] = None,
                    verbose: bool = False) -> SParameters:
    r"""Scattering parameters of an :math:`n`-port driven structure.

    Parameters
    ----------
    mesh : Mesh
        3D mesh of the interior. **Use ``order=2``** — the penalised nodal
        curl-curl form needs it (see :mod:`tensormesh.em.curlcurl`). Resolve the
        *guide* wavelength, not the free-space one: about 10 second-order
        elements per :math:`\lambda_g` puts the phase error near 0.1 %.
    ports : sequence of TerminalPort
        One or more ports; their faces must be planar and must not share nodes.
        Port order fixes the row/column order of the S-matrix.
    frequency : float or torch.Tensor
        A single frequency or a 1D sweep, in Hz.
    eps_r : float or torch.Tensor, optional
        Relative permittivity per cell (or a scalar). May be **complex** for a
        lossy dielectric — see
        :meth:`~tensormesh.em.Material.complex_eps_r`. Default ``1.0``.
    inv_mu : float or torch.Tensor, optional
        Reluctivity :math:`1/\mu_r` per cell (or a scalar). Default ``1.0``.
    dirichlet_mask : torch.Tensor, optional
        PEC mask of shape :math:`[3|\mathcal V|]`. Defaults to "every boundary
        facet that is not part of a port is a perfect conductor", i.e.
        ``pec_mask(mesh, exclude=<union of port masks>)``.
    penalty : float, optional
        Divergence-penalty weight :math:`s`. Default ``1.0``; ``0.0`` disables it.
    reference_impedance : float or torch.Tensor, optional
        Renormalise the result to this reference impedance (50.0 for the usual
        terminal S-parameters). ``None`` (default) leaves the matrix normalised
        to each port's own wave impedance.
    points : torch.Tensor, optional
        Node coordinates; defaults to ``mesh.points``. Pass a differentiable warp
        for shape derivatives of the S-parameters.
    quadrature_order : int, optional
        Overrides the volume-assembler default.
    element_type : str, optional
        Element block the coefficients are sized against.
    verbose : bool, optional
        Print per-frequency progress.

    Returns
    -------
    SParameters
        ``S`` of shape :math:`[n_f, n, n]`, differentiable in ``eps_r``,
        ``inv_mu`` and ``points``.

    Raises
    ------
    ValueError
        For a 2D mesh, an empty port list, overlapping port faces, or a mask of
        the wrong length.

    Examples
    --------
    A two-port straight waveguide section:

    .. code-block:: python

        ports = [rectangular_te10_port(mesh, z_lo, width=a, transverse_axis=0,
                                       polarization_axis=1, name="in"),
                 rectangular_te10_port(mesh, z_hi, width=a, transverse_axis=0,
                                       polarization_axis=1, name="out")]
        sp = driven_terminal(mesh, ports, torch.linspace(8e9, 12e9, 21))
        print(sp.db()[:, 1, 0])                     # insertion loss
        sp.renormalize(50.0).write_touchstone("section.s2p")
    """
    if mesh.dim != 3:
        raise ValueError(f"driven_terminal is 3D (got a {mesh.dim}D mesh)")
    if len(ports) == 0:
        raise ValueError(
            "no ports given — a driven solve needs at least one excitation")
    element_type = single_element_type(mesh, element_type)
    pts = mesh.points if points is None else points
    n_points = pts.shape[0]
    n_dof = 3 * n_points
    n_ports = len(ports)

    freq = _as_frequency_tensor(frequency, pts.dtype, pts.device)
    cdtype = torch.complex128 if pts.dtype == torch.float64 else torch.complex64

    # --- ports must not share nodes ---------------------------------------- #
    union = torch.zeros(n_points, dtype=torch.bool, device=pts.device)
    for port in ports:
        overlap = union & port.boundary_mask
        if bool(overlap.any()):
            raise ValueError(
                f"port {port.name or '<unnamed>'} shares {int(overlap.sum())} "
                "nodes with an earlier port. Ports must be disjoint faces — "
                "overlapping ones would double-count the absorbing term and "
                "make the modal projection ambiguous."
            )
        union = union | port.boundary_mask

    # --- volume operators, assembled once for the whole sweep -------------- #
    common: Dict = dict(points=pts, quadrature_order=quadrature_order,
                        element_type=element_type)
    K = curl_curl_matrix(mesh, inv_mu, **common)
    M = vector_mass_matrix(mesh, eps_r, **common)
    K_values = K.values.to(cdtype)
    M_values = M.values.to(cdtype)
    if penalty != 0.0:
        S_div = divergence_matrix(mesh, inv_mu, **common)
        K_values = K_values + penalty * S_div.values.to(cdtype)

    # --- PEC walls: everything that is not a port -------------------------- #
    if dirichlet_mask is None:
        dirichlet_mask = pec_mask(mesh, exclude=union, points=pts)
    if dirichlet_mask.shape != (n_dof,):
        raise ValueError(
            f"dirichlet_mask has shape {tuple(dirichlet_mask.shape)}, expected "
            f"({n_dof},) — one entry per (node, component) in the interleaved "
            "layout dof = 3*node + component"
        )
    free_mask = ~dirichlet_mask

    # --- port operators and mode vectors ----------------------------------- #
    port_values: List[torch.Tensor] = []       # B_p folded onto K's layout
    port_weight: List[torch.Tensor] = []       # w_p = B_p e_p
    port_norm: List[torch.Tensor] = []         # N_p = <e_p, B_p e_p>
    for port in ports:
        B = port_operator(mesh, port.boundary_mask, points=pts,
                          quadrature_order=2)
        port_values.append(fold_onto_layout(K, B, dtype=cdtype))
        mode = port.mode_vector(dtype=cdtype, free_mask=free_mask)
        weight = B @ mode
        norm = (weight.conj() * mode).sum()
        if not bool(norm.abs() > 0):
            raise ValueError(
                f"port {port.name or '<unnamed>'} has a zero mode norm: its "
                "profile vanishes everywhere the port face is free. Check the "
                "polarization axis against the PEC walls."
            )
        port_weight.append(weight)
        port_norm.append(norm.real.to(pts.dtype))

    impedance = torch.stack([port.impedance(freq) for port in ports], dim=1)
    impedance = impedance.to(cdtype)            # [n_f, n_ports]
    # A propagating mode has a real wave impedance; an imaginary one means the
    # port is below cutoff, carries no real power, and cannot be power-normalised.
    reactive = impedance.imag.abs() > 1e-6 * impedance.real.abs().clamp_min(1e-300)
    if bool(reactive.any()):
        worst = int(reactive.any(dim=0).nonzero()[0])
        raise ValueError(
            f"port {ports[worst].name or worst} is evanescent (below cutoff) at "
            f"{int(reactive[:, worst].sum())} of {freq.shape[0]} sweep points: "
            "its wave impedance is reactive, so there is no propagating mode to "
            "define scattering parameters against. Raise the frequency above the "
            "port's cutoff, or shrink the sweep."
        )
    impedance = impedance.real.to(cdtype)

    # --- sweep ------------------------------------------------------------- #
    condenser = Condenser(dirichlet_mask)
    norms = torch.stack(port_norm)                                   # [n_ports]
    rows: List[torch.Tensor] = []
    for index in range(freq.shape[0]):
        k0 = (2.0 * torch.pi * freq[index] / c0).to(cdtype)
        coefficient = 1j * k0 * eta0 / impedance[index]               # [n_ports]

        values = K_values - (k0 * k0) * M_values
        for p in range(n_ports):
            values = values + coefficient[p] * port_values[p]
        A = SparseMatrix(values, K.row, K.col, K.shape)

        rhs = torch.stack([2.0 * coefficient[p] * port_weight[p]
                           for p in range(n_ports)], dim=1)           # [n_dof, n_p]
        A_inner, rhs_inner = condenser(A, rhs)
        solution = condenser.recover(A_inner.solve(rhs_inner))        # [n_dof, n_p]

        overlap = torch.stack([port_weight[i].conj() @ solution
                               for i in range(n_ports)])              # [n_p(i), n_p(j)]
        amplitude = overlap / norms.to(cdtype)[:, None]
        eye = torch.eye(n_ports, dtype=cdtype, device=pts.device)
        scale = torch.sqrt(norms.to(cdtype) / impedance[index])       # [n_ports]
        rows.append((amplitude - eye) * scale[:, None] / scale[None, :])
        if verbose:
            print(f"[driven_terminal] {index + 1}/{freq.shape[0]}  "
                  f"f = {float(freq[index]) / 1e9:.4f} GHz", flush=True)

    result = SParameters(frequency=freq, S=torch.stack(rows),
                         port_impedance=impedance.real,
                         port_names=tuple(port.name or f"P{i + 1}"
                                          for i, port in enumerate(ports)))
    if reference_impedance is not None:
        result = result.renormalize(reference_impedance)
    return result
