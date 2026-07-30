r"""N-port scattering parameters — container, conversions, and Touchstone I/O.

A driven solve produces, at each frequency, a complex :math:`n \times n` matrix
relating outgoing to incoming power waves at the ports,

.. math::

    b_i = \sum_j S_{ij}\, a_j ,

normalised to a per-port reference impedance. :class:`SParameters` holds that
matrix over a frequency sweep together with the reference impedances, and
provides the operations an RF workflow needs: renormalisation to a different
reference impedance (50 Ω, usually), conversion to the impedance and admittance
matrices, the reciprocity and passivity diagnostics that catch a broken solve,
and Touchstone export so the result can be handed to a circuit simulator.

Everything is a :class:`torch.Tensor` operation, so a scalar objective built from
an S-parameter — insertion loss at a frequency, worst-case return loss over a
band — is differentiable back through the field solve to the geometry and
materials.

Conventions
-----------
* :math:`e^{+i\omega t}`, so a wave travelling in :math:`+z` carries
  :math:`e^{-i\beta z}` and a delay appears as a *negative* phase. This matches
  the PML and port helpers elsewhere in TensorMesh.
* Reference impedances are **real and positive**. The power-wave definition for
  complex reference impedances differs, and mixing the two silently is a classic
  source of wrong answers; :meth:`~tensormesh.em.SParameters.renormalize` rejects them.
* Port ordering is the order the ports were given to the solver, and
  ``port_names`` records the labels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple, Union

import torch

__all__ = ["SParameters"]

Number = Union[float, int, torch.Tensor]


def _as_port_impedance(value: Number, n_freq: int, n_ports: int,
                       dtype: torch.dtype, device) -> torch.Tensor:
    """Broadcast a scalar / per-port / per-(freq, port) impedance to ``[n_f, n]``."""
    tensor = value if torch.is_tensor(value) else torch.as_tensor(
        value, dtype=dtype, device=device)
    tensor = tensor.to(device=device)
    if tensor.ndim == 0:
        return tensor.expand(n_freq, n_ports)
    if tensor.shape == (n_ports,):        # checked before (n_freq,) when equal
        return tensor.expand(n_freq, n_ports)
    if tensor.shape == (n_freq,):
        return tensor[:, None].expand(n_freq, n_ports)
    if tensor.shape == (n_freq, n_ports):
        return tensor
    raise ValueError(
        f"port impedance has shape {tuple(tensor.shape)}; expected a scalar, "
        f"({n_ports},), ({n_freq},), or ({n_freq}, {n_ports})"
    )


@dataclass
class SParameters:
    r"""Scattering parameters of an :math:`n`-port over a frequency sweep.

    Parameters
    ----------
    frequency : torch.Tensor
        Real frequencies in Hz, shape :math:`[n_f]`.
    S : torch.Tensor
        Complex scattering matrix, shape :math:`[n_f, n, n]`. ``S[k, i, j]`` is
        the wave leaving port ``i`` per unit wave incident on port ``j`` at
        ``frequency[k]``.
    port_impedance : torch.Tensor
        Real reference impedance the matrix is normalised to, shape
        :math:`[n_f, n]` (a scalar or ``[n]`` is broadcast on construction).
    port_names : tuple of str
        Port labels, in matrix order.

    Examples
    --------
    .. code-block:: python

        sp = driven_terminal(mesh, ports, frequency=torch.linspace(8e9, 12e9, 21))
        sp50 = sp.renormalize(50.0)                 # terminal S at 50 ohm
        print(sp50.db()[:, 1, 0])                   # |S21| in dB
        sp50.write_touchstone("tee.s3p")
        sp50.db()[10, 1, 0].backward()              # d(insertion loss)/d(anything)
    """

    frequency: torch.Tensor
    S: torch.Tensor
    port_impedance: torch.Tensor
    port_names: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.S.ndim != 3 or self.S.shape[1] != self.S.shape[2]:
            raise ValueError(
                f"S has shape {tuple(self.S.shape)}; expected [n_freq, n, n]")
        if self.frequency.shape != (self.S.shape[0],):
            raise ValueError(
                f"frequency has shape {tuple(self.frequency.shape)} but S has "
                f"{self.S.shape[0]} frequency points"
            )
        if torch.is_tensor(self.port_impedance) and self.port_impedance.is_complex():
            raise ValueError(
                "port_impedance must be real — see the module docstring on why "
                "complex reference impedances are rejected rather than coerced")
        self.port_impedance = _as_port_impedance(
            self.port_impedance, self.n_freq, self.n_ports,
            self.frequency.dtype, self.frequency.device)
        if not self.port_names:
            self.port_names = tuple(f"P{i + 1}" for i in range(self.n_ports))
        elif len(self.port_names) != self.n_ports:
            raise ValueError(
                f"{len(self.port_names)} port names for {self.n_ports} ports")

    # -- basic shape ------------------------------------------------------- #
    @property
    def n_ports(self) -> int:
        """Number of ports."""
        return int(self.S.shape[1])

    @property
    def n_freq(self) -> int:
        """Number of frequency points."""
        return int(self.S.shape[0])

    def __len__(self) -> int:
        return self.n_freq

    def port(self, name: str) -> int:
        """Index of the port called ``name``."""
        try:
            return self.port_names.index(name)
        except ValueError:
            raise KeyError(
                f"no port named {name!r}; have {list(self.port_names)}") from None

    def at(self, frequency: Number) -> torch.Tensor:
        r"""The :math:`n \times n` matrix at the sweep point nearest ``frequency``."""
        target = torch.as_tensor(frequency, dtype=self.frequency.dtype,
                                 device=self.frequency.device)
        return self.S[int((self.frequency - target).abs().argmin())]

    # -- magnitudes -------------------------------------------------------- #
    def db(self, floor: float = 1e-30) -> torch.Tensor:
        r"""Magnitude in dB, :math:`20\log_{10}|S|`, shape :math:`[n_f, n, n]`.

        ``floor`` guards :math:`\log_{10}(0)` at a perfect null (and keeps the
        gradient finite there).
        """
        return 20.0 * torch.log10(self.S.abs().clamp_min(floor))

    def phase(self, *, degrees: bool = True, unwrap: bool = False) -> torch.Tensor:
        """Phase of every entry, shape :math:`[n_f, n, n]`.

        Parameters
        ----------
        degrees : bool, optional
            Degrees (default) or radians.
        unwrap : bool, optional
            Remove :math:`2\\pi` jumps along the frequency axis — needed to read
            a group delay off a long line, where the phase wraps many times.
        """
        angle = torch.angle(self.S)
        if unwrap:
            step = torch.diff(angle, dim=0)
            step = step - 2 * torch.pi * torch.round(step / (2 * torch.pi))
            angle = torch.cat([angle[:1], angle[:1] + torch.cumsum(step, dim=0)])
        return angle * (180.0 / torch.pi) if degrees else angle

    # -- network conversions ----------------------------------------------- #
    def to_impedance(self) -> torch.Tensor:
        r"""Impedance matrix :math:`\mathbf Z = R(\mathbf I - \mathbf S)^{-1}(\mathbf I + \mathbf S)R`.

        with :math:`R = \mathrm{diag}(\sqrt{z_i})`. Shape :math:`[n_f, n, n]`.

        Raises a linear-algebra error for a network with an ideal **open** at a
        port (:math:`\mathbf S` having an eigenvalue exactly :math:`+1`), whose
        impedance really is infinite — a physical statement, not a bug. An ideal
        short (:math:`-1`) is fine and gives :math:`\mathbf Z = 0`.
        """
        eye = torch.eye(self.n_ports, dtype=self.S.dtype, device=self.S.device)
        root = self.port_impedance.sqrt().to(self.S.dtype)          # [n_f, n]
        left = torch.linalg.solve(eye - self.S, eye + self.S)       # [n_f, n, n]
        return root[:, :, None] * left * root[:, None, :]

    def to_admittance(self) -> torch.Tensor:
        r"""Admittance matrix :math:`\mathbf Y = \mathbf Z^{-1}`, shape :math:`[n_f, n, n]`."""
        return torch.linalg.inv(self.to_impedance())

    @classmethod
    def from_impedance(cls, frequency: torch.Tensor, Z: torch.Tensor,
                       port_impedance: Number = 50.0,
                       port_names: Sequence[str] = ()) -> "SParameters":
        r"""Build from an impedance matrix.

        Computed on the **normalised** impedance
        :math:`\hat{\mathbf Z} = R^{-1}\mathbf Z R^{-1}`, for which

        .. math::

            \mathbf S = (\hat{\mathbf Z} + \mathbf I)^{-1}
                         (\hat{\mathbf Z} - \mathbf I) .

        Algebraically identical to
        :math:`R^{-1}(\mathbf Z - R^2)(\mathbf Z + R^2)^{-1}R`, but numerically
        much better behaved — and *manifestly* symmetry-preserving, since
        :math:`\hat{\mathbf Z} \pm \mathbf I` commute. That matters: a
        reciprocal network's S-matrix must stay symmetric through a *per-port*
        renormalisation, and the unnormalised form loses several digits of that
        symmetry on a poorly conditioned network.
        """
        n_ports = Z.shape[-1]
        z_ref = _as_port_impedance(port_impedance, Z.shape[0], n_ports,
                                   frequency.dtype, frequency.device).real
        root = z_ref.sqrt().to(Z.dtype)
        normalized = Z / (root[:, :, None] * root[:, None, :])
        eye = torch.eye(n_ports, dtype=Z.dtype, device=Z.device)
        S = torch.linalg.solve(normalized + eye, normalized - eye)
        return cls(frequency=frequency, S=S, port_impedance=z_ref,
                   port_names=tuple(port_names))

    def renormalize(self, port_impedance: Number) -> "SParameters":
        r"""Re-reference the S-matrix to a new (real, positive) port impedance.

        This is the step that turns modal/wave-impedance S-parameters into the
        50 Ω *terminal* S-parameters a circuit simulator expects — HFSS's
        "renormalize to 50 ohm" on a Driven Terminal setup. Routed through the
        impedance matrix, which is reference-independent.

        Parameters
        ----------
        port_impedance : float or torch.Tensor
            New reference impedance: scalar, ``[n]``, ``[n_f]``, or ``[n_f, n]``.

        Returns
        -------
        SParameters
            A new object; ``self`` is untouched.
        """
        target = _as_port_impedance(port_impedance, self.n_freq, self.n_ports,
                                    self.frequency.dtype, self.frequency.device)
        if target.is_complex():
            raise ValueError(
                "renormalize needs a real reference impedance — the power-wave "
                "definition for complex reference impedances is a different "
                "convention, and mixing them silently gives wrong answers"
            )
        if bool((target <= 0).any()):
            raise ValueError("reference impedances must be positive")
        out = SParameters.from_impedance(
            self.frequency, self.to_impedance(), target.real,
            port_names=self.port_names)
        return out

    # -- diagnostics ------------------------------------------------------- #
    def reciprocity_error(self) -> torch.Tensor:
        r"""Per-frequency :math:`\max_{ij}|S_{ij} - S_{ji}|`, shape :math:`[n_f]`.

        Any reciprocal medium (no ferrites, no bias) must give zero to solver
        accuracy. This is the single cheapest check that a multiport solve is
        wired up correctly, because a mistake in the port normalisation or the
        mode projection almost always breaks the symmetry.
        """
        return (self.S - self.S.transpose(-1, -2)).abs().amax(dim=(-2, -1))

    def unitarity_error(self) -> torch.Tensor:
        r"""Per-frequency :math:`\max_{ij}|(\mathbf S^H\mathbf S - \mathbf I)_{ij}|`, shape :math:`[n_f]`.

        Zero for a **lossless**, fully-enclosed network: power in equals power
        out. Nonzero legitimately when the model has loss, radiation, or ports
        below cutoff, so read it as "power is accounted for" rather than as a
        correctness test in general.
        """
        eye = torch.eye(self.n_ports, dtype=self.S.dtype, device=self.S.device)
        gram = self.S.conj().transpose(-1, -2) @ self.S
        return (gram - eye).abs().amax(dim=(-2, -1))

    def passivity(self) -> torch.Tensor:
        r"""Largest singular value of :math:`\mathbf S` per frequency, shape :math:`[n_f]`.

        A passive network has this :math:`\leq 1`; a value meaningfully above 1
        means the model is generating power, i.e. something is wrong.
        """
        return torch.linalg.svdvals(self.S).amax(dim=-1)

    # -- I/O --------------------------------------------------------------- #
    def write_touchstone(self, path: str, *, comment: str = "") -> str:
        """Write a Touchstone ``.sNp`` file (spec version 1.0, real/imaginary).

        Parameters
        ----------
        path : str
            Output path. The conventional suffix is ``.s2p`` for a 2-port,
            ``.s3p`` for a 3-port, and so on.
        comment : str, optional
            Extra comment lines (``\\n``-separated) written after the header.

        Returns
        -------
        str
            The path written.

        Notes
        -----
        Touchstone v1.0 supports **one** reference impedance for all ports, so a
        sweep whose ports differ, or whose impedance is frequency dependent (a
        waveguide port, for instance), must be renormalised first —
        :meth:`~tensormesh.em.SParameters.renormalize` — otherwise this raises. That is a real constraint of
        the format, not of the solver.
        """
        z_ref = self.port_impedance
        if not bool(torch.allclose(z_ref, z_ref[:1, :1].expand_as(z_ref))):
            raise ValueError(
                "Touchstone v1.0 carries a single reference impedance for every "
                "port and frequency, but this sweep's port_impedance varies "
                "(min "
                f"{float(z_ref.min()):.4g}, max {float(z_ref.max()):.4g} ohm). "
                "Call .renormalize(50.0) first."
            )
        reference = float(z_ref.reshape(-1)[0])
        n = self.n_ports
        S = self.S.detach().cpu()
        frequency = self.frequency.detach().cpu()

        lines = [f"! Touchstone {n}-port written by TensorMesh",
                 f"! ports: {', '.join(self.port_names)}"]
        lines += [f"! {row}" for row in comment.splitlines() if row]
        lines.append(f"# Hz S RI R {reference:g}")

        def pair(value) -> str:
            return f"{value.real:+.10e} {value.imag:+.10e}"

        for k in range(self.n_freq):
            block = S[k]
            if n == 1:
                lines.append(f"{float(frequency[k]):.10e} {pair(block[0, 0])}")
            elif n == 2:
                # the 2-port convention is S11 S21 S12 S22 — column-major, and a
                # perennial source of transposed 2-ports
                lines.append(
                    f"{float(frequency[k]):.10e} "
                    f"{pair(block[0, 0])} {pair(block[1, 0])} "
                    f"{pair(block[0, 1])} {pair(block[1, 1])}")
            else:
                # >=3 ports: one matrix row per logical line, wrapped at 4 pairs
                first = True
                for i in range(n):
                    for start in range(0, n, 4):
                        chunk = " ".join(pair(block[i, j])
                                         for j in range(start, min(start + 4, n)))
                        if first:
                            lines.append(f"{float(frequency[k]):.10e} {chunk}")
                            first = False
                        else:
                            lines.append(f"{'':21s}{chunk}")
        with open(path, "w") as handle:
            handle.write("\n".join(lines) + "\n")
        return path

    def __repr__(self) -> str:                                  # pragma: no cover
        span = (f"{float(self.frequency.min()) / 1e9:.4g}-"
                f"{float(self.frequency.max()) / 1e9:.4g} GHz"
                if self.n_freq > 1 else
                f"{float(self.frequency[0]) / 1e9:.4g} GHz")
        z_ref = self.port_impedance
        z_text = (f"{float(z_ref.reshape(-1)[0]):.4g} ohm"
                  if bool(torch.allclose(z_ref, z_ref.reshape(-1)[0]))
                  else "per-port")
        return (f"SParameters({self.n_ports} ports {list(self.port_names)}, "
                f"{self.n_freq} pts over {span}, Z_ref={z_text})")
