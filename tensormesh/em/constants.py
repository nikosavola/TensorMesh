r"""Electromagnetic constants (SI).

Kept in one place so the electromagnetic solvers, the examples, and the tests
all agree to the last digit — a 10-digit mismatch in :data:`c0` is enough to
make a "0.01 % agreement with the analytic cavity" claim wobble.
"""
from __future__ import annotations

import math

#: Speed of light in vacuum (m/s), exact by definition of the metre.
c0: float = 299_792_458.0

#: Vacuum magnetic permeability (H/m), CODATA-2018 (no longer exactly 4πe-7).
mu0: float = 1.25663706212e-6

#: Vacuum electric permittivity (F/m), from :math:`\varepsilon_0 = 1/(\mu_0 c_0^2)`.
eps0: float = 1.0 / (mu0 * c0 * c0)

#: Wave impedance of free space :math:`\eta_0 = \sqrt{\mu_0/\varepsilon_0}` (Ω).
eta0: float = math.sqrt(mu0 / eps0)

__all__ = ["c0", "mu0", "eps0", "eta0"]
