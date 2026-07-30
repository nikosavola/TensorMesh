"""S-parameter container: conversions, renormalisation, diagnostics, Touchstone."""

import math

import pytest
import torch

from tensormesh.em import SParameters


def reciprocal_S(n_freq: int = 4, n_ports: int = 3, scale: float = 0.3,
                 seed: int = 0) -> torch.Tensor:
    """A random symmetric (hence reciprocal), sub-unity S-matrix."""
    torch.manual_seed(seed)
    raw = torch.randn(n_freq, n_ports, n_ports, dtype=torch.complex128)
    return scale * (raw + raw.transpose(-1, -2))


@pytest.fixture
def sp():
    frequency = torch.linspace(1e9, 2e9, 4, dtype=torch.float64)
    return SParameters(frequency, reciprocal_S(), 50.0)


# --------------------------------------------------------------------------- #
# Construction and shape
# --------------------------------------------------------------------------- #
def test_shape_and_default_names(sp):
    assert (sp.n_ports, sp.n_freq, len(sp)) == (3, 4, 4)
    assert sp.port_names == ("P1", "P2", "P3")
    assert sp.port_impedance.shape == (4, 3)
    assert torch.allclose(sp.port_impedance, torch.full((4, 3), 50.0,
                                                        dtype=torch.float64))


def test_port_lookup_by_name():
    frequency = torch.linspace(1e9, 2e9, 2, dtype=torch.float64)
    sp = SParameters(frequency, reciprocal_S(2, 2), 50.0,
                     port_names=("in", "out"))
    assert sp.port("out") == 1
    with pytest.raises(KeyError, match="no port named"):
        sp.port("nope")


def test_at_picks_the_nearest_frequency(sp):
    assert torch.equal(sp.at(1.02e9), sp.S[0])
    assert torch.equal(sp.at(9e9), sp.S[-1])


@pytest.mark.parametrize("impedance, expected", [
    (50.0, (4, 3)),
    (torch.tensor([50.0, 75.0, 100.0]), (4, 3)),
])
def test_impedance_broadcasting(impedance, expected):
    frequency = torch.linspace(1e9, 2e9, 4, dtype=torch.float64)
    sp = SParameters(frequency, reciprocal_S(), impedance)
    assert sp.port_impedance.shape == expected


def test_rejects_bad_shapes():
    frequency = torch.linspace(1e9, 2e9, 4, dtype=torch.float64)
    with pytest.raises(ValueError, match=r"expected \[n_freq, n, n\]"):
        SParameters(frequency, torch.zeros(4, 3, dtype=torch.complex128), 50.0)
    with pytest.raises(ValueError, match="frequency points"):
        SParameters(torch.linspace(1e9, 2e9, 5), reciprocal_S(), 50.0)
    with pytest.raises(ValueError, match="port names"):
        SParameters(frequency, reciprocal_S(), 50.0, port_names=("a", "b"))
    with pytest.raises(ValueError, match="port impedance has shape"):
        SParameters(frequency, reciprocal_S(), torch.ones(7))


def test_rejects_complex_reference_impedance():
    frequency = torch.linspace(1e9, 2e9, 4, dtype=torch.float64)
    with pytest.raises(ValueError, match="must be real"):
        SParameters(frequency, reciprocal_S(),
                    torch.full((3,), 50.0 + 1j, dtype=torch.complex128))


# --------------------------------------------------------------------------- #
# Magnitudes
# --------------------------------------------------------------------------- #
def test_db_matches_the_definition(sp):
    assert torch.allclose(sp.db(), 20 * torch.log10(sp.S.abs()))


def test_db_is_finite_and_differentiable_at_a_perfect_null():
    frequency = torch.tensor([1e9], dtype=torch.float64)
    S = torch.zeros(1, 1, 1, dtype=torch.complex128, requires_grad=True)
    value = SParameters(frequency, S, 50.0).db()[0, 0, 0]
    assert torch.isfinite(value)
    value.backward()
    assert torch.isfinite(S.grad).all()


def test_phase_unwrap_removes_jumps():
    """A long delay wraps the phase; unwrapping must make it monotone."""
    frequency = torch.linspace(1e9, 5e9, 40, dtype=torch.float64)
    delay = 4e-9                                  # 4 ns -> many 2 pi wraps
    S = torch.exp(-2j * math.pi * frequency * delay).reshape(-1, 1, 1)
    sp = SParameters(frequency, S, 50.0)
    wrapped = sp.phase(degrees=False)[:, 0, 0]
    unwrapped = sp.phase(degrees=False, unwrap=True)[:, 0, 0]
    assert wrapped.max() - wrapped.min() < 2 * math.pi + 1e-9
    assert bool((torch.diff(unwrapped) < 0).all())          # monotone decreasing
    # the group delay read off the unwrapped phase recovers the true delay
    slope = (unwrapped[-1] - unwrapped[0]) / (frequency[-1] - frequency[0])
    assert float(-slope / (2 * math.pi)) == pytest.approx(delay, rel=1e-9)


# --------------------------------------------------------------------------- #
# Network conversions
# --------------------------------------------------------------------------- #
def test_impedance_round_trip(sp):
    Z = sp.to_impedance()
    back = SParameters.from_impedance(sp.frequency, Z, 50.0)
    assert torch.allclose(back.S, sp.S, atol=1e-12)


def test_admittance_is_the_impedance_inverse(sp):
    identity = torch.eye(sp.n_ports, dtype=torch.complex128)
    product = sp.to_admittance() @ sp.to_impedance()
    assert torch.allclose(product, identity.expand_as(product), atol=1e-12)


def test_matched_one_port_has_the_reference_impedance():
    """S = 0 at a one-port means it *is* the reference impedance."""
    frequency = torch.tensor([1e9], dtype=torch.float64)
    sp = SParameters(frequency, torch.zeros(1, 1, 1, dtype=torch.complex128), 75.0)
    assert complex(sp.to_impedance()[0, 0, 0]) == pytest.approx(75.0 + 0j)


def test_short_one_port_has_zero_impedance():
    frequency = torch.tensor([1e9], dtype=torch.float64)
    short = SParameters(frequency, -torch.ones(1, 1, 1, dtype=torch.complex128), 50.0)
    assert abs(complex(short.to_impedance()[0, 0, 0])) < 1e-9


def test_ideal_open_has_a_singular_impedance_matrix():
    """``S = +1`` is an open, whose impedance is genuinely infinite."""
    frequency = torch.tensor([1e9], dtype=torch.float64)
    opened = SParameters(frequency, torch.ones(1, 1, 1, dtype=torch.complex128), 50.0)
    with pytest.raises(torch.linalg.LinAlgError, match="singular"):
        opened.to_impedance()


# --------------------------------------------------------------------------- #
# Renormalisation
# --------------------------------------------------------------------------- #
def test_renormalize_round_trip(sp):
    assert torch.allclose(sp.renormalize(75.0).renormalize(50.0).S, sp.S,
                          atol=1e-12)


def test_renormalize_leaves_the_impedance_matrix_invariant(sp):
    """Z is reference-independent — that is why renormalisation routes through it."""
    Z = sp.to_impedance()
    for target in (75.0, torch.tensor([50.0, 75.0, 100.0])):
        assert torch.allclose(sp.renormalize(target).to_impedance(), Z, atol=1e-10)


def test_renormalize_preserves_reciprocity(sp):
    """Per-port renormalisation must not break S = S^T."""
    mixed = sp.renormalize(torch.tensor([40.0, 60.0, 90.0]))
    # the normalised-impedance formulation keeps this at round-off; the naive
    # unnormalised form loses ~8 digits here
    assert float(mixed.reciprocity_error().max()) < 1e-13


def test_renormalize_to_the_same_impedance_is_a_no_op(sp):
    assert torch.allclose(sp.renormalize(50.0).S, sp.S, atol=1e-12)


def test_renormalize_rejects_invalid_impedances(sp):
    with pytest.raises(ValueError, match="real reference impedance"):
        sp.renormalize(torch.full((3,), 50.0 + 1j, dtype=torch.complex128))
    with pytest.raises(ValueError, match="must be positive"):
        sp.renormalize(-50.0)


# --------------------------------------------------------------------------- #
# Diagnostics
# --------------------------------------------------------------------------- #
def test_reciprocity_error_is_zero_for_a_symmetric_matrix(sp):
    assert float(sp.reciprocity_error().max()) == 0.0


def test_reciprocity_error_catches_asymmetry():
    frequency = torch.tensor([1e9], dtype=torch.float64)
    S = torch.tensor([[[0.1 + 0j, 0.8 + 0j], [0.2 + 0j, 0.1 + 0j]]],
                     dtype=torch.complex128)
    assert float(SParameters(frequency, S, 50.0).reciprocity_error()[0]) == \
        pytest.approx(0.6)


def test_unitarity_and_passivity_of_an_ideal_delay_line():
    """A lossless matched line is unitary and exactly passive."""
    frequency = torch.linspace(1e9, 2e9, 5, dtype=torch.float64)
    phase = torch.exp(-2j * math.pi * frequency * 1e-10)
    zero = torch.zeros_like(phase)
    S = torch.stack([torch.stack([zero, phase], dim=-1),
                     torch.stack([phase, zero], dim=-1)], dim=-2)
    sp = SParameters(frequency, S, 50.0)
    assert float(sp.unitarity_error().max()) < 1e-12
    assert float(sp.passivity().max()) == pytest.approx(1.0, abs=1e-12)
    assert float(sp.reciprocity_error().max()) == 0.0


def test_passivity_flags_an_active_network():
    frequency = torch.tensor([1e9], dtype=torch.float64)
    S = torch.tensor([[[0.0 + 0j, 2.0 + 0j], [2.0 + 0j, 0.0 + 0j]]],
                     dtype=torch.complex128)
    assert float(SParameters(frequency, S, 50.0).passivity()[0]) == \
        pytest.approx(2.0)


def test_lossy_network_is_passive_but_not_unitary():
    frequency = torch.tensor([1e9], dtype=torch.float64)
    S = torch.tensor([[[0.0 + 0j, 0.5 + 0j], [0.5 + 0j, 0.0 + 0j]]],
                     dtype=torch.complex128)
    sp = SParameters(frequency, S, 50.0)
    assert float(sp.passivity()[0]) < 1.0
    assert float(sp.unitarity_error()[0]) == pytest.approx(0.75)


# --------------------------------------------------------------------------- #
# Touchstone
# --------------------------------------------------------------------------- #
def _parse_touchstone(path: str):
    """Minimal reader: returns (n_ports, reference, frequencies, complex rows)."""
    reference, frequencies, blocks = None, [], []
    numbers: list = []
    with open(path) as handle:
        for line in handle:
            line = line.split("!")[0].strip()
            if not line:
                continue
            if line.startswith("#"):
                tokens = line.split()
                reference = float(tokens[tokens.index("R") + 1])
                continue
            values = [float(v) for v in line.split()]
            if line[0] not in " \t" and len(numbers) and False:
                pass
            numbers.append(values)
    # rows that start a frequency point carry an odd count (freq + pairs)
    for values in numbers:
        if len(values) % 2 == 1:
            frequencies.append(values[0])
            blocks.append(list(values[1:]))
        else:
            blocks[-1].extend(values)
    entries = [[complex(row[2 * i], row[2 * i + 1]) for i in range(len(row) // 2)]
               for row in blocks]
    n_ports = int(round(len(entries[0]) ** 0.5))
    return n_ports, reference, frequencies, entries


@pytest.mark.parametrize("n_ports", [1, 2, 3, 5])
def test_touchstone_round_trip(tmp_path, n_ports):
    """Write and read back: values, count, and the 2-port column-major quirk."""
    frequency = torch.linspace(1e9, 3e9, 3, dtype=torch.float64)
    S = reciprocal_S(3, n_ports, seed=n_ports)
    sp = SParameters(frequency, S, 50.0)
    path = sp.write_touchstone(str(tmp_path / f"net.s{n_ports}p"))

    parsed_ports, reference, frequencies, entries = _parse_touchstone(path)
    assert parsed_ports == n_ports
    assert reference == pytest.approx(50.0)
    assert frequencies == pytest.approx(frequency.tolist())
    for k, row in enumerate(entries):
        flat = torch.tensor(row, dtype=torch.complex128).reshape(n_ports, n_ports)
        expected = S[k].T if n_ports == 2 else S[k]   # 2-port order is S11 S21 S12 S22
        assert torch.allclose(flat, expected, atol=1e-9)


def test_touchstone_refuses_a_varying_reference_impedance(tmp_path):
    """Touchstone v1.0 has one reference impedance; a waveguide sweep does not."""
    frequency = torch.linspace(1e9, 2e9, 3, dtype=torch.float64)
    varying = torch.linspace(400.0, 600.0, 3, dtype=torch.float64)
    sp = SParameters(frequency, reciprocal_S(3, 2), varying)
    with pytest.raises(ValueError, match="renormalize"):
        sp.write_touchstone(str(tmp_path / "bad.s2p"))
    # the documented fix works
    sp.renormalize(50.0).write_touchstone(str(tmp_path / "good.s2p"))


def test_touchstone_records_port_names(tmp_path):
    frequency = torch.linspace(1e9, 2e9, 2, dtype=torch.float64)
    sp = SParameters(frequency, reciprocal_S(2, 2), 50.0,
                     port_names=("input", "output"))
    path = sp.write_touchstone(str(tmp_path / "named.s2p"), comment="a note")
    text = open(path).read()
    assert "input, output" in text
    assert "! a note" in text


# --------------------------------------------------------------------------- #
# Differentiability
# --------------------------------------------------------------------------- #
def test_db_gradient_matches_the_closed_form():
    r"""``d(20 log10|S|)/d|S| = 20/(|S| ln 10)``."""
    frequency = torch.tensor([1e9], dtype=torch.float64)
    magnitude = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
    S = (magnitude * torch.exp(torch.tensor(0.3j))).reshape(1, 1, 1)
    SParameters(frequency, S, 50.0).db()[0, 0, 0].backward()
    assert float(magnitude.grad) == pytest.approx(20.0 / (0.4 * math.log(10)),
                                                  rel=1e-10)


def test_gradient_flows_through_renormalisation():
    frequency = torch.tensor([1e9], dtype=torch.float64)
    raw = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    S = raw.to(torch.complex128).reshape(1, 1, 1)
    SParameters(frequency, S, 50.0).renormalize(75.0).S.abs().sum().backward()
    assert torch.isfinite(raw.grad) and float(raw.grad) != 0.0
