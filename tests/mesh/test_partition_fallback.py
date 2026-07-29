"""The spectral-bisection fallback must be loud, deterministic, and RNG-free.

It used to ``except Exception`` and assign a coin flip per node. A random
labelling maximises the edge cut — so the halo of any distributed assembly built
on it is essentially the whole subgraph — and it drew from torch's *global*
generator, which made a seeded run's reproducibility depend on whether the
eigensolver happened to fail.
"""
import pytest
import torch

from tensormesh.mesh import partition as P
from tensormesh.sparse import SparseMatrix


def _path_graph(n):
    """Adjacency of a path 0-1-2-...-(n-1); its Fiedler cut is the midpoint."""
    rows, cols = [], []
    for i in range(n - 1):
        rows += [i, i + 1]
        cols += [i + 1, i]
    row = torch.tensor(rows)
    col = torch.tensor(cols)
    return SparseMatrix(torch.ones(len(rows), dtype=torch.float64), row, col, (n, n))


def test_spectral_bisection_works_on_a_path():
    n = 32
    adj = _path_graph(n)
    a, b = P._spectral_bisection_gpu(adj, torch.arange(n))
    assert a.numel() + b.numel() == n
    assert set(a.tolist()) | set(b.tolist()) == set(range(n))
    # a path splits contiguously
    assert max(a.tolist()) < min(b.tolist()) or max(b.tolist()) < min(a.tolist())


def test_eigensolver_failure_warns_and_stays_deterministic(monkeypatch):
    n = 16
    adj = _path_graph(n)

    def boom(*args, **kwargs):
        raise torch.linalg.LinAlgError("simulated eigensolver failure")

    monkeypatch.setattr(torch.linalg, "eigh", boom)

    with pytest.warns(UserWarning, match="spectral bisection"):
        a1, b1 = P._spectral_bisection_gpu(adj, torch.arange(n))
    with pytest.warns(UserWarning, match="spectral bisection"):
        a2, b2 = P._spectral_bisection_gpu(adj, torch.arange(n))

    assert torch.equal(a1, a2) and torch.equal(b1, b2)     # deterministic
    assert a1.numel() + b1.numel() == n                    # still a partition
    assert set(a1.tolist()) | set(b1.tolist()) == set(range(n))


def test_fallback_does_not_touch_the_global_rng(monkeypatch):
    n = 16
    adj = _path_graph(n)
    monkeypatch.setattr(
        torch.linalg, "eigh",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))

    torch.manual_seed(7)
    expected = torch.rand(3)

    torch.manual_seed(7)
    with pytest.warns(UserWarning):
        P._spectral_bisection_gpu(adj, torch.arange(n))
    assert torch.equal(torch.rand(3), expected)


def test_fallback_names_the_underlying_cause(monkeypatch):
    adj = _path_graph(8)
    monkeypatch.setattr(
        torch.linalg, "eigh",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("cholesky blew up")))
    with pytest.warns(UserWarning, match="cholesky blew up"):
        P._spectral_bisection_gpu(adj, torch.arange(8))


def test_memory_error_is_not_swallowed(monkeypatch):
    """The old bare `except Exception` also caught MemoryError from to_dense()."""
    adj = _path_graph(8)
    monkeypatch.setattr(
        torch.linalg, "eigh",
        lambda *a, **k: (_ for _ in ()).throw(MemoryError("out of memory")))
    with pytest.raises(MemoryError):
        P._spectral_bisection_gpu(adj, torch.arange(8))


# --------------------------------------------------------------------------
# Fiedler validation
# --------------------------------------------------------------------------

def test_validate_fiedler_accepts_an_ordered_eigensolve():
    vals = torch.tensor([0.0, 0.5, 1.0])
    vecs = torch.tensor([[1.0, -1.0, 0.0],
                         [1.0, 0.0, 1.0],
                         [1.0, 1.0, -1.0]])
    fiedler, reason = P._validate_fiedler(vals, vecs)
    assert reason is None
    assert torch.equal(fiedler, vecs[:, 1])


def test_validate_fiedler_rejects_unordered_eigenvalues():
    """lobpcg can return the pair out of order; column 1 is then not Fiedler."""
    vals = torch.tensor([1.0, 0.0])
    vecs = torch.eye(2)
    fiedler, reason = P._validate_fiedler(vals, vecs)
    assert fiedler is None
    assert "unordered" in reason


def test_validate_fiedler_rejects_a_constant_vector():
    vals = torch.tensor([0.0, 0.0])
    vecs = torch.ones(4, 2)
    fiedler, reason = P._validate_fiedler(vals, vecs)
    assert fiedler is None
    assert "constant" in reason


def test_validate_fiedler_rejects_too_few_eigenvectors():
    fiedler, reason = P._validate_fiedler(torch.tensor([0.0]), torch.ones(4, 1))
    assert fiedler is None
    assert ">= 2" in reason


def test_validate_fiedler_rejects_nonfinite():
    vals = torch.tensor([0.0, float("nan")])
    vecs = torch.eye(2)
    fiedler, reason = P._validate_fiedler(vals, vecs)
    assert fiedler is None
    assert "non-finite" in reason


def test_bad_fiedler_falls_back_with_a_warning(monkeypatch):
    """An unordered eigensolve is a silent wrong-partition, not an exception."""
    adj = _path_graph(12)
    monkeypatch.setattr(
        torch.linalg, "eigh",
        lambda *a, **k: (torch.tensor([1.0, 0.0] + [2.0] * 10), torch.eye(12)))
    with pytest.warns(UserWarning, match="unordered"):
        a, b = P._spectral_bisection_gpu(adj, torch.arange(12))
    assert a.numel() + b.numel() == 12
