"""``from_scipy_coo`` must not silently change the numeric type of the values.

It used to run ``matrix.data.astype(np.float32)`` unconditionally *before*
honouring ``dtype``, so a float64 request came back with float32 precision
widened again, and a complex matrix lost its imaginary part with only a numpy
``ComplexWarning``.
"""
import numpy as np
import pytest
import scipy.sparse
import torch

from tensormesh.sparse import SparseMatrix


def _one_by_one(value):
    return scipy.sparse.coo_matrix(
        (np.array([value]), (np.array([0]), np.array([0]))), shape=(1, 1))


def test_float64_round_trip_is_bit_exact():
    value = 1.0 + 1e-12                      # not representable in float32
    A = SparseMatrix.from_scipy_coo(_one_by_one(value), dtype=torch.float64)
    assert A.values.dtype == torch.float64
    assert float(A.values[0]) == value


def test_default_dtype_preserves_the_source():
    A = SparseMatrix.from_scipy_coo(_one_by_one(1.0 + 1e-12))
    assert A.values.dtype == torch.float64
    assert float(A.values[0]) == 1.0 + 1e-12


def test_complex_round_trip_keeps_the_imaginary_part():
    A = SparseMatrix.from_scipy_coo(_one_by_one(1 + 2j), dtype=torch.complex128)
    assert A.values.dtype == torch.complex128
    assert complex(A.values[0]) == 1 + 2j


def test_complex_default_stays_complex():
    A = SparseMatrix.from_scipy_coo(_one_by_one(1 + 2j))
    assert A.values.is_complex()
    assert complex(A.values[0]) == 1 + 2j


def test_complex_to_real_raises_instead_of_dropping_data():
    with pytest.raises(TypeError, match="imaginary part"):
        SparseMatrix.from_scipy_coo(_one_by_one(1 + 2j), dtype=torch.float64)


def test_explicit_downcast_still_allowed():
    A = SparseMatrix.from_scipy_coo(_one_by_one(1.5), dtype=torch.float32)
    assert A.values.dtype == torch.float32
    assert float(A.values[0]) == 1.5


@pytest.mark.parametrize("fmt", ["csr", "csc", "coo", "lil", "dok"])
def test_accepts_any_scipy_format(fmt):
    dense = np.array([[1.0, 0.0], [0.0, 2.5]])
    A = SparseMatrix.from_scipy_coo(scipy.sparse.coo_matrix(dense).asformat(fmt))
    assert A.shape == (2, 2)
    assert torch.allclose(
        A.to_dense(), torch.tensor(dense, dtype=A.values.dtype), atol=0)


def test_full_matrix_round_trip_matches_scipy():
    rng = np.random.default_rng(0)
    dense = rng.standard_normal((6, 4))
    dense[dense < 0.3] = 0.0
    scipy_mat = scipy.sparse.coo_matrix(dense)
    A = SparseMatrix.from_scipy_coo(scipy_mat, dtype=torch.float64)
    back = A.to_scipy_coo()
    np.testing.assert_array_equal(back.toarray(), scipy_mat.toarray())


def test_random_helper_keeps_its_documented_default():
    """`random` names float32 explicitly; the new default must not change it."""
    A = SparseMatrix.random(8, 8, density=0.4)
    assert A.values.dtype == torch.float32
    B = SparseMatrix.random(8, 8, density=0.4, dtype=torch.float64)
    assert B.values.dtype == torch.float64
