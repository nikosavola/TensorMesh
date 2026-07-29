# `SparseMatrix.from_scipy_coo` hard-casts values to float32 — silent precision loss and dropped imaginary part

**Labels:** `bug`, `correctness`, `sparse`

## Summary

`from_scipy_coo` downcasts the value array to `np.float32` **before** honouring
the requested `dtype`. Requesting `torch.float64` therefore returns float32
values widened back to float64 — 8 significant digits lost with no warning — and
requesting a complex dtype returns the real part only.

FEM assembly is float64 by project convention (see the CI note: "CPU + float64 by
convention"), and complex Helmholtz / PML shipped in #39, so both failure modes
sit directly on supported paths.

## Reproduction

```python
import numpy as np, scipy.sparse, torch
from tensormesh.sparse import SparseMatrix

val = 1.0 + 1e-12
A = scipy.sparse.coo_matrix((np.array([val]), ([0], [0])), shape=(1, 1))
print(repr(float(SparseMatrix.from_scipy_coo(A, dtype=torch.float64).values[0])))

Ac = scipy.sparse.coo_matrix((np.array([1 + 2j]), ([0], [0])), shape=(1, 1))
print(SparseMatrix.from_scipy_coo(Ac, dtype=torch.complex128).values)
```

```
1.0                                              # 1e-12 gone
ComplexWarning: Casting complex values to real discards the imaginary part
tensor([1.+0.j])                                 # imaginary part gone
```

## Root cause

`tensormesh/sparse/matrix.py:282`:

```python
edata = torch.from_numpy(matrix.data.astype(np.float32)).to(device).type(dtype)
```

The `astype(np.float32)` is unconditional; `.type(dtype)` afterwards can only
widen the already-truncated values. The default `dtype=torch.float` also
disagrees with the rest of the library, which is float64 throughout.

`SparseMatrix.random` and `random_from_layout` (`matrix.py:396`, `:436`) inherit
the same float32 default, so a "random float64 test matrix" is really a float32
matrix — which quietly weakens any solver test built on it.

## Proposed fix

```python
edata = torch.from_numpy(matrix.data).to(device)
if dtype is not None:
    edata = edata.to(dtype)
```

plus:

* accept any `scipy.sparse` format, not just COO — `matrix = matrix.tocoo()`
  first, since `from_scipy_coo(A.tocsr())` currently fails on `.row`;
* raise a clear `TypeError` when a complex source matrix is asked for a real
  `dtype` instead of relying on numpy's `ComplexWarning`;
* change the default `dtype` to `None` (meaning "keep the source dtype"), or at
  minimum to `torch.float64` to match the library convention. This is an API
  change, so note it in the changelog.

## Acceptance criteria

* Round-trip `float64 -> SparseMatrix -> float64` is bit-exact.
* Round-trip `complex128` preserves the imaginary part.
* `from_scipy_coo(A.tocsr())` works.
* A regression test asserting bit-exactness for float64 and complex128, plus a
  `TypeError` for the complex→real request.
