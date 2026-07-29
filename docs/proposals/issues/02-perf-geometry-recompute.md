# perf: 78 % of a repeat assembly on a static mesh is redundant Jacobian recompute

**Labels:** `performance`, `assembly`

## Summary

`Transformation.batch_shape_grad_jxw()` recomputes shape gradients and `JxW`
from scratch on **every** call and never stores the result, so a
time-stepping / Newton loop that re-assembles on an unchanged mesh pays the full
isoparametric geometry cost each iteration. Measured on CPU, float64, 23 250
P1 triangles: **8.4 ms of a 10.8 ms `__call__` is geometry recompute (78 %)**.

## Measurement

```
repeat __call__ on a STATIC mesh, n_el=23250 : 10.8 ms
  of which batch_shape_grad_jxw              :  8.4 ms
cached geometry buffers present after 5 calls: ['_quadrature_w', '_quadrature_q', '_shape_val']
```

Note the last line: `_shape_grad` / `_jxw` are never in `_buffers`, confirming
the recompute path is taken every time.

## Root cause

`tensormesh/element/transformation.py:1284-1293`:

```python
if "_shape_grad" not in self._buffers or "_jxw" not in self._buffers:
    w, q = self.batch_quadrature(quadrature_start, quadrature_batch)
    e    = self.batch_elements_coords(element_start, element_batch)
    shape_grad, jacobian = self.element.eval_shape_grad(e, q, ...)
    jxw  = torch.einsum('q,eq->eq', w, torch.linalg.det(jacobian).abs())
    return shape_grad, jxw          # <-- computed, never registered
else:
    return (self.shape_grad[:, qs:qs+qb], self.JxW[:, qs:qs+qb])
```

The recompute branch cannot promote itself to the cache because a *partial*
quadrature batch is not a valid full buffer. So the branch that is correct is
slow, and the branch that is fast is stale (see the companion correctness
issue). The two must be fixed together: caching without invalidation makes the
staleness bug unconditional, and invalidation without caching leaves this cost
in place.

## Proposed fix

Combine with the `_geom_version` invalidation from the companion issue:

1. Compute and cache the **full** `_shape_grad` / `_jxw` on first use, then slice
   for batches — the memory footprint is identical to what `shape_grad` already
   allocates when anything touches the property.
2. Keep the current on-the-fly path only for genuine *element* batching
   (`element_batch != -1`), where the point is to avoid materialising the full
   `[n_elem, n_q, n_basis, dim]` tensor. Today the element-batch arguments are
   accepted but never exercised by `ElementAssembler.__call__`, which only
   batches quadrature.
3. While in here: `quadrature_batch=-1` in the cached branch produces
   `[start:start-1]`, i.e. a near-empty slice rather than "all remaining"
   (`transformation.py:1292`). `ElementAssembler` never hits it because it
   normalises `-1` to `n_quadrature` first, but a direct caller does. Normalise
   the sentinel inside `batch_*` instead.

## Secondary allocation wins spotted in the same path

* `SparseMatrix.from_block_coo` (`sparse/matrix.py:362-363`) materialises
  `row[:, None].repeat(1, block_size**2)` — `expand` + the broadcast arithmetic
  gives the same result without the `block_size²`-fold copy of the index arrays.
* `Condenser._compute_layout` (`operator/condense.py:202`) calls `.item()` twice
  on mask sums, forcing two device syncs on the first condensation; the counts
  can stay on-device or be folded into the `torch.arange` sizes via
  `torch.cumsum`.
* `SparseMatrix.layout_mask` allocates a dense `[n_dof, n_dof]` tensor — fine as
  a debugging aid, but it deserves a loud docstring warning since it is reachable
  from a public property.

## Acceptance criteria

* Repeated `asm(points)` on an unchanged mesh spends < 20 % of wall clock in
  geometry evaluation (i.e. the 8.4 ms above collapses to ~0 after the first
  call).
* A benchmark in CI (or at minimum a recorded number in the PR) for
  assemble-in-a-loop on ≥ 20 k elements, so this does not silently regress.
* The correctness criteria of the companion staleness issue still hold —
  caching must not resurrect the stale-geometry bug.
