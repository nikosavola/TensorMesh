# Silent failure modes: non-converged Newton, random-fallback graph partitioning, and swallowed distributed tracebacks

**Labels:** `bug`, `stability`, `error-handling`

## Summary

Three places degrade to a wrong-but-plausible answer instead of reporting
failure. In a numerics library these are worse than crashes, because the output
is consumed as if it were converged.

## 1. `_newton_solve` returns a non-converged iterate with no signal

`tensormesh/sparse/nonlinear_solve.py:53-75`:

```python
for i in range(max_iter):
    ...
    if res_norm < tol:
        return u
    ...
if verbose:
    print(f"Newton solver reached max_iter ({max_iter}) with residual {res_norm:.6e}")
return u
```

Exhausting the iteration budget returns `u` silently unless `verbose=True`, and
the diagnostic goes to `print` rather than the warnings machinery. Additionally:

* the criterion is **absolute only** — `||F(u)|| < 1e-6` is meaningless without
  knowing the scale of `F`; a residual scaled by a stiff material constant never
  converges, one scaled by a soft constant "converges" immediately;
* there is no divergence or `NaN` guard, so a diverging Newton run burns all 100
  iterations and returns `inf`;
* `res_norm` is referenced after the loop and is unbound if `max_iter == 0`.

**Fix:** raise (or `warnings.warn` at minimum) on non-convergence, add a relative
criterion `||F(u)|| < rtol * ||F(u_0)|| + atol`, break on non-finite residual, and
return convergence metadata. Note the module is already marked deprecated in
favour of `torch_sla.SparseTensor.nonlinear_solve` — if removal is imminent, the
right fix may be to delete the module and re-point the docs; if it stays, it needs
the guards.

## 2. Spectral bisection falls back to a *random* partition, silently

`tensormesh/mesh/partition.py:143-169`:

```python
try:
    if n < 2048:
        L_dense = torch.diag(degrees) - A_sparse.to_dense()
        vals, vecs = torch.linalg.eigh(L_dense)
        fiedler = vecs[:, 1]
    else:
        ...
        vals, vecs = torch.lobpcg(L_sparse, k=2, largest=False)
        fiedler = vecs[:, 1]
except Exception as e:
    # Fallback to random bisection if the eigensolver fails
    labels = (torch.rand(n, device=device) > 0.5).long()
    ...
```

A coin flip per node is not a graph partition — it maximises edge cut, so the
resulting halo is essentially the whole mesh and distributed assembly
communication explodes. This happens with **no warning**, and `e` is bound but
never used, so the reason is unrecoverable. Three sub-problems:

* the bare `except Exception` also swallows `MemoryError` from the
  `A_sparse.to_dense()` path (dense `[n, n]` for `n` up to 2047 is fine, but the
  same clause covers it) and any bug in the code above it;
* `torch.lobpcg(..., k=2, largest=False)` on a graph Laplacian is unreliable
  without a preconditioner and its output ordering is not guaranteed, so
  `vecs[:, 1]` may not be the Fiedler vector — producing a bad-but-not-random
  partition that raises nothing at all;
* `torch.rand` draws from the **global** torch RNG, so the fallback perturbs the
  user's random stream and makes an ML training run non-reproducible.

**Fix:** `warnings.warn` with the captured exception before falling back; narrow
the `except` to `(torch.linalg.LinAlgError, RuntimeError)`; use a local
`torch.Generator` rather than the global RNG; prefer a deterministic fallback
(e.g. coordinate/RCB bisection, which `DSparseTensor.partition` already
implements) over random labels; and sanity-check the Fiedler candidate (constant
vector rejected, eigenvalue ordering asserted).

## 3. Distributed assembly discards tracebacks

`tensormesh/distributed/assemble.py:388-401` and `:493-506`:

```python
def _worker(i):
    try:
        ...
    except Exception as e:
        errors.append((i, e))
...
msgs = [f"Partition {pid}: {e}" for pid, e in errors]
raise RuntimeError(f"Distributed assembly failed on {len(errors)} partition(s):\n" + ...)
```

Only `str(e)` survives; the frame where the failure happened is gone, which makes
multi-GPU debugging guesswork. `BaseException` (e.g. `KeyboardInterrupt` inside a
worker thread) is not caught, leaving `results[i] is None` and reaching an
`assert r is not None` that vanishes under `python -O` — then `torch.cat` fails on
a `None`.

**Fix:** capture `traceback.format_exc()` alongside the exception and include it
in the message; chain with `raise RuntimeError(...) from errors[0][1]`; on Python
3.11+ an `ExceptionGroup` conveys all of them properly (the project requires
≥3.10, so guard or use a compat shim). Catch `BaseException` in the worker so a
dead thread is always reported.

## Acceptance criteria

* Newton non-convergence raises or warns; a test drives it to `max_iter` and
  asserts the signal. A relative tolerance is honoured.
* The partition fallback emits a `UserWarning` naming the underlying exception, is
  deterministic, and does not touch the global RNG; a test forces the eigensolver
  to fail and asserts the warning.
* A failing partition in distributed assembly surfaces the original traceback; a
  test asserts the worker's exception type and file appear in the message.
