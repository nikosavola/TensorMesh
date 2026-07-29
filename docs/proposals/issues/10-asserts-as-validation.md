# 464 `assert` statements carry the library's input validation — all of it disappears under `python -O`

**Labels:** `safety`, `error-handling`, `good-first-issue`

## Summary

`tensormesh/` contains **464** `assert` statements, and they are the primary
mechanism for validating *public API arguments* — shapes, dtypes, devices,
sparsity-pattern identity, element-data conformance. Python removes every one of
them under `-O` / `PYTHONOPTIMIZE=1`. In that mode the library does not report bad
input; it computes something. Several of the stripped checks are the only thing
standing between a shape mismatch and a silently mis-scattered global matrix.

There are also 17 `raise Exception(...)` sites, which force callers to catch the
base class and cannot be handled selectively.

## Why this matters here specifically

The dangerous cases are the ones where the operation *succeeds* without the
assert, rather than failing a few lines later:

| Site | Stripped check | Consequence under `-O` |
|---|---|---|
| `operator/condense.py:293` | `matrix.has_same_layout(self.layout_signature)` | condensation applies a **cached edge mask from a different sparsity pattern** — a silently wrong linear system |
| `assemble/projector.py:108-109` | device + `from_shape` match | `index_add_` scatters with a mismatched leading shape |
| `assemble/element_assembler.py:296-300` | `element_data[key][et].shape[0] == n_element` | per-element coefficients misaligned against elements |
| `assemble/element_assembler.py:204-217` | rank/shape of the `forward` return | wrong-rank integrand reaches `einsum` |
| `distributed/assemble.py:433` | `assert r is not None` | `torch.cat` on a `None` from a dead worker thread |
| `assemble/topology.py:154` | order-`n` edge node on the uniform lattice | wrong DOF slot assignment for `order >= 3` |
| `ode/explicit_rungekutta.py:60-66` | Butcher tableau consistency (`sum(b) == 1`, lower-triangular `a`) | a silently inconsistent integrator |

## Proposed fix

Draw a line and apply it mechanically:

* **Public-API argument validation → real exceptions.** `TypeError` for dtype /
  type problems, `ValueError` for shape / value problems, `RuntimeError` for state
  problems (stale layout, uninitialised cache). Keep the existing messages, which
  are generally good and f-string-formatted.
* **Internal invariants → keep `assert`.** Post-conditions and
  "cannot-happen" branches are exactly what `assert` is for; those are fine to
  strip.
* Replace the 17 `raise Exception(...)` with the specific classes.
* Add a short "error handling" convention paragraph to `CONTRIBUTING.md` so the
  distinction survives future PRs.

This is large but almost entirely mechanical, and it partitions cleanly by module
— good for parallel or incremental work. Suggested order, highest risk first:
`operator/condense.py`, `assemble/projector.py`, `assemble/*_assembler.py`,
`assemble/topology.py`, `ode/`, then the rest.

## Guard against regression

Add a CI job that runs the suite under `-O`:

```yaml
- name: Run test suite with assertions stripped
  run: python -O -m pytest tests/ -q
```

Today that job would pass while proving nothing (no test asserts that bad input is
rejected). So pair it with a small `tests/test_input_validation.py` that feeds
each converted call site malformed input and asserts the specific exception type —
those tests must pass under both `python` and `python -O`, which is precisely the
property being established.

## Acceptance criteria

* No `assert` remains in a code path that validates a caller-supplied argument in
  the public API surface (`Mesh`, `*Assembler`, `SparseMatrix`, `Condenser`,
  `Projector`, `ode`, `optimizer`).
* Zero `raise Exception(...)` in `tensormesh/`.
* `python -O -m pytest tests/` is green in CI, including the new validation tests.
* `CONTRIBUTING.md` documents the assert-vs-exception rule.
