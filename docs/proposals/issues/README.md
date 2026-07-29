# Code-health proposals — 2026-07 audit

Issue drafts from an audit of `main` @ `c7d0992` (v0.2.0), focused on **code
safety, stability, and performance**. Every claim below was reproduced against a
live CPU/float64 install; the baseline test suite is green (**420 passed,
17 skipped** in 82 s), which is why none of these are caught today.

Each file is a self-contained GitHub issue body: symptom, runnable
reproduction, root cause with `file:line`, proposed fix, acceptance criteria.

## Correctness — verified, silent, wrong numbers

| # | Issue | Verified symptom |
|---|---|---|
| [01](01-stale-geometry-cache.md) | `update_points()` never invalidates the geometry cache | scaling a unit square 2× still reports area `1.0` instead of `4.0`; `d/d(points)` is severed |
| [03](03-scalar-data-broken.md) | `scalar_data` unusable on `ElementAssembler` / `NodeAssembler` | `ValueError` from `vmap`; `torch.tensor(v)` also detaches gradients |
| [04](04-node-assembler-compile-path.md) | `compile()` fast path freezes geometry, breaks the `forward` contract | the README's `f * v` load form raises under `compile()`; zero test coverage |
| [05](05-from-scipy-coo-precision.md) | `from_scipy_coo` hard-casts to float32 | `1.0 + 1e-12` → `1.0`; complex loses its imaginary part |
| [06](06-assembler-hidden-mutation.md) | `__call__` mutates caller state | one float32 call silently downcasts `from_assembler` siblings; `point_data` gains an `"x"` key |
| [09](09-oc-volume-constraint.md) | OC volume constraint is element-count-weighted | wrong constraint on any graded/unstructured mesh |

## Stability & safety

| # | Issue |
|---|---|
| [08](08-silent-fallbacks.md) | Non-converged Newton returns silently; spectral bisection falls back to a *random* partition; distributed tracebacks discarded |
| [10](10-asserts-as-validation.md) | 464 `assert`s carry public input validation — all stripped under `python -O` |
| [11](11-ci-hardening.md) | No linter, type checker, warning gate, coverage gate, or `conftest.py`; deprecated `torch.cross` / `torch.meshgrid` already in-tree |
| [12](12-pyvista-tempfile-rng.md) | `mesh_to_pyvista` writes scratch files to the CWD and consumes the global NumPy RNG |

## Performance — measured

| # | Issue | Measurement |
|---|---|---|
| [02](02-perf-geometry-recompute.md) | Geometry recomputed on every assembly | **8.4 ms of a 10.8 ms `__call__`** (78 %) on 23 250 static P1 triangles |
| [07](07-perf-build-edges.md) | `build_edges` round-trips through scipy on the host | pure-torch equivalent is **5–6× faster**, bit-identical, and GPU-sync-free |
| [13](13-perf-distributed-threads.md) | Single-process multi-GPU assembly is GIL-serialised | needs a benchmark before refactoring; docstring currently overclaims |

## Suggested order

1. **[01] + [02] together.** They share one root cause — the caching layer is
   wired in two contradictory directions. Fixing either alone makes the other
   worse: caching without invalidation makes the staleness unconditional;
   invalidation without caching leaves the 78 % recompute in place. This pair is
   the highest-value change in the batch.
2. **[11] then [10].** The CI gate makes every later fix verifiable, and `ruff`
   alone would have flagged the unused locals, unused `except … as e` bindings,
   and possibly-unbound names called out across [08], [09], and [01].
3. **[03], [05], [06]** — small, self-contained, each a real silent-wrongness fix.
4. **[04], [09], [08], [12]** — larger or requiring an API decision.
5. **[07], [13]** — performance, once the correctness work has settled.

## Not in scope

Feature work already tracked in [`ROADMAP.md`](../../../ROADMAP.md) — 3D face-DOF
orientation, distributed mixed assembly, H(div)/H(curl) elements, the metamaterial
TopOpt example — is deliberately excluded. These issues are about the code that
already exists.
