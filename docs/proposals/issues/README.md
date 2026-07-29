# Code-health proposals — 2026-07 audit

> **Status: all of these are implemented.** Each has a branch off `main` with the
> fix, tests, and a commit message recording the measurement or reproduction.
> The branch table is at the bottom.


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

## Implementation branches

Each branch is independent, cut from `main`, and green on the full suite.

| Branch | Issues | Notes |
|---|---|---|
| `claude/fix-geometry-cache-invalidation` | [01](01-stale-geometry-cache.md), [02](02-perf-geometry-recompute.md) | Fixed together — one root cause. Repeat `__call__` 10.8 ms → 6.9 ms; geometry recompute 8.4 ms → 0. |
| `claude/fix-scalar-data` | [03](03-scalar-data-broken.md) | Also removes the workaround comment in `test_mixed.py`. |
| `claude/fix-node-assembler-compile` | [04](04-node-assembler-compile-path.md) | Adds `compile(validate=True)` — parity against vmap on first call. |
| `claude/fix-sparse-dtype` | [05](05-from-scipy-coo-precision.md) | Default `dtype` is now `None` (keep source). |
| `claude/fix-assembler-side-effects` | [06](06-assembler-hidden-mutation.md) | Shares `assemble/_inputs.py` with the `scalar-data` branch — additive merge. |
| `claude/perf-build-edges` | [07](07-perf-build-edges.md) | 1.8–3.2× measured, bit-identical against a kept scipy oracle. |
| `claude/fix-silent-fallbacks` | [08](08-silent-fallbacks.md) | Newton, graph partitioning, distributed tracebacks. |
| `claude/fix-oc-volume-constraint` | [09](09-oc-volume-constraint.md) | New `element_volumes` argument; joint bisection for multi-parameter. |
| `claude/validation-exceptions` | [10](10-asserts-as-validation.md) | Suite now passes **identically** under `python -O` (was 4 failures). |
| `claude/ci-hardening` | [11](11-ci-hardening.md) | Lint/typecheck/warnings/`-O`/coverage jobs; fixed 7 defects they found. |
| `claude/fix-pyvista-tempfile` | [12](12-pyvista-tempfile-rng.md) | Verified against a real pyvista install. |
| `claude/perf-distributed` | [13](13-perf-distributed-threads.md) | Benchmark shows the threaded path is **0.62–0.73×** — slower than sequential on CPU. |

### Merge order

`ci-hardening` and `validation-exceptions` touch the most files; land the
narrow correctness branches first. `fix-geometry-cache-invalidation` and
`fix-node-assembler-compile` both concern geometry freshness — the former first.
`fix-scalar-data` and `fix-assembler-side-effects` each add
`tensormesh/assemble/_inputs.py` with different helpers; whichever lands second
needs a one-hunk additive merge in that file.

## Found while implementing (not in the original audit)

Three things surfaced only once the fixes were written and run:

1. **`examples/inverse_design/thermal_topology.py` is broken on `main`.**
   `Condenser` rejects the matrix from a per-iteration rebuilt assembler,
   because `layout_signature` is sequence-identity rather than value based. It
   fails identically before and after the OC change, so it is left alone — but
   it is a shipped example that no test covers, which is exactly the gap the CI
   issue's "example smoke tests" item describes.
2. **`BatchLinearElasticitySolver.create_3d` has two dead domains.** mypy caught
   `Mesh.gen_cylinder` (does not exist) and an `element_type` argument
   `gen_hollow_cube` does not accept — two of four advertised 3D domains raise.
   Handled on `claude/ci-hardening`; a real cylinder generator is separate work.
3. **A validation error message was itself broken.** `element_assembler` /
   `node_assembler` built their point-dimension message from
   `transformation.dimension`, which does not exist (`dim` does). Because an
   assert message is only evaluated on failure, the error path raised
   `AttributeError` and had never been exercised. Fixed on
   `claude/validation-exceptions`.

Two claims in the original drafts needed correcting, both noted in the relevant
commits: issue 11 said ten `torch.meshgrid` sites lacked `indexing=` (only two
did — the rest pass it on a continuation line), and issue 07's 5–6× estimate
measured 1.8–3.2× once benchmarked properly across element types.
