# CI hardening: no linter, no type checker, warnings ignored, deprecated torch APIs already in the tree

**Labels:** `ci`, `safety`, `tooling`

## Summary

The project is thoroughly type-annotated and carries 20 757 lines of library
code, but CI runs `pytest` and nothing else. There is no linter, no type checker,
no warning gate, no coverage gate, and no `conftest.py`. As a result the tree
already contains deprecated PyTorch calls whose defaults are scheduled to change,
and the annotations are decorative — nothing checks them.

## What the current suite is already telling us

`pytest tests/ -v` (green: 420 passed, 17 skipped) emits, among 20 warnings:

```
tensormesh/element/normal.py:113: UserWarning: Using torch.cross without specifying the dim arg
  is deprecated. ... The default value of dim will change to agree with that of linalg.cross
  in a future release.

torch/functional.py:504: UserWarning: torch.meshgrid: in an upcoming release, it will be
  required to pass the indexing argument.
```

Both are announced behaviour changes, and the first is a live correctness hazard,
not just noise:

```python
a = torch.tensor([[1.,0,0],[0,1,0],[0,0,1]])
b = torch.tensor([[0.,1,0],[0,0,1],[1,0,0]])
torch.cross(a, b)                     # [[0,0,-1], [-1,0,0], [0,-1,0]]   <- dim=0
torch.linalg.cross(a, b, dim=-1)      # [[0,0, 1], [ 1,0,0], [0, 1,0]]   <- intended
```

`torch.cross` without `dim` picks the *first* axis of size 3, so
`element/normal.py:113` computes the wrong normals whenever the face count is
exactly 3, and will change behaviour for **all** inputs when PyTorch flips the
default. The surrounding inward/outward flip heuristic
(`normal.py:114-119`) then produces plausible-looking garbage rather than an
error. `torch.meshgrid` without `indexing=` appears at 10 further sites
(`mesh/adjacency.py:39`, `:129`, `element/plot.py:140`, `:220`,
`element/polynomial.py:750`, `:809`, `element/basis.py:443`, `:505`, `:575`).

Also in `normal.py:119`: `normals[is_inwards] *= -1` is an in-place mutation that
will raise on an autograd-tracked input; `torch.where` is the safe form.

## Proposed additions to `.github/workflows/ci.yml`

1. **Warnings as errors.** Add to `pyproject.toml`:
   ```toml
   [tool.pytest.ini_options]
   testpaths = ["tests"]
   addopts = "--strict-markers --strict-config"
   filterwarnings = [
       "error::DeprecationWarning",
       "error::FutureWarning",
       "default",                       # keep third-party UserWarnings visible
   ]
   markers = ["cuda: requires a CUDA device"]
   ```
   Fix the two deprecated APIs above first (pin `dim=-1`, pass `indexing="ij"`),
   otherwise the gate lands red.
2. **Lint.** `ruff check` + `ruff format --check`. Start with a narrow rule set
   (`E`, `F`, `B`, `UP`, `NPY`, `TID`) and `# noqa`-baseline the rest so the job
   goes green on day one; tighten over time. `ruff` would also have caught the
   unused `dtype, device` locals in `Transformation.update_points`, the bound-but-
   unused `except ... as e`, and the possibly-unbound `rho_new` / `res_norm` /
   `lam_mid` noted in the other issues.
3. **Type check.** `mypy tensormesh/` (or `pyright`) in non-strict mode with
   `ignore_missing_imports`. The codebase already annotates heavily and uses
   ~40 `# type: ignore` comments — none of which are currently verified to be
   necessary or sufficient.
4. **Coverage.** `pytest-cov` is already in the `test` extra but unused. Report
   coverage and set a non-regression floor rather than an absolute target.
5. **Example smoke tests.** `examples/` holds ~30 scripts and is the project's
   main documentation surface; several already have paired tests
   (`tests/assemble/test_*_example.py`) but most do not. A nightly job running the
   cheap ones at coarse resolution would catch API drift before users do.
6. **A CUDA job.** Every GPU path (`sparse/solve/cudss_solve.py`,
   `sparse/mm/cupy_mm.py`, `distributed/`) is `skipif`-gated and therefore
   **never executed** in CI — 17 of the 437 tests skip locally for this reason.
   A self-hosted or on-demand GPU runner, even weekly, would cover the code paths
   the README leads with.
7. **`conftest.py`.** There is none. A single root conftest should set
   `torch.set_default_dtype(torch.float64)` (the stated project convention),
   seed the RNG, and define the `cuda` marker/skip logic that is currently
   copy-pasted per test file.

## Packaging inconsistency, same area

`requirements.txt` pins `torch-sla>=0.2.1` while `pyproject.toml` requires
`torch-sla>=0.3.0`, and `sparse/matrix.py:24` prints an install hint for
`torch-sla>=0.2.0`. Three sources of truth for one lower bound. `requirements.txt`
is not referenced by the build or by CI — either delete it in favour of
`pyproject.toml` (recommended) or generate it from the project metadata, and fix
the hint string.

## Acceptance criteria

* `ruff check`, `ruff format --check`, and a type-check job all run on PRs and are
  green.
* `filterwarnings = ["error::DeprecationWarning", "error::FutureWarning"]` is
  active and the suite passes, with `torch.cross(dim=-1)` and
  `torch.meshgrid(indexing=...)` fixed.
* A root `conftest.py` exists and the per-file dtype/seed/skip boilerplate is
  removed.
* One lower bound for `torch-sla`, in `pyproject.toml`.
* A tracked plan (even if not yet enabled) for the CUDA job.
