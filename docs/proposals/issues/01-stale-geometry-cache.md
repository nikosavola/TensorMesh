# `update_points()` never invalidates the geometry cache — silently stale `JxW` / `shape_grad`, and autograd w.r.t. `points` is severed

**Labels:** `bug`, `correctness`, `autograd`, `priority:high`

## Summary

`Transformation.update_points()` replaces the `points` buffer but leaves every
*derived* geometry buffer (`_jacobian`, `_shape_grad`, `_jxw`, `_facet_*`,
`_nanson_scale`) in place. Because those buffers are populated lazily and keyed
only on *presence* (`if "_shape_grad" not in self._buffers`), any assembly that
happens after the cache has been warmed integrates against the **old geometry**
— no error, no warning, just wrong numbers. In the same situation the gradient
path from the assembled matrix back to `points` is silently cut, which breaks
shape / geometry optimisation.

This is the one bug in this batch that can produce *plausible but wrong* FEM
results, so it is filed first.

## Reproduction

```python
import torch, tensormesh as tm
from tensormesh import ElementAssembler
torch.set_default_dtype(torch.float64)

mesh = tm.Mesh.gen_rectangle(chara_length=0.4)
pts  = mesh.points

class Vol(ElementAssembler):
    def forward(self, u, v):            # sum(M) == |Omega|
        return u * v
    def element_energy(self, x):        # integrand 1  ->  energy == |Omega|
        return torch.ones((), dtype=x.dtype)

# --- (a) energy() ignores the new geometry entirely -----------------------
a = Vol.from_mesh(mesh)
print(float(a.energy(points=pts)))        # 1.0   (unit square)      OK
print(float(a.energy(points=pts * 2.0)))  # 1.0   -- expected 4.0    WRONG

# --- (b) __call__ is poisoned once anything warmed the cache -------------
b = Vol.from_mesh(mesh)
print(float(b(pts).values.sum()),        # 1.0
      float(b(pts * 2.0).values.sum()))  # 4.0    OK on a fresh assembler

c = Vol.from_mesh(mesh)
c.energy(points=pts)                      # <-- populates _shape_grad / _jxw
print(float(c(pts).values.sum()),        # 1.0
      float(c(pts * 2.0).values.sum()))  # 1.0   -- expected 4.0    WRONG

# --- (c) autograd w.r.t. points is gone ---------------------------------
d = Vol.from_mesh(mesh)
d.energy(points=pts)
x = pts.clone().requires_grad_(True)
torch.autograd.grad(d(x).values.sum(), x)
# RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
```

Measured output on `main` @ `c7d0992`:

```
area(ref)=1.000000  area(x2)=1.000000  expected 4.000000   -> stale
fresh assembler    : sum(M) ref=1.000000  x2=4.000000      OK
after energy() call: sum(M) ref=1.000000  x2=1.000000      -> stale
autograd BROKE: element 0 of tensors does not require grad and does not have a grad_fn
```

## Root cause

`tensormesh/element/transformation.py:137-160` — the docstring claims it
"resets derived buffers", but the body only re-registers `points`:

```python
def update_points(self, points):
    dtype, device = points.dtype, points.device   # unused
    self.register_buffer("points", points)
    self.n_points = points.shape[0]
```

Meanwhile the cache is half-wired in two opposite directions:

* the properties (`shape_grad`, `JxW`, `jacobian`, `facet_*`) cache **forever**
  (`transformation.py:378`, `:980`, `:418`, …) and are therefore stale after any
  geometry change;
* `batch_shape_grad_jxw` (`transformation.py:1284`) *only* uses the cache if it
  already exists and otherwise recomputes **without storing** — which is what
  makes a fresh assembler accidentally correct, and is also the perf problem in
  the companion issue.

Which of the two branches you get depends on call history, so correctness
depends on whether something happened to touch `.shape_grad` earlier.

## Who is affected

| Call site | Effect |
|---|---|
| `ElementAssembler.energy(points=...)` (`element_assembler.py:658-660` reads `trans.shape_grad` / `trans.JxW` directly) | always integrates on the geometry of the **first** call |
| `ElementAssembler.__call__(points=...)` / `NodeAssembler.__call__(points=...)` after any `.energy()`, `.JxW`, `.shape_grad`, or plotting access | stale |
| `distributed.assemble._warmup_assembler` (`distributed/assemble.py:378`, `:474-478`) deliberately pre-touches `shape_val` / `shape_grad` / `JxW` | **every** distributed assembly with non-initial points is stale |
| shape / geometry optimisation, moving-mesh, updated-Lagrangian, ALE | wrong values *and* no gradient |

## Proposed fix

1. Give `Transformation` a monotonically increasing `_geom_version`, bumped in
   `update_points()`. Invalidate (i.e. `self._buffers.pop(name, None)`) every
   geometry-derived buffer there — a single `_GEOMETRY_BUFFERS` tuple listing
   `_jacobian`, `_shape_grad`, `_jxw`, `_facet_shape_grad`, `_facet_jacobian`,
   `_facet_cell_jacobian`, `_nanson_scale`, `_jxf` and the `_tri` / `_quad`
   variants. `_shape_val`, `_quadrature_*` and the reference basis are geometry
   *independent* and must be kept.
2. Make `update_points()` a no-op when `points is self.points` so the common
   `asm(mesh.points)` path keeps its cache.
3. Make `batch_shape_grad_jxw` and the properties go through one shared
   accessor so there is a single caching policy instead of two.
4. Fix the docstring, or delete the claim.

## Acceptance criteria

* `energy(points=2*pts)` returns `4 * energy(points=pts)` on a unit square.
* `sum(asm(2*pts).values) == 4 * sum(asm(pts).values)` regardless of what was
  called before, including after `.energy()` and after `_warmup_assembler`.
* `torch.autograd.grad(asm(x).values.sum(), x)` returns a finite non-zero
  gradient, and a `gradcheck` of `sum(K(x))` w.r.t. `x` passes in float64.
* A regression test that warms the cache first, then asserts the scaled result —
  the current test suite (420 passed) does not catch any of the three cases
  above.
