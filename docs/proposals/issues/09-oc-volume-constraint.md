# `OCOptimizer` enforces an element-count-weighted volume constraint — wrong on any unstructured mesh

**Labels:** `bug`, `correctness`, `optimization`

## Summary

`OCOptimizer` treats every element as having equal volume: the volume
sensitivity defaults to `1/n_elem` per element and the achieved volume is
reported as `rho.mean()`. That identity only holds on a uniform structured grid
— the classic 99-line-topopt setting. TensorMesh's meshes come from gmsh and have
strongly varying element sizes, so the constraint that gets enforced is not the
volume constraint the user asked for, and the reported `volume` is not the volume
fraction.

The error is systematic, not noise: it biases the design toward filling regions
that happen to be finely meshed (many small elements each counted with weight
`1/n_elem`) and starving coarsely meshed regions.

## Root cause

`tensormesh/optimizer/oc.py:123-126`:

```python
if dv is None:
    dv_local = torch.ones_like(rho) / rho.numel()
```

`oc.py:148` and `:168`:

```python
if rho_new.mean() > self.vf:      # bisection test
...
'volume': self.params[0].mean().item()
```

The correct quantities on a non-uniform mesh are

$$V(\rho)=\frac{\sum_e \rho_e V_e}{\sum_e V_e},\qquad
\frac{\partial V}{\partial \rho_e}=\frac{V_e}{\sum_e V_e}$$

which reduce to the current expressions exactly when all `V_e` are equal.

Element volumes are already available — `Transformation.JxW.sum(dim=1)` is the
per-element volume — so this is a plumbing change, not new maths.

## Additional defects in the same method

* **No convergence check on the bisection.** `oc.py:131-155` breaks on the
  relative bracket width and, if `bisection_max_iter` is exhausted, silently
  returns a design that violates the volume constraint. There is no post-check
  that `V(rho_new) ≈ vf`.
* **Multi-parameter handling is broken.** The loop
  `for rho in self.params:` shares a single explicitly-passed `dc` / `dv` across
  all parameters (`oc.py:114-127`), and `self.state['lambda']` is overwritten
  each iteration (`oc.py:159`), so only the last parameter's multiplier is
  retained. Either support a list properly (per-parameter `dc`/`dv`, per-parameter
  λ, or one *joint* bisection over the concatenated design vector — which is what
  a shared volume constraint actually requires) or restrict `params` to a single
  tensor and raise otherwise.
* `rho_new` is referenced at `oc.py:158` after the loop and is unbound if
  `bisection_max_iter == 0`.
* `move_limit` is applied as an absolute density step before the `rho_min`/`rho_max`
  clamp, which is conventional — worth a docstring note that it is absolute, not
  relative, since both conventions exist in the literature.

## Proposed fix

1. Add an `element_volumes` (or `dv`) argument threaded from the assembler, and
   compute the default as `V_e / sum(V_e)` when it is supplied; keep the uniform
   default only when it is not, with a `UserWarning` that the constraint is
   element-count-weighted.
2. Use the same weights in the bisection test and in `get_volume()` /
   `get_stats()`.
3. After the bisection, assert `|V(rho_new) - vf| <= tol` and `warnings.warn`
   otherwise, reporting the achieved value.
4. Decide the multi-parameter contract and enforce it.

Also worth noting for the roadmap: ROADMAP item 3 flags that OC's monotone-
sensitivity assumption may not suit wave objectives and that MMA may be needed.
`examples/inverse_design/mma_optimizer.py` exists as an example-local
implementation — promoting a corrected MMA into `tensormesh/optimizer/` would
serve both that item and this issue.

## Acceptance criteria

* On a deliberately graded mesh (fine on one half, coarse on the other), a
  converged OC run with `vf=0.5` achieves `sum(rho_e V_e) / sum(V_e) == 0.5`
  within tolerance. The current implementation misses this by the mesh's volume
  non-uniformity.
* On a uniform mesh, results are unchanged from today (regression guard).
* Bisection non-convergence warns and reports the achieved volume fraction.
* `examples/inverse_design/compliance_topology.py` and `thermal_topology.py` still
  converge to visually equivalent designs, with the reported volume fraction now
  volume-weighted.
