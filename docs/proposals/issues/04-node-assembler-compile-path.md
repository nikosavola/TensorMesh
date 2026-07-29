# `NodeAssembler.compile()` fast path freezes the mesh geometry and breaks the documented `forward` contract

**Labels:** `bug`, `performance`, `api`

## Summary

The `compile()` fast path (advertised in the docs as "5–30× faster in tight
loops") captures the geometry tensors as **closure constants at build time** and
keys its cache only on argument *names*. Consequences:

1. `asm(points=new_points)` silently integrates on the geometry that was current
   when `compile()` first ran, and the gradient to `points` is severed;
2. the canonical load-vector form from the README — `forward(self, v, f): return
   f * v` — raises a shape error under `compile()` while working fine on the vmap
   path;
3. vector-valued `point_data` is contracted with `matmul`, which silently
   changes semantics versus the `einsum("eb...,qb->eq...")` used everywhere else.

Nothing in `tests/` exercises `compile()` at all, which is how all three survive
a green suite.

## Reproduction

```python
import torch, tensormesh as tm
from tensormesh import NodeAssembler
torch.set_default_dtype(torch.float64)

mesh = tm.Mesh.gen_rectangle(chara_length=0.3)
n, pts = mesh.points.shape[0], mesh.points

class Load(NodeAssembler):
    def forward(self, v, f):
        return f * v

f = torch.ones(n, dtype=torch.float64)

asm = Load.from_mesh(mesh)
print(float(asm(pts, point_data={"f": f}).sum()))        # 1.0
print(float(asm(pts * 2.0, point_data={"f": f}).sum()))  # 4.0   correct

asm2 = Load.from_mesh(mesh).compile(mode="disable")
asm2(pts, point_data={"f": f})
```

```
RuntimeError: The size of tensor a (42) must match the size of tensor b (3)
at non-singleton dimension 0
```

(`42` = `n_element`, `3` = `n_basis`: `f` arrives as `[n_elem, n_quad]` and `v`
as `[n_quad, n_basis]`, which do not broadcast.)

## Root cause

`tensormesh/assemble/node_assembler.py:173-235`. `_build_compiled_call` snapshots
geometry before returning the closure:

```python
shape_val       = trans.batch_shape_val(0, trans.n_quadrature)
shape_grad, jxw = trans.batch_shape_grad_jxw(quadrature_start=0,
                                             quadrature_batch=trans.n_quadrature)
shape_val_T     = shape_val.T

def compiled_call(point_data_tensors, scalar_data_tensors):
    ...  # closes over shape_val / shape_grad / jxw
```

and the cache key (`node_assembler.py:300`) is

```python
cache_key = f"call_{element_type}_{tuple(point_data_keys)}_{tuple(scalar_data_keys)}"
```

— no geometry identity, no dtype, no device, no trailing shapes. So `points` is
ignored on every subsequent call and a `[n_pt, C]` field is indistinguishable
from a `[n_pt]` field.

The interpolation also hard-codes the scalar case:

```python
args.append(torch.matmul(ele_point_data[key], shape_val_T))               # [E,B] @ [B,Q]
args.append((ele_point_data[key[4:]][:, None, :, None] * shape_grad).sum(dim=2))
```

Both assume `point_data[key]` is `[n_elem, n_basis]`. The vmap path's
`einsum("eb...,qb->eq...")` supports arbitrary trailing dims, so switching a
working assembler to `compile()` changes results for vector fields rather than
erroring.

Finally, `docs/source/user_guide/forms.rst:727-749` states the fast path "falls
back transparently to the vmap path" when its three preconditions fail — but a
*contract mismatch inside `forward`* is not one of the three, so there is no
fallback; the user gets a raw broadcast error from inside their own form.

## Proposed fix

Pick one of two directions and commit to it:

**(a) Make the fast path honest.** Move geometry lookup *inside* `compiled_call`
(read `trans.shape_grad` / `trans.JxW` per call so the `_geom_version`
invalidation from the staleness issue applies), extend the cache key with
`(dtype, device, tuple(v.shape[1:]) for each point_data)`, and route the
interpolation through the same `einsum` the vmap path uses so trailing dims
behave identically. Then wrap the `forward` invocation so a broadcast failure
falls back to vmap with a `RuntimeWarning` instead of surfacing as a user-code
error.

**(b) Deprecate it.** Given that the vmap path is now ~10 ms for 23 k elements
and `torch.compile` can be applied to the vmap path directly, a second
semantics-diverging execution path may not be worth the maintenance. If the
5–30× number still holds after the geometry-caching fix (companion perf issue),
keep it; if the gap collapses, delete it.

Either way: **add tests**. Every documented form in `forms.rst` should be
asserted equal between the vmap and fast paths, on scalar and vector
`point_data`, before and after a geometry update.

## Acceptance criteria

* `Load` above produces identical output on both paths, and `4×` after scaling
  the mesh.
* `asm.compile()(x)` with `x.requires_grad_()` yields the same gradient as the
  vmap path (`gradcheck`, float64).
* A parametrised test asserts vmap ≡ fast path for scalar and vector
  `point_data`, or the API is removed and the docs section deleted.
