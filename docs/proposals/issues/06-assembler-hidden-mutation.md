# `__call__` mutates caller state: implicit whole-module dtype cast leaks across `from_assembler` siblings, and `point_data` is written to in place

**Labels:** `bug`, `api`, `correctness`

## Summary

`ElementAssembler.__call__` performs two undocumented mutations of state it does
not own:

1. `self = self.type(points.dtype).to(points.device)` — `nn.Module.to()` is
   **in-place**, so the dtype of the assembler (and of every buffer it shares)
   is silently rewritten to match whatever `points` happens to be. Because
   `from_assembler` shares `projector` / `transformation` / `elements` *by
   reference*, calling one assembler in float32 downcasts its siblings' geometry
   buffers to float32 too.
2. `point_data["x"] = points` — the caller's dictionary is mutated, gaining an
   `"x"` key it never put there.

Both are silent, and (1) can degrade a whole simulation's precision from a single
mixed-dtype call.

## Reproduction

```python
import torch, tensormesh as tm
from tensormesh import ElementAssembler
torch.set_default_dtype(torch.float64)
mesh = tm.Mesh.gen_rectangle(chara_length=0.4)

class Mass(ElementAssembler):
    def forward(self, u, v):
        return u * v

# (1) sibling aliasing
p = Mass.from_mesh(mesh)
q = Mass.from_assembler(p)
print(p.dtype, q.dtype)                     # float64 float64
q(mesh.points.float())                      # only q is called
print(p.dtype)                              # float32  <-- p was never called
print(p.transformation["triangle"] is q.transformation["triangle"])   # True

# (2) caller dict mutation
pd = {"kappa": torch.ones(mesh.points.shape[0], dtype=torch.float64)}
Mass.from_mesh(mesh)(mesh.points, point_data=pd)
print(pd.keys())                            # dict_keys(['kappa', 'x'])
```

## Root cause

`tensormesh/assemble/element_assembler.py:318-320` (mirrored at `:583-584` in
`energy()` and `node_assembler.py:288-290`):

```python
point_data["x"] = points
self = self.type(points.dtype).to(points.device)
```

`from_assembler` (`element_assembler.py:781-786`) hands the *same* module objects
to the new instance, which is exactly the intended speed-up — but it makes the
in-place cast a cross-object side effect. The rebinding of the local name `self`
is also misleading: it suggests a functional cast, while the mutation has already
happened to the instance.

Downstream symptoms of (1): a stiffness assembler and a mass assembler sharing
topology (the documented pattern for time-dependent problems) can end up at
different precisions depending on call order, and a stray float32 input
permanently degrades both. Symptom of (2): a `point_data` dict reused across
assemblers accumulates keys, and `"x"` collides with a user field genuinely named
`x` — the user's field is overwritten by the coordinates without warning.

## Proposed fix

* Do not mutate the caller's mapping. Build the working dict locally:
  ```python
  point_data = {**point_data, "x": points} if point_data else {"x": points}
  ```
  and raise a `ValueError` if the caller already supplied `"x"` with a different
  tensor, rather than silently overwriting.
* Replace the implicit cast with an explicit contract. Preferred: **validate,
  don't coerce** — raise a `TypeError` when `points.dtype != self.dtype`, telling
  the user to call `.type()` / `.to()` themselves. That matches how `.device`
  mismatches are already surfaced by `Projector.__call__`
  (`assemble/projector.py:108`) and removes the aliasing hazard entirely. If
  auto-coercion must be kept for backwards compatibility, gate it behind a
  keyword (`coerce_dtype=True`) and emit a `UserWarning` on the downcast
  direction (float64 → float32), which is the harmful one.
* Document in `from_assembler` that geometry buffers are **shared, mutable
  state**, and that a dtype/device change on one assembler affects all siblings.
* Drop the misleading `self = ...` rebinding.

## Acceptance criteria

* A `point_data` dict passed in is byte-for-byte unchanged after the call.
* Passing a user field literally named `"x"` either works or raises — it does not
  get silently replaced by the node coordinates.
* Calling a `from_assembler` sibling with a different dtype either raises or
  warns; it never silently mutates the other assembler's buffers.
* Regression tests for all three.
