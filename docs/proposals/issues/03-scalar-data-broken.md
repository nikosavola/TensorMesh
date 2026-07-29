# `scalar_data` is unusable on `ElementAssembler` / `NodeAssembler` (inverted vmap dims) and detaches gradients

**Labels:** `bug`, `api`, `autograd`

## Summary

`scalar_data` is documented as a first-class argument of
`ElementAssembler.__call__` ("Global scalars passed verbatim to `forward` (no
broadcasting)") but any use of it raises `ValueError` from `vmap`. Two
independent defects stack:

1. the broadcast descriptor is **inverted** — scalars are declared as
   *mapped* over every axis instead of *closed over*;
2. the values are rebuilt with `torch.tensor(v)`, which copies **and detaches**,
   so even after (1) is fixed a `requires_grad` scalar parameter would silently
   contribute no gradient.

`MixedElementAssembler` handles scalars correctly, so the feature works on
exactly one of the three assembler families.

## Reproduction

```python
import torch, tensormesh as tm
from tensormesh import ElementAssembler
torch.set_default_dtype(torch.float64)

mesh = tm.Mesh.gen_rectangle(chara_length=0.4)

class Mass(ElementAssembler):
    def forward(self, u, v, c):
        return c * u * v

c = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
Mass.from_mesh(mesh)(mesh.points, scalar_data={"c": c})
```

```
ValueError: vmap(forward, in_dims=(None, None, 0), ...)(<inputs>): Got in_dim=0
for some input, but that input is a Tensor of dimensionality 0 so expected
in_dim to satisfy -0 <= in_dim < 0.

UserWarning: To copy construct from a tensor, it is recommended to use
sourceTensor.detach()...
```

The warning is defect (2) firing on the way in, before defect (1) aborts the call.

## Root cause

`tensormesh/assemble/element_assembler.py:338-339`:

```python
(lambda x: x in scalar_data.keys(),
                        InputBroadcast(True, True,  True,  True )),
```

`InputBroadcast.__init__` maps `True -> 0` ("map over dim 0") and
`False -> None` ("broadcast"), so a global scalar is declared as mapped over
element, quadrature, `u` **and** `v` — the exact opposite of the intent. A 0-dim
tensor has no dim 0, hence the error. `NodeAssembler` repeats it at
`node_assembler.py:324-325`.

Line `element_assembler.py:306` (and `:575`, `mixed_assembler.py:999`):

```python
scalar_data = {k: torch.tensor(v) for k, v in scalar_data.items()}
```

`torch.tensor()` on an existing tensor copies out of the autograd graph. For a
library whose headline feature is end-to-end differentiability this is the
dangerous half of the bug: a calibration / inverse-design script that puts a
learnable material constant in `scalar_data` gets no gradient and no error.

The project is aware of the symptom — `tests/assemble/test_mixed.py:125` notes
*"nu is baked in: ElementAssembler's scalar_data dispatch cannot […]"* — but the
public docstring still advertises the argument.

## Proposed fix

```python
(lambda x: x in scalar_data.keys(),
                        InputBroadcast(False, False, False, False)),
```

and replace the coercion with a non-detaching one:

```python
scalar_data = {
    k: v if isinstance(v, torch.Tensor) else torch.as_tensor(v)
    for k, v in scalar_data.items()
}
```

(`torch.as_tensor` on a tensor is a no-op and preserves the graph; only genuine
Python scalars get wrapped.) Apply to all three sites, and align the dtype/device
of wrapped Python scalars with `points` so a float64 assembler doesn't get a
float32 constant.

## Acceptance criteria

* `asm(points, scalar_data={"c": c})` assembles for a 0-dim tensor, a Python
  `float`, and a Python `int`.
* `torch.autograd.grad(K.values.sum(), c)` returns the analytically correct
  value (for `Mass` above: `sum(M_values) / c`), and `gradcheck` passes.
* No `UserWarning` about copy-construction is emitted.
* Same three assertions for `NodeAssembler`, and the `scalar_data` workaround
  comment in `tests/assemble/test_mixed.py` is removed.
