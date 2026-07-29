# perf: single-process multi-GPU assembly is GIL-serialised, and the assemblers it warms are the ones that go stale

**Labels:** `performance`, `distributed`

## Summary

`_element_assemble_all` / `_node_assemble_all` run per-partition assembly in
Python `threading.Thread` workers, described in the module docstring as
"Phase 2 (parallel threads) … pure computation, all lazy state already cached".
On CPU (gloo, or the single-process CPU path exercised in
`tests/distributed/`) that is not parallel at all: `vmap` dispatch,
`inspect.signature` parsing, the per-argument `einsum` construction, and the
Python-level loop over element types all hold the GIL. On CUDA the threads do
overlap, but only to the extent that kernel launches are asynchronous — they
share the default stream per device, so launch latency is serialised.

Separately, the warm-up these functions perform is what activates the
stale-geometry bug: `_warmup_assembler` deliberately touches `shape_val`,
`shape_grad` and `JxW`, which populates the never-invalidated caches. Any
distributed assembly that passes non-initial `points` therefore integrates on
stale geometry. That half is tracked in the geometry-cache issue; it is noted here
because the fix order matters — fixing the cache first makes this refactor
measurable.

## Root cause

`tensormesh/distributed/assemble.py:382-415` (and `:487-520` for the node path):

```python
def _worker(i):
    try:
        asm, orig_nid, submesh = assemblers[i]
        device = asm.device
        if device.type == 'cuda':
            torch.cuda.set_device(device)
        K_local: SparseMatrix = asm(**call_kwargs)
        global_row = orig_nid[K_local.row.cpu()]     # blocking D2H inside the worker
        global_col = orig_nid[K_local.col.cpu()]
        values = K_local.edata.cpu()
        ...
threads = [threading.Thread(target=_worker, args=(i,)) for ...]
```

Costs beyond the GIL:

* **Three blocking `.cpu()` transfers per partition**, on the default stream, so
  each worker's D2H serialises against every other worker's kernels.
* **The whole global COO is materialised on the host** and `torch.cat`-ed
  (`assemble.py:441`), so peak host memory is the full global `nnz` — the thing
  distribution was supposed to avoid. `_assemble_my_submesh` +
  `_all_to_all_sparse_coo` already implement the properly-sharded route; the
  threaded path is the single-process emulation and should be documented as such
  (a convenience/testing path), not as the scaling path.
* `_compute_partition_ids` (`assemble.py:36-53`) loops over ranks doing host-side
  fancy indexing over an `N_global`-sized tensor per rank — O(world × N) with a
  Python loop. `torch.scatter_reduce` with `reduce="amin"` over the concatenated
  `orig_nid` arrays does it in one pass.

## Proposed direction

1. **Set expectations in the docstring.** State plainly that the threaded path is
   for single-process multi-device convenience and testing, that Python-level
   dispatch is GIL-bound, and point to the `torchrun` / `_assemble_my_submesh`
   path for scaling. Right now the docstring implies the opposite.
2. **Per-device CUDA streams.** Give each worker its own
   `torch.cuda.Stream(device=...)` and use `non_blocking=True` pinned-memory D2H,
   with explicit stream synchronisation before Phase 3. This is the change that
   makes the threading actually buy something on GPU.
3. **Vectorise `_compute_partition_ids`** with `scatter_reduce(amin)`.
4. **Measure before refactoring.** Add a benchmark that reports per-partition and
   total wall clock for 2/4/8 partitions on both CPU and CUDA. Without a number,
   there is no way to know whether (2) is worth its complexity — and given the
   GIL-bound share, it may be that the honest answer is (1) plus pointing users at
   the multi-process path.
5. Traceback loss in these same `except Exception` blocks is covered in the
   silent-fallbacks issue.

## Acceptance criteria

* A recorded benchmark for 2/4/8 partitions, CPU and CUDA, before and after.
* Either a measured speed-up from per-device streams, or a documented decision not
  to pursue it with the numbers that justify it.
* `_compute_partition_ids` produces identical output with no Python loop over ranks.
* The module docstring no longer implies GIL-free parallelism.
