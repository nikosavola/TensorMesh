# perf: `build_edges` round-trips the sparsity pattern through scipy on the host — 5–6× slower, forces a GPU sync, and caps at scipy's index width

**Labels:** `performance`, `assembly`, `gpu`

## Summary

`build_edges` is on the critical path of every `from_mesh()`. It builds the COO
pattern by constructing **two** scipy sparse matrices and then fancy-indexing one
of them with the full `n_element × n_basis²` index arrays. A drop-in pure-torch
implementation using packed keys + `torch.unique` produces **bit-identical**
`edges` and `elem_eids` and is **5–6× faster on CPU**, while also staying on the
input device instead of forcing a GPU→CPU transfer.

## Measurement

Unit-square P1 triangles, CPU, float64:

```
n_pt=  3017  n_el=  5832  nnz= 20713 | scipy 0.029s | torch 0.005s | 6.4x | identical edges=True ids=True
n_pt= 18299  n_el= 36096  nnz=127087 | scipy 0.064s | torch 0.013s | 5.0x | identical edges=True ids=True
```

The equivalence check compares `torch.equal` on both return values, so this is a
behaviour-preserving swap, not an approximation.

## Root cause

`tensormesh/assemble/topology.py:67-101`:

```python
flat[element_type] = (elem_u.cpu().numpy().copy(),      # <-- device sync + host copy
                      elem_v.cpu().numpy().copy())
...
tmp = scipy.sparse.coo_matrix((np.ones_like(all_u), (all_u, all_v)),
                              shape=shape).tocsr().tocoo()
eids_csr = scipy.sparse.coo_matrix((np.arange(num_edges), (edge_u, edge_v)),
                                   shape=shape).tocsr()
elem_eids = {et: torch.from_numpy(np.array(eids_csr[u, v]).ravel()).long()
             for et, (u, v) in flat.items()}
```

Four separate costs:

1. **`.cpu().numpy().copy()`** — on a CUDA mesh this is a blocking transfer of an
   `n_element · n_basis²` int64 array, plus a full host-side duplicate.
2. **Two sparse constructions** where one dedup pass suffices.
3. **`eids_csr[u, v]`** — scipy CSR pair-indexing, which allocates an
   `np.matrix` of the full slot count. This is the dominant term and it scales
   with `n_element · n_basis²`, i.e. 36× the element count for P2 triangles and
   100× for P2 tetrahedra.
4. **Index width** — scipy uses int32 indices where it can; the pattern of a mesh
   whose `n_element · n_basis²` exceeds 2³¹ is not representable, so very large
   3D assemblies fail inside scipy rather than at a TensorMesh boundary.

There is also a latent fragility worth removing while here: edge id `0` is stored
as an **explicit zero** in `eids_csr`. It survives today because
`coo_matrix.tocsr()` does not call `eliminate_zeros()`, but any scipy change (or
an added `.eliminate_zeros()` / `.prune()`) would make slot 0 look absent and
return `0` for *every* missing lookup — a silent mis-scatter of the first edge.
Nothing in the code asserts this invariant.

## Proposed fix

Replace the scipy round trip with packed-key `torch.unique`, which yields CSR
(row-major) ordering for free because sorting `u * n_col + v` is exactly
row-major:

```python
def build_edges(conn_pairs, shape):
    keys, sizes = [], []
    for et, (rc, cc) in conn_pairs.items():
        nb_r, nb_c = rc.shape[1], cc.shape[1]
        u = rc[:, :, None].expand(-1, -1, nb_c).reshape(-1)
        v = cc[:, None, :].expand(-1, nb_r, -1).reshape(-1)
        keys.append(u * shape[1] + v)          # int64: safe while n_col < 2**31
        sizes.append((et, u.numel()))
    cat = torch.cat(keys)
    uniq, inverse = torch.unique(cat, return_inverse=True)
    edges = torch.stack([uniq // shape[1], uniq % shape[1]], 0)
    out, off = {}, 0
    for et, n in sizes:
        out[et] = inverse[off:off + n]
        off += n
    return edges, out
```

Notes for the implementer:

* Guard the packing with an explicit check that
  `shape[0] * shape[1] < 2**63` and raise a clear error otherwise, replacing
  scipy's opaque int32 ceiling with a documented int64 one.
* Keep the existing `row_conn.shape[0] == col_conn.shape[0]` validation.
* `torch.unique` on CUDA sorts on-device, so `from_mesh` on a GPU mesh no longer
  synchronises. Worth measuring separately — the CPU 5–6× is likely the smaller
  half of the win.
* `scipy.sparse` remains a dependency for other call sites, so this is not a
  dependency change.

## Acceptance criteria

* `torch.equal` on both `edges` and every `elem_eids[et]` versus the current
  implementation, across: single element type, mixed element types, rectangular
  (two-space) patterns, and a mesh where some node is unused.
* Same results whether the input connectivity is on CPU or CUDA, with no host
  sync in the CUDA case.
* Recorded `from_mesh` timing before/after on ≥ 100 k elements in the PR.
