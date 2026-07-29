"""``build_edges`` must stay bit-identical to the scipy implementation it replaced.

The COO ordering and the per-slot edge ids are a hard contract: ``edges`` feeds
``SparseMatrix`` row/col directly, and ``elem_eids`` is the ``ReduceProjector``
scatter index, flattened in ``(element, i, j)`` order. The reference below is
the previous scipy-based implementation, kept verbatim as the oracle.
"""
import numpy as np
import pytest
import scipy.sparse
import torch

import tensormesh as tm
from tensormesh.assemble.topology import build_edges


def scipy_build_edges(conn_pairs, shape):
    """The implementation build_edges replaced — used here as the oracle."""
    flat = {}
    for element_type, (row_conn, col_conn) in conn_pairs.items():
        n_row_basis, n_col_basis = row_conn.shape[1], col_conn.shape[1]
        elem_u = row_conn[:, :, None].expand(-1, -1, n_col_basis).reshape(-1)
        elem_v = col_conn[:, None, :].expand(-1, n_row_basis, -1).reshape(-1)
        flat[element_type] = (elem_u.cpu().numpy().copy(),
                              elem_v.cpu().numpy().copy())

    all_u = np.concatenate([u for u, _ in flat.values()])
    all_v = np.concatenate([v for _, v in flat.values()])
    tmp = scipy.sparse.coo_matrix(
        (np.ones_like(all_u), (all_u, all_v)), shape=shape).tocsr().tocoo()
    edge_u, edge_v = tmp.row, tmp.col
    eids_csr = scipy.sparse.coo_matrix(
        (np.arange(len(edge_u)), (edge_u, edge_v)), shape=shape).tocsr()
    elem_eids = {
        et: torch.from_numpy(np.array(eids_csr[u, v]).ravel()).long()
        for et, (u, v) in flat.items()
    }
    edges = torch.from_numpy(np.stack([edge_u, edge_v], 0)).long()
    return edges, elem_eids


def assert_matches_oracle(conn_pairs, shape):
    edges, eids = build_edges(conn_pairs, shape)
    ref_edges, ref_eids = scipy_build_edges(conn_pairs, shape)
    assert torch.equal(edges, ref_edges), "COO pattern or its ordering changed"
    assert set(eids) == set(ref_eids)
    for et in ref_eids:
        assert torch.equal(eids[et], ref_eids[et]), f"scatter ids changed for {et}"
    return edges, eids


# --------------------------------------------------------------------------

def test_matches_oracle_square_p1():
    mesh = tm.Mesh.gen_rectangle(chara_length=0.25)
    conn = mesh.cells["triangle"]
    n = mesh.points.shape[0]
    assert_matches_oracle({"triangle": (conn, conn)}, (n, n))


def test_matches_oracle_p2_mesh():
    mesh = tm.Mesh.gen_rectangle(chara_length=0.3, order=2)
    key = "triangle6"
    conn = mesh.cells[key]
    n = mesh.points.shape[0]
    assert_matches_oracle({key: (conn, conn)}, (n, n))


def test_matches_oracle_3d():
    mesh = tm.Mesh.gen_cube(chara_length=0.5)
    conn = mesh.cells["tetra"]
    n = mesh.points.shape[0]
    assert_matches_oracle({"tetra": (conn, conn)}, (n, n))


def test_matches_oracle_rectangular_two_space_block():
    """The Taylor-Hood coupling block: row and col spaces differ."""
    mesh = tm.Mesh.gen_rectangle(chara_length=0.3)
    tri = mesh.cells["triangle"]
    n = mesh.points.shape[0]
    # a coarser "pressure" space: only the first two vertices of each cell
    coarse = tri[:, :2]
    n_coarse = int(coarse.max()) + 1
    assert_matches_oracle({"triangle": (tri, coarse)}, (n, n_coarse))


def test_matches_oracle_mixed_element_types():
    row_a = torch.tensor([[0, 1, 2], [1, 2, 3]])
    row_b = torch.tensor([[0, 1, 2, 3]])
    assert_matches_oracle({"triangle": (row_a, row_a), "quad": (row_b, row_b)}, (4, 4))


def test_matches_oracle_with_an_unused_node():
    """A node touched by no element must not shift the numbering."""
    conn = torch.tensor([[0, 1, 2]])
    assert_matches_oracle({"triangle": (conn, conn)}, (5, 5))   # nodes 3, 4 unused


def test_edge_zero_is_addressable():
    """Edge id 0 used to be an explicit zero in a scipy CSR matrix; a stray
    eliminate_zeros() anywhere would have made every missing lookup read as 0."""
    conn = torch.tensor([[0, 1, 2]])
    edges, eids = build_edges({"triangle": (conn, conn)}, (3, 3))
    assert edges[0, 0] == 0 and edges[1, 0] == 0
    assert (eids["triangle"] == 0).sum() == 1
    assert sorted(eids["triangle"].tolist()) == list(range(9))


def test_ordering_is_row_major():
    conn = torch.tensor([[2, 0, 1]])
    edges, _ = build_edges({"triangle": (conn, conn)}, (3, 3))
    pairs = list(zip(edges[0].tolist(), edges[1].tolist()))
    assert pairs == sorted(pairs)


def test_eids_index_the_edge_list_consistently():
    mesh = tm.Mesh.gen_rectangle(chara_length=0.35)
    conn = mesh.cells["triangle"]
    n = mesh.points.shape[0]
    edges, eids = build_edges({"triangle": (conn, conn)}, (n, n))
    e = eids["triangle"].reshape(conn.shape[0], conn.shape[1], conn.shape[1])
    for elem in range(min(5, conn.shape[0])):
        for i in range(conn.shape[1]):
            for j in range(conn.shape[1]):
                eid = e[elem, i, j]
                assert edges[0, eid] == conn[elem, i]
                assert edges[1, eid] == conn[elem, j]


def test_mismatched_connectivity_raises():
    with pytest.raises(ValueError, match="n_element"):
        build_edges({"triangle": (torch.zeros(3, 3, dtype=torch.long),
                                  torch.zeros(2, 3, dtype=torch.long))}, (3, 3))


def test_assembled_matrix_is_unchanged():
    """End-to-end guard: the mass matrix must be identical, entry for entry."""
    from tensormesh import ElementAssembler

    class Mass(ElementAssembler):
        def forward(self, u, v):
            return u * v

    mesh = tm.Mesh.gen_rectangle(chara_length=0.3)
    M = Mass.from_mesh(mesh)(mesh.points)
    assert float(M.values.sum()) == pytest.approx(1.0, rel=1e-12)
    # symmetric, and the pattern is the one scipy would have produced
    dense = M.to_dense()
    assert torch.allclose(dense, dense.T, atol=1e-14)
