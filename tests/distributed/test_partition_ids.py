"""``_compute_partition_ids`` must keep lowest-rank-wins ownership.

Rewritten from a Python loop over ranks (two host-side fancy-index passes over an
N_global tensor per rank) to one ``scatter_reduce(amin)``. The mapping is
load-bearing: it decides which rank owns each matrix row, so a change here
silently misroutes the all-to-all.
"""
import pytest
import torch

from tensormesh.distributed.assemble import _compute_partition_ids


class _FakeSubmesh:
    def __init__(self, orig_nid):
        self.point_data = {"orig_nid": torch.as_tensor(orig_nid, dtype=torch.long)}


class _FakeDMesh:
    def __init__(self, submeshes, n_global):
        self.submeshes = [
            None if s is None else _FakeSubmesh(s) for s in submeshes
        ]
        self.num_partitions = len(submeshes)
        self.n_global_points = n_global


def reference(dmesh):
    """The previous loop-based implementation, as the oracle."""
    n, world = dmesh.n_global_points, dmesh.num_partitions
    out = torch.full((n,), world, dtype=torch.long)
    for r in range(world):
        sub = dmesh.submeshes[r]
        if sub is None:
            continue
        orig = sub.point_data["orig_nid"].cpu()
        unset = out[orig] > r
        out[orig[unset]] = r
    return out


def test_disjoint_partitions():
    d = _FakeDMesh([[0, 1, 2], [3, 4, 5]], 6)
    ids = _compute_partition_ids(d)
    assert ids.tolist() == [0, 0, 0, 1, 1, 1]
    assert torch.equal(ids, reference(d))


def test_shared_nodes_go_to_the_lowest_rank():
    d = _FakeDMesh([[0, 1, 2], [2, 3], [3, 4]], 5)
    ids = _compute_partition_ids(d)
    assert ids.tolist() == [0, 0, 0, 1, 2]
    assert torch.equal(ids, reference(d))


def test_matches_the_reference_on_overlapping_halos():
    d = _FakeDMesh([[0, 1, 2, 3], [2, 3, 4, 5], [4, 5, 6, 7], [1, 6, 7]], 8)
    assert torch.equal(_compute_partition_ids(d), reference(d))


def test_empty_partitions_are_skipped():
    d = _FakeDMesh([[0, 1], None, [2, 3]], 4)
    ids = _compute_partition_ids(d)
    assert ids.tolist() == [0, 0, 2, 2]
    assert torch.equal(ids, reference(d))


def test_every_node_owned_by_one_rank_only():
    d = _FakeDMesh([[0, 1, 2], [1, 2, 3], [3, 4]], 5)
    ids = _compute_partition_ids(d)
    assert (ids < d.num_partitions).all()


def test_uncovered_node_raises_with_a_useful_message():
    """Was a bare assert, stripped under python -O; an unowned node would then
    route its rows to a rank that does not exist."""
    d = _FakeDMesh([[0, 1], [2]], 5)          # nodes 3, 4 covered by nobody
    with pytest.raises(RuntimeError, match="not covered by any submesh"):
        _compute_partition_ids(d)


def test_uncovered_node_raises_under_optimized_python():
    """Same as above, but proving the guard is not an assert."""
    import subprocess
    import sys
    code = (
        "import torch;"
        "from tensormesh.distributed.assemble import _compute_partition_ids as f;"
        "import tests.distributed.test_partition_ids as t;"
        "d = t._FakeDMesh([[0, 1]], 4);"
        "\ntry:\n"
        "    f(d)\n"
        "    print('NO_RAISE')\n"
        "except RuntimeError:\n"
        "    print('RAISED')\n"
    )
    out = subprocess.run([sys.executable, "-O", "-c", code],
                         capture_output=True, text=True, cwd=".")
    assert "RAISED" in out.stdout, (out.stdout, out.stderr)


def test_scatter_reduce_result_is_deterministic():
    d = _FakeDMesh([[0, 1, 2], [1, 2, 3]], 4)
    first = _compute_partition_ids(d)
    for _ in range(3):
        assert torch.equal(_compute_partition_ids(d), first)
