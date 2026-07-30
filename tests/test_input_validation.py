"""Public-API input validation must survive ``python -O``.

Python strips every ``assert`` under ``-O``. Where an ``assert`` was the only
thing checking a caller-supplied shape or dtype, ``-O`` did not turn bad input
into an error — it turned it into a silently wrong result. These tests pin the
*specific* exception types, so they pass under both ``python`` and ``python -O``;
run them both ways (CI does).

Convention being enforced:
    TypeError    wrong type or dtype
    ValueError   wrong shape or value
    RuntimeError wrong state
"""
import pytest
import torch

import tensormesh as tm
from tensormesh import Condenser, ElementAssembler, NodeAssembler
from tensormesh.assemble.projector import ReduceProjector, SparseProjector
from tensormesh.assemble.topology import build_edges
from tensormesh.functional import elasticity
from tensormesh.ode import ExplicitRungeKutta
from tensormesh.sparse import SparseMatrix


@pytest.fixture
def mesh():
    return tm.Mesh.gen_rectangle(chara_length=0.4)


class Mass(ElementAssembler):
    def forward(self, u, v):
        return u * v


class Load(NodeAssembler):
    def forward(self, v):
        return v


def test_python_o_flag_matches_debug_state():
    """Guard the premise. Uses ``raise``, not ``assert``: an ``assert`` here
    would itself be stripped under ``-O``, making this check vacuously pass
    in exactly the mode it's supposed to guard."""
    import sys
    if (sys.flags.optimize > 0) != (not __debug__):
        raise RuntimeError(
            "sys.flags.optimize and __debug__ disagree; the -O premise "
            "these tests rely on no longer holds")


# --------------------------------------------------------------------------
# Condenser -- the highest-risk case: a stale layout silently condenses with
# edge masks belonging to a different sparsity pattern.
# --------------------------------------------------------------------------

def test_condenser_rejects_a_non_bool_mask():
    with pytest.raises(TypeError, match="bool tensor"):
        Condenser(torch.zeros(5, dtype=torch.long))


def test_condenser_rejects_a_2d_mask():
    with pytest.raises(ValueError, match="1D"):
        Condenser(torch.zeros(5, 2, dtype=torch.bool))


def test_condenser_rejects_a_badly_sized_value_vector():
    mask = torch.zeros(5, dtype=torch.bool)
    mask[0] = True
    with pytest.raises(ValueError, match="n_outer_dof"):
        Condenser(mask, torch.zeros(3))


def test_condenser_rejects_a_wrong_shaped_matrix(mesh):
    K = Mass.from_mesh(mesh)(mesh.points)
    cond = Condenser(mesh.boundary_mask)
    cond(K, torch.zeros(K.shape[0], dtype=K.values.dtype))
    smaller = SparseMatrix(torch.ones(1), torch.zeros(1, dtype=torch.long),
                           torch.zeros(1, dtype=torch.long), (1, 1))
    with pytest.raises(ValueError, match="shape of matrix"):
        cond(smaller, torch.zeros(1))


def test_condenser_rejects_a_changed_sparsity_pattern(mesh):
    """The dangerous one: cached edge masks are position-dependent."""
    K = Mass.from_mesh(mesh)(mesh.points)
    cond = Condenser(mesh.boundary_mask)
    rhs = torch.zeros(K.shape[0], dtype=K.values.dtype)
    cond(K, rhs)
    # same shape, different pattern
    n = K.shape[0]
    idx = torch.arange(n)
    other = SparseMatrix(torch.ones(n, dtype=K.values.dtype), idx, idx.clone(), (n, n))
    with pytest.raises(RuntimeError, match="sparsity pattern"):
        cond(other, rhs)


def test_condense_rhs_before_call_raises(mesh):
    cond = Condenser(mesh.boundary_mask)
    with pytest.raises(RuntimeError, match="matrix first"):
        cond.condense_rhs(torch.zeros(mesh.points.shape[0]))


def test_condenser_restrict_rejects_a_wrong_length(mesh):
    cond = Condenser(mesh.boundary_mask)
    with pytest.raises(ValueError, match="shape of f"):
        cond.restrict(torch.zeros(3))


def test_condenser_prolong_rejects_a_wrong_length(mesh):
    cond = Condenser(mesh.boundary_mask)
    with pytest.raises(ValueError, match="f_inner"):
        cond.prolong(torch.zeros(3))


# --------------------------------------------------------------------------
# Projector -- a mismatched leading shape mis-scatters the global matrix.
# --------------------------------------------------------------------------

def test_reduce_projector_rejects_2d_indices():
    with pytest.raises(ValueError, match="indices must be 1D"):
        ReduceProjector(torch.zeros(2, 2, dtype=torch.long), (4,), (4,))


def test_reduce_projector_rejects_a_wrong_input_shape():
    proj = ReduceProjector(torch.arange(6), (2, 3), (6,))
    with pytest.raises(ValueError, match="shape of x"):
        proj(torch.zeros(3, 2))


def test_sparse_projector_rejects_mismatched_index_lengths():
    with pytest.raises(ValueError, match="same shape"):
        SparseProjector(torch.arange(4), torch.arange(3), (4,), (4,))


def test_sparse_projector_rejects_a_wrong_dtype():
    proj = SparseProjector(torch.arange(4), torch.arange(4), (4,), (4,))
    with pytest.raises(TypeError, match="dtype of x"):
        proj(torch.zeros(4, dtype=torch.float64))


# --------------------------------------------------------------------------
# Assemblers
# --------------------------------------------------------------------------

def test_element_assembler_rejects_non_dict_point_data(mesh):
    with pytest.raises(TypeError, match="point_data"):
        Mass.from_mesh(mesh)(mesh.points, point_data=[1, 2, 3])


def test_element_assembler_rejects_a_wrong_point_dimension(mesh):
    with pytest.raises(ValueError, match="dimension of points"):
        Mass.from_mesh(mesh)(torch.zeros(mesh.points.shape[0], 3))


def test_element_assembler_rejects_a_badly_sized_point_field(mesh):
    class Weighted(ElementAssembler):
        def forward(self, u, v, kappa):
            return kappa * u * v

    with pytest.raises(ValueError, match=r"\[n_point"):
        Weighted.from_mesh(mesh)(mesh.points, point_data={"kappa": torch.ones(3)})


def test_element_assembler_rejects_badly_sized_element_data(mesh):
    class PerElement(ElementAssembler):
        def forward(self, u, v, rho):
            return rho * u * v

    with pytest.raises(ValueError, match="shape of rho"):
        PerElement.from_mesh(mesh)(mesh.points, element_data={"rho": torch.ones(3)})


def test_from_assembler_rejects_a_foreign_object(mesh):
    with pytest.raises(TypeError, match="ElementAssembler"):
        Mass.from_assembler(object())


def test_node_assembler_from_assembler_rejects_a_foreign_object(mesh):
    with pytest.raises(TypeError, match="NodeAssembler"):
        Load.from_assembler(object())


def test_assembler_rejects_an_unsupported_dtype(mesh):
    with pytest.raises(TypeError, match="dtype"):
        Mass.from_mesh(mesh).type(torch.int64)


def test_forward_returning_a_wrong_rank_raises(mesh):
    class BadRank(ElementAssembler):
        def forward(self, u, v):
            return (u * v).reshape(1, 1, 1)      # 3-d per quadrature point

    with pytest.raises(ValueError, match="shape returned by forward"):
        BadRank.from_mesh(mesh)(mesh.points)


# --------------------------------------------------------------------------
# topology / mesh / ode / functional
# --------------------------------------------------------------------------

def test_build_edges_rejects_mismatched_connectivity():
    with pytest.raises(ValueError, match="n_element"):
        build_edges({"triangle": (torch.zeros(3, 3, dtype=torch.long),
                                  torch.zeros(2, 3, dtype=torch.long))}, (3, 3))


def test_register_point_data_rejects_a_wrong_size(mesh):
    with pytest.raises(ValueError, match="first dimension"):
        mesh.register_point_data("bad", torch.zeros(mesh.n_points + 5))


def test_register_point_data_rejects_a_duplicate_key(mesh):
    mesh.register_point_data("f", torch.zeros(mesh.n_points))
    with pytest.raises(ValueError, match="already exists"):
        mesh.register_point_data("f", torch.zeros(mesh.n_points))


def test_runge_kutta_rejects_an_inconsistent_tableau():
    with pytest.raises(ValueError, match="sum to 1"):
        ExplicitRungeKutta(torch.zeros(1, 1), torch.tensor([0.5]))


def test_runge_kutta_rejects_a_non_lower_triangular_a():
    a = torch.tensor([[0.0, 1.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="lower triangular"):
        ExplicitRungeKutta(a, torch.tensor([0.5, 0.5]))


def test_runge_kutta_rejects_mismatched_a_and_b():
    with pytest.raises(ValueError, match="same shape"):
        ExplicitRungeKutta(torch.zeros(2, 2), torch.tensor([1.0]))


def test_voigt_helpers_reject_a_bad_dimension():
    with pytest.raises(ValueError, match="dim 2 or 3"):
        elasticity.voigt_shape_val(torch.zeros(4), dim=4)
    with pytest.raises(ValueError, match="dim 2 or 3"):
        elasticity.voigt_shape_grad(torch.zeros(4))


def test_no_bare_exception_is_raised_by_the_library():
    """`raise Exception` forces callers to catch the base class."""
    import pathlib
    root = pathlib.Path(tm.__file__).parent
    offenders = [
        f"{p.relative_to(root)}:{i}"
        for p in root.rglob("*.py")
        for i, line in enumerate(p.read_text().split("\n"), 1)
        if "raise Exception(" in line
    ]
    assert offenders == [], f"bare `raise Exception` in: {offenders}"
