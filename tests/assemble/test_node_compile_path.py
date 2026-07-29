"""``compile()`` must agree with the vmap path, or fall back audibly.

Nothing exercised ``compile()`` before, which is how three defects survived a
green suite: the geometry was captured as a closure constant at build time (so
``asm(points=new_points)`` used the old mesh and lost the gradient to
``points``), the cache key held only argument *names* (so a vector field reused
a scalar field's compiled function), and a form written to the documented vmap
contract raised a raw broadcast error from inside the user's own ``forward``.
"""
import warnings

import pytest
import torch

import tensormesh as tm
from tensormesh import NodeAssembler


@pytest.fixture
def mesh():
    return tm.Mesh.gen_rectangle(chara_length=0.3)


class Ones(NodeAssembler):
    """The documented fast-path-friendly form."""
    def forward(self, v):
        return v


class ScalarLoad(NodeAssembler):
    """The README's load form — written to the documented (scalar) contract."""
    def forward(self, v, f):
        return f * v


class VectorLoad(NodeAssembler):
    def forward(self, v, w):
        return (w * w).sum(dim=-1) * v


class UsesCoordinates(NodeAssembler):
    def forward(self, v, x):
        return x.sum(dim=-1) * v


# --------------------------------------------------------------------------
# parity between the two paths
# --------------------------------------------------------------------------

def _both_paths(cls, mesh, **call_kw):
    slow = cls.from_mesh(mesh)(mesh.points, **call_kw)
    fast_asm = cls.from_mesh(mesh).compile(mode="disable")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fast = fast_asm(mesh.points, **call_kw)
    fell_back = any("fast path" in str(w.message) for w in caught)
    return slow, fast, fell_back


def test_parity_no_data(mesh):
    slow, fast, fell_back = _both_paths(Ones, mesh)
    assert not fell_back
    assert torch.allclose(slow, fast, atol=1e-14)


def test_parity_scalar_point_data(mesh):
    f = torch.rand(mesh.points.shape[0], dtype=torch.float64)
    slow, fast, _ = _both_paths(ScalarLoad, mesh, point_data={"f": f})
    assert torch.allclose(slow, fast, atol=1e-14)


def test_parity_vector_point_data(mesh):
    """matmul-based interpolation silently changed results for vector fields."""
    w = torch.rand(mesh.points.shape[0], 2, dtype=torch.float64)
    slow, fast, _ = _both_paths(VectorLoad, mesh, point_data={"w": w})
    assert torch.allclose(slow, fast, atol=1e-14)


def test_parity_coordinates(mesh):
    """`x` is supplied on both paths; parity holds whichever one serves it."""
    slow, fast, _ = _both_paths(UsesCoordinates, mesh)
    assert torch.allclose(slow, fast, atol=1e-14)


# NOTE: a scalar_data parity test belongs here too, but the *vmap* path cannot
# currently accept a global scalar at all (its InputBroadcast entry declares the
# 0-d value as mapped over every axis), so there is no reference to compare
# against. Add it once that is fixed -- it is tracked separately.


# --------------------------------------------------------------------------
# geometry is no longer frozen at build time
# --------------------------------------------------------------------------

def test_fast_path_follows_updated_points(mesh):
    asm = Ones.from_mesh(mesh).compile(mode="disable")
    ref = float(asm(mesh.points).sum())
    scaled = float(asm(mesh.points * 2.0).sum())
    assert ref == pytest.approx(1.0, rel=1e-10)          # |unit square|
    assert scaled == pytest.approx(4.0 * ref, rel=1e-10)


def test_fast_path_keeps_the_gradient_to_points(mesh):
    asm = Ones.from_mesh(mesh).compile(mode="disable")
    x = mesh.points.clone().requires_grad_(True)
    total = asm(x).sum()
    assert total.requires_grad
    (grad,) = torch.autograd.grad(total, x)
    assert torch.isfinite(grad).all()
    assert grad.abs().max() > 0


def test_fast_path_gradient_matches_the_vmap_path(mesh):
    x1 = mesh.points.clone().requires_grad_(True)
    (g_slow,) = torch.autograd.grad(Ones.from_mesh(mesh)(x1).sum(), x1)
    x2 = mesh.points.clone().requires_grad_(True)
    asm = Ones.from_mesh(mesh).compile(mode="disable")
    (g_fast,) = torch.autograd.grad(asm(x2).sum(), x2)
    assert torch.allclose(g_slow, g_fast, atol=1e-12)


# --------------------------------------------------------------------------
# the cache key pins what the closure specialises on
# --------------------------------------------------------------------------

def test_switching_field_rank_rebuilds_the_closure(mesh):
    """A [n_pt] and a [n_pt, C] field must not share a compiled function.

    ``Ones`` ignores ``w``, so the closure is rebuilt purely because the cache
    key now carries the field's trailing shape — which is the thing under test.
    """
    n = mesh.points.shape[0]
    asm = Ones.from_mesh(mesh).compile(mode="disable")
    asm(mesh.points, point_data={"w": torch.rand(n, dtype=torch.float64)})
    key_scalar = asm._compiled_cache_key
    asm(mesh.points, point_data={"w": torch.rand(n, 2, dtype=torch.float64)})
    assert asm._compiled_cache_key != key_scalar


def test_switching_dtype_rebuilds_the_closure(mesh):
    asm = Ones.from_mesh(mesh).compile(mode="disable")
    asm(mesh.points.double())
    key64 = asm._compiled_cache_key
    asm(mesh.points.float())
    assert asm._compiled_cache_key != key64


# --------------------------------------------------------------------------
# incompatible forms fall back instead of erroring inside user code
# --------------------------------------------------------------------------

# `f * v` is [n_element, n_quad] * [n_quad, n_basis]: it does not broadcast, so
# the fast path cannot serve the README's own load form.
NeedsScalars = ScalarLoad


def test_incompatible_form_falls_back_with_a_warning(mesh):
    f = torch.rand(mesh.points.shape[0], dtype=torch.float64)
    asm = NeedsScalars.from_mesh(mesh).compile(mode="disable")
    with pytest.warns(UserWarning, match="fast path"):
        out = asm(mesh.points, point_data={"f": f})
    ref = NeedsScalars.from_mesh(mesh)(mesh.points, point_data={"f": f})
    assert torch.allclose(out, ref, atol=1e-14)


def test_fallback_is_remembered(mesh):
    f = torch.rand(mesh.points.shape[0], dtype=torch.float64)
    asm = NeedsScalars.from_mesh(mesh).compile(mode="disable")
    with pytest.warns(UserWarning, match="fast path"):
        asm(mesh.points, point_data={"f": f})
    assert asm._fast_path_disabled
    # second call is silent and still correct
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        out = asm(mesh.points, point_data={"f": f})
    ref = NeedsScalars.from_mesh(mesh)(mesh.points, point_data={"f": f})
    assert torch.allclose(out, ref, atol=1e-14)


def test_recompiling_retries_the_fast_path(mesh):
    f = torch.rand(mesh.points.shape[0], dtype=torch.float64)
    asm = NeedsScalars.from_mesh(mesh).compile(mode="disable")
    with pytest.warns(UserWarning):
        asm(mesh.points, point_data={"f": f})
    asm.compile(mode="disable")
    assert not asm._fast_path_disabled


def test_reset_compile_clears_the_flag(mesh):
    f = torch.rand(mesh.points.shape[0], dtype=torch.float64)
    asm = NeedsScalars.from_mesh(mesh).compile(mode="disable")
    with pytest.warns(UserWarning):
        asm(mesh.points, point_data={"f": f})
    asm.reset_compile()
    assert not asm._fast_path_disabled
    assert not asm.is_compiled


def test_func_override_uses_the_vmap_path(mesh):
    """Documented precondition 3: func= always goes through vmap."""
    asm = Ones.from_mesh(mesh).compile(mode="disable")
    out = asm(mesh.points, func=lambda v: 2.0 * v)
    ref = Ones.from_mesh(mesh)(mesh.points, func=lambda v: 2.0 * v)
    assert torch.allclose(out, ref, atol=1e-14)
