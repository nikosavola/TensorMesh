"""Geometry caches must not outlive the coordinates they were built from.

``Transformation`` caches ``jacobian`` / ``shape_grad`` / ``JxW`` lazily. Before
the invalidation in ``update_points`` those buffers survived a geometry change,
so an assembly after the cache had been warmed integrated on the *previous*
configuration and lost the autograd connection to the new ``points``.

Every test here scales a unit square by 2 and checks the measure scales by 4 —
the cheapest possible manufactured check on the geometry map.
"""
import pytest
import torch

import tensormesh as tm
from tensormesh import ElementAssembler, NodeAssembler


class Measure(ElementAssembler):
    """``sum(M) == |Omega|`` for the mass matrix; ``energy() == |Omega|`` too."""

    def forward(self, u, v):
        return u * v

    def element_energy(self, x):
        return torch.ones((), dtype=x.dtype)


class Load(NodeAssembler):
    def forward(self, v, f):
        return f * v


@pytest.fixture
def mesh():
    return tm.Mesh.gen_rectangle(chara_length=0.4)


def test_energy_follows_updated_points(mesh):
    asm = Measure.from_mesh(mesh)
    ref = asm.energy(points=mesh.points)
    assert float(ref) == pytest.approx(1.0, rel=1e-10)
    scaled = asm.energy(points=mesh.points * 2.0)
    assert float(scaled) == pytest.approx(4.0 * float(ref), rel=1e-10)


def test_call_follows_updated_points_on_fresh_assembler(mesh):
    asm = Measure.from_mesh(mesh)
    ref = asm(mesh.points).values.sum()
    scaled = asm(mesh.points * 2.0).values.sum()
    assert float(scaled) == pytest.approx(4.0 * float(ref), rel=1e-10)


def test_call_follows_updated_points_after_cache_is_warm(mesh):
    """The regression: anything that touched the cache used to poison __call__."""
    asm = Measure.from_mesh(mesh)
    asm.energy(points=mesh.points)          # populates _shape_grad / _jacobian / _jxw
    ref = asm(mesh.points).values.sum()
    scaled = asm(mesh.points * 2.0).values.sum()
    assert float(scaled) == pytest.approx(4.0 * float(ref), rel=1e-10)


@pytest.mark.parametrize("warm", [False, True])
def test_node_assembler_follows_updated_points(mesh, warm):
    asm = Load.from_mesh(mesh)
    f = torch.ones(mesh.points.shape[0], dtype=mesh.points.dtype)
    if warm:
        _ = asm.transformation["triangle"].JxW
    ref = asm(mesh.points, point_data={"f": f}).sum()
    scaled = asm(mesh.points * 2.0, point_data={"f": f}).sum()
    assert float(scaled) == pytest.approx(4.0 * float(ref), rel=1e-10)


def test_autograd_reaches_points_after_cache_is_warm(mesh):
    asm = Measure.from_mesh(mesh)
    asm.energy(points=mesh.points)          # warm the cache
    x = mesh.points.clone().requires_grad_(True)
    total = asm(x).values.sum()
    (grad,) = torch.autograd.grad(total, x)
    assert grad is not None
    assert torch.isfinite(grad).all()
    # d|Omega|/dx is not identically zero for a mesh that can be scaled.
    assert grad.abs().max() > 0


def test_gradcheck_through_geometry():
    """d|Omega|/d(displacement), warm cache, against finite differences.

    Parametrised by a displacement rather than by ``points`` directly: that is
    the usual way a deformed configuration is built (``reference + u``) and it
    keeps ``gradcheck`` honest, since it perturbs its input through ``.data``,
    which no version counter — and no part of autograd — can observe.
    """
    mesh = tm.Mesh.gen_rectangle(chara_length=0.7)
    asm = Measure.from_mesh(mesh)
    reference = mesh.points.clone().double()
    _ = asm.transformation["triangle"].shape_grad     # warm the cache first

    def measure(u):
        return asm(reference + u).values.sum()

    u = torch.zeros_like(reference).requires_grad_(True)
    assert torch.autograd.gradcheck(measure, (u,), atol=1e-6, rtol=1e-4)


def test_in_place_deformation_invalidates_the_cache():
    """``points.add_(du)`` under no_grad bumps the version counter; the cache
    must notice even though the tensor object never changes."""
    mesh = tm.Mesh.gen_rectangle(chara_length=0.4)
    asm = Measure.from_mesh(mesh)
    pts = mesh.points.clone()
    ref = float(asm(pts).values.sum())
    with torch.no_grad():
        pts.mul_(2.0)                    # same object, new contents
    assert float(asm(pts).values.sum()) == pytest.approx(4.0 * ref, rel=1e-10)


def test_detach_deformation_invalidates_the_cache():
    mesh = tm.Mesh.gen_rectangle(chara_length=0.4)
    asm = Measure.from_mesh(mesh)
    pts = mesh.points.clone()
    ref = float(asm(pts).values.sum())
    pts.detach().mul_(2.0)
    assert float(asm(pts).values.sum()) == pytest.approx(4.0 * ref, rel=1e-10)


def test_reference_caches_survive_a_geometry_change(mesh):
    """shape_val / quadrature depend on the reference element only."""
    trans = Measure.from_mesh(mesh).transformation["triangle"]
    shape_val = trans.shape_val
    _ = trans.shape_grad
    trans.update_points(mesh.points * 3.0)
    assert "_shape_val" in trans._buffers
    assert "_quadrature_w" in trans._buffers
    assert torch.equal(trans.shape_val, shape_val)
    # ... while the geometry-derived ones are gone
    for name in ("_shape_grad", "_jacobian", "_jxw"):
        assert name not in trans._buffers


def test_updating_with_the_same_tensor_keeps_the_cache(mesh):
    """The hot path: asm(mesh.points) must not throw the cache away."""
    trans = Measure.from_mesh(mesh).transformation["triangle"]
    _ = trans.shape_grad
    _ = trans.JxW
    trans.update_points(trans.points)
    assert "_shape_grad" in trans._buffers
    assert "_jxw" in trans._buffers


def test_batch_sentinel_returns_everything(mesh):
    """``batch=-1`` means 'all remaining', not an empty slice."""
    trans = Measure.from_mesh(mesh).transformation["triangle"]
    n_q = trans.n_quadrature
    assert trans.batch_shape_val(0, -1).shape[0] == n_q
    grad, jxw = trans.batch_shape_grad_jxw(quadrature_start=0, quadrature_batch=-1)
    assert grad.shape[1] == n_q
    assert jxw.shape[1] == n_q
    if n_q > 1:
        assert trans.batch_shape_val(1, -1).shape[0] == n_q - 1


def test_element_batching_still_computes_a_sub_range(mesh):
    trans = Measure.from_mesh(mesh).transformation["triangle"]
    full_grad, full_jxw = trans.batch_shape_grad_jxw()
    grad, jxw = trans.batch_shape_grad_jxw(element_start=0, element_batch=3)
    assert grad.shape[0] == 3
    assert torch.allclose(grad, full_grad[:3])
    assert torch.allclose(jxw, full_jxw[:3])


def test_quadrature_batched_assembly_matches_unbatched(mesh):
    asm = Measure.from_mesh(mesh, quadrature_order=3)
    whole = asm(mesh.points).values
    chunked = asm(mesh.points, batch_size=1).values
    assert torch.allclose(whole, chunked, atol=1e-12)
