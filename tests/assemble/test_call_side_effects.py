"""``__call__`` must not mutate state it does not own.

Two undocumented side effects used to live here: ``point_data["x"] = points``
wrote into the caller's dict (and silently replaced a user field genuinely named
``x``), and the implicit ``self.type(points.dtype)`` cast — in place on an
``nn.Module`` whose buffers ``from_assembler`` shares by reference — rewrote the
precision of sibling assemblers that were never called.
"""
import warnings

import pytest
import torch

import tensormesh as tm
from tensormesh import ElementAssembler, MixedElementAssembler, NodeAssembler
from tensormesh.assemble.mixed_assembler import Field


@pytest.fixture
def mesh():
    return tm.Mesh.gen_rectangle(chara_length=0.4)


class Weighted(ElementAssembler):
    def forward(self, u, v, kappa):
        return kappa * u * v


class WeightedLoad(NodeAssembler):
    def forward(self, v, kappa):
        return kappa * v


class UsesX(ElementAssembler):
    def forward(self, u, v, x):
        return x.sum() * u * v


# --------------------------------------------------------------------------
# point_data is the caller's; leave it alone
# --------------------------------------------------------------------------

def test_element_call_does_not_touch_point_data(mesh):
    pd = {"kappa": torch.ones(mesh.points.shape[0], dtype=torch.float64)}
    before = dict(pd)
    Weighted.from_mesh(mesh)(mesh.points, point_data=pd)
    assert set(pd) == set(before) == {"kappa"}
    assert pd["kappa"] is before["kappa"]


def test_node_call_does_not_touch_point_data(mesh):
    pd = {"kappa": torch.ones(mesh.points.shape[0], dtype=torch.float64)}
    WeightedLoad.from_mesh(mesh)(mesh.points, point_data=pd)
    assert set(pd) == {"kappa"}


def test_energy_does_not_touch_point_data(mesh):
    class E(ElementAssembler):
        def forward(self, u, v):
            return u * v

        def element_energy(self, kappa):
            return kappa

    pd = {"kappa": torch.ones(mesh.points.shape[0], dtype=torch.float64)}
    E.from_mesh(mesh).energy(points=mesh.points, point_data=pd)
    assert set(pd) == {"kappa"}


def test_mixed_call_does_not_touch_point_data(mesh):
    class M(MixedElementAssembler):
        fields = [Field(trial="u", test="v", order=1)]

        def forward(self, u, v, kappa):
            return kappa * u * v

    pd = {"kappa": torch.ones(mesh.points.shape[0], dtype=torch.float64)}
    M.from_mesh(mesh)(point_data=pd)
    assert set(pd) == {"kappa"}


def test_dict_reused_across_assemblers_stays_clean(mesh):
    pd = {"kappa": torch.ones(mesh.points.shape[0], dtype=torch.float64)}
    a = Weighted.from_mesh(mesh)
    b = WeightedLoad.from_mesh(mesh)
    a(mesh.points, point_data=pd)
    b(mesh.points, point_data=pd)
    a(mesh.points, point_data=pd)
    assert set(pd) == {"kappa"}


# --------------------------------------------------------------------------
# "x" stays available to forward, and a conflict is reported
# --------------------------------------------------------------------------

def test_x_is_still_supplied_to_forward(mesh):
    out = UsesX.from_mesh(mesh)(mesh.points)
    assert out.values.shape[0] > 0
    assert torch.isfinite(out.values).all()


def test_user_field_named_x_raises_instead_of_being_overwritten(mesh):
    pd = {"x": torch.ones(mesh.points.shape[0], dtype=torch.float64)}
    with pytest.raises(ValueError, match="reserved"):
        UsesX.from_mesh(mesh)(mesh.points, point_data=pd)


def test_passing_points_as_x_is_accepted(mesh):
    """Idempotent: the same tensor under both names is not a conflict."""
    out = UsesX.from_mesh(mesh)(mesh.points, point_data={"x": mesh.points})
    assert torch.isfinite(out.values).all()


# --------------------------------------------------------------------------
# the shared-buffer downcast is at least audible now
# --------------------------------------------------------------------------

def test_downcast_warns(mesh):
    asm = Weighted.from_mesh(mesh)
    assert asm.dtype == torch.float64
    kappa32 = torch.ones(mesh.points.shape[0], dtype=torch.float32)
    with pytest.warns(UserWarning, match="loses precision"):
        asm(mesh.points.float(), point_data={"kappa": kappa32})


def test_upcast_is_silent(mesh):
    asm = Weighted.from_mesh(mesh)
    asm.type(torch.float32)
    kappa64 = torch.ones(mesh.points.shape[0], dtype=torch.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        asm(mesh.points.double(), point_data={"kappa": kappa64})


def test_same_dtype_is_silent(mesh):
    asm = Weighted.from_mesh(mesh)
    kappa = torch.ones(mesh.points.shape[0], dtype=torch.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        asm(mesh.points, point_data={"kappa": kappa})


def test_sibling_downcast_is_reported(mesh):
    """from_assembler shares buffers; the cast still propagates, but audibly."""
    p = Weighted.from_mesh(mesh)
    q = Weighted.from_assembler(p)
    assert p.transformation["triangle"] is q.transformation["triangle"]
    kappa32 = torch.ones(mesh.points.shape[0], dtype=torch.float32)
    with pytest.warns(UserWarning, match="sibling"):
        q(mesh.points.float(), point_data={"kappa": kappa32})
    assert p.dtype == torch.float32          # documented consequence of sharing


def test_assembly_is_unchanged_by_the_refactor(mesh):
    """Guard the numerics: the mass matrix must be what it always was."""
    class Mass(ElementAssembler):
        def forward(self, u, v):
            return u * v

    M = Mass.from_mesh(mesh)(mesh.points)
    # sum of all entries of the mass matrix == area of the unit square
    assert float(M.values.sum()) == pytest.approx(1.0, rel=1e-10)
