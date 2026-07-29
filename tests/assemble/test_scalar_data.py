"""``scalar_data`` must reach ``forward`` and keep its autograd connection.

Two independent defects used to stack here: the vmap descriptor declared a
global scalar as *mapped* over element / quadrature / u / v (so a 0-d tensor
raised ``ValueError``), and the values were rebuilt with ``torch.tensor(v)``,
which copy-constructs out of the autograd graph.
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


class ScaledMass(ElementAssembler):
    def forward(self, u, v, c):
        return c * u * v


class PlainMass(ElementAssembler):
    def forward(self, u, v):
        return u * v


class ScaledLoad(NodeAssembler):
    def forward(self, v, c):
        return c * v


class PlainLoad(NodeAssembler):
    def forward(self, v):
        return v


# --------------------------------------------------------------------------
# ElementAssembler
# --------------------------------------------------------------------------

@pytest.mark.parametrize("value", [2.0, 2, torch.tensor(2.0, dtype=torch.float64)])
def test_element_scalar_data_accepted(mesh, value):
    scaled = ScaledMass.from_mesh(mesh)(mesh.points, scalar_data={"c": value}).values
    plain = PlainMass.from_mesh(mesh)(mesh.points).values
    assert torch.allclose(scaled, 2.0 * plain, atol=1e-12)


def test_element_scalar_data_does_not_warn(mesh):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ScaledMass.from_mesh(mesh)(
            mesh.points, scalar_data={"c": torch.tensor(2.0, dtype=torch.float64)})
    assert not [w for w in caught if "copy construct" in str(w.message)]


def test_element_scalar_data_carries_gradient(mesh):
    c = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
    total = ScaledMass.from_mesh(mesh)(mesh.points, scalar_data={"c": c}).values.sum()
    (grad,) = torch.autograd.grad(total, c)
    # a(u, v) is linear in c, so dK/dc == K / c
    assert float(grad) == pytest.approx(float(total.detach()) / 3.0, rel=1e-10)


def test_element_scalar_data_gradcheck(mesh):
    asm = ScaledMass.from_mesh(mesh)

    def assemble(c):
        return asm(mesh.points, scalar_data={"c": c}).values.sum()

    c = torch.tensor(1.7, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(assemble, (c,))


def test_python_scalar_adopts_assembly_dtype(mesh):
    """A Python float must not drag the assembly down to the global default."""
    asm = ScaledMass.from_mesh(mesh)
    out = asm(mesh.points.double(), scalar_data={"c": 2.0})
    assert out.values.dtype == torch.float64


# --------------------------------------------------------------------------
# energy()
# --------------------------------------------------------------------------

class ScaledEnergy(ElementAssembler):
    def forward(self, u, v):
        return u * v

    def element_energy(self, x, c):
        return c * torch.ones((), dtype=x.dtype)


def test_energy_scalar_data_carries_gradient(mesh):
    c = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    total = ScaledEnergy.from_mesh(mesh).energy(
        points=mesh.points, scalar_data={"c": c})
    (grad,) = torch.autograd.grad(total, c)
    assert float(total.detach()) == pytest.approx(2.0, rel=1e-10)   # 2 * |unit square|
    assert float(grad) == pytest.approx(1.0, rel=1e-10)


# --------------------------------------------------------------------------
# NodeAssembler
# --------------------------------------------------------------------------

@pytest.mark.parametrize("value", [2.0, 2, torch.tensor(2.0, dtype=torch.float64)])
def test_node_scalar_data_accepted(mesh, value):
    scaled = ScaledLoad.from_mesh(mesh)(mesh.points, scalar_data={"c": value})
    plain = PlainLoad.from_mesh(mesh)(mesh.points)
    assert torch.allclose(scaled, 2.0 * plain, atol=1e-12)


def test_node_scalar_data_carries_gradient(mesh):
    c = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
    total = ScaledLoad.from_mesh(mesh)(mesh.points, scalar_data={"c": c}).sum()
    (grad,) = torch.autograd.grad(total, c)
    assert float(grad) == pytest.approx(float(total.detach()) / 3.0, rel=1e-10)


# --------------------------------------------------------------------------
# MixedElementAssembler -- already worked, guard against regressing it
# --------------------------------------------------------------------------

class MixedScaled(MixedElementAssembler):
    fields = [Field(trial="u", test="v", order=1)]

    def forward(self, u, v, c):
        return c * u * v


def test_mixed_scalar_data_carries_gradient(mesh):
    c = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    total = MixedScaled.from_mesh(mesh)(scalar_data={"c": c}).values.sum()
    (grad,) = torch.autograd.grad(total, c)
    assert float(grad) == pytest.approx(float(total.detach()) / 2.0, rel=1e-10)
