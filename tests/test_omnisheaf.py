"""Unit tests for models/omnisheaf.py (CPU, no CUDA/JIT).

Covers all six OmniSheaf variants (the three ``variant`` values x DeepSets/Transformer
pooling) on the Diag and General restriction families, plus the helper functions and the
input-validation guards. Ortho is skipped: it needs the torch-householder JIT (MSVC).
"""

import math

import pytest
import torch
import torch.nn.functional as F

from models.omnisheaf import (
    ComplexSheafPMA,
    OmniSheaf,
    SheafPMA,
    _complex_relu,
    _encode_charge,
    _reduce_op,
)

VARIANTS = ["undirected", "phase", "copresheaf"]
SHEAF_TYPES = ["DiagSheafs", "GeneralSheafs"]


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("sheaf_type", SHEAF_TYPES)
@pytest.mark.parametrize("attention", [False, True])
@pytest.mark.parametrize("d", [1, 3])
def test_forward_shape_dtype_grad(
    variant, sheaf_type, attention, d, tiny_data, args_factory
):
    args = args_factory(d)
    model = OmniSheaf(
        tiny_data.x.shape[1],
        tiny_data.num_classes,
        args,
        attention=attention,
        sheaf_type=sheaf_type,
        variant=variant,
    )
    model.reset_parameters()

    out = model(tiny_data)
    assert out.shape == (tiny_data.x.shape[0], tiny_data.num_classes)
    assert out.dtype == torch.float32, "logits must be real"
    assert torch.isfinite(out).all()

    loss = F.nll_loss(F.log_softmax(out, dim=1), tiny_data.y)
    loss.backward()
    grads = [
        p.grad
        for n, p in model.named_parameters()
        if "layers.0" in n and p.grad is not None
    ]
    assert grads, "no gradient reached the first layer"
    assert any(g.abs().sum() > 0 for g in grads), "first-layer gradients are all zero"


def test_reduce_matrix_hyperedge_path(tiny_data, args_factory):
    """With a reduce_matrix the model returns per-hyperedge logits [E, num_classes]."""
    args = args_factory(2)
    model = OmniSheaf(
        tiny_data.x.shape[1],
        tiny_data.num_classes,
        args,
        attention=False,
        sheaf_type="DiagSheafs",
        variant="undirected",
    )
    num_nodes = tiny_data.x.shape[0]
    num_edges = int(tiny_data.edge_index[1].max()) + 1
    ones = torch.ones(tiny_data.edge_index.shape[1])
    reduce_matrix = torch.sparse_coo_tensor(
        tiny_data.edge_index, ones, (num_nodes, num_edges)
    )
    out = model(tiny_data, reduce_matrix=reduce_matrix)
    assert out.shape == (num_edges, tiny_data.num_classes)


# --------------------------------------------------------------------------- guards


def test_pma_heads_must_divide_width():
    with pytest.raises(AssertionError):
        SheafPMA(48, 48, 1, heads=5)
    with pytest.raises(AssertionError):
        ComplexSheafPMA(48, 48, 1, heads=5)


def test_ortho_requires_d_ge_2(args_factory):
    args = args_factory(1)
    with pytest.raises(ValueError):
        OmniSheaf(8, 3, args, attention=False, sheaf_type="OrthoSheafs")


# -------------------------------------------------------------------------- helpers


def test_reduce_op():
    assert _reduce_op("sum") == "sum"
    assert _reduce_op("add") == "sum"
    assert _reduce_op("mean") == "mean"


def test_encode_charge_q0_all_ones():
    ew = torch.tensor([1.0, -1.0, 1.0, -1.0])
    s = _encode_charge(ew, q=0.0)
    assert torch.allclose(s, torch.ones_like(s))


def test_encode_charge_head_one_tail_phase():
    ew = torch.tensor([1.0, -1.0])
    s = _encode_charge(ew, q=0.25)  # tail phase e^{2*pi*i*0.25} = i
    assert torch.allclose(s[0], torch.tensor(1.0 + 0j, dtype=torch.complex64))
    expected_tail = complex(math.cos(math.pi / 2), math.sin(math.pi / 2))  # ~ i
    assert torch.allclose(
        s[1], torch.tensor(expected_tail, dtype=torch.complex64), atol=1e-6
    )


def test_complex_relu():
    x = torch.complex(torch.tensor([-1.0, 2.0]), torch.tensor([5.0, -3.0]))
    y = _complex_relu(x)
    # Re<0 entry zeroed on both parts; Re>=0 entry kept as-is.
    assert torch.allclose(y[0], torch.tensor(0.0 + 0j))
    assert torch.allclose(y[1], torch.tensor(2.0 - 3.0j))


# ----------------------------------------------------------------------- PMA units


def test_sheaf_pma_shapes_real():
    k, w, dim = 10, 12, 4
    pma = SheafPMA(w, w, num_layers=1, heads=2)
    x = torch.randn(k, w)
    index = torch.randint(0, dim, (k,))
    out = pma(x, index, dim)
    assert out.shape == (dim, w)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


def test_complex_sheaf_pma_shapes_complex():
    k, w, dim = 10, 12, 4
    pma = ComplexSheafPMA(w, w, num_layers=1, heads=2)
    x = torch.complex(torch.randn(k, w), torch.randn(k, w))
    index = torch.randint(0, dim, (k,))
    out = pma(x, index, dim)
    assert out.shape == (dim, w)
    assert out.is_complex()
    assert torch.isfinite(out.real).all() and torch.isfinite(out.imag).all()


def test_blocks_to_matrix_diag(tiny_data, args_factory):
    """Diag builder output -> [K, d, d] with zero off-diagonal."""
    args = args_factory(3)
    model = OmniSheaf(
        8, 3, args, attention=False, sheaf_type="DiagSheafs", variant="undirected"
    )
    layer = model.layers[0]
    blocks = torch.randn(5 * args.d)  # K=5 diagonal entries flattened
    mats = layer._blocks_to_matrix(blocks, 5)
    assert mats.shape == (5, args.d, args.d)
    off_diag = mats - torch.diag_embed(torch.diagonal(mats, dim1=-2, dim2=-1))
    assert torch.allclose(off_diag, torch.zeros_like(off_diag))
