"""Build + forward smoke test for *every* model in the dispatch (CPU).

Uses the repo's own construction path via ``main.build_model`` (extracted from ``main()``)
so each baseline is built and preprocessed exactly as a real run would. Ortho variants and
PhenomNN are skipped (torch-householder JIT / throwaway-build). Any model that genuinely
cannot run on a small synthetic node-classification hypergraph is marked ``xfail``.
"""

import argparse

import pytest
import torch
from torch_geometric.data import Data

from main import build_model

DEVICE = torch.device("cpu")


def full_args(method, **over):
    """A complete argparse-default Namespace (main.py defaults) + small overrides."""
    ns = argparse.Namespace(
        seed=0,
        dname="synthetic",
        base_dir="./data",
        train_prop=0.5,
        valid_prop=0.25,
        feature_noise="1",
        normtype="all_one",
        second_name="",
        directed=True,
        epochs=2,
        runs=1,
        cuda=0,
        dropout=0.0,
        input_dropout=0.2,
        lr=5e-3,
        wd=5e-4,
        display_step=999,
        config_number=0,
        save_result=False,
        method=method,
        All_num_layers=1,
        MLP_num_layers=1,
        MLP_hidden=16,
        Classifier_num_layers=1,
        Classifier_hidden=16,
        aggregate="mean",
        normalization="ln",
        activation="relu",
        other_complex=False,
        nconv=1,
        MLP2_num_layers=-1,
        MLP3_num_layers=-1,
        edconv_type="EquivSet",
        restart_alpha=0.5,
        AllSet_input_norm=True,
        AllSet_GPR=True,
        AllSet_LearnMask=True,
        AllSet_PMA=False,
        AllSet_num_heads=1,
        HyperGCN_mediators=False,
        HyperGCN_fast=False,
        HyperSAGE_power=1.0,
        HyperSAGE_num_sample=100,
        HNHN_alpha=-1.5,
        HNHN_beta=-0.5,
        HNHN_nonlinear_inbetween=True,
        HCHA_symdegnorm=False,
        HCHA_att=False,
        UniGNN_use_norm=False,
        UniGNN_degV=0,
        UniGNN_degE=0,
        HyperND_ord=1.0,
        HyperND_tol=1e-4,
        HyperND_steps=100,
        LP=False,
        lam4=0,
        lam0=10,
        lam1=10,
        normalize_type="full",
        H=False,
        HisI=False,
        residual=False,
        notresidual=False,
        twoHgamma=False,
        nbaseblocklayer=1,
        alp=1,
        prop_step=4,
        lamda=0.5,
        alpha=0.1,
        variant=False,
        sigma=-1,
        nhidden=1,
        light=False,
        sheaf_wd=5e-3,
        sheaf_num_layers=1,
        sheaf_left_proj=False,
        sheaf_dropout=False,
        shared_weights=False,
        dynamic_sheaf=False,
        sheaf_special_head=False,
        init_hedge="avg",
        d=2,
        sheaf_normtype="sym_block_norm",
        sheaf_act="tanh",
        sheaf_pred_block="MLP_var3",
        sheaf_transformer_head=1,
        orthogonal_map="householder",
        elementwise_affine=True,
        add_identity=True,
        q=0.25,
        use_wandb=False,
        wandb_project="p",
        wandb_entity="e",
        early_stopping=10000,
    )
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


@pytest.fixture
def syn_data():
    """A small synthetic node-classification hypergraph (no empty hyperedges).

    6 hyperedges over 18 nodes; each edge has one tail (-1) and >=2 heads (+1).
    """
    edges = [
        [0, 1, 2, 3],
        [3, 4, 5, 6],
        [6, 7, 8, 9],
        [9, 10, 11, 12],
        [12, 13, 14, 15],
        [15, 16, 17, 0],
    ]
    v, e, w = [], [], []
    for ei, members in enumerate(edges):
        for j, node in enumerate(members):
            v.append(node)
            e.append(ei)
            w.append(-1.0 if j == 0 else 1.0)  # first member tail, rest heads
    edge_index = torch.tensor([v, e], dtype=torch.long)
    edge_weight = torch.tensor(w)
    num_nodes, num_classes = 18, 3
    x = torch.randn(num_nodes, 5)
    y = torch.arange(num_nodes) % num_classes
    data = Data(x=x, edge_index=edge_index, edge_weight=edge_weight, y=y)
    data.num_classes = num_classes
    data.num_hyperedges = len(edges)
    data.num_nodes = num_nodes
    return data


# Every method the dispatch accepts and can run on a synthetic node-cls graph.
# Ortho + PhenomNN are skipped; a couple of exotic baselines are xfail (see reasons).
_SKIP = {
    "PhenomNN": "throwaway build + run-loop rebuild; not a single construct",
    "SheafGeDiOrtho": "torch-householder JIT (MSVC)",
    "SheafHyperGNNOrtho": "torch-householder JIT (MSVC)",
    "SheafHyperGCNOrtho": "torch-householder JIT (MSVC)",
    "OmniDeepSheafOrtho": "torch-householder JIT (MSVC)",
    "OmniPhaseSheafOrtho": "torch-householder JIT (MSVC)",
    "OmniCopreSheafOrtho": "torch-householder JIT (MSVC)",
}

_XFAIL = {
    "DHGNN": "upstream: uses scipy csr_matrix.A, removed in scipy >= 1.14",
}

METHODS = (
    [
        "AllDeepSets",
        "AllSetTransformer",
        "HGNN",
        "HCHA",
        "HyperGCN",
        "HNHN",
        "UniGCNII",
        "HyperND",
        "EDGNN",
        "HyperSAGE",
        "LEGCN",
        "GeDi",
        "SheafGeDiDiag",
        "SheafGeDiGeneral",
        "SheafHyperGNNDiag",
        "SheafHyperGNNGeneral",
        "SheafHyperGCNDiag",
        "SheafHyperGCNGeneral",
        "OmniDeepSheafDiag",
        "OmniDeepSheafGeneral",
        "OmniSheafTransformerDiag",
        "OmniSheafTransformerGeneral",
        "OmniPhaseSheafDiag",
        "OmniPhaseSheafGeneral",
        "OmniPhaseSheafTransformerDiag",
        "OmniPhaseSheafTransformerGeneral",
        "OmniCopreSheafDiag",
        "OmniCopreSheafGeneral",
        "OmniCopreSheafTransformerDiag",
        "OmniCopreSheafTransformerGeneral",
    ]
    + [pytest.param(m, marks=pytest.mark.skip(reason=r)) for m, r in _SKIP.items()]
    + [
        pytest.param(m, marks=pytest.mark.xfail(reason=r, strict=False))
        for m, r in _XFAIL.items()
    ]
)


@pytest.mark.parametrize("method", METHODS)
def test_build_and_forward(method, syn_data):
    args = full_args(method)
    model, data = build_model(args, syn_data, DEVICE)
    assert model is not None, f"{method}: build_model returned no model"
    model.eval()
    with torch.no_grad():
        out = model(data)
    assert out.dim() == 2
    assert out.shape[0] == data.x.shape[0], "expected per-node logits"
    assert torch.isfinite(out).all(), f"{method}: non-finite output"


def test_unknown_method_raises(syn_data):
    with pytest.raises(ValueError):
        build_model(full_args("NoSuchModel"), syn_data, DEVICE)
