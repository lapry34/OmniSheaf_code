"""Unit tests for the repo infrastructure in omnisheaf/src/ (CPU, no datasets)."""

import argparse

import torch
import torch.nn as nn
from torch_geometric.data import Data

from dataset_loaders import datasets_direction
from src import process_magnetic_laplacian_sparse
from src.utils import (
    NodeClsEvaluator,
    count_heads_tails,
    count_parameters,
    rand_train_test_idx_2,
    resolve_dataset_paths,
)


def test_node_cls_evaluator_accuracy():
    y_true = torch.tensor([0, 1, 2, 0])
    # logits argmax -> [0, 1, 2, 1]: 3/4 correct.
    y_pred = torch.tensor([[9.0, 0, 0], [0, 9, 0], [0, 0, 9], [0, 9, 0]])
    acc = NodeClsEvaluator().eval(y_true, y_pred)["acc"]
    assert float(acc) == 0.75


def test_count_parameters():
    lin = nn.Linear(4, 3)  # 4*3 weights + 3 biases
    assert count_parameters(lin) == 15


def test_rand_split_disjoint_and_covers():
    y = torch.arange(20) % 4
    torch.manual_seed(1)
    s = rand_train_test_idx_2(y, train_prop=0.5, valid_prop=0.25)
    tr, va, te = s["train"], s["valid"], s["test"]
    assert tr.numel() == 10 and va.numel() == 5 and te.numel() == 5
    allidx = torch.cat([tr, va, te]).sort().values
    assert torch.equal(allidx, torch.arange(20))  # partition covers every node
    # pairwise disjoint
    assert len(set(tr.tolist()) & set(va.tolist())) == 0
    assert len(set(tr.tolist()) & set(te.tolist())) == 0
    assert len(set(va.tolist()) & set(te.tolist())) == 0


def _paths_args(dname, directed=True):
    return argparse.Namespace(dname=dname, base_dir="./data", directed=directed)


def test_resolve_dataset_paths_routing():
    cora = resolve_dataset_paths(_paths_args("cora"), datasets_direction)
    assert cora.category == "cocitation" and cora.ds == "cora"
    assert cora.proc_sub == "cora_directed"

    tel = resolve_dataset_paths(_paths_args("telegram"), datasets_direction)
    assert tel.category == "other" and tel.ds == "telegram"

    cor = resolve_dataset_paths(_paths_args("cornell"), datasets_direction)
    assert cor.category == "other" and cor.ds == "WebKB" and cor.sec == "cornell"

    prot = resolve_dataset_paths(_paths_args("Dataset-1"), datasets_direction)
    assert prot.category == "protein"

    undirected = resolve_dataset_paths(
        _paths_args("cora", directed=False), datasets_direction
    )
    assert undirected.proc_sub == "cora"  # no _directed suffix


def test_count_heads_tails():
    # e0: tail 0, heads 1,2 ; e1: tail 3, head 4.
    edge_index = torch.tensor([[0, 1, 2, 3, 4], [0, 0, 0, 1, 1]], dtype=torch.long)
    edge_weight = torch.tensor([-1.0, 1, 1, -1, 1])
    data = Data(edge_index=edge_index, edge_weight=edge_weight)
    counts = count_heads_tails(data)
    assert counts[0] == {"head": 2, "tail": 1}
    assert counts[1] == {"head": 1, "tail": 1}


def test_magnetic_laplacian_runs_finite():
    # small directed graph (node->node edges), not a hypergraph incidence.
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
    edge_weight = torch.tensor([1.0, 1.0, 1.0])
    x = torch.randn(3, 4)
    out_ei, norm_real, norm_imag = process_magnetic_laplacian_sparse(
        edge_index=edge_index,
        x_real=x,
        edge_weight=edge_weight,
        q=0.25,
        normalization="sym",
        num_nodes=3,
        return_lambda_max=False,
    )
    assert norm_real.shape == norm_imag.shape
    assert torch.isfinite(norm_real).all() and torch.isfinite(norm_imag).all()
    assert out_ei.shape[0] == 2
