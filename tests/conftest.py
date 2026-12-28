"""Shared pytest fixtures.

The research code under ``omnisheaf/`` is imported cwd-relative (``import models``,
``import src.utils``, ``import sweep_utils`` ...), so it is only importable once that
directory is on ``sys.path``. Put it there for the whole test session.
"""

import argparse
import os
import sys
from pathlib import Path

# Force CPU-only tests: several vendored models place internal buffers on args.cuda's
# device when torch.cuda.is_available(). Hiding the GPU makes that logic pick CPU, so a
# CUDA machine and a CPU machine behave identically here. Must precede `import torch`.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import pytest  # noqa: E402
import torch  # noqa: E402
from torch_geometric.data import Data  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SHEAF_DIR = ROOT / "omnisheaf"
if str(SHEAF_DIR) not in sys.path:
    sys.path.insert(0, str(SHEAF_DIR))


@pytest.fixture(autouse=True)
def _seed():
    """Deterministic RNG for every test."""
    torch.manual_seed(0)


def make_args(d, hidden=8, heads=2, pred_block="MLP_var3"):
    """A minimal but complete arg Namespace for building a OmniSheaf (CPU)."""
    return argparse.Namespace(
        d=d,
        MLP_hidden=hidden,
        All_num_layers=2,
        MLP_num_layers=1,
        Classifier_hidden=hidden,
        Classifier_num_layers=2,
        dropout=0.0,
        aggregate="sum",
        normalization="ln",
        AllSet_input_norm=True,
        AllSet_num_heads=heads,
        sheaf_pred_block=pred_block,
        sheaf_act="tanh",
        orthogonal_map="householder",
        sheaf_dropout=False,
        sheaf_special_head=False,
        sheaf_normtype="sym_block_norm",
        sheaf_left_proj=False,
        shared_weights=False,
        elementwise_affine=True,
        residual=True,
        add_identity=True,
        dynamic_sheaf=False,
        init_hedge="avg",
        q=0.25,
        cuda=0,
    )


@pytest.fixture
def args_factory():
    """Return the ``make_args`` builder so tests can vary ``d``/heads/etc."""
    return make_args


@pytest.fixture
def tiny_data():
    """A small directed hypergraph (6 nodes) with tails (-1) and heads (+1).

    e0: tail 0, heads 1,2 ; e1: tail 2, heads 3,4 ; e2: tails 4,5 (all-tail edge).
    """
    edge_index = torch.tensor(
        [[0, 1, 2, 2, 3, 4, 4, 5], [0, 0, 0, 1, 1, 1, 2, 2]], dtype=torch.long
    )
    edge_weight = torch.tensor([-1.0, 1, 1, -1, 1, 1, -1, -1])
    num_features, num_classes = 8, 3
    x = torch.randn(6, num_features)
    y = torch.randint(0, num_classes, (6,))
    data = Data(x=x, edge_index=edge_index, edge_weight=edge_weight, y=y)
    data.num_classes = num_classes
    return data
