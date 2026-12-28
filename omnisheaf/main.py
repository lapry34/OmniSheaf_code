# Modified by the OmniSheaf authors from the DSHN code
# (https://github.com/EmaMule/DirectionalSheafHypergraphs, Apache License 2.0); see NOTICE.
import os, sys
import math, time, random
import pickle
import argparse, configargparse
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

import torch_geometric

from tqdm import tqdm

from models import SetGNN, HCHA, HNHN, HyperGCN, HyperSAGE, \
    LEGCN, UniGCNII, HyperND, EquivSetGNN, GeDiHNN, GCNModel, SheafHyperGNN, SheafHyperGCN, SheafGeDi, \
    DHGNN_new, DHGNN_feat, OmniSheaf

import torch

from src.utils import ce_homophily, count_heads_tails

from torch.profiler import profile, record_function, ProfilerActivity

from models.hypergcn import get_HyperGCN_He_dict
from scipy.sparse import coo_matrix

from src import process_magnetic_laplacian_sparse
from dataset_loaders import datasets_direction

import src.utils as utils

import math

import torch
import torch.nn.functional as F
from torch_scatter import scatter_add

from src.utils import complex_phase, get_data

import shutil

import wandb

from torch_geometric import transforms as T

from itertools import combinations

import torch
import torch_scatter
import torch_sparse

from src.utils import resolve_dataset_paths
from src.utils import classification_metrics
from dataset_loaders.liftings import LIFTINGS, apply_lifting, lifting_stats

# datasets with a predefined split
predefined_splits = ['texas', 'cornell', 'wisconsin', 'telegram', 'chameleon', 'squirrel', 'roman', 'amazon', 'questions']

# old version
def vertex_degree(edge_index, num_nodes):
    # incident matrix construction
    row, col = edge_index
    size_col = max(col) + 1
    H = coo_matrix((np.ones(len(edge_index.T)), (row, col)), shape=(num_nodes, size_col), dtype=np.float32).tocsr()

    # -1, 1 --> vertex degree

    degree = torch.from_numpy(np.sum(np.abs(H), axis = 1)).float()
    #return degree / degree.max()
    return degree

import torch

# torch 2.8 defaults torch.load(weights_only=True), which breaks the repo's pickled
# processed data and the loaders inside torch_geometric_signed_directed; restore the
# permissive default process-wide. Placed after the
# imports because nothing loads a checkpoint at import time.
_orig_torch_load = torch.load


def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)


torch.load = _patched_torch_load


def label_distribution_tensor(labels):
    """
    Compute the distribution of labels in a PyTorch tensor,
    returning both counts and percentages.
    
    Args:
        labels (torch.Tensor): 1D tensor of labels (integers)
        
    Returns:
        dict: Dictionary mapping each unique label to a tuple (count, percentage)
    """
    unique_labels, counts = torch.unique(labels, return_counts=True)
    total = counts.sum().item()
    return {int(label): (int(count), (count.item() / total) * 100)
            for label, count in zip(unique_labels, counts)}

@torch.no_grad()
def evaluate_hyperedge(
    model, data, reduce_matrix, train_idx, val_idx, test_idx,
    evaluator, loss_fn=None, return_out=False
):
    model.eval()
    out = model(data, reduce_matrix)
    out = F.log_softmax(out, dim=1)

    train_acc, train_precision, train_recall, train_f1 = evaluator.eval(
        data.y[train_idx], out[train_idx]
    )
    valid_acc, valid_precision, valid_recall, valid_f1 = evaluator.eval(
        data.y[val_idx], out[val_idx]
    )
    test_acc, test_precision, test_recall, test_f1 = evaluator.eval(
        data.y[test_idx], out[test_idx]
    )

    # acc_list = [train_acc, valid_acc, test_acc]
    # precision_list = [train_precision, valid_precision, test_precision]
    # recall_list = [train_recall, valid_recall, test_recall]
    f1_list = [train_f1, valid_f1, test_f1]

    # Losses
    if loss_fn is not None:
        train_loss = loss_fn(out[train_idx], data.y[train_idx])
        valid_loss = loss_fn(out[val_idx], data.y[val_idx])
        test_loss  = loss_fn(out[test_idx],  data.y[test_idx])
        f1_list += [train_loss, valid_loss, test_loss]

    if return_out:
        f1_list.append(out)

    return f1_list


@torch.no_grad()
def evaluate(model, data, reduce_matrix, train_index, val_index, test_index, evaluator, loss_fn=None, return_out=False):
    model.eval()
    out = model(data, reduce_matrix=reduce_matrix) if reduce_matrix is not None else model(data)
    out = F.log_softmax(out, dim=1)

    train_acc = evaluator.eval(data.y[train_index], out[train_index])['acc']
    valid_acc = evaluator.eval(data.y[val_index], out[val_index])['acc']
    test_acc = evaluator.eval(data.y[test_index], out[test_index])['acc']
    ret_list = [train_acc, valid_acc, test_acc]

    # Also keep track of losses
    if loss_fn is not None:
        train_loss = loss_fn(out[train_index], data.y[train_index])
        valid_loss = loss_fn(out[val_index], data.y[val_index])
        test_loss = loss_fn(out[test_index], data.y[test_index])
        ret_list += [train_loss, valid_loss, test_loss]

    if return_out:
        ret_list.append(out)

    return ret_list

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# OS-Linear: the exact DSHN instance (``--omni_exact dshn``) trained as a model. The
# undirected family is the q = 0 case, used on the undirected suite; the phase family
# carries the magnetic charge. General maps are not offered: the exact normalizer
# needs F^dagger F diagonal (see models/omnisheaf.py, _ExactReduction).
_LINEAR_METHODS = {
    'OmniSheafLinear': ('DiagSheafs', 'undirected'),
    'OmniSheafLinearDiag': ('DiagSheafs', 'undirected'),
    'OmniSheafLinearOrtho': ('OrthoSheafs', 'undirected'),
    'OmniPhaseSheafLinear': ('DiagSheafs', 'phase'),
    'OmniPhaseSheafLinearDiag': ('DiagSheafs', 'phase'),
    'OmniPhaseSheafLinearOrtho': ('OrthoSheafs', 'phase'),
}

# Every OmniSheaf ``--method`` -> (attention, sheaf_type, variant). Used for the
# parameter-matched ablation, which has to rebuild the model at several widths.
_OMNI_METHODS = {}
for _fam, _att, _var in (('OmniDeepSheaf', False, 'undirected'),
                         ('OmniSheafTransformer', True, 'undirected'),
                         ('OmniPhaseSheaf', False, 'phase'),
                         ('OmniPhaseSheafTransformer', True, 'phase'),
                         ('OmniCopreSheaf', False, 'copresheaf'),
                         ('OmniCopreSheafTransformer', True, 'copresheaf')):
    for _suffix, _st in (('', 'DiagSheafs'), ('Diag', 'DiagSheafs'),
                         ('Ortho', 'OrthoSheafs'), ('General', 'GeneralSheafs')):
        _OMNI_METHODS[_fam + _suffix] = (_att, _st, _var)
for _name, (_st, _var) in _LINEAR_METHODS.items():
    _OMNI_METHODS[_name] = (False, _st, _var)


def _omni_param_count(args, num_features, num_classes, width):
    """Parameters of the OmniSheaf ``args.method`` at ``MLP_hidden=width`` (CPU)."""
    attention, sheaf_type, variant = _OMNI_METHODS[args.method]
    trial = argparse.Namespace(**vars(args))
    trial.MLP_hidden = width
    model = OmniSheaf(num_features, num_classes, trial, attention=attention,
                        sheaf_type=sheaf_type, variant=variant)
    return count_parameters(model)


def match_width_to_learned(args, num_features, num_classes):
    """Width at which a non-learned-map model has the learned model's parameter count.

    The identity / random ablations drop the restriction-map predictor, so at equal
    width they are smaller than the model they are compared to. This picks the
    ``MLP_hidden`` that brings them back to the learned model's budget, so a gap
    cannot be explained by capacity alone.

    Args:
        args: Namespace with ``omni_maps`` set to ``identity`` or ``random``.
        num_features: Input feature dimension.
        num_classes: Number of classes.

    Returns:
        ``(width, target_params, matched_params)``. Attention models only consider
        widths for which ``AllSet_num_heads`` divides ``d * width``.
    """
    learned = argparse.Namespace(**vars(args))
    learned.omni_maps = 'learned'
    base = args.MLP_hidden
    target = _omni_param_count(learned, num_features, num_classes, base)
    attention = _OMNI_METHODS[args.method][0]

    # PMA needs heads | d * width, i.e. width a multiple of heads / gcd(d, heads).
    # Search over multiples of that step only, so no invalid model is ever built.
    step = args.AllSet_num_heads // math.gcd(args.d, args.AllSet_num_heads) \
        if attention else 1
    count = {}

    def params(k):
        if k not in count:
            count[k] = _omni_param_count(args, num_features, num_classes, k * step)
        return count[k]

    # Parameter count increases with width: bisect for the first multiple at or above
    # the target, then keep whichever neighbour of the crossing is closer.
    lo = hi = max(1, base // step)
    while params(hi) < target:
        hi *= 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if params(mid) < target:
            lo = mid
        else:
            hi = mid
    best = min({lo, hi}, key=lambda k: (abs(params(k) - target), k))
    return best * step, target, params(best)


def build_model(args, data, device):
    """Preprocess ``data`` and construct the model for ``args.method``.

    Extracted verbatim from ``main()`` so construction is importable/testable.
    Returns ``(model, data)`` because some preprocessing replaces the data object
    (e.g. LEGCN line expansion). ``model`` is ``None`` only for PhenomNN, whose
    real instance is (re)built inside the run loop.
    """
    model = None
    # Restriction-map ablation (additional experiment e2): widen identity/random-map models to
    # the learned model's parameter count. Done before construction so the model below
    # is built once, at the matched width.
    if getattr(args, 'omni_maps', 'learned') != 'learned':
        if args.method not in _OMNI_METHODS:
            raise ValueError(f'--omni_maps applies to OmniSheaf methods only, not {args.method}')
        if getattr(args, 'omni_param_match', False):
            width, target, matched = match_width_to_learned(
                args, data.num_features, data.num_classes)
            print(f'PARAM_MATCH width {args.MLP_hidden} -> {width} '
                  f'(target {target} params, matched {matched})', flush=True)
            args.param_match_base_width = args.MLP_hidden
            args.param_match_target = target
            args.MLP_hidden = width
    # some sort of data preprocessing
    if args.method in ['AllSetTransformer', 'AllDeepSets']:
        data = SetGNN.norm_contruction(data, option=args.normtype)
    elif args.method == 'HNHN':
        data = HNHN.generate_norm(data, args)
    elif args.method == 'HyperSAGE':
        data = HyperSAGE.generate_hyperedge_dict(data)
    elif args.method == 'LEGCN':
        data = LEGCN.line_expansion(data)
    elif args.method =='PhenomNN':
        data = GCNModel.data_creation(data, args)
    elif args.method =='GeDi': # GeDi
        edge_index, norm_real, norm_imag = process_magnetic_laplacian_sparse(edge_index=data.edge_index, x_real=data.x, edge_weight=data.edge_weight, q = args.q, \
        normalization = 'sym', num_nodes=data.num_nodes, return_lambda_max = False)
        # added these lines otherwise it crashes due to device mismatch
        print("edge_index before to device:", edge_index.max().item())
        edge_index = edge_index.to(device)
        print("edge_index device:", edge_index.max().item())
        norm_real = norm_real.to(device)
        norm_imag = norm_imag.to(device)

    # define the model
    if args.method == 'AllSetTransformer':
        if args.AllSet_LearnMask:
            model = SetGNN(data.num_features, data.num_classes, args, data.norm)
        else:
            model = SetGNN(data.num_features, data.num_classes, args)
    elif args.method == 'AllDeepSets':
        args.AllSet_PMA = False
        args.aggregate = 'add'
        if args.AllSet_LearnMask:
            model = SetGNN(data.num_features, data.num_classes, args, data.norm)
        else:
            model = SetGNN(data.num_features, data.num_classes, args)
    elif args.method in ['HGNN', 'HCHA']:
        args.method = 'HCHA_att_sym' if args.HCHA_att and args.HCHA_symdegnorm else \
              'HCHA_att' if args.HCHA_att else args.method
        model = HCHA(data.num_features, data.num_classes, args)

    elif args.method in 'DHGNN':
        model = DHGNN_new(
            data.num_features,
            data.num_nodes, 
            data.num_hyperedges, 
            data.edge_index,
            data.edge_weight,
            data.num_classes,
            args
        )
    elif args.method in 'DHGNN_feat':
        model = DHGNN_feat(
            data.num_features,
            data.num_nodes, 
            data.num_hyperedges, 
            data.edge_index,
            data.edge_weight,
            data.num_classes,
            args
        )
    elif args.method in 'HyperGCN':
        model = HyperGCN(data.num_features, data.num_classes, args)
    elif args.method == 'HyperSAGE':
        model = HyperSAGE(data.num_features, data.num_classes, args)
    elif args.method == 'LEGCN':
        model = LEGCN(data.num_features, data.num_classes, args)
    elif args.method in 'HNHN':
        model = HNHN(data.num_features, data.num_classes, args)
    elif args.method == 'UniGCNII':
        model = UniGCNII(data.num_features, data.num_classes, args)
    elif args.method == 'HyperND':
        model = HyperND(data.num_features, data.num_classes, args)
    elif args.method == 'EDGNN':
        model = EquivSetGNN(data.num_features, data.num_classes, args)
    elif args.method == 'PhenomNN':
        _ = GCNModel(nfeat=data.num_features, nhid=args.MLP_hidden, nclass=data.num_classes, nhidlayer=args.nhidden,
                    dropout=args.dropout, baseblock='phenomnn', nbaselayer=args.nbaseblocklayer,
                    args=args)
    elif args.method == 'GeDi':
        model = GeDiHNN(K=1, num_features=data.num_features, hidden=args.MLP_hidden, label_dim=data.num_classes,     # hidden=256 dropout= 0.3
                            i_complex = False,  layer=args.nconv, other_complex=args.other_complex, edge_index=edge_index,\
                           norm_real=norm_real, norm_imag=norm_imag, dropout=args.dropout, gcn=False, args=args)

    elif args.method == 'SheafGeDiDiag':
        model = SheafGeDi(num_features=data.num_features, num_classes=data.num_classes, edge_weights = data.edge_weight, q = args.q, args=args, sheaf_type='DiagSheafs')
    elif args.method == 'SheafGeDiOrtho':
        model = SheafGeDi(num_features=data.num_features, num_classes=data.num_classes, edge_weights = data.edge_weight, q = args.q, args=args, sheaf_type='OrthoSheafs')
    elif args.method == 'SheafGeDiGeneral':
        model = SheafGeDi(num_features=data.num_features, num_classes=data.num_classes, edge_weights = data.edge_weight, q = args.q,  args=args, sheaf_type='GeneralSheafs')
    elif args.method == 'SheafHyperGNNDiag':
        model = SheafHyperGNN(num_features=data.num_features, num_classes=data.num_classes, args=args, sheaf_type='DiagSheafs')
    elif args.method == 'SheafHyperGNNGeneral':
        model = SheafHyperGNN(num_features=data.num_features, num_classes=data.num_classes, args=args, sheaf_type='GeneralSheafs')
    elif args.method == 'SheafHyperGNNOrtho':
        model = SheafHyperGNN(num_features=data.num_features, num_classes=data.num_classes, args=args, sheaf_type='OrthoSheafs')
    elif args.method == 'SheafHyperGCNDiag':
        model = SheafHyperGCN(num_features=data.num_features, num_classes=data.num_classes, args=args, sheaf_type='DiagSheafs')
    elif args.method == 'SheafHyperGCNGeneral':
        model = SheafHyperGCN(num_features=data.num_features, num_classes=data.num_classes, args=args, sheaf_type='GeneralSheafs')
    elif args.method == 'SheafHyperGCNOrtho':
        model = SheafHyperGCN(num_features=data.num_features, num_classes=data.num_classes, args=args, sheaf_type='OrthoSheafs')

    # OmniSheaf: spectrum-free sheaf message passing over sets.
    # OmniDeepSheaf* -> DeepSets pooling; OmniSheafTransformer* -> PMA pooling.
    elif args.method in ('OmniDeepSheaf', 'OmniDeepSheafDiag'):
        model = OmniSheaf(data.num_features, data.num_classes, args, attention=False, sheaf_type='DiagSheafs')
    elif args.method == 'OmniDeepSheafOrtho':
        model = OmniSheaf(data.num_features, data.num_classes, args, attention=False, sheaf_type='OrthoSheafs')
    elif args.method == 'OmniDeepSheafGeneral':
        model = OmniSheaf(data.num_features, data.num_classes, args, attention=False, sheaf_type='GeneralSheafs')
    elif args.method in ('OmniSheafTransformer', 'OmniSheafTransformerDiag'):
        model = OmniSheaf(data.num_features, data.num_classes, args, attention=True, sheaf_type='DiagSheafs')
    elif args.method == 'OmniSheafTransformerOrtho':
        model = OmniSheaf(data.num_features, data.num_classes, args, attention=True, sheaf_type='OrthoSheafs')
    elif args.method == 'OmniSheafTransformerGeneral':
        model = OmniSheaf(data.num_features, data.num_classes, args, attention=True, sheaf_type='GeneralSheafs')

    # Directed OmniSheaf: OmniPhaseSheaf (complex, recovers DSHN) and OmniCopreSheaf (real copresheaf, recovers DirGNN).
    elif args.method in ('OmniPhaseSheaf', 'OmniPhaseSheafDiag'):
        model = OmniSheaf(data.num_features, data.num_classes, args, attention=False, sheaf_type='DiagSheafs', variant='phase')
    elif args.method == 'OmniPhaseSheafOrtho':
        model = OmniSheaf(data.num_features, data.num_classes, args, attention=False, sheaf_type='OrthoSheafs', variant='phase')
    elif args.method == 'OmniPhaseSheafGeneral':
        model = OmniSheaf(data.num_features, data.num_classes, args, attention=False, sheaf_type='GeneralSheafs', variant='phase')
    elif args.method in ('OmniPhaseSheafTransformer', 'OmniPhaseSheafTransformerDiag'):
        model = OmniSheaf(data.num_features, data.num_classes, args, attention=True, sheaf_type='DiagSheafs', variant='phase')
    elif args.method == 'OmniPhaseSheafTransformerOrtho':
        model = OmniSheaf(data.num_features, data.num_classes, args, attention=True, sheaf_type='OrthoSheafs', variant='phase')
    elif args.method == 'OmniPhaseSheafTransformerGeneral':
        model = OmniSheaf(data.num_features, data.num_classes, args, attention=True, sheaf_type='GeneralSheafs', variant='phase')
    elif args.method in ('OmniCopreSheaf', 'OmniCopreSheafDiag'):
        model = OmniSheaf(data.num_features, data.num_classes, args, attention=False, sheaf_type='DiagSheafs', variant='copresheaf')
    elif args.method == 'OmniCopreSheafOrtho':
        model = OmniSheaf(data.num_features, data.num_classes, args, attention=False, sheaf_type='OrthoSheafs', variant='copresheaf')
    elif args.method == 'OmniCopreSheafGeneral':
        model = OmniSheaf(data.num_features, data.num_classes, args, attention=False, sheaf_type='GeneralSheafs', variant='copresheaf')
    elif args.method in ('OmniCopreSheafTransformer', 'OmniCopreSheafTransformerDiag'):
        model = OmniSheaf(data.num_features, data.num_classes, args, attention=True, sheaf_type='DiagSheafs', variant='copresheaf')
    elif args.method == 'OmniCopreSheafTransformerOrtho':
        model = OmniSheaf(data.num_features, data.num_classes, args, attention=True, sheaf_type='OrthoSheafs', variant='copresheaf')
    elif args.method == 'OmniCopreSheafTransformerGeneral':
        model = OmniSheaf(data.num_features, data.num_classes, args, attention=True, sheaf_type='GeneralSheafs', variant='copresheaf')
    elif args.method in _LINEAR_METHODS:
        # OS-Linear (additional experiment e1): the factorized DSHN operator, same predictor.
        sheaf_type, variant = _LINEAR_METHODS[args.method]
        args.omni_exact = 'dshn'
        model = OmniSheaf(data.num_features, data.num_classes, args, attention=False, sheaf_type=sheaf_type, variant=variant)
    else:
        raise ValueError(f'Undefined model name: {args.method}')
    
    if not args.method == 'PhenomNN':
        model = model.to(device)
        num_params = count_parameters(model)
        print(f"Total parameters: {num_params}")
    return model, data


# (family, variant, pooling) for the OmniSheaf family, longest family name first so
# that e.g. OmniPhaseSheafTransformer is not swallowed by the OmniPhaseSheaf prefix.
_OMNISHEAF_FAMILIES = (
    ('OmniSheafTransformer', 'undirected', 'pma'),
    ('OmniDeepSheaf', 'undirected', 'deepsets'),
    ('OmniSheafLinear', 'undirected', 'linear'),
    ('OmniPhaseSheafTransformer', 'phase', 'pma'),
    ('OmniPhaseSheafLinear', 'phase', 'linear'),
    ('OmniPhaseSheaf', 'phase', 'deepsets'),
    ('OmniCopreSheafTransformer', 'copresheaf', 'pma'),
    ('OmniCopreSheaf', 'copresheaf', 'deepsets'),
)


def describe_method(method):
    """Split a OmniSheaf ``--method`` into its W&B grouping axes.

    Args:
        method: Value of ``--method``, e.g. ``'OmniPhaseSheafTransformerOrtho'``.

    Returns:
        A ``(family, restriction_map, variant, pooling)`` tuple, or ``None`` when
        ``method`` is not part of the OmniSheaf family. A bare family name (no
        suffix) is reported as the ``Diag`` restriction map, matching ``build_model``.
    """
    for family, variant, pooling in _OMNISHEAF_FAMILIES:
        if not method.startswith(family):
            continue
        suffix = method[len(family):]
        if suffix not in ('', 'Diag', 'Ortho', 'General'):
            continue
        return family, suffix or 'Diag', variant, pooling
    return None


def init_wandb(args):
    """Start the W&B run for this process, tagged for cross-model comparison."""
    if wandb is None:
        print("Please install wandb to enable logging.")
        sys.exit(1)

    # Synthetic --dname values carry ':' and '='; keep them out of W&B identifiers.
    dname = args.dname.replace(':', '_').replace('=', '-')

    # Data-side marker, independent of the model. The directed and undirected suites use
    # genuinely different hypergraph constructions, so every run has to say which one
    # produced it or the two cannot be told apart in the UI. sheaf_variant covers the
    # model side; this covers the data side.
    construction = ('undirected'
                    if args.dname in datasets_direction.HypergraphDataset.undirected
                    else 'directed')

    described = describe_method(args.method)
    if described is not None:
        family, restriction_map, variant, pooling = described
        tags = [family, restriction_map, variant, pooling, dname,
                f'd{args.d}', 'omnisheaf']
        extra_config = {
            'model_family': family,
            'restriction_map': restriction_map,
            'sheaf_variant': variant,
            'pooling': pooling,
        }
    else:
        family = args.method
        tags = [args.method, dname]
        extra_config = {'model_family': args.method}

    tags.append(construction)
    extra_config['construction'] = construction

    # Additional-experiment axes. Tagged only when they differ from the main-table setup, so the
    # main-table runs and these stay filterable from one another.
    if getattr(args, 'lifting', 'default') != 'default':
        tags.append(f'lifting:{args.lifting}')
    if getattr(args, 'omni_maps', 'learned') != 'learned':
        tags.append(f'maps:{args.omni_maps}')
    if getattr(args, 'exp_name', ''):
        tags.append(f'exp:{args.exp_name}')
    tags += [t for t in getattr(args, 'wandb_tags', '').split(',') if t]
    # W&B rejects tags longer than 64 characters (the synthetic dataset names are close).
    tags = [t[:64] for t in tags]

    wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        config=vars(args),
        group=f'{family}/{dname}',
        job_type=dname,
        tags=tags,
    )
    wandb.config.update(extra_config, allow_val_change=True)
    if wandb.run is not None:
        wandb.run.name = f'{args.method}-d{args.d}-{dname}-{wandb.run.id[:6]}'

    # Per-epoch curves share the global epoch counter rather than W&B's internal step.
    wandb.define_metric('epoch')
    for metric in ('train_acc', 'valid_acc', 'test_acc',
                   'train_loss', 'valid_loss', 'test_loss'):
        wandb.define_metric(metric, step_metric='epoch')


def main(args):

    # Initialize W&B
    if args.use_wandb:
        init_wandb(args)

    # device
    device = torch.device('cuda:'+str(args.cuda) if torch.cuda.is_available() else 'cpu')
    print("device:", device)

    # automatic dataset loading
    # resolve dataset paths
    paths = resolve_dataset_paths(args, datasets_direction)

    data = get_data(
        ds=paths.ds,
        sec=paths.sec,
        processed_root=paths.processed_root,
        raw_dir=paths.raw_dir,
        feature_noise=args.feature_noise,
    )

    # fallback degree-feature
    if data.x is None:
        print("No node features found, using vertex degree as feature.")
        data.x = vertex_degree(data.edge_index, data.num_nodes)
        print("NO NODE FEATURES, using vertex degree as feature")

    # Alternative lifting (additional experiment e3). Applied after the degree fallback so the
    # node features never depend on the lifting: only the hypergraph changes.
    if getattr(args, 'lifting', 'default') != 'default':
        if args.dname in ['Dataset-1', 'Dataset-2', 'Dataset-3'] or \
                args.dname in datasets_direction.HypergraphDataset.undirected:
            raise ValueError(f'--lifting={args.lifting} needs a dataset lifted from a '
                             f'directed graph; {args.dname} is a native hypergraph.')
        data = apply_lifting(data, args.lifting)
        stats = lifting_stats(data)
        print('LIFTING', args.lifting, stats, flush=True)
        if args.use_wandb:
            wandb.summary.update(stats)

    if args.dname not in ['Dataset-1', 'Dataset-2', 'Dataset-3']:
        h = ce_homophily(data)
        print(f'Hypergraph clique-expansion homophily: {h:.4f}')
    
    print("edge_weight has", data.edge_weight.size(0), "elements, with min =", data.edge_weight.min().item(), "max =", data.edge_weight.max().item(), "number of non -1 or 1 is:", ((data.edge_weight != 1) & (data.edge_weight != -1)).sum().item())
    print("edge_weight matches edge_index size?", data.edge_weight.size(0) == data.edge_index.size(1))
    data = data.to(device)

    # incident matrix creation
    if args.dname in ['Dataset-1', 'Dataset-2', 'Dataset-3']:
        reduce_matrix = torch.sparse_coo_tensor(data.edge_index, torch.ones(data.edge_index.size(1)).to(device), (data.num_nodes, data.num_hyperedges))
    else:
        reduce_matrix = None

    if args.dname in predefined_splits:
        # Get splits already defined
        data.y = data.y.long()
        train_mask = data.train_mask.data.cpu().numpy().astype('bool_')
        val_mask = data.val_mask.data.cpu().numpy().astype('bool_')
        test_mask = data.test_mask.data.cpu().numpy().astype('bool_')
        data = data.to(device)
    else:
        # Get splits
        split_idx_lst = []
        for run in range(args.runs):
            if args.dname in ['WikiCS']:
                split_idx = utils.rand_train_test_idx_2(
                data.y, train_prop=args.train_prop, valid_prop=args.valid_prop, balance=True) 
            else:
                split_idx = utils.rand_train_test_idx_2(
                data.y, train_prop=args.train_prop, valid_prop=args.valid_prop, balance=False) 
            split_idx_lst.append(split_idx)
    

    model, data = build_model(args, data, device)
    num_params = count_parameters(model)
    if args.use_wandb:
        wandb.summary['num_params'] = num_params
        if hasattr(args, 'param_match_target'):
            # build_model widened the model; record what it was matched to. Kept under
            # separate keys so the recorded MLP_hidden stays the requested width.
            wandb.summary['param_match_width'] = args.MLP_hidden
            wandb.summary['param_match_base_width'] = args.param_match_base_width
            wandb.summary['param_match_target'] = args.param_match_target

    print("# Classes:", data.num_classes)
    print("# Number of nodes:", data.x.size(0))
    print("# Number of hyperedges:", data.num_hyperedges)
    print("# number of available labels:", data.y.size(0))
    print("# Number of hyperedges:", data.num_hyperedges)
    loss_fn = nn.NLLLoss()
    if args.dname in ['Dataset-1', 'Dataset-2', 'Dataset-3']:
        evaluator = utils.HyperedgeClsEvaluator()
    else:
        evaluator = utils.NodeClsEvaluator()

    all_best_metrics = []   # full metric set at each run's selected epoch
    all_best_vals = []
    all_best_tests = []
    all_runtimes = []
    all_train_times = []
    all_infer_times = []
    all_peak_mem = []
    all_step_ms = []
    all_epochs = []
    on_cuda = device.type == 'cuda'

    def sync():
        # CUDA launches are asynchronous: without a sync, a timer read right after
        # backward() measures the launch, not the step.
        if on_cuda:
            torch.cuda.synchronize(device)

    for run in range(args.runs):
        print(f"\n=== Run {run + 1}/{args.runs} ===")

        if args.dname in predefined_splits:
            train_idx = train_mask[:, run]
            val_idx = val_mask[:, run]
            test_idx = test_mask[:, run]
        else:
            split_idx = split_idx_lst[run]
            train_idx = split_idx['train'].to(device)
        
        if args.method =="PhenomNN":
            model = GCNModel(nfeat=data.num_features, nhid=args.MLP_hidden, nclass=data.num_classes, nhidlayer=args.nhidden,
                    dropout=args.dropout, baseblock='phenomnn', nbaselayer=args.nbaseblocklayer,
                    args=args).to(device)
            _,A_beta,D_beta,I=GCNModel.B2A(data.B,normalize_type="node")
            L_alpha,A_gamma,D_gamma,_= GCNModel.B2A(data.B,normalize_type="full")
            data.H=[A_beta,A_gamma]
            data.G=[D_beta,D_gamma,I]
            num_params = count_parameters(model)
        
        # Reset model
        model.reset_parameters()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

        loss_fn = nn.NLLLoss()
        if args.dname in ['Dataset-1', 'Dataset-2', 'Dataset-3']:
            evaluator = utils.HyperedgeClsEvaluator()
        else:
            evaluator = utils.NodeClsEvaluator()

        best_val_acc = 0.0
        best_test_acc = 0.0
        best_train_acc = 0.0
        best_losses = None
        best_metrics = {}
        best_logits = None
        patience_counter = 0

        if on_cuda:
            sync()
            torch.cuda.reset_peak_memory_stats(device)
        start_time = time.time()
        train_time_total = 0.0
        infer_time_total = 0.0
        epochs_run = 0
        for epoch in range(args.epochs):
            epochs_run = epoch + 1
            sync()
            t0 = time.time()
            model.train()
            optimizer.zero_grad()
            out = model(data, reduce_matrix=reduce_matrix)
            out = F.log_softmax(out, dim=1)
            loss = loss_fn(out[train_idx], data.y[train_idx])
            loss.backward()
            optimizer.step()
            sync()
            # One training step = forward + backward + optimizer step, timed on a
            # synchronized clock.
            train_time_total += time.time() - t0
            t1 = time.time()

            eval_fn = evaluate_hyperedge if args.dname in ['Dataset-1', 'Dataset-2', 'Dataset-3'] else evaluate

            # Call it with the right split. return_out=True is free (the tensor already
            # exists) and lets us compute the full metric set at the selected epoch.
            if args.dname in predefined_splits:
                idx_tr, idx_va, idx_te = train_idx, val_idx, test_idx
            else:
                idx_tr = split_idx['train']
                idx_va = split_idx['valid']
                idx_te = split_idx['test']
            result = eval_fn(
                model, data, reduce_matrix, idx_tr, idx_va, idx_te,
                evaluator, loss_fn, return_out=True
            )
            out_logits = result[-1]
                        
            infer_time_total += time.time() - t1
            
            train_acc, val_acc, test_acc = result[0:3]
            train_loss, val_loss, test_loss = result[3:6]

            if args.use_wandb:
                wandb.log({
                    'epoch': run * args.epochs + epoch,
                    'run': run,
                    'train_loss': train_loss,
                    'valid_loss': val_loss,
                    'test_loss': test_loss,
                    'train_acc': train_acc,
                    'valid_acc': val_acc,
                    'test_acc': test_acc,
                })

            if epoch % args.display_step == 0:
                print(f"Epoch {epoch:03d} | "
                      f"Train Acc: {100 * train_acc:.2f}% | "
                      f"Val Acc: {100 * val_acc:.2f}% | "
                      f"Test Acc: {100 * test_acc:.2f}% | "
                      f"Loss: {loss.item():.4f}")

            if val_acc > best_val_acc:
                # Keep the selected epoch's logits and derive the full metric set once,
                # after the loop. Computing it here instead would cost ~290 ms per
                # improvement on roman -- minutes per run, for an identical answer.
                best_logits = out_logits
                best_val_acc = val_acc
                best_test_acc = test_acc
                best_train_acc = train_acc
                best_losses = (train_loss, val_loss, test_loss)
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= args.early_stopping:
                    print(f"[Early Stopping] Epoch {epoch} - No improvement in {args.early_stopping} epochs.")
                    break

        end_time = time.time()
        # Full metric set for the selected epoch: one computation per run.
        if best_logits is not None:
            for split, idx in (('train', idx_tr), ('valid', idx_va), ('test', idx_te)):
                for key, value in classification_metrics(data.y[idx], best_logits[idx]).items():
                    best_metrics[f'{split}_{key}'] = value
        all_best_metrics.append(best_metrics)
        all_best_vals.append(best_val_acc * 100)
        all_best_tests.append(best_test_acc * 100)
        all_runtimes.append(end_time - start_time)
        all_train_times.append(train_time_total)
        all_infer_times.append(infer_time_total)
        peak_mb = (torch.cuda.max_memory_allocated(device) / 1e6) if on_cuda else float('nan')
        step_ms = 1e3 * train_time_total / max(epochs_run, 1)
        all_peak_mem.append(peak_mb)
        all_step_ms.append(step_ms)
        all_epochs.append(epochs_run)
        # Peak = max_memory_allocated over training *and* per-epoch evaluation.
        print(f"RUN_COST {run + 1} peak_mem_MB={peak_mb:.1f} train_ms_per_step={step_ms:.2f} "
              f"epochs={epochs_run} runtime_s={end_time - start_time:.1f}", flush=True)

        # One machine-readable line per run, flushed immediately. PER_RUN_TEST below is
        # only printed once every run has finished, so without these a crash part-way
        # through a runs=10 confirmation would discard every completed run with it.
        # sweep_utils.parse_partial_runs falls back to these when PER_RUN_TEST is absent.
        print(f"RUN_RESULT {run + 1} test={best_test_acc * 100:.4f} "
              f"val={best_val_acc * 100:.4f}", flush=True)

        if args.use_wandb:
            # Running mean after every run, so the sweep metric has a multi-point
            # history for Hyperband to prune on. Logging it only once at the end
            # would make early_terminate a silent no-op.
            per_run = {f'run_{k}': v for k, v in best_metrics.items() if v is not None}
            wandb.log({
                'avg_best_val_acc': float(np.mean(all_best_vals)),
                'run': run,
                **per_run,
            })

    # Aggregate the full metric set across runs. roc_auc is None on splits where it is
    # undefined, so drop those before averaging and skip a metric entirely if no run
    # produced it -- never write a NaN into the summary.
    extra_metrics = {}
    extra_vectors = {}
    for key in sorted({k for m in all_best_metrics for k in m}):
        values = [m[key] for m in all_best_metrics
                  if m.get(key) is not None and not np.isnan(m[key])]
        if not values:
            continue
        extra_metrics[f'avg_{key}'] = float(np.mean(values) * 100)
        extra_metrics[f'std_{key}'] = float(np.std(values) * 100)
        extra_vectors[f'per_run_{key}'] = [round(float(v) * 100, 4) for v in values]

    # Final average metrics across runs
    mean_val = np.mean(all_best_vals)
    std_val = np.std(all_best_vals)
    mean_test = np.mean(all_best_tests)
    std_test = np.std(all_best_tests)
    mean_runtime = np.mean(all_runtimes)
    mean_train_time = np.mean(all_train_times)
    mean_infer_time = np.mean(all_infer_times)

    print(f"\nAll runs completed.")
    print("PER_RUN_TEST", [round(float(v), 4) for v in all_best_tests])
    print("PER_RUN_VAL", [round(float(v), 4) for v in all_best_vals])
    print(f"Average best validation accuracy: {mean_val:.2f}% +/- {std_val:.2f}")
    print(f"Average best test accuracy: {mean_test:.2f}% +/- {std_test:.2f}")
    print(f"Average runtime per run: {mean_runtime:.2f} seconds")
    print(f"Average training time per run: {mean_train_time:.2f} seconds")
    print(f"Average inference time per run: {mean_infer_time:.2f} seconds")
    print(f"Average training ms per step: {np.mean(all_step_ms):.2f}")
    if on_cuda:
        print(f"Peak GPU memory (max over runs): {np.max(all_peak_mem):.1f} MB")
    for key in ('test_f1_macro', 'test_f1_micro', 'test_f1_weighted',
                'test_f1_macro_from_pr', 'test_roc_auc', 'test_precision_macro',
                'test_recall_macro'):
        if f'avg_{key}' in extra_metrics:
            print(f"Average {key}: {extra_metrics[f'avg_{key}']:.2f} "
                  f"+/- {extra_metrics[f'std_{key}']:.2f}")

    if args.use_wandb:
        final_metrics = {
            'avg_best_val_acc': mean_val,
            'std_best_val_acc': std_val,
            'avg_best_test_acc': mean_test,
            'std_best_test_acc': std_test,
            'avg_runtime': mean_runtime,
            'avg_train_time': mean_train_time,
            'avg_infer_time': mean_infer_time,
            'avg_train_ms_per_step': float(np.mean(all_step_ms)),
            'max_peak_mem_MB': float(np.max(all_peak_mem)) if on_cuda else float('nan'),
            'avg_epochs_run': float(np.mean(all_epochs)),
            **extra_metrics,
        }
        wandb.log(final_metrics)
        # Summary is what the sweep reads.
        wandb.summary.update(final_metrics)
        wandb.summary['per_run_test'] = [round(float(v), 4) for v in all_best_tests]
        wandb.summary['per_run_val'] = [round(float(v), 4) for v in all_best_vals]
        wandb.summary.update(extra_vectors)
        wandb.finish()

    print('All done! Exit python code')

def str2bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
    print("the parser sees: ", v)
    raise argparse.ArgumentTypeError('Boolean value expected.')


def build_parser():
    """The full ``main.py`` CLI. Module-level so other scripts and tests share its defaults."""
    parser = configargparse.ArgumentParser()
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--config', is_config_file=True)

    # Dataset specific arguments
    parser.add_argument('--dname', default='texas')
    parser.add_argument('--base_dir', type=str, required=False, default = "./data")
    parser.add_argument('--train_prop', type=float, default=0.5)
    parser.add_argument('--valid_prop', type=float, default=0.25)
    parser.add_argument('--feature_noise', default='1', type=str)
    parser.add_argument('--normtype', default='all_one', choices=['all_one', 'deg_half_sym'])
    parser.add_argument('--second_name', type=str, default='')
    parser.add_argument('--directed', type=str2bool, default=True)

    # Training specific hyperparameters
    parser.add_argument('--epochs', default=500, type=int)
    parser.add_argument('--runs', default=10, type=int)
    parser.add_argument('--cuda', default=0, type=int)
    parser.add_argument('--dropout', default=0.5, type=float)
    parser.add_argument('--input_dropout', default=0.2, type=float)
    parser.add_argument('--lr', default=5e-3, type=float)
    parser.add_argument('--wd', default=5e-4, type=float)
    parser.add_argument('--display_step', type=int, default=50)

    # For saving
    parser.add_argument('--config_number', type=int, default=0)
    parser.add_argument('--save_result', type=str2bool, default=False)

    # Model common hyperparameters
    parser.add_argument('--method', default='EDGNN')
    parser.add_argument('--All_num_layers', default=2, type=int)
    parser.add_argument('--MLP_num_layers', default=2, type=int)
    parser.add_argument('--MLP_hidden', default=64, type=int)
    parser.add_argument('--Classifier_num_layers', default=2, type=int)
    parser.add_argument('--Classifier_hidden', default=64, type=int)
    parser.add_argument('--aggregate', default='mean', choices=['sum', 'mean'])
    parser.add_argument('--normalization', default='ln', choices=['bn', 'ln', 'None'])
    parser.add_argument('--activation', default='relu', choices=['Id', 'relu', 'prelu'])

    # Args for GeDi
    parser.add_argument('--other_complex', type=str2bool, default=False)
    parser.add_argument('--nconv', default=2, type=int)

    # Args for EDGNN
    parser.add_argument('--MLP2_num_layers', default=-1, type=int)
    parser.add_argument('--MLP3_num_layers', default=-1, type=int)
    parser.add_argument('--edconv_type', default='EquivSet', choices=['EquivSet', 'JumpLink', 'MeanDeg'])
    parser.add_argument('--restart_alpha', default=0.5, type=float)

    # Args for AllSet
    parser.add_argument('--AllSet_input_norm', type=str2bool, default=True)
    parser.add_argument('--AllSet_GPR', type=str2bool, default=True)
    parser.add_argument('--AllSet_LearnMask', type=str2bool, default=True)
    parser.add_argument('--AllSet_PMA', type=str2bool, default=False)
    parser.add_argument('--AllSet_num_heads', default=1, type=int)

    # Args for HyperGCN
    parser.add_argument('--HyperGCN_mediators', type=str2bool, default=False)
    parser.add_argument('--HyperGCN_fast', type=str2bool, default=False)

    # Args for HyperSAGE
    parser.add_argument('--HyperSAGE_power', default=1., type=float)
    parser.add_argument('--HyperSAGE_num_sample', default=100, type=int)

    # Args for HNHN
    parser.add_argument('--HNHN_alpha', default=-1.5, type=float)
    parser.add_argument('--HNHN_beta', default=-0.5, type=float)
    parser.add_argument('--HNHN_nonlinear_inbetween', type=str2bool, default=True)

    # Args for HCHA
    parser.add_argument('--HCHA_symdegnorm', type=str2bool, default=False)
    parser.add_argument('--HCHA_att', type=str2bool, default=False)

    # Args for UniGNN
    parser.add_argument('--UniGNN_use_norm', type=str2bool, default=False)
    parser.add_argument('--UniGNN_degV', default=0)
    parser.add_argument('--UniGNN_degE', default=0)

    # Args for HyperND
    parser.add_argument('--HyperND_ord', default=1., type=float)
    parser.add_argument('--HyperND_tol', default=1e-4, type=float)
    parser.add_argument('--HyperND_steps', default=100, type=int)

    # Args for PhenomNN
    parser.add_argument('--LP', type=str2bool, default=False)
    parser.add_argument('--lam4', type=float, default=0)
    parser.add_argument('--lam0', type=float, default=10)
    parser.add_argument('--lam1', type=float, default=10)
    parser.add_argument('--normalize_type', type=str, default="full")
    parser.add_argument('--H', type=str2bool, default=False)
    parser.add_argument('--HisI', type=str2bool, default=False)
    parser.add_argument('--residual', type=str2bool, default=False)
    parser.add_argument('--notresidual', type=str2bool, default=False)
    parser.add_argument('--twoHgamma', type=str2bool, default=False)
    parser.add_argument('--nbaseblocklayer', type=int, default=1)
    parser.add_argument('--alp', type=float, default=1)
    parser.add_argument('--prop_step', type=int, default=16)
    parser.add_argument('--lamda', type=float, default=0.5)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--variant', type=str2bool, default=False)
    parser.add_argument('--sigma', type=float, default=-1)
    parser.add_argument('--nhidden', default=2, type=int)

    # Sheaf
    parser.add_argument('--light', type=str2bool, default=False)
    parser.add_argument('--sheaf_wd', type=float, default=5e-3)
    parser.add_argument('--sheaf_num_layers', type=int, default=3)
    parser.add_argument('--sheaf_left_proj', type=str2bool, default=False)
    parser.add_argument('--sheaf_dropout', type=str2bool, default=False)
    parser.add_argument('--shared_weights', type=str2bool, default=False)
    parser.add_argument('--dynamic_sheaf', type=str2bool, default=False)
    parser.add_argument('--sheaf_special_head', type=str2bool, default=False)
    parser.add_argument('--init_hedge', choices=['rand', 'avg'], default='avg')
    parser.add_argument('--d', type=int, default=1)
    parser.add_argument('--sheaf_normtype', choices=['degree_norm', 'block_norm', 'sym_degree_norm', 'sym_block_norm'], default='sym_block_norm')
    parser.add_argument('--sheaf_act', choices=['sigmoid', 'tanh', 'relu', 'none'], default='sigmoid')
    parser.add_argument('--sheaf_pred_block', type=str, default='MLP_var1')
    parser.add_argument('--sheaf_transformer_head', type=int, default=1)
    parser.add_argument('--orthogonal_map', choices=['cayley', 'matrix_exp', 'householder', 'none'], default='householder')
    parser.add_argument('--elementwise_affine', type=str2bool, default=True)
    parser.add_argument('--add_identity', type=str2bool, default=True)
    parser.add_argument('--q', default=0.25, type=float)
    # OmniSheaf exact-reduction instances, used by the reduction tests and, as 'dshn',
    # by OS-Linear (Appendix H.1). 'dshn' -> linear degree-normalized stages, for the undirected and phase
    # variants; 'dirgnn' -> linear pooling and role-combine, for the copresheaf variant.
    # Requires DeepSets pooling and DiagSheafs/OrthoSheafs. See models/omnisheaf.py.
    parser.add_argument('--omni_exact', default='none',
                        choices=['none', 'dshn', 'dirgnn'])
    # Normalizer of the 'dshn' instance (and of OS-Linear): 'left' = D_V^-1 B^+ D_E^-1 B
    # (DSHN's Eq. 2), 'sym' = D_V^-1/2 B^+ D_E^-1 B D_V^-1/2 (the vendored DSHN default).
    parser.add_argument('--omni_exact_norm', default='left', choices=['left', 'sym'])
    parser.add_argument('--omni_exact_add_identity', type=str2bool, default=False)
    # Restriction-map ablation (additional experiment e2): learned (reported), identity, or one
    # fixed Haar-random orthogonal map per incidence. --omni_param_match widens the
    # identity/random models to the learned model's parameter count.
    parser.add_argument('--omni_maps', default='learned',
                        choices=['learned', 'identity', 'random'])
    parser.add_argument('--omni_param_match', type=str2bool, default=False)
    # Graph-to-hypergraph lifting (additional experiment e3); see dataset_loaders/liftings.py.
    parser.add_argument('--lifting', default='default', choices=list(LIFTINGS))
    # Bookkeeping for the experiment runner: experiment name and extra W&B tags.
    parser.add_argument('--exp_name', type=str, default='')
    parser.add_argument('--wandb_tags', type=str, default='')

    # W&B
    parser.add_argument('--use_wandb', type=str2bool, default=True)
    # Set WANDB_PROJECT / WANDB_ENTITY in the environment; `wandb sweep` reads the same
    # two vars, so one export covers both the CLI and this script.
    parser.add_argument('--wandb_project', type=str,
                        default=os.environ.get('WANDB_PROJECT', 'OmniSheaf'))
    parser.add_argument('--wandb_entity', type=str,
                        default=os.environ.get('WANDB_ENTITY', None))

    parser.add_argument('--early_stopping', type=int, default=10000) # by default not used
    return parser


if __name__ == '__main__':
    parser = build_parser()
    args = parser.parse_args()

    if wandb.run:
        args_dict = vars(args)
        args_dict.update(wandb.config)

    print(args)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    main(args)
