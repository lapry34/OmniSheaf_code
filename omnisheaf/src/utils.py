# Modified by the OmniSheaf authors from the DSHN code
# (https://github.com/EmaMule/DirectionalSheafHypergraphs, Apache License 2.0); see NOTICE.
import os, sys
import matplotlib.pyplot as plt

import numpy as np

import torch

import matplotlib.pyplot as plt
import numpy as np
from torch.nn import functional as F
from torch_scatter import scatter_add

from dataset_loaders import datasets_direction

from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true, logits):
    """Every standard classification metric for one split.

    Reporting accuracy alone is misleading on skewed datasets -- `questions` is ~97%
    one class, so accuracy looks excellent for a model that has learnt nothing, which
    is why Platonov et al. report ROC-AUC for it. This computes the full set so W&B has
    them all; model selection is unchanged and still uses accuracy.

    Args:
        y_true: Ground-truth labels, ``[N]`` tensor.
        logits: Model output, ``[N, C]``. Log-probabilities (``log_softmax``) or raw
            logits both work -- only the argmax and the softmax ranking are used.

    Returns:
        A dict of floats. ``roc_auc`` is ``None`` when it is undefined (a split
        containing a single class, say), rather than raising.
    """
    y_true_np = y_true.detach().cpu().numpy()
    y_pred = logits.argmax(dim=-1).detach().cpu().numpy()

    keep = (~np.isnan(y_true_np)) & (~np.isinf(y_true_np))
    y_true_np = y_true_np[keep].astype(int)
    y_pred = y_pred[keep]

    out = {
        'acc': float(np.mean(y_true_np == y_pred)) if len(y_true_np) else float('nan'),
        'precision_macro': float(precision_score(y_true_np, y_pred, average='macro',
                                                 zero_division=0)),
        'recall_macro': float(recall_score(y_true_np, y_pred, average='macro',
                                           zero_division=0)),
        'f1_macro': float(f1_score(y_true_np, y_pred, average='macro',
                                   zero_division=0)),
        'precision_weighted': float(precision_score(y_true_np, y_pred,
                                                    average='weighted',
                                                    zero_division=0)),
        'recall_weighted': float(recall_score(y_true_np, y_pred, average='weighted',
                                              zero_division=0)),
        'f1_weighted': float(f1_score(y_true_np, y_pred, average='weighted',
                                      zero_division=0)),
        'precision_micro': float(precision_score(y_true_np, y_pred, average='micro',
                                                 zero_division=0)),
        'recall_micro': float(recall_score(y_true_np, y_pred, average='micro',
                                           zero_division=0)),
        'f1_micro': float(f1_score(y_true_np, y_pred, average='micro',
                                   zero_division=0)),
    }

    # The repo's HyperedgeClsEvaluator -- and therefore the Molecular F1 in the paper's
    # tables -- computes 2PR/(P+R) from macro-averaged P and R. That is NOT sklearn's
    # macro-F1 (the mean of per-class F1s), so log it separately and by name; otherwise
    # a comparison silently compares two different quantities.
    p_macro, r_macro = out['precision_macro'], out['recall_macro']
    denom = p_macro + r_macro
    out['f1_macro_from_pr'] = float(2 * p_macro * r_macro / denom) if denom else 0.0

    # Ranking metric needs probabilities, not the argmax.
    probs = torch.softmax(logits.detach().float(), dim=-1).cpu().numpy()[keep]
    present = np.unique(y_true_np)
    try:
        if len(present) < 2:
            out['roc_auc'] = None          # undefined with a single class present
        elif probs.shape[1] == 2:
            out['roc_auc'] = float(roc_auc_score(y_true_np, probs[:, 1]))
        else:
            out['roc_auc'] = float(roc_auc_score(
                y_true_np, probs, multi_class='ovr', average='macro',
                labels=np.arange(probs.shape[1])))
    except ValueError:
        # e.g. a class absent from y_true under one-vs-rest; report nothing rather
        # than crash a 10-run job at epoch 400.
        out['roc_auc'] = None
    return out

class NodeClsEvaluator:

    def __init__(self):
        return

    def eval(self, y_true, y_pred):
        acc_list = []
        y_true = y_true.detach().cpu().numpy()
        y_pred = y_pred.argmax(dim=-1, keepdim=False).detach().cpu().numpy()

        is_labeled = (~np.isnan(y_true)) & (~np.isinf(y_true)) # no nan and inf
        correct = (y_true[is_labeled] == y_pred[is_labeled])
        acc_list.append(float(np.sum(correct))/len(correct))

        return {'acc': sum(correct) / sum(is_labeled)}

class HyperedgeClsEvaluator:

    def __init__(self):
        return

    def f1_score(self, precision, recall):
        if precision == 0 and recall == 0:
            return 0.0  
        return 2 * ((precision * recall) / (precision + recall))
    
    def eval(self, y_true, y_pred):
        acc_list = []
        y_true = y_true.detach().cpu().numpy()
        y_pred = y_pred.argmax(dim=-1, keepdim=False).detach().cpu().numpy()

        is_labeled = (~np.isnan(y_true)) & (~np.isinf(y_true)) # no nan and inf
        #is_labeled = (~torch.isnan(y_true)) & (~torch.isinf(y_true)) # no nan and inf
        correct = (y_true == y_pred)
        acc_list.append(float(np.sum(correct))/len(correct))

        # Precision, Recall, F1 Score calculation
        #precision_1, recall_1, f1_1, _ = precision_recall_fscore_support(
        #    y_true, y_pred, average='macro', zero_division=0
        #)
        #f1 = f1_score(y_true, y_pred, average='macro')
        precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
        recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
        f1 = self.f1_score(precision, recall)
        #f1 = multiclass_f1_score(y_true, y_pred, average='macro', num_classes=10)
        #precision = multiclass_precision(y_true, y_pred, average='macro', num_classes=10)
        #recall = multiclass_recall(y_true, y_pred, average='macro', num_classes=10)
        return sum(correct) / sum(is_labeled), precision, recall, f1 #{'acc': sum(correct) / sum(is_labeled), 'precision': precision, 'recall':recall, 'f1_score': f1}


class NodeRegEvaluator:

    def __init__(self):
        return

    def eval(self, y_true, y_pred):
        y_true = y_true.detach().cpu()
        y_pred = y_pred.detach().cpu()
        d = y_true - y_pred
        return {
            'mse': torch.mean(torch.square(d)).item(),
            'mae': torch.mean(torch.abs(d)).item(),
            'mape': torch.mean(torch.abs(d) / torch.abs(y_true)).item(),
        }

""" Adapted from https://github.com/snap-stanford/ogb/ """
class Logger:

    def __init__(self, runs, log_path=None):
        self.log_path = log_path
        self.results = [[] for _ in range(runs)]

    def add_result(self, run, train_acc, valid_acc, test_acc):
        result = [train_acc, valid_acc, test_acc]
        assert len(result) == 3
        assert run >= 0 and run < len(self.results)
        self.results[run].append(result)

    def get_statistics(self, run=None):
        if run is not None:
            result = 100 * torch.tensor(self.results[run])
            max_train = result[:, 0].max().item()
            max_test = result[:, 2].max().item()

            argmax = result[:, 1].argmax().item()
            train = result[argmax, 0].item()
            valid = result[argmax, 1].item()
            test = result[argmax, 2].item()
            return {'max_train': max_train, 'max_test': max_test,
                'train': train, 'valid': valid, 'test': test}
        else:
            keys = ['max_train', 'max_test', 'train', 'valid', 'test']

            best_results = []
            for r in range(len(self.results)):
                best_results.append([self.get_statistics(r)[k] for k in keys])

            ret_dict = {}
            best_result = torch.tensor(best_results)
            for i, k in enumerate(keys):
                ret_dict[k+'_mean'] = best_result[:, i].mean().item()
                ret_dict[k+'_std'] = best_result[:, i].std().item()

            return ret_dict

    def print_statistics(self, run=None, args=None):
        if run is not None:
            result = self.get_statistics(run)
            print(f"Run {run + 1:02d}:")
            print(f"Highest Train: {result['max_train']:.2f}")
            print(f"Highest Valid: {result['valid']:.2f}")
            print(f"  Final Train: {result['train']:.2f}")
            print(f"   Final Test: {result['test']:.2f}")
        else:
            result = 100 * torch.tensor(self.results)
            best_results = []
            for r in result:
                train1 = r[:, 0].max().item()
                valid = r[:, 1].max().item()
                train2 = r[r[:, 1].argmax(), 0].item()
                test = r[r[:, 1].argmax(), 2].item()
                best_results.append((train1, valid, train2, test))

            best_result = torch.tensor(best_results)

            print(f'All runs:')
            r = best_result[:, 0]
            print(f'Highest Train: {r.mean():.2f} +/- {r.std():.2f}')
            r = best_result[:, 1]
            print(f'Highest Valid: {r.mean():.2f} +/- {r.std():.2f}')
            r = best_result[:, 2]
            print(f'  Final Train: {r.mean():.2f} +/- {r.std():.2f}')
            r = best_result[:, 3]
            print(f'   Final Test: {r.mean():.2f} +/- {r.std():.2f}')

            return best_result[:, 1], best_result[:, 3]

    def save_results(self, result, args):
        if args.second_name != None:
            save_path = os.path.join('./result', args.dname, args.second_name)
        else:
            save_path = os.path.join('./result', args.dname)
        csv_name = os.path.join(save_path, f'results.csv')
        if not os.path.isfile(csv_name):
            if os.path.isdir(save_path) == False:
                os.makedirs(save_path)
            with open(csv_name, 'a', encoding = "utf-8") as file:
                file.write('method, train, train_std,'
                        'test, test_sd'
                        )
                file.write("\n")
                file.close()
        with open(csv_name, 'a', encoding = "utf-8") as file:
            file.write(f"{args.method}_config_{args.config_number}, {result['train_mean']:.2f}, {result['train_std']:.2f}, {result['test_mean']:.2f}, {result['test_std']:.2f}"
                    )
            file.write("\n")
            file.close()



    def plot_result(self, run=None):
        plt.style.use('seaborn')
        if run is not None:
            result = 100 * torch.tensor(self.results).mean(0)
            x = torch.arange(result.shape[0])
            plt.figure()
            print(f'Run {run + 1:02d}:')
            plt.plot(x, result[:, 0], x, result[:, 1], x, result[:, 2])
            plt.legend(['Train', 'Valid', 'Test'])
        else:
            result = 100 * torch.tensor(self.results[0])
            x = torch.arange(result.shape[0])
            plt.figure()
            plt.plot(x, result[:, 0], x, result[:, 1], x, result[:, 2])
            plt.legend(['Train', 'Valid', 'Test'])

""" Adapted from https://github.com/CUAI/Non-Homophily-Benchmarks"""
""" randomly splits label into train/valid/test splits """
def rand_train_test_idx_2(label, train_prop, valid_prop, balance=False):
    if not balance:
        n = label.shape[0]
        train_num = int(n * train_prop)
        valid_num = int(n * valid_prop)

        perm = torch.randperm(n)

        train_idx = perm[:train_num]
        valid_idx = perm[train_num:train_num + valid_num]
        test_idx = perm[train_num + valid_num:]
        split_idx = {
            'train': train_idx,
            'valid': valid_idx,
            'test': test_idx
        }

    else:
        indices = []
        for i in range(label.max()+1):
            index = torch.where((label == i))[0].view(-1)
            index = index[torch.randperm(index.size(0))]
            indices.append(index)

        percls_trn = int(train_prop/(label.max()+1)*len(label))
        val_lb = int(valid_prop*len(label))
        train_idx = torch.cat([ind[:percls_trn] for ind in indices], dim=0)
        rest_index = torch.cat([ind[percls_trn:] for ind in indices], dim=0)
        valid_idx = rest_index[:val_lb]
        test_idx = rest_index[val_lb:]

        split_idx = {
            'train': train_idx,
            'valid': valid_idx,
            'test': test_idx
        }

    return split_idx

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# to add the complex-phase in the directional datasets
def complex_phase(q: float, tol: float = 1e-8) -> complex:
    """
    Return e^{2*pi*i*q}, but snap to exactly 0 (or exactly +/-1, +/-i) 
    whenever the real or imaginary part is below `tol`.
    """
    angle = 2 * np.pi * q
    val = np.cos(angle) + 1j * np.sin(angle)
    # zero small parts:
    real = val.real if abs(val.real) > tol else 0.0
    imag = val.imag if abs(val.imag) > tol else 0.0
    return real + 1j * imag


def get_data(
    ds: str,
    sec: str = None,
    processed_root: str = None,
    raw_dir: str = None,
    feature_noise: float = 0.0,
):
    print(f"[directed] loading {ds}/{sec or ds}")
    data = datasets_direction.HypergraphDataset(
        root=processed_root,
        name=ds,
        path_to_download=raw_dir,
        feature_noise=feature_noise,
        transform=None,
        second_name=sec,
    ).data

    return data

import torch_sparse
import torch_scatter

def ce_homophily(data):
    """
    Compute the clique-expansion homophily of a hypergraph.
    
    Assumes:
      - data.edge_index is a LongTensor [2, E_h] of (vertex, hyperedge) incidences
      - data.y is a LongTensor [N] of node labels
      - self-loops have already been added (e.g. via AddHypergraphSelfLoops)
    """
    # 1) pull out incidence and move to device
    V, E = data.edge_index
    device = V.device
    V, E = V.to(device), E.to(device)
    
    # 2) re-index so both V and E start at zero
    V0 = V - V.min()
    E0 = E - E.min()
    N = int(V0.max() - V0.min() + 1)    # number of vertices
    M = int(E0.max() - E0.min() + 1)    # number of hyperedges
    
    # 3) build the CE-adjacency via sparse matrix multiplication
    #    A = incidence @ incidence^T
    ones_VE = torch.ones(V0.size(0), device=device, dtype=torch.float32)
    clique_idx, clique_vals = torch_sparse.spspmm(
        torch.stack([V0, E0], dim=0),     # rows, cols of H
        ones_VE,                          # values of H
        torch.stack([E0, V0], dim=0),     # rows, cols of H^T
        ones_VE,                          # values of H^T
        N, M, N,
        coalesced=True
    )
    # sum duplicates
    (row, col), _ = torch_sparse.coalesce(clique_idx, clique_vals, N, N, op="add")
    
    # 4) compute per-node CE-degree
    deg = torch_scatter.scatter_add(
        torch.ones_like(row, dtype=torch.float32),
        row, dim=0, dim_size=N
    )
    
    # 5) count same-label neighbors
    y = data.y.to(device)
    matches = (y[row] == y[col]).float()
    same = torch_scatter.scatter_add(matches, row, dim=0, dim_size=N)
    
    # 6) per-node homophily (0 for isolates), then mean
    hom = torch.zeros_like(deg)
    nonzero = deg > 0
    hom[nonzero] = same[nonzero] / deg[nonzero]
    
    return hom.mean().item()

import os
from dataclasses import dataclass

@dataclass
class DatasetInfo:
    category: str
    ds: str
    sec: str
    raw_dir: str
    proc_base: str
    base_name: str
    proc_sub: str
    processed_root: str

def resolve_dataset_paths(args, datasets_direction) -> DatasetInfo:
    cocit      = datasets_direction.HypergraphDataset.cocitation_list
    additional = datasets_direction.HypergraphDataset.additional
    protein    = datasets_direction.HypergraphDataset.protein
    mail       = datasets_direction.HypergraphDataset.mail
    synth      = datasets_direction.HypergraphDataset.synthetic
    undirected = datasets_direction.HypergraphDataset.undirected
    webkb      = {'cornell', 'texas', 'wisconsin'}

    dname = args.dname
    if dname in cocit:
        category, ds, sec = 'cocitation', dname, ''
    elif dname in protein:
        category, ds, sec = 'protein', dname, ''
    elif dname in additional:
        category, ds, sec = 'additional', dname, ''
    elif dname in mail:
        category, ds, sec = 'mail', dname, ''
    elif dname in synth:
        category, ds, sec = 'synthetic', dname, ''
    elif dname in undirected:
        # Duta/AllSet construction; must come before the 'other' fallback, which would
        # route these to the WebKB/load_directed_real_data path and fail.
        category, ds, sec = 'undirected', dname, ''
    elif dname in webkb:
        category, ds, sec = 'other', 'WebKB', dname
    else:
        category, ds, sec = 'other', dname, dname

    raw_dir = os.path.join(args.base_dir, 'original_data', category)
    if category == 'undirected':
        # The undirected suite reads AllSet's published raw tree, which is committed at
        # the repo root, instead of a second copy under data/original_data/. Anchored to
        # this file rather than to base_dir so it does not depend on the cwd.
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        raw_dir = os.path.join(repo_root, 'AllSet_all_raw_data')
    proc_base = os.path.join(args.base_dir, 'processed_data', category)
    base_name = sec if sec else ds
    # Synthetic --dname values contain ':', which is not a legal path component on
    # Windows. Sanitize here so the cache directory is portable; a no-op elsewhere.
    proc_sub  = base_name.replace(':', '_') + ('_directed' if args.directed else '')
    processed_root = os.path.join(proc_base, proc_sub)

    print("raw_dir is", raw_dir)
    print("processed_root is", processed_root)

    return DatasetInfo(
        category=category,
        ds=ds,
        sec=sec,
        raw_dir=raw_dir,
        proc_base=proc_base,
        base_name=base_name,
        proc_sub=proc_sub,
        processed_root=processed_root,
    )

import torch

def count_heads_tails(data):
    """
    Count the number of head (+1) and tail (-1) nodes for each hyperedge (vectorized).
    
    Args:
        data: torch_geometric.data.Data object
              Assumes `data.edge_index` has shape [2, num_incidences]
              where edge_index[0] = node ids, edge_index[1] = hyperedge ids,
              and data.edge_weight contains incidence directions (-1 for tail, +1 for head).

    Returns:
        hyperedge_counts: dict
            key = hyperedge id
            value = dict {'head': count, 'tail': count}
    """
    hyperedge_ids = data.edge_index[1]
    edge_weight = data.edge_weight

    num_hyperedges = hyperedge_ids.max().item() + 1

    head_counts = torch.bincount(
        hyperedge_ids[edge_weight == 1], minlength=num_hyperedges
    )
    tail_counts = torch.bincount(
        hyperedge_ids[edge_weight == -1], minlength=num_hyperedges
    )

    hyperedge_counts = {}
    for he in range(num_hyperedges):
        head = int(head_counts[he])
        tail = int(tail_counts[he])

        if head == 0 or tail == 0:
            kind = "only heads" if tail == 0 else "only tails"
            print(
                f"Warning: hyperedge {he} contains {kind} "
                f"(heads={head}, tails={tail})"
            )

        hyperedge_counts[he] = {'head': head, 'tail': tail}

    return hyperedge_counts




