# Based on the Sheaf Hypergraph Networks code of Duta et al. (2023):
# https://github.com/IuliaDuta/sheaf_HNN
"""Undirected hypergraph loaders, ported from Duta's SheafHyperGNN reference code.

Why this exists as a separate module rather than a flag on the directed loaders: the
two build genuinely different hypergraphs. ``data_utils_direction.processing`` prepends
the citing node to every hyperedge as a *tail* with weight -1, whereas Duta's loader
uses the stored node set verbatim with no orientation. That difference is why
``AllDeepSets`` scores ~86 on cora through the directed pipeline against high-70s in
the published AllSet results. Our numbers can only sit beside the table of Duta et al.
(2023) if they come from the same construction, so this is a faithful port, not a
reinterpretation.

Ported from ``load_citation_dataset`` and ``load_cornell_dataset`` in
``src/load_other_datasets.py`` and from ``Add_Self_Loops`` in ``src/preprocessing.py`` of
AllSet (https://github.com/jianhao2016/AllSet, Copyright (c) 2022 Jianhao Peng, MIT
License, see LICENSE-AllSet), as used by the Sheaf Hypergraph Networks code
(https://github.com/IuliaDuta/sheaf_HNN). Two fixes the original needs on a modern
stack: ``np.int`` -> ``np.int64`` (removed in NumPy >= 1.24) and no ``ipdb`` import.
"""

import os
import pickle

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from .data_utils_direction import (
    count_duplicates_ignore_weight,
    deduplicate_ignore_weight,
)


# Where each --dname lives inside AllSet's published raw tree (AllSet_all_raw_data/ at
# the repo root, already committed). The map exists because our names and AllSet's
# directory layout disagree: we need cora_und / cora_ca to be distinct --dname values,
# while AllSet distinguishes the same two by parent directory (cocitation/ vs
# coauthorship/) and calls both "cora". Reading AllSet's tree directly rather than
# copying the pickles under data/original_data/ keeps one copy of each file.
SOURCE_SUBDIR = {
    "cora_und": os.path.join("cocitation", "cora"),
    "citeseer_und": os.path.join("cocitation", "citeseer"),
    "pubmed_und": os.path.join("cocitation", "pubmed"),
    "cora_ca": os.path.join("coauthorship", "cora"),
    "dblp_ca": os.path.join("coauthorship", "dblp"),
    # The Cornell/ARB sets sit at the top level under their own name, which is also the
    # stem of their two filenames.
    "senate-committees": "senate-committees",
    "house-committees": "house-committees",
    "congress-bills": "congress-bills",
}


def undirected_source_dir(path, dname):
    """Resolve the directory holding ``dname``'s raw files.

    Args:
        path: Root of AllSet's raw tree.
        dname: A ``--dname`` from ``HypergraphDataset.undirected``.

    Returns:
        The directory the loaders read from.

    Raises:
        KeyError: If ``dname`` is not an undirected dataset.
    """
    if dname not in SOURCE_SUBDIR:
        raise KeyError(f"{dname} is not an undirected dataset; known: "
                       f"{sorted(SOURCE_SUBDIR)}")
    return os.path.join(path, SOURCE_SUBDIR[dname])


def add_self_loop_hyperedges(hypergraph, num_nodes):
    """Give every node its own singleton hyperedge.

    Equivalent to ``Add_Self_Loops`` in the reference code, but applied to the
    hyperedge dict before the incidence list is built rather than to an already-built
    ``edge_index``. Same result, and it keeps the whole construction inside the loader.

    Nodes that already sit in a size-1 hyperedge are skipped, matching the original.

    Args:
        hypergraph: ``{hyperedge_key: iterable_of_node_ids}``.
        num_nodes: Number of nodes ``N``.

    Returns:
        A new dict with the extra singleton hyperedges appended.
    """
    augmented = {key: list(nodes) for key, nodes in hypergraph.items()}
    already = {nodes[0] for nodes in augmented.values() if len(nodes) == 1}

    next_key = 0
    for node in range(num_nodes):
        if node in already:
            continue
        while f"self_loop_{next_key}" in augmented:
            next_key += 1
        augmented[f"self_loop_{next_key}"] = [node]
        next_key += 1
    return augmented


def _to_data(hypergraph, labels, features):
    """Build the Data object every loader in this package is expected to return.

    Mirrors ``data_utils_direction.processing`` -- symmetric bipartite ``edge_index``
    ``[2, 2K]`` with hyperedge ids offset by ``num_nodes`` -- except that hyperedges
    are taken verbatim (no tail node prepended) and every incidence has weight ``+1``.
    An undirected hypergraph has no tails; ``models/omnisheaf.py`` reads
    ``edge_weight`` only in the phase and copresheaf variants, which never see these.
    """
    num_nodes = len(labels)
    edge_idx = num_nodes
    node_list, edge_list = [], []

    for nodes in hypergraph.values():
        cur_he = list(nodes)
        node_list += cur_he
        edge_list += [edge_idx] * len(cur_he)
        edge_idx += 1

    edge_index = torch.tensor(
        [node_list + edge_list, edge_list + node_list], dtype=torch.long
    )
    edge_weight = torch.ones(edge_index.shape[1], dtype=torch.float32)

    edge_index, edge_weight = deduplicate_ignore_weight(edge_index, edge_weight)
    num_dup, num_total = count_duplicates_ignore_weight(edge_index)
    print(f"Duplicate node-hyperedge incidences after dedup: {num_dup} / {num_total}")

    data = Data(x=features, edge_index=edge_index, edge_weight=edge_weight, y=labels)
    data.num_classes = int(torch.unique(labels).numel())
    data.num_nodes = num_nodes
    data.num_hyperedges = len(hypergraph)
    return data


def load_undirected_cocitation(path, dataset, add_self_loop=True):
    """Load a HyperGCN-format cocitation or coauthorship hypergraph.

    Serves cora_und / citeseer_und / pubmed_und (cocitation) and cora_ca / dblp_ca
    (coauthorship) -- the reference code uses one loader for both, differing only in
    which directory the pickles live in.

    Args:
        path: Root of AllSet's raw tree.
        dataset: The ``--dname``; resolved through ``SOURCE_SUBDIR``.
        add_self_loop: Append a singleton hyperedge per node, as the reference code
            does by default for sheaf models.

    Returns:
        A ``Data`` object; see ``_to_data`` for the contract.
    """
    print(f"[undirected] loading cocitation/coauthorship: {dataset}")
    root = undirected_source_dir(path, dataset)

    with open(os.path.join(root, "features.pickle"), "rb") as handle:
        features = pickle.load(handle)
        features = np.asarray(features.todense())

    with open(os.path.join(root, "labels.pickle"), "rb") as handle:
        labels = pickle.load(handle)

    num_nodes, feature_dim = features.shape
    assert num_nodes == len(labels), (
        f"{dataset}: {num_nodes} feature rows but {len(labels)} labels"
    )
    print(f"number of nodes:{num_nodes}, feature dimension: {feature_dim}")

    with open(os.path.join(root, "hypergraph.pickle"), "rb") as handle:
        hypergraph = pickle.load(handle)
    print(f"number of hyperedges: {len(hypergraph)}")

    if add_self_loop:
        hypergraph = add_self_loop_hyperedges(hypergraph, num_nodes)
        print(f"number of hyperedges after self-loops: {len(hypergraph)}")

    features = torch.FloatTensor(features)
    labels = torch.LongTensor(labels)
    return _to_data(hypergraph, labels, features)


def load_undirected_benchmark(path, dataset, feature_noise=1.0, feature_dim=None,
                              add_self_loop=True):
    """Load a Cornell/ARB benchmark hypergraph (senate / house / congress).

    These have no natural node features. The reference code builds a one-hot encoding of
    each node's OWN label and adds Gaussian noise, so the features deliberately leak the
    target; accuracy on these datasets is therefore largely a function of
    ``feature_noise``. That is the published protocol -- reproducing it exactly is the
    whole point, since the numbers are otherwise incomparable to the table of Duta et al.

    Args:
        path: Root of AllSet's raw tree.
        dataset: The ``--dname``, which for these three is also the subdirectory name
            and the stem of the two filenames.
        feature_noise: Standard deviation of the Gaussian noise (``--feature_noise``).
        feature_dim: Zero-pad the one-hot features out to this width, for the ``-100``
            dataset variants. ``None`` leaves them at ``num_classes`` columns.
        add_self_loop: Append a singleton hyperedge per node.

    Returns:
        A ``Data`` object; see ``_to_data`` for the contract.
    """
    print(f"[undirected] loading cornell benchmark: {dataset}")
    root = undirected_source_dir(path, dataset)

    label_path = os.path.join(root, f"node-labels-{dataset}.txt")
    df_labels = pd.read_csv(label_path, names=["node_label"])
    num_nodes = df_labels.shape[0]
    labels = df_labels.values.flatten()

    # One-hot of the node's own label, then noise. Labels are 1-indexed on disk.
    num_classes = int(labels.max())
    features = np.zeros((num_nodes, num_classes))
    features[np.arange(num_nodes), labels - 1] = 1
    if feature_dim is not None:
        pad = np.zeros((num_nodes, feature_dim - num_classes), dtype=features.dtype)
        features = np.hstack((features, pad))
    features = np.random.normal(features, float(feature_noise), features.shape)
    print(f"number of nodes:{num_nodes}, feature dimension: {features.shape[1]}")

    # Hyperedges: one per line, comma-separated, 1-indexed node ids.
    edge_path = os.path.join(root, f"hyperedges-{dataset}.txt")
    hypergraph = {}
    with open(edge_path, "r") as handle:
        for i, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            hypergraph[i] = [int(x) for x in line.split(",")]

    # Shift node ids to 0-based, as the reference code does.
    node_min = min(min(nodes) for nodes in hypergraph.values())
    hypergraph = {k: [n - node_min for n in v] for k, v in hypergraph.items()}
    print(f"number of hyperedges: {len(hypergraph)}")

    if add_self_loop:
        hypergraph = add_self_loop_hyperedges(hypergraph, num_nodes)
        print(f"number of hyperedges after self-loops: {len(hypergraph)}")

    # Labels are 1-indexed on disk; main.py's NLLLoss needs 0-based classes.
    labels = torch.LongTensor(labels)
    labels = labels - labels.min()
    features = torch.FloatTensor(features)
    return _to_data(hypergraph, labels, features)
