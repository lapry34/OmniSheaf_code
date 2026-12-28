# Modified by the OmniSheaf authors from the DSHN code
# (https://github.com/EmaMule/DirectionalSheafHypergraphs, Apache License 2.0); see NOTICE.
import torch
import pickle
import os
import numpy as np
import pandas as pd

from torch_geometric.data import Data
from torch_geometric.data import InMemoryDataset
from tqdm import tqdm

from torch_sparse import coalesce
from sklearn.feature_extraction.text import CountVectorizer
import networkx as nx

# load protein / molecular dataset

import os
import pickle
import torch
import numpy as np
from torch_geometric.data import Data
from torch_sparse import coalesce

def count_duplicates_ignore_weight(edge_index, verbose=True):
    """
    Counts duplicate incidences based on (node, hyperedge) only,
    ignoring edge_weight.
    Prints duplicates if verbose=True.

    Returns:
        num_duplicates, num_total
    """
    # edge_index: [2, E]
    pairs = edge_index.t()  # [E, 2]

    unique_pairs, counts = torch.unique(
        pairs, dim=0, return_counts=True
    )

    dup_mask = counts > 1
    dup_pairs = unique_pairs[dup_mask]
    dup_counts = counts[dup_mask]

    num_total = pairs.size(0)
    num_duplicates = dup_counts.sum().item() - dup_pairs.size(0) if dup_pairs.numel() > 0 else 0
    # equivalent to: num_total - unique_pairs.size(0)

    if verbose:
        if dup_pairs.numel() == 0:
            print("No duplicate incidences found.")
        else:
            print(f"Found {dup_pairs.size(0)} duplicated incidences:\n")
            for (node, hyperedge), c in zip(dup_pairs.tolist(), dup_counts.tolist()):
                print(f"(node={node}, hyperedge={hyperedge}) appears {c} times")

    return num_duplicates, num_total

import torch

import torch

def deduplicate_ignore_weight(edge_index, edge_weight):
    """
    Deduplicate incidences based on (node, hyperedge) only,
    ignoring edge_weight. Keeps the FIRST associated edge_weight per pair.
    Then reorders edges by node id (primary) and hyperedge id (secondary).
    """

    # Convert to tuples for Python set deduplication
    pairs = edge_index.t()
    pair_list = [tuple(row.tolist()) for row in pairs]

    seen = set()
    first_indices = []

    for i, pair in enumerate(pair_list):
        if pair not in seen:
            seen.add(pair)
            first_indices.append(i)

    first_indices = torch.tensor(first_indices, dtype=torch.long, device=edge_index.device)

    edge_index = edge_index[:, first_indices]
    edge_weight = edge_weight[first_indices]

    # Lexicographic sort: first by node_id, then hyperedge_id
    node_ids = edge_index[0]
    hyperedge_ids = edge_index[1]
    n_cols = hyperedge_ids.max().item() + 1

    order = torch.argsort(node_ids * n_cols + hyperedge_ids)

    # check if already sorted
    if torch.equal(order, torch.arange(order.numel(), device=order.device)):
        print("Edge order already lexicographically sorted. No reordering needed.")
    else:
        print("Reordering edges lexicographically (node_id, hyperedge_id).")

    edge_index = edge_index[:, order]
    edge_weight = edge_weight[order]

    return edge_index, edge_weight

def load_directed_molecular_dataset(path, dataset):
    """
    Reads molecular dataset and converts edge_list to 
    [[ -V- | -E- ]
     [ -E- | -V- ]]
    Drops any nodes in hyperedges that are out of range and
    skips hyperedges where the same node appears in both tails and heads.
    """
    import os, pickle, numpy as np
    import torch
    from torch_geometric.data import Data

    print(f'Loading {dataset} dataset...')

    # Load node features
    with open(os.path.join(path, dataset, 'features_more_data.pickle'), 'rb') as f:
        features = np.array(pickle.load(f))
    num_nodes, feature_dim = features.shape
    print(f'number of nodes:{num_nodes}, feature dimension: {feature_dim}')
    features = torch.FloatTensor(features)

    # Load hypergraph
    with open(os.path.join(path, dataset, 'hypergraph_more_class_more_data.pickle'), 'rb') as f:
        hypergraph = pickle.load(f)
    print(f'original number of hyperedges: {len(hypergraph)}')

    edge_idx = num_nodes
    node_list, edge_list, edge_weight, labels = [], [], [], []
    tail_weight = -1

    for i, he in hypergraph.items():
        cur_he1 = he['reagente']   # tails
        cur_he2 = he['prodotto']   # heads

        # Remove duplicates within tails and heads separately
        cur_he1 = list(dict.fromkeys(cur_he1))
        cur_he2 = list(dict.fromkeys(cur_he2))

        # Drop nodes that are out-of-range
        cur_he1 = [node for node in cur_he1 if 0 <= node < num_nodes]
        cur_he2 = [node for node in cur_he2 if 0 <= node < num_nodes]

        # Skip hyperedges with empty tails or heads
        if not cur_he1 or not cur_he2:
            print(f"Skipping hyperedge {i}: empty tails or heads after filtering")
            continue

        # Skip hyperedges where the same node appears in both tails and heads
        if set(cur_he1).intersection(cur_he2):
            print(f"Skipping hyperedge {i}: node(s) appear in both tails and heads -> {set(cur_he1).intersection(cur_he2)}")
            continue

        cur_he = cur_he1 + cur_he2
        node_list += cur_he
        edge_list += [edge_idx] * len(cur_he)
        edge_weight += [tail_weight] * len(cur_he1) + [1] * len(cur_he2)
        labels.append(he['class'])
        edge_idx += 1

    # Build symmetric edge_index
    edge_index = torch.tensor(
        [node_list + edge_list, edge_list + node_list],
        dtype=torch.long
    )
    edge_weight = torch.tensor(edge_weight * 2, dtype=torch.float32)

    # Deduplicate node-hyperedge incidences
    num_dup, num_total = count_duplicates_ignore_weight(edge_index)
    print(f"Duplicate node-hyperedge incidences (ignoring edge_weight): {num_dup} / {num_total}")
    edge_index, edge_weight = deduplicate_ignore_weight(edge_index, edge_weight)
    num_dup, num_total = count_duplicates_ignore_weight(edge_index)
    print(f"After deduplication: {num_dup} / {num_total}")

    labels = torch.LongTensor(labels)
    if labels.min() == 1:
        labels -= 1

    data = Data(
        x=features,
        edge_index=edge_index,
        edge_weight=edge_weight,
        y=labels
    )
    data.num_classes = int(torch.unique(labels).numel())
    data.num_nodes = num_nodes
    data.num_hyperedges = len(labels)

    print(f'number of classes: {data.num_classes}')
    print(f'number of nodes: {data.num_nodes}')
    print(f'number of hyperedges (after filtering): {data.num_hyperedges}')
    print(f'number of labels: {len(labels)}')

    return data



def load_mail_dataset_direction(path, dataset):
    # then load node labels:
    with open(os.path.join(path, dataset, 'weight_graph.pickle'), 'rb') as f:
        graph = pickle.load(f)
       
    
    graph = np.array(graph)

    hypergraph = {}

    for citation in tqdm(graph):
        ste, t = citation[1], citation[0] # Correct direction of links!
        if t not in hypergraph.keys():
            hypergraph[t] = set()

        hypergraph[t].add(ste)
    
    # then load node labels:
    with open(os.path.join(path, dataset,  'weight_label.pickle'), 'rb') as f:
        labels = pickle.load(f)
    num_nodes = len(labels)
    print(f'number of nodes:{num_nodes}')
    labels = torch.LongTensor(labels)

    data = processing_without_feature(hypergraph=hypergraph, labels=labels)
    return data

# from direcetd graph to undirecetd graph
def load_other_directed_graph(dataset):
    graph = np.array(dataset.edge_index).T
    #print(graph)

    hypergraph = {}

    for citation in tqdm(graph):
        i, t = citation[1], citation[0] # Correct direction of links!

        if t not in hypergraph.keys():
            hypergraph[t] = set()

        if i == t: # remove self-loops present in the dataset
            continue

        hypergraph[t].add(i)

        
    num_nodes, feature_dim = dataset.x.shape
    assert num_nodes == len(dataset.y)
    print(f'number of nodes:{num_nodes}, feature dimension: {feature_dim}')

   
    data = processing2(hypergraph=hypergraph, data=dataset)
    
    return data

#Dataset loading for chameleon and squirrel dataset
import os
import numpy as np
import torch
from torch_geometric.data import Data

def _npz_edges_to_edge_index(edges_np: np.ndarray) -> torch.Tensor:

    if not isinstance(edges_np, np.ndarray):
        raise TypeError("`edges` must be a NumPy array.")
    if edges_np.dtype == object:
        raise ValueError("Object-dtype `edges` not supported here. Provide a (2,E) or (E,2) int array.")

    if edges_np.ndim != 2:
        raise ValueError("`edges` must be 2D, got shape {}.".format(edges_np.shape))

    # If edges are (E,2), transpose to (2,E)
    if edges_np.shape[0] != 2 and edges_np.shape[1] == 2:
        edges_np = edges_np.T
    elif edges_np.shape[0] == 2:
        pass
    else:
        raise ValueError("`edges` must be of shape (2,E) or (E,2); got {}.".format(edges_np.shape))

    return torch.as_tensor(edges_np, dtype=torch.long)

def load_additional_dataset(path: str, dataset: str) -> Data:

    npz_file = os.path.join(path, dataset, f"{dataset}_filtered.npz")
    npz = np.load(npz_file, allow_pickle=True)

    x_np = npz["node_features"]
    y_np = npz["node_labels"]

    x = torch.as_tensor(x_np, dtype=torch.float32)
    y = torch.as_tensor(y_np, dtype=torch.long)

    edge_index = _npz_edges_to_edge_index(npz["edges"])

    def _maybe_mask(key):
        if key in npz.files:
            t = torch.as_tensor(npz[key])
            return t if t.dtype == torch.bool else (t > 0)
        return None

    train_mask = _maybe_mask("train_masks").T
    val_mask   = _maybe_mask("val_masks").T
    test_mask  = _maybe_mask("test_masks").T

    dataset = Data(x=x, y=y, edge_index=edge_index)

    if train_mask is not None: dataset.train_mask = train_mask
    if val_mask   is not None: dataset.val_mask   = val_mask
    if test_mask  is not None: dataset.test_mask  = test_mask

    # graph: E x 2 (src, dst)
    graph = edge_index.T.cpu().numpy()

    hypergraph = {}

    # For each directed edge (src -> dst), create/extend a hyperedge anchored at src (t)
    # and containing itself plus its out-neighbor (dst).
    for citation in graph:
        t = int(citation[0])  # source (tail)
        i = int(citation[1])  # target (head)

        if t not in hypergraph:
            hypergraph[t] = set()

        hypergraph[t].add(i)

    num_nodes, feature_dim = dataset.x.shape
    assert num_nodes == dataset.y.numel()
    print(f"number of nodes:{num_nodes}, feature dimension: {feature_dim}")

    data = processing2(hypergraph=hypergraph, data=dataset)
    return data

def load_synthetic_dataset(path, dataset):

    '''
    Dataset loading for syntehtic dataset
    '''

    print(f'Loading Synthetic hypergraph dataset')

    # The registry declares these as 'node:500_...' but the shipped directories are
    # named 'node_500_...' (a colon cannot be checked out on Windows). Accept either.
    src = os.path.join(path, dataset)
    if not os.path.isdir(src):
        src = os.path.join(path, dataset.replace(':', '_'))
    if not os.path.isdir(src):
        raise FileNotFoundError(
            f'Synthetic dataset directory not found for {dataset!r} under {path!r}')

    # then load node labels:
    with open(os.path.join(src, 'label.pickle'), 'rb') as f:
        labels = pickle.load(f)

    num_nodes = len(labels)
    assert num_nodes == len(labels)
    print(f'number of nodes:{num_nodes}')

    labels = torch.LongTensor([int(x) for x in labels]) #torch.LongTensor([int(x) -1 for x in labels])

    # The last, load hypergraph.
    with open(os.path.join(src, 'hypergraph_directed.pickle'), 'rb') as f:
        # hypergraph in hyperGCN is in the form of a dictionary.
        # { hyperedge: [list of nodes in the he], ...}
        hypergraph = pickle.load(f)

    print(f'number of hyperedges: {len(hypergraph)}')


    edge_idx = num_nodes
    node_list = []
    edge_list = []
    num_hyperedges = 0
    edge_weight = []
    # Handling both undirecetd and directed hyperedge!
    #tail_weight = complex_phase(q)  # <-- generalized phase weight
    tail_weight = -1
    for k, v in hypergraph.items():
        if v == [()]:
            cur_he = k
            cur_size = len(cur_he)
            node_list += list(cur_he)
            edge_list += [edge_idx] * cur_size
            edge_idx += 1
            edge_weight += [tail_weight] * len(list(cur_he)) # forse qua e' meglio usare tail_weight? non dovrebbe cambiare nulla
            num_hyperedges += 1
        else:
            cur_he1 = list(k)
            cur_he2 = v
            cur_he = cur_he1 + list(cur_he2)
            print(cur_he)
            cur_size = len(cur_he)
            node_list += cur_he
            edge_list += [edge_idx] * cur_size
            edge_idx += 1
            edge_weight += [tail_weight]* len(list(cur_he1)) + [1] * len(list(cur_he2))
            num_hyperedges += 1


    # double the weights
    edge_weight = edge_weight * 2 
    edge_index = np.array([node_list + edge_list,
                edge_list + node_list], dtype = np.int64)
    
    edge_index = torch.LongTensor(edge_index)
    edge_weight = torch.tensor(edge_weight, dtype=torch.float32)

    num_dup, num_total = count_duplicates_ignore_weight(edge_index)
    print(f"Duplicate node-hyperedge incidences (ignoring edge_weight): {num_dup} / {num_total}")
    edge_index, edge_weight = deduplicate_ignore_weight(edge_index, edge_weight)

    data = Data(edge_index = edge_index, 
                edge_weight = edge_weight,
                y = labels)
    
    num_dup, num_total = count_duplicates_ignore_weight(data.edge_index)
    print(f"Duplicate node-hyperedge incidences (ignoring edge_weight): {num_dup} / {num_total}")

    data.num_classes = len(np.unique(labels.numpy()))
    data.num_nodes = num_nodes
    data.num_hyperedges = num_hyperedges
    return data    


def load_citation_dataset_direction(path, dataset):
    
    file_name_content = f'{dataset}.content'
    p2idx_features_labels = os.path.join(path, dataset,  file_name_content)
    content = np.genfromtxt(p2idx_features_labels,
                                        dtype=np.dtype(str))
    
    # read citation graph
    file_name = f'{dataset}.cites'
    p2idx_citation_labels = os.path.join(path, dataset, file_name)
    with open(p2idx_citation_labels, "r") as f: 
        cites = f.readlines()
    indices = {j: i for i, j in enumerate(content[:, 0])}
    citations, n = [], 0

    for c in cites:
        c = c.strip("\n").split("\t")
        if c[0] in indices.keys() and c[1] in indices.keys():
            citations.append([c[0], c[1]])
            n = n + 1
    citations = np.array(citations)
    graph = np.array(list(map(indices.get, citations.flatten())), dtype=np.int32).reshape(citations.shape)

    hypergraph = {}

    for citation in tqdm(graph):
        # t cites i
        i, t = citation[1], citation[0] # Correct direction of links!
        # t is what I call tail, i is what I call head
        if t not in hypergraph.keys():
            hypergraph[t] = set()
        
        if i == t: # remove self-loops present in the dataset
            continue
            
        hypergraph[t].add(i)
        
    # first load node features:
    with open(os.path.join(path, dataset,  'features.pickle'), 'rb') as f:
        features = pickle.load(f)
        features = features.todense()

    # then load node labels:
    with open(os.path.join(path, dataset,  'labels.pickle'), 'rb') as f:
        labels = pickle.load(f)

    num_nodes, feature_dim = features.shape
    assert num_nodes == len(labels)
    print(f'number of nodes:{num_nodes}, feature dimension: {feature_dim}')
    features = torch.FloatTensor(features)
    labels = torch.LongTensor(labels)
 

    data = processing(hypergraph=hypergraph, labels=labels, features=features)
    return data

def processing(hypergraph, labels, features):
    num_nodes = len(labels)
    edge_idx = num_nodes
    node_list, edge_list, edge_weight = [], [], []

    tail_weight = -1

    for k, v in hypergraph.items():
        cur_he1 = [k]
        #print(f'cur_he1: {cur_he1}')
        cur_he2 = list(v)
        #print(f'cur_he2: {cur_he2}')
        cur_he = cur_he1 + cur_he2
        #print(f'cur_he: {cur_he}')

        node_list += cur_he
        edge_list += [edge_idx] * len(cur_he)
        edge_weight += (
            [tail_weight] * len(cur_he1) +
            [1] * len(cur_he2)
        )

        edge_idx += 1

    edge_index = torch.tensor(
        [node_list + edge_list,
         edge_list + node_list],
        dtype=torch.long
    )

    edge_weight = torch.tensor(edge_weight * 2, dtype=torch.float32)

    num_dup, num_total = count_duplicates_ignore_weight(edge_index)
    print(f"Duplicate node-hyperedge incidences (ignoring edge_weight): {num_dup} / {num_total}")
    
    edge_index, edge_weight = deduplicate_ignore_weight(edge_index, edge_weight)

    data = Data(
        x=features,
        edge_index=edge_index,
        edge_weight=edge_weight,
        y=labels
    )

    num_dup, num_total = count_duplicates_ignore_weight(data.edge_index)
    print(f"Duplicate node-hyperedge incidences (ignoring edge_weight): {num_dup} / {num_total}")

    data.num_classes = int(torch.unique(labels).numel())
    data.num_nodes = num_nodes
    data.num_hyperedges = len(hypergraph)

    return data

def processing_without_feature(hypergraph, labels):
    num_nodes = len(labels)
    edge_idx = num_nodes
    node_list, edge_list, edge_weight = [], [], []

    tail_weight = -1

    for k, v in hypergraph.items():
        cur_he1 = [k]
        cur_he2 = list(v)
        cur_he = cur_he1 + cur_he2

        node_list += cur_he
        edge_list += [edge_idx] * len(cur_he)
        edge_weight += (
            [tail_weight] * len(cur_he1) +
            [1] * len(cur_he2)
        )

        edge_idx += 1

    edge_index = torch.tensor(
        [node_list + edge_list,
         edge_list + node_list],
        dtype=torch.long
    )

    edge_weight = torch.tensor(edge_weight * 2, dtype=torch.float32)

    num_dup, num_total = count_duplicates_ignore_weight(edge_index)
    print(f"Duplicate node-hyperedge incidences (ignoring edge_weight): {num_dup} / {num_total}")

    edge_index, edge_weight = deduplicate_ignore_weight(edge_index, edge_weight)

    data = Data(
        edge_index=edge_index,
        edge_weight=edge_weight,
        y=labels
    )

    num_dup, num_total = count_duplicates_ignore_weight(data.edge_index)
    print(f"Duplicate node-hyperedge incidences (ignoring edge_weight): {num_dup} / {num_total}")


    data.num_classes = int(torch.unique(labels).numel())
    data.num_nodes = num_nodes
    data.num_hyperedges = len(hypergraph)

    return data


def processing2(hypergraph, data):
        n =  len(data.y)
        d = len(hypergraph)
    
        # Initialize a matrix of zeros
        #H = np.zeros((n, d), dtype=np.complex128)
        values = []
        rows = []
        cols = []
        #tail_weight = complex_phase(q)
        tail_weight = -1
        # Populate the matrix based on the dictionary
        print('sono pronto a creare il grafo')
        for i, (key, subdict) in enumerate(hypergraph.items()):

            rows.append(key)
            cols.append(i)
            values.append(tail_weight)

            for raw in subdict:
                if raw != key:
                    rows.append(raw)
                    cols.append(i)
                    values.append(1)

        # attention: if you use coalesce it sums the values of duplicate entries
        H = torch.sparse_coo_tensor(torch.tensor([rows, cols]), torch.tensor(values), torch.Size([n, d])).coalesce()
      
        
        edge_index = torch.LongTensor(H.indices())
        edge_weight = torch.tensor(np.array(H.values(), dtype=np.float32), dtype=torch.float32)

        num_dup, num_total = count_duplicates_ignore_weight(edge_index)
        print(f"Duplicate node-hyperedge incidences (ignoring edge_weight): {num_dup} / {num_total}")
        edge_index, edge_weight = deduplicate_ignore_weight(edge_index, edge_weight) #sort of coalesce

        data.edge_index = edge_index
        data.edge_weight = edge_weight

        data.num_classes = len(np.unique(data.y.numpy()))
        data.num_nodes = n
        data.num_hyperedges = len(hypergraph)
        return data



# I DID NOT USE THIS FUNCTION
def load_citation_pubmed_dataset_direction_reverse(path, dataset):
    
    # then load node labels:
    with open(os.path.join(path, dataset,  'hypergraph.pickle'), 'rb') as f:
        hypergraph = pickle.load(f)
    # Create an array of indices for each element in hypergraph2
    reverse_graph = []

    for s, neighbors in hypergraph.items():
        for c in neighbors:
            reverse_graph.append([c, s])
    
    
    graph = np.array(reverse_graph)
    hypergraph, copy = {}, {}

    for citation in tqdm(graph):
        ste, t = citation[1], citation[0] # Correct direction of links!
        if t not in hypergraph.keys():
            hypergraph[t], copy[t] = set(), set()
            hypergraph[t].add(t)

        hypergraph[t].add(ste)
        copy[t].add(ste)


    
    #    # first load node features:
    with open(os.path.join(path, dataset,  'features.pickle'), 'rb') as f:
        features = pickle.load(f)
        features = features.todense()

    # then load node labels:
    with open(os.path.join(path, dataset,  'labels.pickle'), 'rb') as f:
        labels = pickle.load(f)

    num_nodes, feature_dim = features.shape
    assert num_nodes == len(labels)
    print(f'number of nodes:{num_nodes}, feature dimension: {feature_dim}')
    features = torch.FloatTensor(features)
    labels = torch.LongTensor(labels)

    data = processing(hypergraph=hypergraph, labels=labels, features=features)
    return data


# I DID NOT USE THIS FUNCTION
def load_citation_pubmed_dataset_direction(path, dataset):
    
    file_name_content = 'Pubmed-Diabetes.NODE.paper.tab'
    p2idx_features_labels = os.path.join(path, dataset,  file_name_content)
    num_feats = 500
    num_nodes = 19717 
    feat_data = np.zeros((num_nodes, num_feats))
    labels_2 = np.empty((num_nodes, 1), dtype=np.int64)
    node_map = {}
    with open(p2idx_features_labels) as fp:
        fp.readline()
        feat_map = {entry.split(":")[1]: i - 1 for i, entry in enumerate(fp.readline().split("\t"))}
        for i, line in enumerate(fp):
            info = line.split("\t")
            node_map[info[0]] = i
            labels_2[i] = int(info[1].split("=")[1]) - 1
            for word_info in info[2:-1]:
                word_info = word_info.split("=")
                feat_data[i][feat_map[word_info[0]]] = float(word_info[1])



     # read citation graph
    file_name = 'Pubmed-Diabetes.DIRECTED.cites.tab'
    p2idx_citation_labels = os.path.join(path, dataset, file_name)
    citations, n = [], 0
    with open(p2idx_citation_labels, "r") as f: 
        cites = f.readlines()
    for c in cites:
        try:
            c = c.strip().split("\t")
            paper1 = node_map[c[1].split(":")[1]]
            paper2 = node_map[c[-1].split(":")[1]]
            citations.append([paper1, paper2])
            n = n + 1
        except:
            continue
    graph = np.array(citations)
    
    hypergraph, copy = {}, {}

    for citation in tqdm(graph):
        ste, t = citation[1], citation[0] # Correct direction of links!
        if t not in hypergraph.keys():
            hypergraph[t], copy[t] = set(), set()
            hypergraph[t].add(t)

        hypergraph[t].add(ste)
        copy[t].add(ste)
    


    # first load node features:
    with open(os.path.join(path, dataset, 'features.pickle'), 'rb') as f:
        features = pickle.load(f)
        features = features.todense()
    # then load node labels:
    with open(os.path.join(path, dataset, 'labels.pickle'), 'rb') as f:
        labels = pickle.load(f)
    num_nodes, feature_dim = features.shape
    assert num_nodes == len(labels)
    print(f'number of nodes:{num_nodes}, feature dimension: {feature_dim}')
    features = torch.FloatTensor(features)
    labels = torch.LongTensor(labels_2.flatten())
    
    data = processing(hypergraph=hypergraph, labels=labels, features=features)
    return data