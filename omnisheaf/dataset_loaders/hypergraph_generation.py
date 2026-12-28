from typing import Tuple
import math
import itertools
import math
import networkx as nx
from networkx.utils import py_random_state
import numpy as np
import scipy.sparse as sp
import numpy.random as rnd
from random import randint
import random
import pickle
import os

@py_random_state(3)
def stochastic_block_model_2(
    sizes, p, nodelist=None, seed=None, directed=False, selfloops=False, sparse=True
):
    """Returns a stochastic block model graph.
    """
    # Check if dimensions match
    if len(sizes) != len(p):
        raise nx.NetworkXException("'sizes' and 'p' do not match.")
    # Check for probability symmetry (undirected) and shape (directed)
    for row in p:
        if len(p) != len(row):
            raise nx.NetworkXException("'p' must be a square matrix.")
    if not directed:
        p_transpose = [list(i) for i in zip(*p)]
        for i in zip(p, p_transpose):
            for j in zip(i[0], i[1]):
                if abs(j[0] - j[1]) > 1e-08:
                    raise nx.NetworkXException("'p' must be symmetric.")
    # Check for probability range
    for row in p:
        for prob in row:
            if prob < 0 or prob > 1:
                raise nx.NetworkXException("Entries of 'p' not in [0,1].")
    # Check for nodelist consistency
    if nodelist is not None:
        if len(nodelist) != sum(sizes):
            raise nx.NetworkXException("'nodelist' and 'sizes' do not match.")
        if len(nodelist) != len(set(nodelist)):
            raise nx.NetworkXException("nodelist contains duplicate.")
    else:
        nodelist = range(0, sum(sizes))

    # Setup the graph conditionally to the directed switch.
    block_range = range(len(sizes))
    if directed:
        g = nx.DiGraph()
        block_iter = itertools.product(block_range, block_range)
    else:
        g = nx.Graph()
        block_iter = itertools.combinations_with_replacement(block_range, 2)
    # Split nodelist in a partition (list of sets).
    size_cumsum = [sum(sizes[0:x]) for x in range(0, len(sizes) + 1)]
    g.graph["partition"] = [
        set(nodelist[size_cumsum[x] : size_cumsum[x + 1]])
        for x in range(0, len(size_cumsum) - 1)
    ]
    # Setup nodes and graph name
    for block_id, nodes in enumerate(g.graph["partition"]):
        for node in nodes:
            g.add_node(node, block=block_id)

    g.name = "stochastic_block_model"

    # Test for edge existence
    parts = g.graph["partition"]
    for i, j in block_iter:
        if i == j:
            if directed:
                if selfloops:
                    edges = itertools.product(parts[i], parts[i])
                else:
                    edges = itertools.permutations(parts[i], 2)
            else:
                edges = itertools.combinations(parts[i], 2)
                if selfloops:
                    edges = itertools.chain(edges, zip(parts[i], parts[i]))
            for e in edges:
                if seed.random() < p[i][j]:
                    #value = randint(2, 1000) # Nuovi valori
                    value = 1 #random.randrange(50, 5000, 50) #randint(1000, 5000)
                    g.add_edge(*e, weight=value)  # __safe
        else:
            edges = itertools.product(parts[i], parts[j])
        if sparse:
            if p[i][j] == 1:  # Test edges cases p_ij = 0 or 1
                for e in edges:
                    #value = randint(2, 1000)
                    value = 1 #random.randrange(50, 5000, 50)
                    g.add_edge(*e, weight=value)  # __safe
            elif p[i][j] > 0:
                while True:
                    try:
                        logrand = math.log(seed.random())
                        skip = math.floor(logrand / math.log(1 - p[i][j]))
                        # consume "skip" edges
                        next(itertools.islice(edges, skip, skip), None)
                        e = next(edges)
                        #value = randint(2, 1000)
                        value = 1 #random.randrange(50, 5000, 50)
                        g.add_edge(*e, weight=value)  # __safe
                    except StopIteration:
                        break
        else:
            for e in edges:
                if seed.random() < p[i][j]:
                    #value = randint(2, 1000)
                    value = 50 #random.randrange(50, 5000, 50)
                    g.add_edge(*e, weight=value)  # __safe
    return g

def to_dataset(A, label, save_path):
    import pickle as pk
    import scipy.sparse as sparse
    import torch
    from numpy import linalg as LA
    from torch_geometric.data import Data

   
    label = torch.from_numpy(label).long()

    s_A = sparse.csr_matrix(A)
    coo = s_A.tocoo()
    values = coo.data
    
    indices = np.vstack((coo.row, coo.col))
    indices = torch.from_numpy(indices).long()
    '''
    A_sym = 0.5*(A + A.T)
    A_sym[A_sym > 0] = 1
    d_out = np.sum(np.array(A_sym), axis = 1)
    _, v = LA.eigh(d_out - A_sym)
    features = torch.from_numpy(np.sum(v, axis = 1, keepdims = True)).float()
    '''
    #s = np.random.normal(0, 1.0, (len(A), 1))
    #features = torch.from_numpy(s).float()

    data = Data(edge_index=indices, edge_weight=coo.data, y=label)


    pk.dump(data, open(save_path, 'wb'))
    return data

def desymmetric_stochastic(sizes = [100, 100, 100],
                probs = [[0.5, 0.45, 0.45],
                         [0.45, 0.5, 0.45],
                         [0.45, 0.45, 0.5]],
                seed = 0,
                off_diag_prob = 0.9, 
                norm = False):
    from sklearn.model_selection import train_test_split
    
    g = stochastic_block_model_2(sizes, probs, seed=seed)
    original_A = nx.adjacency_matrix(g).todense()
    A = original_A.copy()   
    # label assignment based on parameter sizes 
    label = []
    for i, s in enumerate(sizes):
        label.extend([i]*s)
    label = np.array(label) 
    return np.array(original_A), np.array(A), label

def DSBM(p_in, p_inter, p_q, sizes, cluster):
  prob = np.diag([p_in]*cluster)
  prob[prob == 0] = p_inter
  for seed in [10]:#, 10, 20, 30, 40]:
    _, A, label = desymmetric_stochastic(sizes = sizes, probs = prob, off_diag_prob = p_q, seed=seed)

  return A, label
  
def extract_subsets_indices(labels, subset_size_min,  subset_size_max, N_intra, N_inter):
    class_indices = {}

    # Get unique class labels
    unique_labels = np.unique(labels)

    for label in unique_labels:
        for _ in range(N_intra):
        # Randomly sample indices from the current class
            class_indices_label = np.where(labels == label)[0]
            subset_size = random.randint(subset_size_min,  subset_size_max)
            class_sample = np.random.choice(class_indices_label, size=subset_size, replace=False)
            class_indices[tuple(class_sample)] = [()]

    for i in range(len(unique_labels)):
        for j in range(i + 1, len(unique_labels)):
            for _ in range(N_inter):
                # Sample indices from class i and j
                class_i_indices = np.where(labels == i)[0]
                class_j_indices = np.where(labels == j)[0]
                 # Randomly sample one index from each class
                subset_size_head = random.randint(subset_size_min,  subset_size_max)
                #print(subset_size_head)
                subset_size_tail = random.randint(subset_size_min,  subset_size_max)
                #print(subset_size_tail)
                head_index = np.random.choice(class_i_indices, size=subset_size_head, replace=False)
                #print(head_index)
                tail_index = np.random.choice(class_j_indices, size=subset_size_tail, replace=False)
                #print(tail_index)

                # Add the modified samples to the dictionary
                class_indices[tuple(head_index)] = tuple(tail_index)

    print('lunghezza', len(class_indices))    
    
    return class_indices
    
# create the undirecetd version for all the model
def undirected_hypergraph_definition(final):
    transformed_dict = {}
    for i, (key, value_list) in enumerate(final.items()):
        #print(key, value_list)
        if value_list == [()]:
            transformed_dict[i] = list(key)
        elif key  == [()]:
            transformed_dict[i] = list(value_list)
        else:
            #print(list(value_list))
            transformed_dict[i] = (list(key), list(value_list))
            #transformed_dict[i].append(list(key))
            transformed_dict[i] = transformed_dict[i][0] + transformed_dict[i][1]
    return transformed_dict
    
if __name__ == "__main__":

    node = 100
    cluster = 5
    sizes = [node]*cluster
    p_in = 0.3
    for p_inter in [0.01]: #, 0.08, 0.05]:
        for p_q in [0.9]: #, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6]:
            _, label = DSBM(p_in, p_inter, p_q, sizes, cluster)

    subset_size_min = 3
    subset_size_max = 4
    N_intra = 1
    N_inter = 10

    #N_inter = choose_N_inter(cluster, N_intra, 0.2)
    

    # Generate the directed hypergraph
    directed_hypergraph = extract_subsets_indices(label, subset_size_min = subset_size_min,  subset_size_max = subset_size_max, N_intra = N_intra, N_inter = N_inter)    
    # Convert to undirected hypergraph
    undirected_hypergraph = undirected_hypergraph_definition(directed_hypergraph)

    h = compute_heterophily(directed_hypergraph)
    print(f"Generated directed hypergraph: total_he={len(directed_hypergraph)}, "
          f"intra={len(directed_hypergraph) - int(h*len(directed_hypergraph))}, "
          f"inter={int(h*len(directed_hypergraph))}, heterophily={h:.3f}")

    folder = f'node:500_subset-min={subset_size_min}_subset-max={subset_size_max}_N-intra={N_intra}_N-inter={N_inter}'

    if os.path.isdir(folder) == False:
            os.makedirs(folder)


    with open(f'{folder}/hypergraph_directed.pickle', 'wb') as handle:
            pickle.dump(directed_hypergraph, handle, protocol=pickle.HIGHEST_PROTOCOL)

    # saving undirecetd hypergraph
    with open(f'{folder}/hypergraph_undirected.pickle', 'wb') as handle:
        pickle.dump(undirected_hypergraph, handle, protocol=pickle.HIGHEST_PROTOCOL)
    # sving label    
    with open(f'{folder}/label.pickle', 'wb') as handle:
    	pickle.dump(label, handle, protocol=pickle.HIGHEST_PROTOCOL)




  
  
