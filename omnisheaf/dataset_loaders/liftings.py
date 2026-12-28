"""Alternative graph-to-hypergraph liftings for the directed graph datasets.

The directed graph benchmarks (cora, citeseer, telegram, the WebKB sets, chameleon,
squirrel, roman, amazon, questions) reach the models already lifted: one hyperedge per
node ``v`` with tail ``{v}`` and head set ``N_out(v)`` (Mule et al., App. D.5). This
module rebuilds the hypergraph from the *same* directed edges in two other ways, so the
lifting can be varied while features, labels and splits stay fixed:

* ``2uniform`` -- every directed edge ``u -> v`` is its own hyperedge, tail ``{u}``,
  head ``{v}``. The hypergraph *is* the digraph: no higher-order grouping at all.
* ``2hop``     -- one hyperedge per node ``v`` with tail ``{v}`` and head set
  ``N_out(v) | N_out(N_out(v))`` minus ``v``: larger hyperedges than the default.

``default`` returns the data untouched. The directed edges are read back from the
lifted incidence (``tail -> head`` for every tail/head pair of a hyperedge), which for
the default lifting is exactly the original edge list with self-loops removed -- the
loaders drop those before lifting.

Incidence conventions match ``data_utils_direction``: ``edge_index[0]`` is the node,
``edge_index[1]`` the hyperedge (``0..E-1``), ``edge_weight`` is ``-1`` for tails and
``+1`` for heads, sorted by (node, hyperedge).
"""

import numpy as np
import scipy.sparse as sp
import torch

LIFTINGS = ("default", "2uniform", "2hop")


def directed_edges(edge_index, edge_weight):
    """Recover the directed edges ``(src, dst)`` encoded by a lifted hypergraph.

    Args:
        edge_index: ``[2, K]`` (node, hyperedge) incidences.
        edge_weight: ``[K]``; negative = tail, non-negative = head.

    Returns:
        ``(src, dst)`` int64 numpy arrays, deduplicated, without self-loops.
    """
    nodes = edge_index[0].cpu().numpy()
    edges = edge_index[1].cpu().numpy()
    w = edge_weight.cpu().numpy()
    num_e = int(edges.max()) + 1 if edges.size else 0
    num_n = int(nodes.max()) + 1 if nodes.size else 0
    tail = w < 0
    # Tail and head incidence matrices T, H [E, N]; T^T H puts a 1 at (u, v) for every
    # tail u and head v that share a hyperedge.
    t_mat = sp.csr_matrix(
        (np.ones(tail.sum()), (edges[tail], nodes[tail])), shape=(num_e, num_n)
    )
    h_mat = sp.csr_matrix(
        (np.ones((~tail).sum()), (edges[~tail], nodes[~tail])), shape=(num_e, num_n)
    )
    adj = (t_mat.T @ h_mat).tocoo()
    keep = adj.row != adj.col
    return adj.row[keep].astype(np.int64), adj.col[keep].astype(np.int64)


def _incidence_from_hyperedges(tails, heads, num_nodes):
    """Build sorted ``(edge_index, edge_weight)`` from per-hyperedge tail/head lists.

    ``tails`` and ``heads`` are aligned lists of 1-D int arrays. A node that is both a
    tail and a head of the same hyperedge keeps the tail role, matching the loaders.
    """
    rows, cols, vals = [], [], []
    for e, (t, h) in enumerate(zip(tails, heads, strict=True)):
        h = np.setdiff1d(h, t)
        rows.append(t)
        cols.append(np.full(len(t), e))
        vals.append(np.full(len(t), -1.0))
        rows.append(h)
        cols.append(np.full(len(h), e))
        vals.append(np.ones(len(h)))
    node = np.concatenate(rows).astype(np.int64)
    edge = np.concatenate(cols).astype(np.int64)
    weight = np.concatenate(vals).astype(np.float32)
    order = np.lexsort((edge, node))  # primary key node, secondary hyperedge
    edge_index = torch.from_numpy(np.stack([node[order], edge[order]]))
    edge_weight = torch.from_numpy(weight[order])
    assert int(edge_index[0].max()) < num_nodes
    return edge_index, edge_weight


def lift_2uniform(src, dst, num_nodes):
    """One hyperedge per directed edge: tail ``{u}``, head ``{v}``."""
    tails = [np.array([u]) for u in src]
    heads = [np.array([v]) for v in dst]
    return _incidence_from_hyperedges(tails, heads, num_nodes)


def lift_2hop(src, dst, num_nodes):
    """One hyperedge per node with out-edges: tail ``{v}``, heads within two hops."""
    adj = sp.csr_matrix((np.ones(len(src)), (src, dst)), shape=(num_nodes, num_nodes))
    adj.data[:] = 1.0
    reach = adj + adj @ adj
    reach.setdiag(0)
    reach.eliminate_zeros()
    reach = reach.tocsr()
    tails, heads = [], []
    for v in np.flatnonzero(np.diff(reach.indptr)):
        tails.append(np.array([v]))
        heads.append(reach.indices[reach.indptr[v] : reach.indptr[v + 1]])
    return _incidence_from_hyperedges(tails, heads, num_nodes)


def apply_lifting(data, lifting):
    """Rebuild ``data``'s hypergraph with ``lifting``; features/labels/masks kept.

    Args:
        data: A lifted ``torch_geometric`` ``Data`` from ``get_data``.
        lifting: One of ``LIFTINGS``.

    Returns:
        ``data`` (modified in place for non-default liftings).
    """
    if lifting not in LIFTINGS:
        raise ValueError(f"--lifting must be one of {LIFTINGS}, got {lifting!r}")
    if lifting == "default":
        return data
    num_nodes = int(data.num_nodes)
    src, dst = directed_edges(data.edge_index, data.edge_weight)
    if src.size == 0:
        raise ValueError("cannot re-lift: the hypergraph encodes no directed edge")
    if lifting == "2uniform":
        edge_index, edge_weight = lift_2uniform(src, dst, num_nodes)
    else:
        edge_index, edge_weight = lift_2hop(src, dst, num_nodes)
    data.edge_index = edge_index
    data.edge_weight = edge_weight
    data.num_hyperedges = int(edge_index[1].max()) + 1
    return data


def lifting_stats(data):
    """Size summary of a lifted hypergraph, for logs and the additional-experiment tables."""
    e_idx = data.edge_index[1]
    num_e = int(e_idx.max()) + 1
    sizes = torch.bincount(e_idx, minlength=num_e).float()
    return {
        "lift_num_hyperedges": num_e,
        "lift_num_incidences": int(e_idx.numel()),
        "lift_avg_edge_size": float(sizes.mean()),
        "lift_max_edge_size": int(sizes.max()),
    }
