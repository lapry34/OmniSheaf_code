import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
import torch.nn.functional as F
from models.mlp import MLP

# original baseline: link prediction for directed hyperedges
class DHGNN(nn.Module):
    def __init__(self, nums, norm_L, args):
        super(DHGNN,self).__init__()
        self.nums=nums
        self.norm_L=norm_L
        self.device = args.device
        self.emb_size = args.embed_size

        self.node_dropout = args.node_dropout[0]
        self.mess_dropout = args.mess_dropout

        self.layers = eval(args.layer_size)
        self.weight_dict,self.embedding_dict = self.init_weight()
        self.norm_L = torch.tensor(norm_L.todense(),dtype=torch.float32).to(self.device)
        self.sparse_norm_adj = self._convert_sp_mat_to_sp_tensor(norm_L).to(self.device)


    def init_weight(self):
        # xavier init
        initializer = nn.init.xavier_uniform_

        embedding_dict = nn.ParameterDict({
            'emb': nn.Parameter(initializer(torch.empty(self.nums,
                                                 self.emb_size)))
        })
        weight_dict = nn.ParameterDict()
        layers = [self.emb_size] + self.layers
        for k in range(len(self.layers)):
            weight_dict.update({'W_gc_%d'%k: nn.Parameter(initializer(torch.empty(layers[k],
                                                                      layers[k+1])))})
            weight_dict.update({'b_gc_%d'%k: nn.Parameter(initializer(torch.empty(1, layers[k+1])))})

        return  weight_dict,embedding_dict
    def _convert_sp_mat_to_sp_tensor(self, X):
        coo = X.tocoo()
        i = torch.LongTensor([coo.row, coo.col])
        v = torch.from_numpy(coo.data).float()
        return torch.sparse.FloatTensor(i, v, coo.shape)
    def sparse_dropout(self, x, rate, noise_shape):
        random_tensor = 1 - rate
        random_tensor += torch.rand(noise_shape).to(x.device)
        dropout_mask = torch.floor(random_tensor).type(torch.bool)
        i = x._indices()
        v = x._values()

        i = i[:, dropout_mask]
        v = v[dropout_mask]

        out = torch.sparse.FloatTensor(i, v, x.shape).to(x.device)
        return out * (1. / (1 - rate))

    def rating(self, i_embeddings, pos_i_embeddings):
        return torch.matmul(i_embeddings, pos_i_embeddings.t())

    def forward(self, drop_flag=True):

        A_hat = self.sparse_dropout(self.sparse_norm_adj,
                                    self.node_dropout,
                                    self.sparse_norm_adj._nnz()) if drop_flag else self.sparse_norm_adj

        ego_embeddings = self.embedding_dict['emb']

        all_embeddings = [ego_embeddings]

        for k in range(len(self.layers)):
            side_embeddings = torch.sparse.mm(A_hat, ego_embeddings)  # L* embddding

            sum_embeddings = torch.matmul(side_embeddings, self.weight_dict['W_gc_%d' % k]) \
                             + self.weight_dict['b_gc_%d' % k]

            ego_embeddings = sum_embeddings

            # message dropout.
            ego_embeddings = nn.Dropout(self.mess_dropout[k])(ego_embeddings)

            # normalize the distribution of embeddings.
            norm_embeddings = F.normalize(ego_embeddings, p=2, dim=1)

            all_embeddings += [norm_embeddings]  # embedding

        all_embeddings = torch.cat(all_embeddings, 1)

        i_g_embeddings = all_embeddings

        return i_g_embeddings


# this are utility functions to compute the laplacian
# from scipy.sparse import coo_matrix
# def compute_approx_laplacian(N, H_head, H_tail, alpha=0.1):
#     n1 = np.sum(H_head, axis=1)
#     n2 = np.sum(H_tail, axis=0)
#     print(n1, n2)
    
#     print(H_tail.shape)
#     print(H_head.shape)

#     D_e_head = np.sum(H_head, axis=0)
#     D_e_tail = np.sum(H_tail, axis=0)

#     D_v_head = np.sum(H_head, axis=1)
#     D_v_tail = np.sum(H_tail, axis=1)

#     print(D_v_tail.shape)
#     print(D_e_tail.shape)
#     print(D_v_head, D_e_head, D_v_tail, D_e_tail)

#     # D_e_tail = np.mat(np.diag(np.power(D_e_tail, -1)))
#     # D_v_head = np.mat(np.diag(np.power(D_v_head, -1)))
#     D_e_head = np.mat(np.diag(np.power(D_e_head, -1)))
#     D_v_tail = np.mat(np.diag(np.power(D_v_tail, -1)))

#     D_e_head[np.isinf(D_e_head)]=0

#     # W = np.ones(N)
#     # W = np.mat(np.diag(W))
#     H_head = np.mat(H_head)
#     H_tail = np.mat(H_tail)
#     H_head = H_head.T

#     print('h_tail', H_tail)
#     print('h_head', H_head)
#     print('dd_head', D_e_head)
#     print('dv,_tail', D_v_tail)

#     #P = D_v_tail * H_tail * W * D_e_head * H_head
#     P = D_v_tail * H_tail * D_e_head * H_head

#     P[np.isnan(P)] = 0



#     p_v = np.zeros([N + 1, N + 1])

#     p_v[0:N, 0:N] = (1 - alpha) * P
#     p_v[N, 0:N] = 1.0 / N
#     p_v[0:N, N] = alpha
#     p_v[N, N] = 0.0
#     print(np.sum(p_v, axis=1))

#     print('p_v:', p_v)

#     eig_value, left_vector = np.linalg.eig(p_v)
#     left_vector = left_vector.real
#     ind = np.argsort(eig_value)
#     pi = left_vector[:, ind[-1]]  # choose the largest eig vector
#     print('pi:', pi)
#     print('max', np.argmax(eig_value))
#     print(ind[-1])

#     pi = pi[0:N]

#     pi = pi / pi.sum()

#     p1 = np.diag(np.power(pi, 0.5))
#     p2 = np.diag(np.power(pi, -0.5))

#     PT = P.T
#     I = np.diag(np.eye(N))

#     G = p1 * P * p2 + p2 * PT * p1

#     print('G', G)

#     L = 0.5 * G

#     L[np.isnan(L)] = 0


#     deg = np.sum(L, axis=0)

#     deg = deg.A
#     deg = deg.squeeze()


#     deg1 = np.diag(np.power(deg, -0.5))
#     deg2 = np.diag(np.power(deg, 0.5))

#     deg1[deg1 == float('inf')] = 0
#     L = deg1 * L * deg1
#     L[np.isnan(L)] = 0
#     print('L', L)

#     return coo_matrix(L)
#     #return L

import torch

import torch

def compute_approx_laplacian(
    N,
    H_head,
    H_tail,
    alpha=0.1,
    device="cpu",
):
    """
    Eigenvalue-based computation of the directed hypergraph Laplacian.

    Args:
      N (int): number of nodes
      H_head, H_tail: numpy arrays [N, E]
      alpha (float): teleportation probability
      device (str): "cpu" or "cuda"

    Returns:
      torch.sparse.FloatTensor Laplacian [N, N]
    """

    # --- convert to torch ---
    H_head = torch.tensor(H_head, dtype=torch.float32, device=device)
    H_tail = torch.tensor(H_tail, dtype=torch.float32, device=device)

    # --- degrees ---
    D_e_head = H_head.sum(0)        # [E]
    D_v_tail = H_tail.sum(1)        # [N]

    D_e_head_inv = torch.where(D_e_head > 0, 1.0 / D_e_head, torch.zeros_like(D_e_head))
    D_v_tail_inv = torch.where(D_v_tail > 0, 1.0 / D_v_tail, torch.zeros_like(D_v_tail))

    # --- transition matrix ---
    P = (
        torch.diag(D_v_tail_inv)
        @ H_tail
        @ torch.diag(D_e_head_inv)
        @ H_head.T
    )  # [N, N]

    # --- PageRank operator ---
    ones = torch.ones((N, N), device=device) / N
    M = (1 - alpha) * P.T + alpha * ones

    # --- dominant eigenvector (like NumPy version) ---
    eigvals, eigvecs = torch.linalg.eig(M)
    eigvals = eigvals.real
    eigvecs = eigvecs.real

    # Sort eigenvalues, pick the largest
    idx = torch.argsort(eigvals)
    pi = eigvecs[:, idx[-1]]  # eigenvector corresponding to largest eigenvalue

    # optional: restrict to first N entries (like NumPy snippet)
    pi = pi[:N]

    # normalize
    pi = pi / pi.sum()

    # --- sanity checks ---
    print("sum(pi):", pi.sum().item())
    err = torch.norm(pi - (M @ pi), p=1)
    print("stationarity error:", err.item())

    # --- build Laplacian ---
    p1 = torch.diag(torch.sqrt(pi))
    p2 = torch.diag(1.0 / torch.sqrt(pi))

    G = p1 @ P @ p2 + p2 @ P.T @ p1
    L = 0.5 * G

    deg = L.sum(1)
    deg_inv_sqrt = torch.where(deg > 0, 1.0 / torch.sqrt(deg), torch.zeros_like(deg))
    D_inv_sqrt = torch.diag(deg_inv_sqrt)
    L = D_inv_sqrt @ L @ D_inv_sqrt

    idx = L.nonzero(as_tuple=False).T
    vals = L[idx[0], idx[1]]
    L_sparse = torch.sparse.FloatTensor(
        idx, vals, torch.Size([N, N])
    ).coalesce()

    return L_sparse


# utility to build incidence matrices from edge_index and edge_weights
import numpy as np
import torch
from scipy.sparse import coo_matrix

def build_incidence_matrices(edge_index: torch.Tensor,
                              edge_weights: torch.Tensor,
                              num_nodes: int):
    """
    Construct H_tail and H_head (NumPy dense arrays, shape = [num_nodes, num_hyperedges])
    from a bipartite edge_index and signed edge_weights.
      - edge_index[0] are node ids in [0, num_nodes-1]
      - edge_index[1] are hyperedge ids (either 0..E-1 or shifted by +num_nodes)
      - edge_weights < 0 => tail incidence, > 0 => head incidence
    """
    # to CPU NumPy
    ei = edge_index.detach().cpu().long()
    ew = edge_weights.detach().cpu().numpy()

    row = ei[0].numpy()            # node ids
    col = ei[1].numpy()            # hyperedge ids

    # number of hyperedges (columns)
    size_col = int(col.max() + 1)

    # masks
    tail_mask = ew < 0
    head_mask = ew > 0

    # Tail incidence
    if tail_mask.any() and size_col > 0:
        H_tail = coo_matrix(
            (np.ones(tail_mask.sum(), dtype=np.float32),
             (row[tail_mask], col[tail_mask])),
            shape=(num_nodes, size_col),
            dtype=np.float32
        ).tocsr().A  # dense NumPy
        print("H_tail created with shape:", H_tail.shape)
    else:
        H_tail = np.zeros((num_nodes, size_col), dtype=np.float32)

    # Head incidence
    if head_mask.any() and size_col > 0:
        H_head = coo_matrix(
            (np.ones(head_mask.sum(), dtype=np.float32),
             (row[head_mask], col[head_mask])),
            shape=(num_nodes, size_col),
            dtype=np.float32
        ).tocsr().A  # dense NumPy
        print("H_head created with shape:", H_head.shape)
    else:
        H_head = np.zeros((num_nodes, size_col), dtype=np.float32)

    return H_tail, H_head

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.sparse import coo_matrix, issparse

class DHGNN_new(nn.Module):
    def __init__(self, in_feats, num_nodes, num_edges, edge_index, edge_weights, n_classes, args):
        super(DHGNN_new, self).__init__()
        self.device = torch.device(f"cuda:{getattr(args, 'cuda', 0)}") if torch.cuda.is_available() else torch.device("cpu")

        self.in_feats   = int(in_feats)
        self.num_nodes  = int(num_nodes)
        self.n_classes  = int(n_classes)

        self.node_dropout = float(args.dropout)
        self.layer_size   = int(args.MLP_hidden)
        self.num_layers   = int(args.All_num_layers)
        self.layers       = [self.layer_size for _ in range(self.num_layers)]
        self.mess_dropout = [float(args.dropout) for _ in range(self.num_layers)]

        H_tail, H_head = build_incidence_matrices(edge_index, edge_weights, self.num_nodes)

        self.norm_L = compute_approx_laplacian(self.num_nodes, H_head, H_tail, alpha=0.1, device = self.device)

        self.Classifier_hidden = args.Classifier_hidden
        self.Classifier_num_layers = args.Classifier_num_layers
        self.dropout = args.dropout
        self.normalization = args.normalization

        #self.sparse_norm_adj = self._to_torch_sparse(self.norm_L).to(self.device)
        self.sparse_norm_adj = self.norm_L.to(self.device)
        self.embedding = nn.Parameter(torch.empty(self.num_nodes, self.in_feats))
        self.weight_dict, self.bias_dict, self.classifier = self.init_weight()
        self.reset_parameters()

    def init_weight(self):
        initializer = nn.init.xavier_uniform_

        weight_dict = nn.ParameterDict()
        bias_dict   = nn.ParameterDict()

        dims = [self.in_feats] + self.layers
        for k in range(len(self.layers)):
            weight_dict[f"W_gc_{k}"] = nn.Parameter(initializer(torch.empty(dims[k],   dims[k+1])))
            b = nn.Parameter(torch.zeros(1, dims[k+1]))
            bias_dict[f"b_gc_{k}"] = b

        classifier = MLP(in_channels=self.in_feats + sum(self.layers),
            hidden_channels=self.Classifier_hidden,
            out_channels=self.n_classes,
            num_layers=self.Classifier_num_layers,
            dropout=self.dropout,
            Normalization=self.normalization,
            InputNorm=False)
        return weight_dict, bias_dict, classifier

    def reset_parameters(self):
        # embeddings
        nn.init.xavier_uniform_(self.embedding)

        # GCN layers
        for k in range(len(self.layers)):
            nn.init.xavier_uniform_(self.weight_dict[f"W_gc_{k}"])
            nn.init.zeros_(self.bias_dict[f"b_gc_{k}"])

        # classifier
        self.classifier.reset_parameters()

    def _to_torch_sparse(self, X):
        """
        Accepts:
          - scipy.sparse matrix (preferred)
          - numpy ndarray or numpy.matrix (dense)
        Returns:
          torch.sparse.FloatTensor (coalesced)
        """
        if issparse(X):
            coo = X.tocoo()
        else:
            # X is dense numpy (maybe np.matrix). Convert to scipy coo first for sparsification.
            X = np.array(X)  # ensures ndarray (not matrix)
            coo = coo_matrix(X)

        i = torch.tensor([coo.row, coo.col], dtype=torch.long)
        v = torch.tensor(coo.data, dtype=torch.float32)
        return torch.sparse.FloatTensor(i, v, torch.Size(coo.shape)).coalesce()

    def sparse_dropout(self, x, rate, noise_shape=None):
        if rate <= 0.0:
            return x
        x = x.coalesce()
        nnz = x._nnz()
        keep_prob = 1.0 - rate
        mask = (torch.rand(nnz, device=x.device) < keep_prob)
        i = x._indices()[:, mask]
        v = x._values()[mask] / keep_prob
        return torch.sparse.FloatTensor(i, v, x.shape).to(x.device)

    def rating(self, i_embeddings, pos_i_embeddings):
        return torch.matmul(i_embeddings, pos_i_embeddings.t())

    def forward(self, data=None, reduce_matrix = None):
        """
        Returns: logits [N, n_classes]
        Note: `data` is ignored; we use learned node embeddings like the original baseline.
        """
        A_hat = self.sparse_dropout(self.sparse_norm_adj, self.node_dropout) if True else self.sparse_norm_adj

        ego_embeddings = self.embedding.to(self.device)  # [N, in_feats]
        all_embeddings = [ego_embeddings]

        for k in range(len(self.layers)):
            side_embeddings = torch.sparse.mm(A_hat, ego_embeddings)  # [N, d_k]
            sum_embeddings  = side_embeddings @ self.weight_dict[f"W_gc_{k}"] + self.bias_dict[f"b_gc_{k}"]
            ego_embeddings  = nn.Dropout(self.mess_dropout[k])(sum_embeddings)
            norm_embeddings = F.normalize(ego_embeddings, p=2, dim=1)
            all_embeddings += [norm_embeddings]

        x = torch.cat(all_embeddings, dim=1)           # [N, in_feats + sum(layers)]
        if reduce_matrix is not None:
            H = reduce_matrix
            x = torch.sparse.mm(H.t(), x)  # [E, C]
        logits = self.classifier(x)                    # [N, n_classes]
        return logits

from scipy.sparse import coo_matrix, issparse

class DHGNN_feat(nn.Module):
    
    def __init__(self, in_feats, num_nodes, num_edges, edge_index, edge_weights, n_classes, args):
        super(DHGNN_feat, self).__init__()
        self.device = torch.device(f"cuda:{getattr(args, 'cuda', 0)}") if torch.cuda.is_available() else torch.device("cpu")

        # sizes
        self.in_feats   = int(in_feats)     # dim of input features X
        self.num_nodes  = int(num_nodes)
        self.n_classes  = int(n_classes)

        # hyperparams
        self.node_dropout = float(args.dropout)
        self.layer_size   = int(args.MLP_hidden)
        self.num_layers   = int(args.All_num_layers)
        self.layers       = [self.layer_size for _ in range(self.num_layers)]
        self.mess_dropout = [float(args.dropout) for _ in range(self.num_layers)]

        
        H_tail, H_head = build_incidence_matrices(edge_index, edge_weights, self.num_nodes)
        
        self.norm_L = compute_approx_laplacian(self.num_nodes, H_head, H_tail, alpha=0.1, device = self.device)

        self.Classifier_hidden = args.Classifier_hidden
        self.Classifier_num_layers = args.Classifier_num_layers
        self.dropout = args.dropout
        self.normalization = args.normalization

       
        #self.sparse_norm_adj = self._to_torch_sparse(self.norm_L).to(self.device)
        self.sparse_norm_adj = self.norm_L.to(self.device)
        self.weight_dict, self.bias_dict, self.classifier = self.init_weight()
        self.reset_parameters()

    def init_weight(self):
        initializer = nn.init.xavier_uniform_

        weight_dict = nn.ParameterDict()
        bias_dict   = nn.ParameterDict()

        dims = [self.in_feats] + self.layers
        for k in range(len(self.layers)):
            weight_dict[f"W_gc_{k}"] = nn.Parameter(initializer(torch.empty(dims[k],   dims[k+1])))
            bias_dict[f"b_gc_{k}"]   = nn.Parameter(torch.zeros(1, dims[k+1]))  # zero bias

        classifier = MLP(in_channels=self.in_feats + sum(self.layers),
            hidden_channels=self.Classifier_hidden,
            out_channels=self.n_classes,
            num_layers=self.Classifier_num_layers,
            dropout=self.dropout,
            Normalization=self.normalization,
            InputNorm=False)
        return weight_dict, bias_dict, classifier

    def reset_parameters(self):
        for k in range(len(self.layers)):
            nn.init.xavier_uniform_(self.weight_dict[f"W_gc_{k}"])
            nn.init.zeros_(self.bias_dict[f"b_gc_{k}"])
        self.classifier.reset_parameters()

    def _to_torch_sparse(self, X):
        """Accept scipy.sparse or numpy (ndarray/matrix); return torch.sparse (coalesced)."""
        if issparse(X):
            coo = X.tocoo()
        else:
            X = np.array(X)  # force ndarray (not np.matrix)
            coo = coo_matrix(X)
        i = torch.tensor([coo.row, coo.col], dtype=torch.long)
        v = torch.tensor(coo.data, dtype=torch.float32)
        return torch.sparse.FloatTensor(i, v, torch.Size(coo.shape)).coalesce()

    def sparse_dropout(self, x, rate, noise_shape=None):
        if rate <= 0.0:
            return x
        x = x.coalesce()
        nnz = x._nnz()
        keep_prob = 1.0 - rate
        mask = (torch.rand(nnz, device=x.device) < keep_prob)
        i = x._indices()[:, mask]
        v = x._values()[mask] / keep_prob
        return torch.sparse.FloatTensor(i, v, x.shape).to(x.device)

    def rating(self, i_embeddings, pos_i_embeddings):
        return torch.matmul(i_embeddings, pos_i_embeddings.t())

    # ---- forward (uses raw features) ----
    def forward(self, data, reduce_matrix = None):
        """
        data.x: [N, in_feats] dense node features
        returns logits: [N, n_classes]
        """
        X = data.x.to(self.device)  # raw features
        A_hat = self.sparse_dropout(self.sparse_norm_adj, self.node_dropout) if True else self.sparse_norm_adj

        ego = X # start from features
        all_embeddings = [ego]

        for k in range(len(self.layers)):
            side = torch.sparse.mm(A_hat, ego)
            summed = side @ self.weight_dict[f"W_gc_{k}"] + self.bias_dict[f"b_gc_{k}"]
            ego = nn.Dropout(self.mess_dropout[k])(summed)
            norm = F.normalize(ego, p=2, dim=1)
            all_embeddings += [norm]

        x = torch.cat(all_embeddings, dim=1)
        if reduce_matrix is not None:
            H = reduce_matrix
            x = torch.sparse.mm(H.t(), x)  # [E, C]
        logits = self.classifier(x)
        return logits

