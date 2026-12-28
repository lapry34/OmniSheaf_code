import math
from time import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
import numpy as np
from torch.nn import Parameter
# from torch_scatter import scatter_add
# from torch_geometric.nn.conv import MessagePassing
# from torch_geometric.utils import to_undirected, is_undirected
# from torch_geometric.nn.inits import glorot, zeros
from typing import Optional, Union, List, Tuple, Dict, Any, TYPE_CHECKING
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import degree
from torch_geometric.utils import softmax, add_remaining_self_loops

class DiHGAEConvEdge_withoutfts(MessagePassing):
    def __init__(self, out_feats, nums, attention,iterable):
        super().__init__(aggr="add")
        self.attention = attention
        self.iterable = iterable
        self.nums = nums
        self.dropout = nn.Dropout(p=0.2)
        self.leakrelu = nn.LeakyReLU(0.1)
        if self.iterable:
        #可迭代的注意力系数
            self.a = nn.Parameter(torch.ones(size=(out_feats, 1)))
        #不可迭代注意力系数（降维）
        else:
            self.a = torch.ones(size=(out_feats, 1))
        self.x = nn.Parameter(torch.empty(self.nums,out_feats))
        nn.init.xavier_uniform_(self.x)
        nn.init.xavier_uniform_(self.a)

        # self.alpha = torch.nn.Parameter(torch.ones(1))
        # self.beta = torch.nn.Parameter(torch.zeros(1))

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.x)
        nn.init.xavier_uniform_(self.a)

    def forward(self, edge_index):
        edge_index, _ = add_remaining_self_loops(edge_index)
        # 计算 Wh
        x = self.x
        x_edge = 0 * x
        x = torch.vstack((x, x_edge))
        x = self.dropout(x)

        row, col = edge_index

        # 根据超边的度计算注意力权重
        # in_degree = degree(col)
        # out_degree = degree(row)
        # alpha = 1
        # beta = 0
        #
        # in_norm_inv = pow(in_degree, -alpha)
        # out_norm_inv = pow(out_degree, -beta)
        # out_norm = out_norm_inv[row]
        # in_norm = in_norm_inv[col]
        # norm = in_norm * out_norm
        deg = degree(col, x.size(0), dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        # 启动消息传播
        h_prime = self.propagate(edge_index, x=x, norm=norm)
        return h_prime

    def message(self, x_j, edge_index_i, norm):
        if self.attention:
        # 注意力系数计算
            e = torch.matmul(x_j, self.a)
            e = self.leakrelu(e)
            alpha = softmax(e, edge_index_i)
            x_j = x_j * alpha
        x_j = norm.view(-1, 1) * x_j
        return x_j

class DiHGAEConvEdge(MessagePassing):
    def __init__(self, in_feats, out_feats,attention,iterable):
        super().__init__(aggr="add")
        self.attention = attention
        self.iterable = iterable
        self.lin = nn.Linear(in_feats, out_feats, bias = False)
        self.dropout = nn.Dropout(p=0.2)

        if iterable:
            self.a = nn.Parameter(torch.ones(size=(out_feats, 1)))
        else:
            #不可迭代注意力系数（降维）
            self.a = torch.ones(size=(out_feats, 1))

        self.leakrelu = nn.LeakyReLU(0.1)
        nn.init.xavier_uniform_(self.a)
        # self.alpha = torch.nn.Parameter(torch.ones(1))
        # self.beta = torch.nn.Parameter(torch.zeros(1))
    
    def reset_parameters(self):
        self.lin.reset_parameters()
        nn.init.xavier_uniform_(self.a)

    def forward(self, x, edge_index):
        edge_index, _ = add_remaining_self_loops(edge_index)
        # 计算 Wh
        x_edge = 0 * x
        x = torch.vstack((x, x_edge))
        # x = self.dropout(x)
        h = self.lin(x)
        row, col = edge_index

            # 根据超边的度计算注意力权重
            # in_degree = degree(col)
            # out_degree = degree(row)
            #
            # alpha = 1
            # beta = 0
            #
            # in_norm_inv = pow(in_degree, -alpha)
            # out_norm_inv = pow(out_degree, -beta)
            #
            # out_norm = out_norm_inv[row]
            # in_norm = in_norm_inv[col]
            # norm = in_norm * out_norm
        deg = degree(col, x.size(0), dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        # 启动消息传播
        h_prime = self.propagate(edge_index, x=h, norm=norm)
        # h_prime = self.propagate(edge_index, x=h)
        return h_prime

    def message(self, x_j, edge_index_i,norm):
        if self.attention:
            # 注意力系数计算
            e = torch.matmul(x_j, self.a)
            e = self.leakrelu(e)
            alpha = softmax(e, edge_index_i)
            x_j = x_j * alpha
        x_j = norm.view(-1, 1) * x_j
        return x_j

    # def message(self, x_j, norm):
    #     return norm.view(-1, 1) * x_j

class DiHGAEConvNode(MessagePassing):
    def __init__(self,out_feats):
        super().__init__(aggr="add")
        # self.att = nn.Parameter(torch.ones(size=(out_feats, 1)))
        self.leakrelu = nn.LeakyReLU(0.2)
        # nn.init.xavier_uniform_(self.att)
    
    def reset_parameters(self):
        pass

    def forward(self, x, edge_index):
        edge_index, _ = add_remaining_self_loops(edge_index)
        #
        row, col = edge_index
        deg = degree(col, x.size(0), dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        # 启动消息传播
        h_prime = self.propagate(edge_index, x=x, norm=norm)
        # h_prime = self.propagate(edge_index, x=x)
        h_prime = h_prime[:int(h_prime.shape[0]/2),]
        return h_prime

    def message(self, x_j, edge_index_j, norm):
        # e = torch.matmul(x_j, self.att)
        # e = self.leakrelu(e)
        # alpha = softmax(e, edge_index_j)
        # x_j = x_j * alpha
        # print(x_j.shape)
        # x_j has shape [E, out_channels]
        # Step 4: Normalize node features.
        return norm.view(-1, 1) * x_j
        # return x_j

class DiHGAEConvNodeneg(MessagePassing):
    def __init__(self,out_feats):
        super().__init__(aggr="add")
        # self.b = nn.Parameter(torch.ones(size=(out_feats, 1)))
        self.leakrelu = nn.LeakyReLU(0.2)
        # nn.init.xavier_uniform_(self.b)
    
    def reset_parameters(self):
        pass

    def forward(self, x, edge_index):
        edge_index, _ = add_remaining_self_loops(edge_index)
        #
        row, col = edge_index
        deg = degree(col, x.size(0), dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        # 启动消息传播
        h_prime = self.propagate(edge_index, x=x, norm=norm)
        # h_prime = self.propagate(edge_index, x=x)
        h_prime = h_prime[:int(h_prime.shape[0]/2),]
        return h_prime

    def message(self, x_j, edge_index_j, norm):
        # e = torch.matmul(x_j, self.b)
        # e = self.leakrelu(e)
        # alpha = softmax(e, edge_index_j)
        # x_j = x_j * alpha
        # x_j has shape [E, out_channels]
        # Step 4: Normalize node features.
        return norm.view(-1, 1) * x_j
        # return x_j

class DiHGAEConvEdge_classificate(MessagePassing):
    def __init__(self, in_feats, out_feats,attention,iterable):
        super().__init__(aggr="add")
        self.attention = attention
        self.iterable = iterable
        self.lin = nn.Linear(in_feats, out_feats, bias = False)
        self.dropout = nn.Dropout(p=0.9)

        if iterable:
            self.a = nn.Parameter(torch.ones(size=(out_feats, 1)))
        else:
            #不可迭代注意力系数（降维）
            self.a = torch.ones(size=(out_feats, 1))

        self.leakrelu = nn.LeakyReLU(0.2)
        nn.init.xavier_uniform_(self.a)
        # self.alpha = torch.nn.Parameter(torch.ones(1))
        # self.beta = torch.nn.Parameter(torch.zeros(1))
    
    def reset_parameters(self):
        self.lin.reset_parameters()
        nn.init.xavier_uniform_(self.a)

    def forward(self, x, edge_index):
        edge_index, _ = add_remaining_self_loops(edge_index)
        # 计算 Wh
        x_edge = 0 * x
        x = torch.vstack((x, x_edge))
        x = self.dropout(x)
        h = self.lin(x)
        row, col = edge_index

        # 根据超边的度计算注意力权重
        # in_degree = degree(col)
        # out_degree = degree(row)
        #
        # alpha = 1
        # beta = 0
        #
        # in_norm_inv = pow(in_degree, -alpha)
        # out_norm_inv = pow(out_degree, -beta)
        #
        # out_norm = out_norm_inv[row]
        # in_norm = in_norm_inv[col]
        # norm = in_norm * out_norm
        deg = degree(col, x.size(0), dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        # 启动消息传播
        h_prime = self.propagate(edge_index, x=h, norm=norm)
        return h_prime

    def message(self, x_j, edge_index_i, norm):
        if self.attention:
            # 注意力系数计算
            e = torch.matmul(x_j, self.a)
            e = self.leakrelu(e)
            alpha = softmax(e, edge_index_i)
            x_j = x_j * alpha
        x_j = norm.view(-1, 1) * x_j
        return x_j

class DiHGAEConvNode1(MessagePassing):
    def __init__(self):
        super().__init__(aggr="add")

    def forward(self, x, edge_index, para):
        self.para = para
        edge_index, _ = add_remaining_self_loops(edge_index)
        #
        row, col = edge_index
        deg = degree(col, x.size(0), dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        # 启动消息传播
        h_prime = self.propagate(edge_index, x=x, norm=norm)
        h_prime= h_prime[:int(h_prime.shape[0]/2),]
        return h_prime

    def message(self, x_j, norm):
        x_j = torch.vstack((1/2 * x_j[:int(x_j.shape[0]/2),], self.para * x_j[int(x_j.shape[0]/2):,]))
        # x_j has shape [E, out_channels]
        # Step 4: Normalize node features.
        return norm.view(-1, 1) * x_j

class DiHGAEConvNode2(MessagePassing):
    def __init__(self):
        super().__init__(aggr="add")

    def forward(self, x, edge_index, para):
        self.para = para
        edge_index, _ = add_remaining_self_loops(edge_index)
        #
        row, col = edge_index
        deg = degree(col, x.size(0), dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        # 启动消息传播
        h_prime = self.propagate(edge_index, x=x, norm=norm)
        h_prime= h_prime[:int(h_prime.shape[0]/2),]
        return h_prime

    def message(self, x_j, norm):
        x_j = torch.vstack((1/2 * x_j[:int(x_j.shape[0]/2),], (1-self.para) * x_j[int(x_j.shape[0]/2):,]))
        # x_j has shape [E, out_channels]
        # Step 4: Normalize node features.
        return norm.view(-1, 1) * x_j

# the model for node classification with features
class DirectedHGAE_classificate_feat(torch.nn.Module):
    def __init__(self, in_fts, nums, edge_index, edge_weight, nclass, args):
        super(DirectedHGAE_classificate_feat, self).__init__()
        # utility to convert bipartite directed hypergraphs representation to directed edges
        #edge_index = directed_graph_from_bipartite(edge_index, roles = edge_weight, num_nodes=nums, remove_self_loops=True, coalesce=True, device=edge_index.device)
        in_feats = in_fts
        self.nclass = nclass
        if torch.cuda.is_available():
            self.device = torch.device(f"cuda:{args.cuda}")
        else:
            self.device = torch.device("cpu")

        self.nums = nums
        self.B_Agree = True
        self.B_Broad = True
        attention = True
        iterable = True

        self.dropout = nn.Dropout(args.dropout)
        out_feats = args.MLP_hidden
        self.lin = nn.Linear(out_feats, self.nclass, bias=True)
        self.conv1 = DiHGAEConvEdge_classificate(in_feats=in_feats, out_feats=out_feats, attention=attention, iterable=iterable)
        # self.conv1 = DiHGAEConvEdge_withoutfts(in_feats=in_feats, out_feats=out_feats,nums = self.nums)
        self.conv2 = DiHGAEConvNode(out_feats=nclass)
        # self.conv3 = DiHGAEConvNode()
        # self.conv3 = DiHGAEConvEdge(in_feats=hidden_feats, out_feats=hidden_feats)
        # self.conv4 = DiHGAEConvNode(in_feats=hidden_feats, out_feats=out_feats)

        #超边至右侧顶点
        self.edge_index_hypergraph = []
        self.edge_index_hypergraph.append([x for x in range(nums, 2 * nums)])
        self.edge_index_hypergraph.append([x for x in range(0, nums)])
        self.edge_index_hypergraph = np.array(self.edge_index_hypergraph)

        #左侧顶点至超边
        # self.edge_index_nodetoedge = edge_index
        # self.edge_index_nodetoedge = np.array(self.edge_index_nodetoedge)
        # self.edge_index_nodetoedge[1] = self.edge_index_nodetoedge[1] + self.nums
        self.edge_index_nodetoedge = edge_index.detach().cpu().numpy()
        self.edge_index_nodetoedge[1] += self.nums
        self.edge_index_nodetoedge = np.array(self.edge_index_nodetoedge, dtype=np.int64)


        if self.B_Agree:
            # 添加右侧顶点（可注释）
            self.edgetoedge = self.edge_index_hypergraph.tolist()
            self.edgetoedge[0], self.edgetoedge[1] = self.edgetoedge[1], self.edgetoedge[0]
            self.edgetoedge = np.array(self.edgetoedge)
            self.edge_index_nodetoedge = np.concatenate((self.edge_index_nodetoedge, self.edgetoedge), axis=1)

        #超边至左侧顶点
        self.edge_index_edgetonode = self.edge_index_nodetoedge.tolist()
        self.edge_index_edgetonode[0], self.edge_index_edgetonode[1] = self.edge_index_edgetonode[1], self.edge_index_edgetonode[0]
        self.edge_index_edgetonode = np.array(self.edge_index_edgetonode)

        self.edge_index_nodetoedge = torch.tensor(self.edge_index_nodetoedge, dtype=torch.int64, device=self.device)
        self.edge_index_edgetonode = torch.tensor(self.edge_index_edgetonode, dtype=torch.int64, device=self.device)
        self.edge_index_hypergraph = torch.tensor(self.edge_index_hypergraph, dtype=torch.int64, device=self.device)

        self.alpha = torch.nn.Parameter((torch.FloatTensor([1.0])).to(self.device))
        # self.beta = torch.nn.Parameter((torch.FloatTensor([1.0])).to(self.device))

    def reset_parameters(self):
        self.lin.reset_parameters()
        self.alpha.data.fill_(1.0)
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()
        # self.conv3.reset_parameters()
        # self.conv4.reset_parameters()

    def forward(self, data):
        # 顶点信息传播至超边
        x = self.conv1(data.x, self.edge_index_nodetoedge)
        #x =  self.conv1(self.edge_index_nodetoedge)
        # 超边信息传播至顶点
        # x = F.dropout(x, p=0.5, training=self.training)
        x_1 = self.conv2(x, self.edge_index_hypergraph)
        x_2 = self.conv2(x, self.edge_index_edgetonode)


        if self.B_Broad:
            x = self.alpha * x_1 + x_2
        else:
            x = x_1
            # x = x_2
        x = self.dropout(x)
        x = self.lin(x)
        return x

    def rating(self, u_g_embeddings, pos_i_g_embeddings):
        return torch.matmul(u_g_embeddings, pos_i_g_embeddings.t())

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
    else:
        H_head = np.zeros((num_nodes, size_col), dtype=np.float32)

    return H_tail, H_head

# the model for node classification without features
class DirectedHGAE_classificate_new(torch.nn.Module):
    def __init__(self, in_fts, nums, edge_index, edge_weight, nclass, args):
        super(DirectedHGAE_classificate_new, self).__init__()
        # utility to convert bipartite directed hypergraphs representation to directed edges
        #edge_index = directed_graph_from_bipartite(edge_index, roles = edge_weight, num_nodes=nums, remove_self_loops=True, coalesce=True, device=edge_index.device)
        H_head, H_tail = build_incidence_matrices(edge_index, edge_weight, nums)
        in_feats = in_fts
        self.nclass = nclass
        if torch.cuda.is_available():
            self.device = torch.device(f"cuda:{args.cuda}")
        else:
            self.device = torch.device("cpu")

        self.nums = nums
        self.B_Agree = True
        self.B_Broad = True
        attention = True
        iterable = True

        self.dropout = nn.Dropout(args.dropout)
        out_feats = args.MLP_hidden
        self.lin = nn.Linear(out_feats, self.nclass, bias=True)
        #self.conv1 = DiHGAEConvEdge_classificate(in_feats=in_feats, out_feats=out_feats, attention=attention, iterable=iterable)
        self.conv1 = DiHGAEConvEdge_withoutfts(out_feats=out_feats, nums = self.nums, attention=attention, iterable=iterable)
        self.conv2 = DiHGAEConvNode(out_feats=nclass)
        # self.conv3 = DiHGAEConvNode()
        # self.conv3 = DiHGAEConvEdge(in_feats=hidden_feats, out_feats=hidden_feats)
        # self.conv4 = DiHGAEConvNode(in_feats=hidden_feats, out_feats=out_feats)

        #超边至右侧顶点
        # self.edge_index_hypergraph = []
        # self.edge_index_hypergraph.append([x for x in range(nums, 2 * nums)])
        # self.edge_index_hypergraph.append([x for x in range(0, nums)])
        # self.edge_index_hypergraph = np.array(self.edge_index_hypergraph)
        self.edge_index_hypergraph = edge_index.detach().cpu().numpy()

        #左侧顶点至超边
        # self.edge_index_nodetoedge = edge_index
        # self.edge_index_nodetoedge = np.array(self.edge_index_nodetoedge)
        # self.edge_index_nodetoedge[1] = self.edge_index_nodetoedge[1] + self.nums
        self.edge_index_nodetoedge = H_tail
        #self.edge_index_nodetoedge[1] += self.nums
        #self.edge_index_nodetoedge = np.array(self.edge_index_nodetoedge, dtype=np.int64)


        if self.B_Agree:
            # 添加右侧顶点（可注释）
            self.edgetoedge = self.edge_index_hypergraph.tolist()
            self.edgetoedge[0], self.edgetoedge[1] = self.edgetoedge[1], self.edgetoedge[0]
            self.edgetoedge = np.array(self.edgetoedge)
            self.edge_index_nodetoedge = np.concatenate((self.edge_index_nodetoedge, self.edgetoedge), axis=1)

        #超边至左侧顶点
        self.edge_index_edgetonode = self.edge_index_nodetoedge.tolist()
        self.edge_index_edgetonode[0],self.edge_index_edgetonode[1] = self.edge_index_edgetonode[1],self.edge_index_edgetonode[0]
        self.edge_index_edgetonode = np.array(self.edge_index_edgetonode)

        self.edge_index_nodetoedge = torch.tensor(self.edge_index_nodetoedge, dtype=torch.int64, device=self.device)
        self.edge_index_edgetonode = torch.tensor(self.edge_index_edgetonode, dtype=torch.int64, device=self.device)
        self.edge_index_hypergraph = torch.tensor(self.edge_index_hypergraph, dtype=torch.int64, device=self.device)

        self.alpha = torch.nn.Parameter((torch.FloatTensor([1.0])).to(self.device))
        # self.beta = torch.nn.Parameter((torch.FloatTensor([1.0])).to(self.device))

    def reset_parameters(self):
        self.lin.reset_parameters()
        self.alpha.data.fill_(1.0)
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()
        # self.conv3.reset_parameters()
        # self.conv4.reset_parameters()

    def forward(self, data):
        # 顶点信息传播至超边
        #x = self.conv1(data.x, self.edge_index_nodetoedge)
        x =  self.conv1(self.edge_index_nodetoedge)
        # 超边信息传播至顶点
        # x = F.dropout(x, p=0.5, training=self.training)
        x_1 = self.conv2(x, self.edge_index_hypergraph)
        x_2 = self.conv2(x, self.edge_index_edgetonode)


        if self.B_Broad:
            x = self.alpha * x_1 + x_2
        else:
            x = x_1
            # x = x_2
        x = self.dropout(x)
        x = self.lin(x)
        return x

    def rating(self, u_g_embeddings, pos_i_g_embeddings):
        return torch.matmul(u_g_embeddings, pos_i_g_embeddings.t())