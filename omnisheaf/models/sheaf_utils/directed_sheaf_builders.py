# Modified by the OmniSheaf authors from the DSHN code
# (https://github.com/EmaMule/DirectionalSheafHypergraphs, Apache License 2.0); see NOTICE.
# Based on the Sheaf Hypergraph Networks code of Duta et al. (2023):
# https://github.com/IuliaDuta/sheaf_HNN
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter, scatter_mean, scatter_add
from models.sheaf_utils.real_orthogonal import Orthogonal
import numpy as np

from models.complex_utils.complex_linear import RealLinear
from models.complex_utils.complex_operators import complex_dropout
from models.complex_utils.normalized_linear import Linear

from models.complex_utils.complex_operators import complex_relu_layer, complex_elu_layer, complex_tanh_layer, complex_dropout, complex_sigmoid_layer

class DirectedSheafBuilderBase(nn.Module):
    """
    Base class providing common predict-block variants (no activation).
    """
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.d = args.d
        self.dropout = args.dropout
        self.sheaf_dropout = args.sheaf_dropout
        self.special_head = args.sheaf_special_head
        self.prediction_type = args.sheaf_pred_block
        self.MLP_hidden = args.MLP_hidden
        self.norm = args.AllSet_input_norm
        self.shared_weights = args.shared_weights
        self.sheaf_act = self.args.sheaf_act

    def _predict_var1(self, x, e, hyperedge_index, lin):
        row, col = hyperedge_index
        xs = torch.index_select(x, 0, row)
        xs = torch.cat([xs.real, xs.imag], dim=-1)
        es = torch.index_select(e, 0, col)
        es = torch.cat([es.real, es.imag], dim=-1)

        out = lin(torch.cat([xs, es], dim=-1))

        if self.sheaf_act == "sigmoid":
            return F.sigmoid(out)
        elif self.sheaf_act == "tanh":
            return F.tanh(out)
        elif self.sheaf_act == "relu":
            return F.relu(out)
        else:
            return out

    def _predict_var2(self, x, hyperedge_index, lin):
        row, col = hyperedge_index
        device = x.device
        m = int(col.max().item()) + 1
        count = scatter_add(torch.ones(col.size(0), device=device), col, dim=0, dim_size=m)
        summed = scatter_add(x[row], col, dim=0, dim_size=m)
        e = summed / count.unsqueeze(-1)
        xs = x[row]
        es = e[col]
        xs_cat = torch.cat([xs.real, xs.imag], dim=-1)
        es_cat = torch.cat([es.real, es.imag], dim=-1)

        out = lin(torch.cat([xs_cat, es_cat], dim=-1))

        if self.sheaf_act == "sigmoid":
            return F.sigmoid(out)
        elif self.sheaf_act == "tanh":
            return F.tanh(out)
        elif self.sheaf_act == "relu":
            return F.relu(out)
        else:
            return out


    def _predict_var3(self, x, hyperedge_index, lin1, lin2):
        row, col = hyperedge_index

        xs = torch.index_select(x, 0, row)

        x_e = lin2(x)
        #x_e = x

        m = int(col.max().item()) + 1
        e = scatter_add(x_e[row], col, dim=0, dim_size=m)
        es = torch.index_select(e, 0, col)

        xs = torch.cat([xs.real, xs.imag], dim=-1)
        es = torch.cat([es.real, es.imag], dim=-1)

        features = torch.cat([xs, es], dim=-1)
        #out = lin1(features)
        out = lin1(features)

        if self.sheaf_act == "sigmoid":
            return F.sigmoid(out)
        elif self.sheaf_act == "tanh":
            return F.tanh(out)
        elif self.sheaf_act == "relu":
            return F.relu(out)
        else:
            return out

class DirectedSheafBuilderDiag(DirectedSheafBuilderBase):
    def __init__(self, args):
        super().__init__(args)
        self.sheaf_lin = Linear(4*self.MLP_hidden, self.d, bias=False, norm=False) # the norm seem to be very bad
        if self.prediction_type == 'MLP_var3':
            # is this the right choice?
            #self.sheaf_lin2 = ComplexLinear(self.MLP_hidden, self.MLP_hidden, bias=False, shared_weights=self.shared_weights, norm = self.norm)
            self.sheaf_lin2 = RealLinear(self.MLP_hidden, self.MLP_hidden, bias=False, norm=False)
    def reset_parameters(self):
        self.sheaf_lin.reset_parameters()
        if hasattr(self, 'sheaf_lin2'): self.sheaf_lin2.reset_parameters()

    def forward(self, x, e, hyperedge_index):
        N = x.size(0)//self.d
        E = hyperedge_index[1].max().item()+1
        x = x.view(N, self.d, -1).mean(1)
        e = e.view(E, self.d, -1).mean(1)
        # print("x is", x)
        # print("e is", e)
        if self.prediction_type == 'MLP_var1':
            h = self._predict_var1(x, e, hyperedge_index, self.sheaf_lin)
        elif self.prediction_type == 'MLP_var2':
            h = self._predict_var2(x, hyperedge_index, self.sheaf_lin)
        else:
            h = self._predict_var3(x, hyperedge_index, self.sheaf_lin, self.sheaf_lin2)
        
        if self.sheaf_dropout: # must retry
            h = complex_dropout(h, p=self.dropout, training=self.training)
        
        if self.special_head: # must try
            mask = torch.tensor([1]*(self.d-1)+[0], device=h.device)
            sp = torch.tensor([0]*(self.d-1)+[1], device=h.device)
            h = h*mask + sp
                  
        h_sheaf_attributes = h.reshape(-1) #(d*K)

        d_range = torch.arange(self.d, device=x.device).view(1,-1,1).repeat(2,1,1) #2xdx1
        hyperedge_index = hyperedge_index.unsqueeze(1) #2x1xK
        hyperedge_index = self.d * hyperedge_index + d_range #2xdxK
        hyperedge_index = hyperedge_index.permute(0,2,1).reshape(2,-1) #2x(d*K)
        h_sheaf_index = hyperedge_index

        #the resulting (index, values) pair correspond to the diagonal of each block sub-matrix
        return h_sheaf_index, h_sheaf_attributes

class DirectedSheafBuilderOrtho(DirectedSheafBuilderBase):
    def __init__(self, args):
        super().__init__(args)
        assert args.orthogonal_map in ['householder', 'cayley', 'matrix_exp'], \
            f"Error: {args.orthogonal_map} not recognized"
        if args.orthogonal_map == 'householder':
            assert args.d > 1, "Householder map requires d > 1"
        
        self.orthogonal_map = args.orthogonal_map
        param_counts = {
            'matrix_exp':   self.d * (self.d + 1) // 2,  # lower+diag
            'cayley':       self.d * (self.d + 1) // 2,
            'householder':  self.d * (self.d - 1) // 2,  # strict lower triangle
        }
        self.orth_transform = Orthogonal(d=self.d, orthogonal_map = self.orthogonal_map)
        self.orth_lin = Linear(4*self.MLP_hidden, param_counts[self.orthogonal_map], bias=False, norm = False)

        if self.prediction_type == 'MLP_var3':
            # is this the right choice?
            #self.orth_lin2 = ComplexLinear(self.MLP_hidden, self.MLP_hidden, bias=False, shared_weights=self.shared_weights, norm = self.norm)
            self.orth_lin2 = RealLinear(self.MLP_hidden, self.MLP_hidden, bias=False, norm = False)

    def reset_parameters(self):
        self.orth_lin.reset_parameters()
        if hasattr(self, 'orth_lin2'): self.orth_lin2.reset_parameters()

    def forward(self, x, e, hyperedge_index):
        N = x.size(0)//self.d
        E = hyperedge_index[1].max().item()+1
        x = x.view(N, self.d, -1).mean(1)
        e = e.view(E, self.d, -1).mean(1)

        if self.prediction_type == 'MLP_var1':
            h_orth_sheaf = self._predict_var1(x, e, hyperedge_index, self.orth_lin)
        elif self.prediction_type == 'MLP_var2':
            h_orth_sheaf = self._predict_var2(x, hyperedge_index, self.orth_lin)
        else:
            h_orth_sheaf = self._predict_var3(x, hyperedge_index, self.orth_lin, self.orth_lin2)
        
        h_orth_sheaf = self.orth_transform(h_orth_sheaf) # transform to orthogonal matrix

        if self.sheaf_dropout:
            h_orth_sheaf = F.dropout(h_orth_sheaf, p=self.dropout, training=self.training)
        
        if self.special_head:
            #add a head having just 1 on the diagonal. this should be similar to the normal hypergraph conv
            new_head_mask = np.ones((self.d, self.d))
            new_head_mask[:,-1] = np.zeros((self.d))
            new_head_mask[-1,:] = np.zeros((self.d))
            new_head = np.zeros((self.d, self.d))
            new_head[-1,-1] = 1
            h_orth_sheaf = h_orth_sheaf * torch.tensor(new_head_mask, device=x.device) + torch.tensor(new_head, device=x.device)
            h_orth_sheaf = h_orth_sheaf.float()
        
        d_range = torch.arange(self.d, device=x.device)
        d_range_edges = d_range.repeat(self.d).view(-1,1) #0,1..d,0,1..d..   d*d elems
        d_range_nodes = d_range.repeat_interleave(self.d).view(-1,1) #0,0..0,1,1..1..d,d..d  d*d elems
        hyperedge_index = hyperedge_index.unsqueeze(1) 

        hyperedge_index_0 = self.d * hyperedge_index[0] + d_range_nodes
        hyperedge_index_0 = hyperedge_index_0.permute((1,0)).reshape(1,-1)
        hyperedge_index_1 = self.d * hyperedge_index[1] + d_range_edges
        hyperedge_index_1 = hyperedge_index_1.permute((1,0)).reshape(1,-1)
        h_orth_sheaf_index = torch.concat((hyperedge_index_0, hyperedge_index_1), 0)
        h_orth_sheaf_attributes = h_orth_sheaf.reshape(-1)

        return h_orth_sheaf_index, h_orth_sheaf_attributes

class DirectedSheafBuilderGeneral(DirectedSheafBuilderBase):
    def __init__(self, args):
        super().__init__(args)
        
        self.general_sheaf_lin = Linear(4*self.MLP_hidden,
                                           self.d*self.d,
                                           bias=False, norm = False)

        if self.prediction_type == 'MLP_var3':
            self.general_sheaf_lin2 = RealLinear(self.MLP_hidden, self.MLP_hidden, bias=False, norm = False)

    def reset_parameters(self):
        self.general_sheaf_lin.reset_parameters()
        if hasattr(self, 'general_sheaf_lin2'):
            self.general_sheaf_lin2.reset_parameters()

    def forward(self, x, e, hyperedge_index):

        N = x.size(0)//self.d
        E = hyperedge_index[1].max().item()+1
        x = x.view(N, self.d, -1).mean(1)
        e = e.view(E, self.d, -1).mean(1)

        if self.prediction_type == 'MLP_var1':
            h_general_sheaf = self._predict_var1(x, e, hyperedge_index, self.general_sheaf_lin)
        elif self.prediction_type == 'MLP_var2':
            h_general_sheaf = self._predict_var2(x, hyperedge_index, self.general_sheaf_lin)
        elif self.prediction_type == 'MLP_var3':
            h_general_sheaf = self._predict_var3(x, hyperedge_index, self.general_sheaf_lin, self.general_sheaf_lin2)
        else:
            raise ValueError(f"Error: {self.prediction_type} not recognized")

        if self.sheaf_dropout:
            h_general_sheaf = F.dropout(h_general_sheaf, p=self.dropout, training=self.training)

        d_range = torch.arange(self.d, device=x.device)
        d_range_edges = d_range.repeat(self.d).view(-1,1) #0,1..d,0,1..d..   d*d elems
        d_range_nodes = d_range.repeat_interleave(self.d).view(-1,1) #0,0..0,1,1..1..d,d..d  d*d elems
        hyperedge_index = hyperedge_index.unsqueeze(1) 

        hyperedge_index_0 = self.d * hyperedge_index[0] + d_range_nodes
        hyperedge_index_0 = hyperedge_index_0.permute((1,0)).reshape(1,-1)
        hyperedge_index_1 = self.d * hyperedge_index[1] + d_range_edges
        hyperedge_index_1 = hyperedge_index_1.permute((1,0)).reshape(1,-1)
        h_general_sheaf_index = torch.concat((hyperedge_index_0, hyperedge_index_1), 0)
        h_general_sheaf_attributes = h_general_sheaf.reshape(-1)
        
        #create the big matrix from the dxd blocks  
        return h_general_sheaf_index, h_general_sheaf_attributes
