# Modified by the OmniSheaf authors from the DSHN code
# (https://github.com/EmaMule/DirectionalSheafHypergraphs, Apache License 2.0); see NOTICE.
# Based on the Sheaf Hypergraph Networks code of Duta et al. (2023):
# https://github.com/IuliaDuta/sheaf_HNN
import torch

import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn.conv import MessagePassing

import math 

from torch_scatter import scatter, scatter_mean, scatter_add, scatter_sum
from torch_geometric.utils import softmax
import torch_sparse

from models.sheaf_utils.directed_sheaf_builders import DirectedSheafBuilderDiag, DirectedSheafBuilderOrtho, DirectedSheafBuilderGeneral

from models.sheaf_utils.directed_sheaf_layers import DirectedHyperDiffusionDiagSheafConv, DirectedHyperDiffusionGeneralSheafConv, DirectedHyperDiffusionOrthoSheafConv

from models.complex_utils.complex_operators import complex_elu_layer, complex_dropout, complex_relu_layer
from models.complex_utils.complex_linear import RealLinear

from models.mlp import MLP

import numpy as np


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

def encode_directionality(edge_weight, q):
    phase = complex_phase(q)
    print(phase)
    ew = edge_weight.float()
    mask_p = (ew ==  1)
    mask_n = (ew == -1)
    ones = torch.ones_like(ew, dtype=torch.complex64)
    phs  = torch.full_like(ew, phase, dtype=torch.complex64)
    complex_weights = torch.where(
        mask_p, ones,
        torch.where(mask_n, phs, ew.to(torch.complex64))
    )
    return complex_weights

class SheafGeDi(nn.Module):
    """
        This is a Hypergraph Sheaf Model with 
        the dxd blocks in H_BIG associated to each pair (node, hyperedge)
        being **diagonal**
    """
    def __init__(self, num_features, num_classes, edge_weights, q, args, sheaf_type):
        super(SheafGeDi, self).__init__()
        assert edge_weights is not None, "Edge weights must be provided for SheafGeDi model."

        self.num_layers = args.sheaf_num_layers
        self.dropout = args.dropout  # Note that default is 0.6
        self.num_features = num_features
        self.MLP_hidden = args.MLP_hidden 
        self.d = args.d  # dimension of the stalks
        self.init_hedge = args.init_hedge # how to initialise hyperedge attributes: avg or rand
        self.norm_type = args.sheaf_normtype #type of laplacian normalisation degree_norm or block_norm
        self.act = args.sheaf_act # type of nonlinearity used when predicting the dxd blocks
        self.left_proj = args.sheaf_left_proj # multiply with (I x W_1) to the left
        self.args = args
        self.light = args.light
        self.norm = args.AllSet_input_norm
        self.dynamic_sheaf = args.dynamic_sheaf # if True, theb sheaf changes from one layer to another
        self.elementwise_affine = args.elementwise_affine
        self.edge_weights = encode_directionality(edge_weights, q)
        self.q = q
        self.residual = args.residual
        self.add_identity = args.add_identity

        self.hyperedge_attr = None
        if args.cuda in [0, 1]:
            self.device = torch.device('cuda:'+str(args.cuda)
                              if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device('cpu')

        self.lin = RealLinear(in_features=self.num_features, out_features=self.MLP_hidden*self.d, bias=False, norm=False, elementwise_affine=self.elementwise_affine)

        if sheaf_type == 'DiagSheafs':
            ModelSheaf, ModelConv = DirectedSheafBuilderDiag, DirectedHyperDiffusionDiagSheafConv
        elif sheaf_type == 'OrthoSheafs':
            ModelSheaf, ModelConv = DirectedSheafBuilderOrtho, DirectedHyperDiffusionOrthoSheafConv
        elif sheaf_type == 'GeneralSheafs':
            ModelSheaf, ModelConv = DirectedSheafBuilderGeneral, DirectedHyperDiffusionGeneralSheafConv
        else:
            # Note: I removed LowRank
            raise ValueError(f"Unknown sheaf type: {sheaf_type}")

        self.convs = nn.ModuleList()
        # Model to generate the reduction maps
        self.sheaf_builder = nn.ModuleList()

        for i in range(self.num_layers):
            if i == 0 or self.dynamic_sheaf:
                self.sheaf_builder.append(ModelSheaf(args))
            # Sheaf Diffusion layers
            self.convs.append(ModelConv(in_channels=self.MLP_hidden, out_channels=self.MLP_hidden, d=self.d, device=self.device, 
                                        norm_type=self.norm_type, left_proj=self.left_proj, edge_weights = self.edge_weights,
                                        norm = self.norm, residual=self.residual,
                                        elementwise_affine=self.elementwise_affine,
                                        build_laplacian = True if i==0 or self.dynamic_sheaf else False,
                                        light=self.light, add_identity=self.add_identity
                                        ))
        

        self.Classifier = MLP(in_channels=2*args.MLP_hidden*self.d,
            hidden_channels=args.Classifier_hidden,
            out_channels=num_classes,
            num_layers=args.Classifier_num_layers,
            dropout=args.dropout,
            Normalization=args.normalization,
            InputNorm=False)

        
        self.relu = complex_relu_layer()

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for sheaf_builder in self.sheaf_builder:
            sheaf_builder.reset_parameters()

        self.lin.reset_parameters()
        #self.Conv.reset_parameters()
        self.Classifier.reset_parameters()
        #self.norm_in.reset_parameters()


    def init_hyperedge_attr(self, init_type, num_edges=None, x=None, hyperedge_index=None):
        if init_type == 'rand':
            rand = torch.randn(num_edges, self.num_features, device=self.device, dtype = torch.complex64)
            return rand
        elif init_type == 'avg':
            idx, edge = hyperedge_index
            real_mean = scatter_mean(x.real[idx], edge, dim=0, dim_size=num_edges)
            imag_mean = scatter_mean(x.imag[idx], edge, dim=0, dim_size=num_edges)
            return torch.complex(real_mean, imag_mean)
        else:
            raise ValueError(f"Unknown init hyperedge type: {init_type}")

    def forward(self, data, reduce_matrix = None):
        x_real = data.x
        x_img  = data.x.clone().detach()
        #x_img = torch.zeros_like(x_real, device=x_real.device)
        x = torch.complex(x_real, x_img)
        edge_index = data.edge_index # extracted from forward --> look into it
        num_nodes = data.x.shape[0] #data.edge_index[0].max().item() + 1
        num_edges = data.edge_index[1].max().item() + 1

        #if we are at the first epoch, initialise the attribute, otherwise use the previous ones
        if self.hyperedge_attr is None:
            self.hyperedge_attr = self.init_hyperedge_attr(self.init_hedge, num_edges=num_edges, x=x, hyperedge_index=edge_index)

        # project node features
        x = self.lin(x)

        x = x.view((num_nodes*self.d, self.MLP_hidden)) # (N * d) x num_features

        # project hyperedge features
        hyperedge_attr = self.lin(self.hyperedge_attr)
        hyperedge_attr = hyperedge_attr.view((hyperedge_attr.shape[0]*self.d, self.MLP_hidden))

        L = None
        for i, conv in enumerate(self.convs):
            # infer the sheaf as a sparse incidence matrix Nd x Ed, with each block being diagonal
            if i == 0 or self.dynamic_sheaf:
                h_sheaf_index, h_sheaf_attributes = self.sheaf_builder[i](x, hyperedge_attr, edge_index)
            
            L, x = conv(x = x, hyperedge_index=h_sheaf_index, alpha=h_sheaf_attributes, num_nodes=num_nodes, num_edges=num_edges, prebuilt_laplacian=L)

            if i < self.num_layers - 1:
                x = self.relu(x)
                x = complex_dropout(x, p=self.dropout, training=self.training)


        x = x.view(num_nodes, self.MLP_hidden * self.d)
        x = torch.cat((x.real, x.imag), dim=-1)  # [N, 2*M*d]

        if reduce_matrix is not None:
            H = reduce_matrix
            x = torch.sparse.mm(H.t(), x)  # [E, C]
        
        x = self.Classifier(x)


        return x