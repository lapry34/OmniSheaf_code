# Modified by the OmniSheaf authors from the DSHN code
# (https://github.com/EmaMule/DirectionalSheafHypergraphs, Apache License 2.0); see NOTICE.
import math
import torch
import torch.nn as nn
from torch import Tensor
#from torch.nn import Linear
from torch_scatter import scatter_add
import torch_sparse

from models.sheaf_utils.utils import sparse_diagonal, generate_indices_general, batched_sym_matrix_pow
from models.complex_utils.complex_operators import complex_dropout

from models.complex_utils.complex_sparse import cspspmm, cs_spmm, spspmm, spmm
from models.complex_utils.complex_norm import normalisation_matrices_complex, normalisation_matrices_real

from models.complex_utils.complex_linear import RealLinear

from torch.nn import Parameter
from torch_geometric.nn.inits import zeros

import torch
from torch import Tensor
from typing import Tuple

import torch
import torch_sparse

class DirectedHyperDiffusionDiagSheafConv(nn.Module):
    def __init__(self,
        in_channels: int,
        out_channels: int,
        d: int,
        device: torch.device,
        norm_type: str = 'degree_norm',
        left_proj: bool = False,
        edge_weights: Tensor = None,
        norm = True,
        residual = True,
        bias = True,
        elementwise_affine: bool = True,
        build_laplacian = True,
        light = False,
        add_identity = True
    ):
        assert edge_weights is not None, "Must supply per-edge complex weights!"
        super().__init__()
        self.d = d
        self.device = device
        self.norm_type = norm_type
        self.left_proj = left_proj
        self.edge_weights = edge_weights
        self.residual = residual
        self.norm = norm
        self.build_laplacian = build_laplacian
        self.light = light
        self.add_identity = add_identity

        if left_proj:
            self.lin_left = RealLinear(d, d, bias=False, norm = self.norm, elementwise_affine=elementwise_affine)
        self.lin = RealLinear(in_channels, out_channels, bias=False, norm = self.norm, elementwise_affine=elementwise_affine) # is this better than the complex case? I don't believe so

        # embed directionality into alpha --> Leverage edge weights
        w = self.edge_weights
        self.w_block = w.repeat_interleave(self.d)   # shape [num_edges * d]

        if bias:
            self.bias = Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)


    def reset_parameters(self):
        zeros(self.bias)
        if self.left_proj:
            self.lin_left.reset_parameters()
        self.lin.reset_parameters()

    def forward(self,
        x: Tensor,
        hyperedge_index: Tensor,
        alpha: Tensor,
        num_nodes: int,
        num_edges: int,
        prebuilt_laplacian
    ) -> Tensor:

        # residual
        data_x = x

        if self.left_proj:
            x = x.t().reshape(-1, self.d)
            x = self.lin_left(x)
            x = x.view(-1, num_nodes*self.d).t()

        x = self.lin(x)

        if self.build_laplacian:

            directed_alpha = alpha * self.w_block # following the idea of GeDi we build complex-valued restriction maps from real-valued alpha

            D_vec, B_vec = normalisation_matrices_complex(
                directed_alpha, hyperedge_index, num_nodes, num_edges, self.d, self.norm_type, add_identity=self.add_identity)
            H = torch.sparse_coo_tensor(
                hyperedge_index, directed_alpha,
                (num_nodes*self.d, num_edges*self.d),
                device=self.device
            ).coalesce()

            # transpose
            H_t = torch.sparse_coo_tensor(
                hyperedge_index.flip(0), directed_alpha.conj(), # compute conj to build hermitian
                (num_edges*self.d, num_nodes*self.d),
                device=self.device
            ).coalesce()

            # Build sparse diagonals -- > valid only for diagonal case
            D_inv = sparse_diagonal(D_vec, (num_nodes*self.d, num_nodes*self.d)).coalesce()
            B_inv = sparse_diagonal(B_vec, (num_edges*self.d, num_edges*self.d)).coalesce()

            # If symmetric norm, fold D_inv into H_t
            if self.norm_type.startswith('sym_'):
                idx, vals = cspspmm(
                    H_t.indices(), H_t.values(),
                    D_inv.indices(), D_inv.values(),
                    H_t.size(0), H_t.size(1), D_inv.size(1),
                    light=self.light
                )
                H_t = torch.sparse_coo_tensor(idx, vals, H_t.size(),
                                            device=self.device).coalesce()

            # Chain three complex spspmm calls
            # M1 = H @ B_inv
            idx1, val1 = cspspmm(
                H.indices(), H.values(),
                B_inv.indices(), B_inv.values(),
                H.size(0), H.size(1), B_inv.size(1),
                light=self.light
            )
            
            # M2 = M1 @ H_t
            idx2, val2 = cspspmm(
                idx1, val1,
                H_t.indices(), H_t.values(),
                H.size(0), B_inv.size(1), H_t.size(1),
                light=self.light
            )

            # Q  = D_inv @ M2
            idx3, val3 = cspspmm(
                D_inv.indices(), D_inv.values(),
                idx2, val2,
                D_inv.size(0), D_inv.size(1), H_t.size(1),
                light=self.light
            )

            Q = torch.sparse_coo_tensor(
                idx3, val3,
                (num_nodes*self.d, num_nodes*self.d),
                dtype=val3.dtype, device=self.device
            ).coalesce()


            # final diffusion operator is I - (I - Q) = Q
            L = Q
            L = L.coalesce()

        else:
            assert prebuilt_laplacian is not None, "Must provide prebuilt Laplacian if build_laplacian is False"
            #print("employing prebuilt!")
            L = prebuilt_laplacian

        # now apply the Laplacian rather than Q
        out = cs_spmm(
            L.indices(), L.values(),
            L.size(0),   L.size(1),
            x)
        
        if self.residual:
            out = out + data_x
        
        if self.bias is not None: # doing like GeDi
            bias = torch.complex(self.bias, self.bias)
            out = out + bias
        
        return L, out

class DirectedHyperDiffusionOrthoSheafConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 d: int, device: torch.device,
                 norm_type: str = 'degree_norm',
                 left_proj: bool = False,
                 edge_weights: Tensor = None,
                 norm = True,
                 residual = True,
                 bias = True,
                 elementwise_affine: bool = True,
                 build_laplacian = True,
                 light = False,
                 add_identity = True
                 ):
        super().__init__()
        assert edge_weights is not None, "Must supply per-edge complex weights!"
        
        if norm_type == 'block_norm':
            norm_type = 'degree_norm'
        elif norm_type == 'sym_block_norm':
            norm_type = 'sym_degree_norm'

        self.d            = d
        self.device       = device
        self.norm_type    = norm_type
        self.left_proj    = left_proj
        self.edge_weights = edge_weights
        self.norm = norm
        self.residual = residual
        self.elementwise_affine = elementwise_affine
        self.build_laplacian = build_laplacian
        self.light = light
        self.add_identity = add_identity

        if left_proj:
            self.lin_left = RealLinear(d, d, bias=False, norm = self.norm, elementwise_affine=elementwise_affine)
        self.lin = RealLinear(in_channels, out_channels, bias=False, norm = self.norm, elementwise_affine = elementwise_affine) # is this better than the complex case? I don't believe so

        # kronecker product over the block matrices
        self.w_block = self.edge_weights.repeat_interleave(self.d * self.d)

        if bias:
            self.bias = Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)


    def reset_parameters(self):
        zeros(self.bias)
        if self.left_proj:
            self.lin_left.reset_parameters()
        self.lin.reset_parameters()

    def forward(self, x: Tensor, hyperedge_index: Tensor,
                alpha: Tensor, num_nodes: int, num_edges: int, 
                prebuilt_laplacian) -> Tensor:
                
        # residual
        data_x = x
        # optional left-projection
        if self.left_proj:
            x = x.t().reshape(-1, self.d)
            x = self.lin_left(x)
            x = x.view(-1, num_nodes * self.d).t()

        # channel mixing
        x = self.lin(x)

        if self.build_laplacian:

            directed_alpha = alpha * self.w_block # encode directionality

            # get normalization vectors
            D_inv, B_inv = normalisation_matrices_complex(
                directed_alpha, hyperedge_index, num_nodes, num_edges,
                self.d, self.norm_type)

            # build incidence from complex
            H = torch.sparse_coo_tensor(
                hyperedge_index, directed_alpha,
                (num_nodes*self.d, num_edges*self.d),
                device=self.device
            ).coalesce()

            H_t = torch.sparse_coo_tensor(
                hyperedge_index.flip(0),
                directed_alpha.conj(), # conj to build hermitian
                (num_edges*self.d, num_nodes*self.d),
                device=self.device
            ).coalesce()

            # lift to diagonal sparse normalization matrices
            B_inv = sparse_diagonal(
                B_inv, (num_edges*self.d, num_edges*self.d)
            ).coalesce()
            D_inv = sparse_diagonal(
                D_inv, (num_nodes*self.d, num_nodes*self.d)
            ).coalesce()

            if self.norm_type.startswith('sym_'):
                idx, vals = cspspmm(
                    H_t.indices(), H_t.values(),
                    D_inv.indices(), D_inv.values(),
                    H_t.size(0), H_t.size(1), D_inv.size(1),
                    light=self.light
                )
                H_t = torch.sparse_coo_tensor(idx, vals, H_t.size(),
                                            device=self.device).coalesce()
                
            idx, vals = cspspmm(
                B_inv.indices(), B_inv.values(),
                H_t.indices(),   H_t.values(),
                B_inv.size(0), B_inv.size(1), H_t.size(1),
                light=self.light
            )

            idx, vals = cspspmm(
                H.indices(), H.values(),
                idx,         vals,
                H.size(0), H.size(1), H_t.size(1),
                light=self.light
            )

            idx, vals = cspspmm(
                D_inv.indices(), D_inv.values(),
                idx,            vals,
                D_inv.size(0), D_inv.size(1), H_t.size(1),
                light=self.light
            )

            # assemble Laplacian and propagate
            Q = torch.sparse_coo_tensor(
                idx, vals,
                (num_nodes*self.d, num_nodes*self.d),
                dtype=vals.dtype, device=self.device
            ).coalesce()

            # final diffusion operator is I - (I - Q) = Q
            L = Q
            L = L.coalesce()
        else:
            assert prebuilt_laplacian is not None, "Must provide prebuilt Laplacian if build_laplacian is False"
            L = prebuilt_laplacian

        # now apply the Laplacian rather than Q
        out = cs_spmm(
            L.indices(), L.values(),
            L.size(0),   L.size(1),
            x)
        
        if self.residual:
            out = out + data_x
         
        if self.bias is not None: # doing like GeDi
            bias = torch.complex(self.bias, self.bias)
            out = out + bias


        return L, out

class DirectedHyperDiffusionGeneralSheafConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 d: int, device: torch.device,
                 norm_type: str = 'degree_norm',
                 left_proj: bool = False,
                 edge_weights: Tensor = None,
                 norm = True,
                 residual = True,
                 bias = True,
                 elementwise_affine: bool = True,
                 build_laplacian = True,
                 light = False,
                 add_identity = True
                 ):
        super().__init__()
        assert edge_weights is not None, "Must supply per-edge complex weights!"

        self.d            = d
        self.device       = device
        self.norm_type    = norm_type
        self.left_proj    = left_proj
        self.edge_weights = edge_weights
        self.norm = norm
        self.residual = residual
        self.build_laplacian = build_laplacian
        self.light = light
        self.add_identity = add_identity

        if left_proj:
            self.lin_left = RealLinear(d, d, bias=False, norm = self.norm, elementwise_affine=elementwise_affine)
        self.lin = RealLinear(in_channels, out_channels, bias=False, norm = self.norm, elementwise_affine=elementwise_affine) # is this better than the complex case? I don't believe so

        # kronecker product over the block matrices
        self.w_block = self.edge_weights.repeat_interleave(self.d * self.d)

        if bias:
            self.bias = Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
        
    def normalise(self, alpha: Tensor, hyperedge_index: Tensor, num_nodes: int) -> Tensor:
        # index correspond to the small matrix
        row_small = hyperedge_index[0].view(-1, self.d, self.d)[:, 0, 0] // self.d
        alpha_1 = alpha.reshape(row_small.shape[0], self.d, self.d)

        to_be_inv_nodes = torch.bmm(alpha_1, alpha_1.conj().permute(0, 2, 1))  # [E, d, d]
        to_be_inv_nodes = scatter_add(to_be_inv_nodes, row_small, dim=0, dim_size=num_nodes)  # [N, d, d]

        # Add identity matrix to each block --> stability (similar to GeDi and the original Sheaf Diffusion)
        eye = torch.eye(self.d, device=to_be_inv_nodes.device, dtype=to_be_inv_nodes.dtype).unsqueeze(0)  # [1, d, d]
        to_be_inv_nodes = to_be_inv_nodes + eye  # broadcasting: [N, d, d] + [1, d, d]

        power = -0.5 if self.norm_type == 'sym_block_norm' else -1.0
        d_sqrt_inv_nodes = batched_sym_matrix_pow(to_be_inv_nodes, power).detach() # detach is needed? I don't think so

        return d_sqrt_inv_nodes

        
    def reset_parameters(self):
        zeros(self.bias)
        if self.left_proj:
            self.lin_left.reset_parameters()
        self.lin.reset_parameters()

    def forward(self, x: Tensor, hyperedge_index: Tensor,
                alpha: Tensor, num_nodes: int, num_edges: int,
                prebuilt_laplacian) -> Tensor:

        # residual
        data_x = x

        if self.left_proj:
            x = x.t().reshape(-1, self.d)
            x = self.lin_left(x)
            x = x.view(-1, num_nodes * self.d).t()

        x = self.lin(x)

        if self.build_laplacian:

            directed_alpha = alpha * self.w_block

            # get normalization vectors
            D_vec, B_vec = normalisation_matrices_complex(
                directed_alpha, hyperedge_index, num_nodes, num_edges,
                self.d, self.norm_type, add_identity=self.add_identity)

            H = torch.sparse_coo_tensor(
                hyperedge_index, directed_alpha,
                (num_nodes*self.d, num_edges*self.d),
                device=self.device
            ).coalesce()
            H_t = torch.sparse_coo_tensor(
                hyperedge_index.flip(0),
                directed_alpha.conj(),
                (num_edges*self.d, num_nodes*self.d),
                device=self.device
            ).coalesce()

            # if the normalization is "spectral", nothing changes
            if self.norm_type in ('degree_norm','sym_degree_norm'):
                D_inv = sparse_diagonal(D_vec,
                        (num_nodes*self.d, num_nodes*self.d)
                        ).coalesce()
            else:
                # if the normalization is "block_norm" or "sym_block_norm", we need to compute the D_inv differently --> we require a power of a real matrix
                D_blocks = self.normalise(directed_alpha, hyperedge_index, num_nodes) # detach - creava problemi
                assert torch.all(torch.isfinite(D_blocks))
                idx_D = generate_indices_general(
                            torch.stack([torch.arange(num_nodes),
                                            torch.arange(num_nodes)],dim=0), self.d).to(self.device)  # [2, num_nodes*d]
                
                D_inv = torch.sparse_coo_tensor(
                            idx_D,
                            D_blocks.reshape(-1),
                            (num_nodes*self.d, num_nodes*self.d),
                            device=self.device
                        ).coalesce() # this is the matrix to "apply"
            
            # B_inv is always a diagonal matrix, so we can use the sparse diagonal
            B_inv = sparse_diagonal(B_vec,
                    (num_edges*self.d, num_edges*self.d)
                ).coalesce()

            if self.norm_type.startswith('sym_'):
                idx, vals = cspspmm(
                    H_t.indices(), H_t.values(),
                    D_inv.indices(), D_inv.values(),
                    H_t.size(0), H_t.size(1), D_inv.size(1),
                    light=self.light
                )
                H_t = torch.sparse_coo_tensor(idx, vals, H_t.size(),
                                            device=self.device).coalesce()
            
            
            idx, vals = cspspmm(B_inv.indices(), B_inv.values(), H_t.indices(), H_t.values(), B_inv.size(0), B_inv.size(1), H_t.size(1), light=self.light)
            idx, vals = cspspmm(H.indices(), H.values(), idx, vals, H.size(0), H.size(1), H_t.size(1), light=self.light)
            idx, vals = cspspmm(D_inv.indices(), D_inv.values(),idx,vals, D_inv.size(0), D_inv.size(1), H_t.size(1), light=self.light)

            # assemble Laplacian and propagate
            Q = torch.sparse_coo_tensor(
                idx, vals,
                (num_nodes*self.d, num_nodes*self.d),
                dtype=vals.dtype, device=self.device
            ).coalesce()

            # final diffusion operator is I - (I - Q) = Q
            L = Q
            L = L.coalesce()
        else:
            assert prebuilt_laplacian is not None, "Must provide prebuilt Laplacian if build_laplacian is False"
            L = prebuilt_laplacian

        # now apply the Laplacian rather than Q
        out = cs_spmm(
            L.indices(), L.values(),
            L.size(0),   L.size(1),
            x)
        
        if self.residual:
            out = out + data_x
  
        if self.bias is not None: # doing like GeDi
            bias = torch.complex(self.bias, self.bias)
            out = out + bias

        return L, out