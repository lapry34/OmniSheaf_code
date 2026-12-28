import torch
from torch_scatter import scatter_add
from torch import Tensor

# Normalization for complex sheaf weights
def normalisation_matrices_complex(alpha: Tensor, hyperedge_index: Tensor,
                                   num_nodes: int, num_edges: int, d: int,
                                   norm_type: str = 'degree_norm',
                                   add_identity: bool = True):
    ones = torch.ones(hyperedge_index.size(1), device=alpha.device)
    if norm_type in ('degree_norm', 'sym_degree_norm'):
        D = scatter_add(ones, hyperedge_index[0], dim=0, dim_size=num_nodes * d)
        B = scatter_add(ones, hyperedge_index[1], dim=0, dim_size=num_edges * d)
        if add_identity:
            D = D + 1.0
        D = D.pow(-1 if norm_type == 'degree_norm' else -0.5)
        B = B.pow(-1)
    else:
        mag = (alpha * alpha.conj()).real  # magnitude of complex weights --> valid only in the diag case
        D = scatter_add(mag, hyperedge_index[0], dim=0, dim_size=num_nodes * d)
        B = scatter_add(ones, hyperedge_index[1], dim=0, dim_size=num_edges * d)

        exp = -1.0 if norm_type == 'block_norm' else -0.5

        if add_identity:
            D = D + 1.0  # augment with identity (per feature dimension)

        eps = 1e-6
        D = D.clamp(min=eps).pow(exp)
        B = B.clamp(min=eps).pow(-1.0)

    D[~torch.isfinite(D)] = 0
    B[~torch.isfinite(B)] = 0
    
    return D, B

def normalisation_matrices_real(alpha: Tensor, hyperedge_index: Tensor,
                                num_nodes: int, num_edges: int, d: int,
                                norm_type: str = 'degree_norm',
                                add_identity: bool = True):
    """
    Real-valued alternative to `normalisation_matrices_complex`.
    Assumes alpha is real; for the diagonal (sheaf) case, the block norm
    uses alpha^2 to aggregate node degrees.
    """
    device = alpha.device
    ones = torch.ones(hyperedge_index.size(1), device=device)

    if norm_type in ('degree_norm', 'sym_degree_norm'):
        # degree-style: count incidences
        D = scatter_add(ones, hyperedge_index[0], dim=0, dim_size=num_nodes * d)
        B = scatter_add(ones, hyperedge_index[1], dim=0, dim_size=num_edges * d)

        if add_identity:
            D = D + 1.0

        D = D.pow(-1.0 if norm_type == 'degree_norm' else -0.5)
        B = B.pow(-1.0)

    else:
        # block norm variants: accumulate squared restriction magnitudes per node
        # (diag sheaf => |alpha|^2 == alpha**2 for real alpha)
        mag = alpha * alpha  # alpha**2, stays real and nonnegative
        D = scatter_add(mag, hyperedge_index[0], dim=0, dim_size=num_nodes * d)
        B = scatter_add(ones, hyperedge_index[1], dim=0, dim_size=num_edges * d)

        exp = -1.0 if norm_type == 'block_norm' else -0.5

        if add_identity:
            D = D + 1.0

        D = D.pow(exp)
        B = B.pow(-1.0)

    # clean up nans/infs
    D[~torch.isfinite(D)] = 0
    B[~torch.isfinite(B)] = 0

    # Assert: there must be some non-zero values
    assert torch.count_nonzero(D) > 0, "normalisation_matrices_real: D has no non-zero entries"
    assert torch.count_nonzero(B) > 0, "normalisation_matrices_real: B has no non-zero entries"

    return D, B

