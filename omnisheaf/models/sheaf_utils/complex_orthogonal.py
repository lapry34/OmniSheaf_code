# Modified by the OmniSheaf authors from the DSHN code
# (https://github.com/EmaMule/DirectionalSheafHypergraphs, Apache License 2.0); see NOTICE.
import torch
from torch import nn
# this is a complex unitary matrix parametrization --> no householder because it does not work for complex matrices
# no clear advantage implementation-wise compared to general or diagonal but still good to have

class ComplexOrthogonal(nn.Module):
    """
    Builds dxd complex-orthogonal (unitary) matrices M such that
        M @ M.conj().transpose(-2, -1) = I

    Supported orthogonal_maps:
      - 'matrix_exp': expm(A), A = P - P^H (skew-Hermitian)
      - 'cayley': (I - A/2)^{-1}(I + A/2)
      - 'householder': direct Householder reflections via torch.linalg.householder_product

    """
    def __init__(self, d: int, orthogonal_map: str = 'matrix_exp'):
        super().__init__()
        orthogonal_maps = ['matrix_exp', 'cayley', 'householder']
        if orthogonal_map not in orthogonal_maps:
            raise ValueError(f"orthogonal_map must be one of {orthogonal_maps}")
        self.d = d
        self.orthogonal_map = orthogonal_map
        # indices for strict lower (offset=-1) and lower+diag (offset=0)
        self.tril_strict = torch.tril_indices(d, d, offset=-1)
        self.tril_lo = torch.tril_indices(d, d, offset=0)
        self.n_strict = d*(d-1)//2
        self.n_lo = d*(d+1)//2

    def forward(self, P: torch.Tensor) -> torch.Tensor:
        assert torch.is_complex(P), "Expected complex input"
        batch = P.shape[0]

        # Build full Pmat
        if P.ndim == 2 and P.shape[1] == self.n_strict:
            Pmat = P.new_zeros(batch, self.d, self.d)
            Pmat[:, self.tril_strict[0], self.tril_strict[1]] = P
        elif P.ndim == 2 and P.shape[1] == self.n_lo:
            Pmat = P.new_zeros(batch, self.d, self.d)
            Pmat[:, self.tril_lo[0], self.tril_lo[1]] = P
        elif P.ndim == 3 and P.shape[1:] == (self.d, self.d):
            Pmat = P
        else:
            raise ValueError(
                f"For '{self.orthogonal_map}', expected shapes (batch,{self.n_strict}), "
                f"(batch,{self.n_lo}), or (batch,{self.d},{self.d}), got {tuple(P.shape)}"
            )

        if self.orthogonal_map == 'householder':
            eye = torch.eye(self.d, dtype=Pmat.dtype, device=Pmat.device)
            A = Pmat.tril(diagonal=-1) + eye.unsqueeze(0)
            v_norm_sq = (A.conj() * A).sum(dim=1)
            tau = 2.0 / v_norm_sq
            Q = torch.linalg.householder_product(A, tau)
            return Q

        # For matrix_exp and cayley, form skew-Hermitian generator
        A = Pmat - Pmat.conj().transpose(-2, -1)
        if self.orthogonal_map == 'matrix_exp':
            return torch.linalg.matrix_exp(A)
        if self.orthogonal_map == 'cayley':
            I = torch.eye(self.d, dtype=A.dtype, device=A.device)
            I = I.unsqueeze(0).expand(batch, -1, -1)
            return torch.linalg.solve(I - 0.5 * A, I + 0.5 * A)

        # Should not reach here
        raise RuntimeError(f"Unknown orthogonal_map '{self.orthogonal_map}'")
