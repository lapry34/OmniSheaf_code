# Modified by the OmniSheaf authors from the DSHN code
# (https://github.com/EmaMule/DirectionalSheafHypergraphs, Apache License 2.0); see NOTICE.
import math
import torch
import torch.nn as nn
from torch.nn import init
from typing import Union, List

class ComplexLayerNorm(nn.Module):
    def __init__(
        self,
        normalized_shape: Union[int, List[int], torch.Size],
        eps: float = 1e-5,
        elementwise_affine: bool = True,
    ):
        super().__init__()

        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        elif isinstance(normalized_shape, list):
            normalized_shape = tuple(normalized_shape)
        elif isinstance(normalized_shape, torch.Size):
            normalized_shape = tuple(normalized_shape)
        else:
            raise TypeError("Invalid normalized_shape type")

        self.normalized_shape = normalized_shape
        self.eps = eps
        self.elementwise_affine = elementwise_affine

        if elementwise_affine:
            shape = (2, 2) + self.normalized_shape  # [2, 2, D]
            self.weight = nn.Parameter(torch.ones(shape))
            self.bias = nn.Parameter(torch.zeros((2,) + self.normalized_shape))  # [2, D]
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.elementwise_affine:
            eye = torch.eye(2).reshape(2, 2, 1)
            self.weight.data.copy_(0.70710678 * eye.expand_as(self.weight))
            init.zeros_(self.bias)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        orig_shape = input.shape
        d = input.size(-1)

        x = input.view(-1, d)  # [B, D]
        
        x_r, x_i = x.real, x.imag
        x_stack = torch.stack([x_r, x_i], dim=0)  # [2, B, D]

        # Mean and center
        mean = x_stack.mean(dim=1, keepdim=True)  # [2, 1, D]
        x_centered = x_stack - mean               # [2, B, D]

        x_r, x_i = x_centered[0], x_centered[1]

        # Covariance
        v_rr = (x_r ** 2).mean(dim=0)   # [D]
        v_ii = (x_i ** 2).mean(dim=0)   # [D]
        v_ri = (x_r * x_i).mean(dim=0)  # [D]

        delta = v_rr * v_ii - v_ri ** 2

        trace = v_rr + v_ii
        s = torch.sqrt(delta + self.eps)
        t = torch.sqrt(trace + 2 * s + self.eps)
        inv_st = 1.0 / (s * t + self.eps)

        w = (v_ii + s) * inv_st  # [D]
        z = (v_rr + s) * inv_st  # [D]
        x_ = -v_ri * inv_st      # [D]

        # Whitening
        x_white_r = w * x_r + x_ * x_i  # [B, D]
        x_white_i = x_ * x_r + z * x_i  # [B, D]
        x_white = torch.stack([x_white_r, x_white_i], dim=0)  # [2, B, D]

        if self.elementwise_affine:
            # Apply affine: [2, 2, D] x [2, B, D] -> [2, B, D]
            W = self.weight  # [2, 2, D]
            B = self.bias    # [2, D]

            y0 = W[0, 0] * x_white[0] + W[0, 1] * x_white[1] + B[0].unsqueeze(0)
            y1 = W[1, 0] * x_white[0] + W[1, 1] * x_white[1] + B[1].unsqueeze(0)
            x_white = torch.stack([y0, y1], dim=0)  # [2, B, D]

        return torch.complex(x_white[0], x_white[1]).view(orig_shape)

class RealLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        norm: bool = False,
        elementwise_affine: bool = True,
    ):
        """
        A real-valued linear layer applied identically to real and imaginary parts
        of a complex input, with optional separate LayerNorms.

        Args:
            in_features (int): Number of input features.
            out_features (int): Number of output features.
            bias (bool): If True, adds a learnable bias to each output.
            norm (bool): If True, applies separate LayerNorm to real/imag components.
        """
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.apply_norm = norm
        if self.apply_norm:
            self.norm = ComplexLayerNorm(out_features, elementwise_affine=elementwise_affine)

    def reset_parameters(self) -> None:
        """
        Reinitialize learnable parameters: linear weights, biases, and norms.
        """
        self.linear.reset_parameters()
        #nn.init.xavier_uniform_(self.linear.weight.data, gain=0.3)
        self.norm.reset_parameters() if self.apply_norm else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): Complex-valued tensor of shape (..., in_features).

        Returns:
            torch.Tensor: Complex-valued tensor of shape (..., out_features).
        """
        x_re, x_im = x.real, x.imag
        # Apply linear transformation to real and imaginary parts
        out_re = self.linear(x_re)
        out_im = self.linear(x_im)

        out = torch.complex(out_re, out_im)

        if self.apply_norm:
            out = self.norm(out)

        return out

    def extra_repr(self) -> str:
        return (f"RealLinear(in_features={self.linear.in_features}, "
                f"out_features={self.linear.out_features}, norm={self.apply_norm})")


