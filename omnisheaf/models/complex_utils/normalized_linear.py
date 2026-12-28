# Modified by the OmniSheaf authors from the DSHN code
# (https://github.com/EmaMule/DirectionalSheafHypergraphs, Apache License 2.0); see NOTICE.
import torch
import torch.nn as nn

class LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        self.ln = nn.LayerNorm(normalized_shape)

    def reset_parameters(self):
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x)

class Linear(nn.Module):
    def __init__(self,
                 in_features: int,
                 out_features: int,
                 bias: bool = True,
                 norm: bool = False):
        super().__init__()
        self.apply_norm = norm
        if self.apply_norm:
            self.layer_norm = LayerNorm(out_features)
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.reset_parameters()

    def reset_parameters(self):
        self.linear.reset_parameters()
        if self.apply_norm:
            self.layer_norm.reset_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        if self.apply_norm:
            out = self.layer_norm(out)
        return out
