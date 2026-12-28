# Modified by the OmniSheaf authors from the DSHN code
# (https://github.com/EmaMule/DirectionalSheafHypergraphs, Apache License 2.0); see NOTICE.
import torch
import torch.nn as nn
import torch.nn.functional as F

class complex_relu_layer(nn.Module):
    """
    Complex ReLU activation for a complex tensor.
    Based on MagNet: A Neural Network for Directed Graphs.
    """

    def __init__(self):
        super(complex_relu_layer, self).__init__()

    def complex_relu(self, x: torch.Tensor):
        real = x.real
        mask = (real >= 0).float()
        return torch.complex(mask * real, mask * x.imag)

    def forward(self, x: torch.Tensor):
        return self.complex_relu(x)

def complex_relu(x: torch.Tensor) -> torch.Tensor:
    """
    Functional Complex ReLU: zeroes out both real and imaginary
    parts wherever the real part is negative.

    Args:
        x: complex-valued torch.Tensor

    Returns:
        a torch.Tensor of the same shape & dtype as x
    """
    real = x.real
    mask = (real >= 0)
    # mask is bool; we cast to the tensor's dtype so we can multiply
    m = mask.to(x.dtype)
    return torch.complex(m * real, m * x.imag)


class complex_elu_layer(nn.Module):
    """A complex ELU layer.
    
    This layer applies an ELU-like activation function to a complex input.
    For each complex number z = real + i*imag:
      - If real >= 0, the output is unchanged.
      - If real < 0, the real part becomes alpha * (exp(real) - 1)
        and the imaginary part is scaled by alpha * exp(real).
    """
    
    def __init__(self, alpha: float = 1.0):
        super(complex_elu_layer, self).__init__()
        self.alpha = alpha

    def complex_elu(self, x):
        """
        Apply a complex ELU activation.
        
        For positions where real >= 0, output remains unchanged.
        For positions where real < 0:
           new_real = alpha*(exp(real)-1)
           new_imag = alpha*exp(real)*imag

        Args:
            real (torch.FloatTensor): The real part of the input.
            imag (torch.FloatTensor): The imaginary part of the input.

        Returns:
            (torch.FloatTensor, torch.FloatTensor): Activated real and imaginary parts.
        """
        real = x.real
        imag = x.imag

        mask = (real >= 0).float()

        return torch.complex(mask * real + (1 - mask) * (self.alpha * (torch.exp(real) - 1)), mask * imag + (1 - mask) * (self.alpha * (torch.exp(real) -1))) #* imag)
        
    def forward(self, x):
        """
        Forward pass of the complex ELU layer.
        
        Args:
            real (torch.FloatTensor): Real part of the input.
            imag (torch.FloatTensor): Imaginary part of the input.

        Returns:
            (torch.FloatTensor, torch.FloatTensor): Activated real and imaginary parts.
        """
        return self.complex_elu(x)

class complex_tanh_layer(nn.Module):
    """
    Complex tanh activation layer.
    Applies PyTorch's tanh to complex inputs directly.
    """

    def __init__(self):
        super(complex_tanh_layer, self).__init__()

    def forward(self, x: torch.Tensor):
        return torch.tanh(x)

def complex_dropout(x: torch.Tensor, p: float = 0.5, training: bool = True) -> torch.Tensor:
    """
    Applies dropout to complex-valued inputs by creating a binary mask on the real part
    and applying it to both real and imaginary parts.

    Args:
        x (Tensor): A complex-valued tensor.
        p (float): Probability of dropping out a unit.
        training (bool): Whether the model is in training mode.

    Returns:
        Tensor: Dropout-applied complex tensor.
    """
    if not training or p == 0.0:
        return x

    if x.is_complex():
        mask = F.dropout(torch.ones_like(x.real), p=p, training=True)
        return x * mask
    else:
        return F.dropout(x, p=p, training=True)

class complex_sigmoid_layer(nn.Module):
    """
    Complex sigmoid activation.
    Applies sigmoid to the real part and scales the imaginary accordingly.
    Reference: general heuristic extension of sigmoid to C.
    """

    def __init__(self):
        super(complex_sigmoid_layer, self).__init__()

    def complex_sigmoid(self, x: torch.Tensor):
        real = x.real
        imag = x.imag
        sig_real = torch.sigmoid(real)
        sig_imag = torch.sigmoid(imag)
        return torch.complex(sig_real, sig_imag)

    def forward(self, x: torch.Tensor):
        return self.complex_sigmoid(x)
