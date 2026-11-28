"""Shared building blocks: RMSNorm, causal ShortConv, rotary embeddings, GLU feed-forwards."""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# --------------------------------------------------------------------------- normalisation

def rms_norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return rms_norm(x, self.eps) * self.weight


# --------------------------------------------------------------------------- short convolution

class ShortConv(nn.Module):
    """Depthwise causal conv (kernel 4) + Swish, applied to q/k/v inside KDA.

    For incremental decoding the layer carries the last ``kernel-1`` *inputs* as state;
    starting from a zero state is exactly the causal zero-padding used in training.
    """

    def __init__(self, dim: int, kernel: int = 4):
        super().__init__()
        self.kernel = kernel
        self.weight = nn.Parameter(torch.randn(dim, 1, kernel) / kernel ** 0.5)

    def forward(self, x: Tensor, state: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """x: [B, T, C], state: [B, kernel-1, C] or None  ->  (y [B, T, C], new_state)."""
        B, _, C = x.shape
        if state is None:
            state = x.new_zeros(B, self.kernel - 1, C)
        xs = torch.cat([state, x], dim=1)                                    # [B, T+k-1, C]
        y = F.conv1d(xs.transpose(1, 2), self.weight, groups=C).transpose(1, 2)
        return F.silu(y), xs[:, -(self.kernel - 1):]


# --------------------------------------------------------------------------- rotary embeddings

def rope(x: Tensor, positions: Tensor, base: float = 10000.0) -> Tensor:
    """Rotate pairs (x[..., :D/2], x[..., D/2:]) by angle pos * base^(-i/(D/2)).

    x: [..., T, D], positions: [T] (any integer/float positions, e.g. an offset for decoding).
    """
    half = x.shape[-1] // 2
    freqs = base ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    ang = positions.to(torch.float32)[:, None] * freqs[None]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


# --------------------------------------------------------------------------- activations (§2.3.2, App. B)

def swiglu(g: Tensor, u: Tensor) -> Tensor:
    return F.silu(g) * u


def situ_glu(g: Tensor, u: Tensor, beta1: float = 4.0, beta2: float = 25.0) -> Tensor:
    """Sigmoid Tanh Unit GLU (Eq. 12):  β1·tanh(g/β1) · σ(g) · β2·tanh(u/β2).

    Equals SwiGLU to first order near the origin, recovers it as β1, β2 → ∞,
    and is bounded everywhere: |out| < β1·β2 (= 100 for K3).
    """
    return beta1 * torch.tanh(g / beta1) * torch.sigmoid(g) * (beta2 * torch.tanh(u / beta2))


GLU_ACTIVATIONS = {"situ": situ_glu, "swiglu": swiglu}


class GLUFFN(nn.Module):
    """Dense gated FFN:  W_down · act(W_gate x, W_up x).  Used for shared experts and dense layers."""

    def __init__(self, d_in: int, d_ff: int, act: str = "situ"):
        super().__init__()
        self.w_gate = nn.Linear(d_in, d_ff, bias=False)
        self.w_up = nn.Linear(d_in, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_in, bias=False)
        self.act = GLU_ACTIVATIONS[act]
        self.last_absmax: Optional[Tensor] = None   # peak |activation| of the last forward (outlier monitor)

    def forward(self, x: Tensor) -> Tensor:
        h = self.act(self.w_gate(x), self.w_up(x))
        self.last_absmax = h.detach().abs().amax()
        return self.w_down(h)
