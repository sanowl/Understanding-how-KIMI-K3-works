"""Multi-Token Prediction layer (Table 1: 1 MTP layer) and its EAGLE-3 draft fine-tuning pieces (§4.1.4).

MTP (DeepSeek-V3 style): at position t, combine the backbone's final hidden state h_t with
the embedding of the *next* token x_{t+1}, run one extra decoder layer, and predict x_{t+2}
with the shared output head:

    h'_t = W_M [ RMSNorm(h_t) ; RMSNorm(Emb(x_{t+1})) ]
    h''_t = Layer(h'_t)            — "mirrors the structure of a backbone block": Gated MLA + Stable LatentMoE
    logits_t = Head(RMSNorm(h''_t))  → predicts x_{t+2}

After pre-training, K3 turns this layer into an EAGLE-3 draft model: its input becomes a
fusion of low/mid/high-level target features (outputs of AttnRes blocks 1, 4 and the final
one), concatenated and projected by a bias-free W_E3 initialised to [0 0 I] so that at
init the draft sees exactly the high-level feature the MTP layer was trained on. The draft
is trained with the LK loss −log Σ_x min(p(x), q(x)), i.e. −log(acceptance rate).
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from .layers import RMSNorm
from .mla import GatedMLA, MLACache
from .moe import StableLatentMoE


class MTPLayer(nn.Module):
    def __init__(self, d: int, attn: GatedMLA, ffn: StableLatentMoE):
        super().__init__()
        self.norm_h, self.norm_e = RMSNorm(d), RMSNorm(d)
        self.proj = nn.Linear(2 * d, d, bias=False)
        self.norm_attn, self.attn = RMSNorm(d), attn
        self.norm_ffn, self.ffn = RMSNorm(d), ffn
        self.norm_out = RMSNorm(d)

    def forward(self, h: Tensor, next_emb: Tensor, cache: Optional[MLACache] = None) -> Tensor:
        """h: backbone hidden at positions t, next_emb: Emb(x_{t+1}); returns pre-head features."""
        x = self.proj(torch.cat([self.norm_h(h), self.norm_e(next_emb)], dim=-1))
        x = x + self.attn(self.norm_attn(x), cache)
        x = x + self.ffn(self.norm_ffn(x))
        return self.norm_out(x)


class EagleFeatureFusion(nn.Module):
    """W_E3: [low ; mid ; high] → d, bias-free, initialised to [0 0 I]."""

    def __init__(self, d: int):
        super().__init__()
        self.proj = nn.Linear(3 * d, d, bias=False)
        with torch.no_grad():
            self.proj.weight.zero_()
            self.proj.weight[:, 2 * d:] = torch.eye(d)

    def forward(self, low: Tensor, mid: Tensor, high: Tensor) -> Tensor:
        return self.proj(torch.cat([low, mid, high], dim=-1))


def lk_loss(target_logits: Tensor, draft_logits: Tensor) -> Tensor:
    """Eq. 16: −log Σ_x min(p(x), q(x)), p = target, q = draft, both at temperature 1.

    Σ_x min(p, q) is exactly the acceptance probability of lossless speculative sampling.
    """
    p = target_logits.float().softmax(dim=-1)
    q = draft_logits.float().softmax(dim=-1)
    return -torch.minimum(p, q).sum(dim=-1).clamp(min=1e-9).log().mean()
