"""Gated Multi-head Latent Attention with NoPE (§2.1.2) + QK-Clip (MuonClip, from Kimi K2).

Every token's keys/values are compressed into one latent c_t = RMSNorm(W_c x_t) ∈ R^{d_c};
that latent is the *only* thing cached. Per-head keys/values are linear in it:
k_t^h = W_uk^h c_t, v_t^h = W_uv^h c_t. Because K3's MLA uses no positional encoding,
these up-projections can be absorbed into the query/output at decode time exactly:

    score_{t,s}^h = q_t^h · (W_uk^h c_s) = (W_uk^hᵀ q_t^h) · c_s
    o_t^h        = W_uv^h Σ_s p_{t,s}^h c_s

so decoding attends directly over the cached latents (no per-head K/V ever materialised).
(With RoPE between W_uk and the dot product this absorption breaks — that's why DeepSeek
needs a decoupled RoPE branch; NoPE avoids the issue entirely.)

Output gate (Eq. 7):  y = W_o [ σ(W_g x) ⊙ õ ].
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .layers import RMSNorm, rope


@dataclass
class MLACache:
    """Growing KV cache of one MLA layer: just the latents, [B, T, d_c]."""
    c: Optional[Tensor] = None

    @property
    def length(self) -> int:
        return 0 if self.c is None else self.c.shape[1]


class GatedMLA(nn.Module):
    def __init__(self, d: int, n_heads: int, head_dim: int, kv_latent: int,
                 q_latent: int = 0, use_rope: bool = False):
        super().__init__()
        self.H, self.dh, self.d_c, self.use_rope = n_heads, head_dim, kv_latent, use_rope
        hd = n_heads * head_dim
        if q_latent:   # low-rank query, as in DeepSeek-V2/V3 and Kimi K2
            self.q_down = nn.Linear(d, q_latent, bias=False)
            self.q_norm = RMSNorm(q_latent)
            self.q_up = nn.Linear(q_latent, hd, bias=False)
        else:
            self.q_up = nn.Linear(d, hd, bias=False)
            self.q_down = self.q_norm = None
        self.kv_down = nn.Linear(d, kv_latent, bias=False)        # c_t = RMSNorm(W_c x_t)  ← the KV cache
        self.kv_norm = RMSNorm(kv_latent)
        self.k_up = nn.Linear(kv_latent, hd, bias=False)
        self.v_up = nn.Linear(kv_latent, hd, bias=False)
        for w in (self.q_up.weight, self.k_up.weight, self.v_up.weight):
            w.per_head = n_heads
        self.g_proj = nn.Linear(d, hd, bias=False)                # full-rank, channel-wise output gate
        self.o_proj = nn.Linear(hd, d, bias=False)
        # QK-Clip bookkeeping: running max pre-softmax logit per head while training.
        self.track_max_logit = False
        self.max_logit: Optional[Tensor] = None
        self.logit_block = 256   # query rows per block when tracking (memory B·H·block·T, not B·H·T²)

    # ------------------------------------------------------------------ helpers
    def _heads(self, t: Tensor) -> Tensor:
        B, T, _ = t.shape
        return t.view(B, T, self.H, self.dh).transpose(1, 2)

    def _query(self, x: Tensor) -> Tensor:
        h = self.q_norm(self.q_down(x)) if self.q_down is not None else x
        return self._heads(self.q_up(h))

    @torch.no_grad()
    def _record_max_logit(self, q: Tensor, k: Tensor) -> None:
        """Per-head max causal logit, computed in blocks of query rows."""
        T = q.shape[2]
        per_head = None
        for i in range(0, T, self.logit_block):
            j = min(i + self.logit_block, T)                       # rows i..j−1 see keys 0..j−1
            logits = (q[:, :, i:j] @ k[:, :, :j].transpose(-1, -2)) / math.sqrt(self.dh)
            mask = torch.ones(j - i, j, dtype=torch.bool, device=q.device).tril(diagonal=i)
            m = logits.masked_fill(~mask, -float("inf")).amax(dim=(0, 2, 3))
            per_head = m if per_head is None else torch.maximum(per_head, m)
        self.max_logit = per_head if self.max_logit is None else torch.maximum(self.max_logit, per_head)

    @torch.no_grad()
    def apply_qk_clip(self, tau: float) -> None:
        """MuonClip/QK-Clip: if head h's max logit S_h exceeded τ, rescale W_q^h and W_k^h by
        sqrt(τ/S_h) each, so that head's logits shrink by τ/S_h. Heads under τ are untouched."""
        if self.max_logit is None:
            return
        gamma = (tau / self.max_logit.clamp(min=1e-6)).clamp(max=1.0)
        scale = gamma.sqrt().repeat_interleave(self.dh)[:, None]
        self.q_up.weight.mul_(scale)
        self.k_up.weight.mul_(scale)
        self.max_logit = None

    # ------------------------------------------------------------------ forward
    def forward(self, x: Tensor, cache: Optional[MLACache] = None) -> Tensor:
        B, T, _ = x.shape
        c_new = self.kv_norm(self.kv_down(x))
        q = self._query(x)
        if cache is None:
            o = self._attend_full(q, c_new)
        else:
            past = cache.length
            cache.c = c_new if cache.c is None else torch.cat([cache.c, c_new], dim=1)
            o = self._attend_cached(q, cache.c, past)
        o = o.transpose(1, 2).reshape(B, T, self.H * self.dh)
        return self.o_proj(torch.sigmoid(self.g_proj(x)) * o)

    def _attend_full(self, q: Tensor, c: Tensor) -> Tensor:
        """Training / prefill without cache: expand latents to per-head K, V; causal SDPA."""
        k, v = self._heads(self.k_up(c)), self._heads(self.v_up(c))
        if self.use_rope:
            pos = torch.arange(q.shape[2], device=q.device)
            q, k = rope(q, pos), rope(k, pos)
        if self.training and self.track_max_logit:
            self._record_max_logit(q, k)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    def _attend_cached(self, q: Tensor, c: Tensor, past: int) -> Tensor:
        """Attend new queries (positions past..past+Tq−1) over all cached latents."""
        Tq, Tk = q.shape[2], c.shape[1]
        mask = torch.ones(Tq, Tk, dtype=torch.bool, device=q.device).tril(diagonal=past)
        if self.use_rope:  # absorption is not exact with RoPE → expand keys/values explicitly
            k, v = self._heads(self.k_up(c)), self._heads(self.v_up(c))
            q = rope(q, torch.arange(past, past + Tq, device=q.device))
            k = rope(k, torch.arange(Tk, device=q.device))
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        W_uk = self.k_up.weight.view(self.H, self.dh, self.d_c)
        W_uv = self.v_up.weight.view(self.H, self.dh, self.d_c)
        q_lat = torch.einsum("bhtd,hdc->bhtc", q, W_uk)                     # absorb W_uk into the query
        scores = (q_lat @ c[:, None].transpose(-1, -2)) / math.sqrt(self.dh)  # [B, H, Tq, Tk]
        probs = scores.masked_fill(~mask, -float("inf")).softmax(dim=-1)
        o_lat = probs @ c[:, None]                                          # [B, H, Tq, d_c]
        return torch.einsum("bhtc,hdc->bhtd", o_lat, W_uv)                  # absorb W_uv into the output
