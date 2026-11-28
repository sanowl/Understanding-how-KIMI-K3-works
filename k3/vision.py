"""MoonViT-V2 vision tower + projector (§2.4).

From the report: a ViT trained *from scratch* with next-token prediction (no SigLIP init);
RMSNorm everywhere and no bias terms; images and videos share all parameters; attention is
factorised into an intra-frame spatial pass and an inter-frame temporal pass; temporal
pooling compresses time; 2×2 pixel-shuffle before a light MLP projector.

From the released config.json: 27 layers, width 1024, attention width 1536 (12 heads × 128),
MLP 4096 with tanh-GELU, patch 14, and *fixed, divided* position embeddings: a spatial table
on a 64×64 grid plus a temporal table over 4 steps, bilinearly interpolated to the input size.

ASSUMPTION (not specified anywhere public that this code checked): the tables are sinusoidal;
the spatial table splits channels between row and column; images get no temporal embedding;
the temporal pass reuses the spatial attention weights; pooling is a mean over ``t_pool``
frames; the projector is RMSNorm → Linear → GELU → Linear.
"""
from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .layers import RMSNorm


def sincos(positions: Tensor, dim: int, base: float = 10000.0) -> Tensor:
    """Fixed sinusoidal embedding: [N] positions → [N, dim]."""
    half = dim // 2
    freqs = base ** (-torch.arange(half, dtype=torch.float32) / half)
    ang = positions.float()[:, None] * freqs[None]
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


class DividedFixedPosEmb(nn.Module):
    """Spatial table on a grid×grid lattice (+ temporal table over ``time`` steps), resized
    bilinearly / linearly to each input. Buffers, not parameters: nothing here is learned."""

    def __init__(self, d: int, grid: int = 64, time: int = 4):
        super().__init__()
        if d % 4:
            raise ValueError("vision width must be divisible by 4 for 2-D sinusoidal embeddings")
        rows = sincos(torch.arange(grid), d // 2)[:, None].expand(grid, grid, d // 2)
        cols = sincos(torch.arange(grid), d // 2)[None, :].expand(grid, grid, d // 2)
        self.register_buffer("spatial", torch.cat([rows, cols], dim=-1).permute(2, 0, 1)[None], persistent=False)
        self.register_buffer("temporal", sincos(torch.arange(time), d).T[None], persistent=False)

    def forward(self, frames: int, h: int, w: int) -> Tensor:
        """→ [frames, h, w, d] embedding to add to the patch embeddings."""
        sp = F.interpolate(self.spatial, size=(h, w), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        emb = sp[None].expand(frames, h, w, -1)
        if frames > 1:
            tm = F.interpolate(self.temporal, size=frames, mode="linear", align_corners=False)[0].T
            emb = emb + tm[:, None, None, :]
        return emb


class ViTAttention(nn.Module):
    def __init__(self, d: int, n_heads: int, head_dim: Optional[int] = None):
        super().__init__()
        self.H, self.dh = n_heads, head_dim or d // n_heads
        inner = self.H * self.dh
        self.qkv = nn.Linear(d, 3 * inner, bias=False)
        self.qkv.weight.per_head = 3 * n_heads                        # Per-Head Muon: q, k, v heads
        self.o = nn.Linear(inner, d, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """x: [G, N, d] — G independent groups, each attending bidirectionally over N tokens."""
        G, N, _ = x.shape
        q, k, v = self.qkv(x).view(G, N, 3, self.H, self.dh).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.o(o.transpose(1, 2).reshape(G, N, self.H * self.dh))


class ViTBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, d_ff: int, head_dim: Optional[int] = None):
        super().__init__()
        self.norm_attn, self.attn = RMSNorm(d), ViTAttention(d, n_heads, head_dim)
        self.norm_mlp = RMSNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d_ff, bias=False), nn.GELU(approximate="tanh"),
                                 nn.Linear(d_ff, d, bias=False))

    def forward(self, x: Tensor) -> Tensor:
        """x: [F, h, w, d] for one image (F = 1) or video clip."""
        Fr, h, w, d = x.shape
        x = x + self.attn(self.norm_attn(x).view(Fr, h * w, d)).view(Fr, h, w, d)       # spatial pass
        if Fr > 1:                                                                        # temporal pass
            seq = self.norm_attn(x).permute(1, 2, 0, 3).reshape(h * w, Fr, d)
            x = x + self.attn(seq).view(h, w, Fr, d).permute(2, 0, 1, 3)
        return x + self.mlp(self.norm_mlp(x))


class MoonViTV2(nn.Module):
    """Pixels → visual tokens in the LLM embedding space."""

    def __init__(self, d_llm: int, d: int = 1024, n_layers: int = 27, n_heads: int = 12,
                 d_ff: int = 4096, patch: int = 14, t_pool: int = 4, merge: int = 2,
                 head_dim: Optional[int] = 128):
        super().__init__()
        self.patch, self.t_pool, self.merge = patch, t_pool, merge
        self.patch_embed = nn.Linear(3 * patch * patch, d, bias=False)
        self.pos_emb = DividedFixedPosEmb(d)
        self.blocks = nn.ModuleList(ViTBlock(d, n_heads, d_ff, head_dim) for _ in range(n_layers))
        self.norm = RMSNorm(d)
        self.projector = nn.Sequential(
            RMSNorm(d * merge * merge),
            nn.Linear(d * merge * merge, d_llm, bias=False), nn.GELU(),
            nn.Linear(d_llm, d_llm, bias=False))

    def num_tokens(self, frames: int, height: int, width: int) -> int:
        unit = self.patch * self.merge
        return math.ceil(frames / self.t_pool) * (height // unit) * (width // unit)

    def encode(self, pixels: Tensor) -> Tensor:
        """pixels: [F, 3, H, W] with H, W multiples of patch·merge (28)  →  [num_tokens, d_llm]."""
        Fr, _, H, W = pixels.shape
        p, unit = self.patch, self.patch * self.merge
        if H % unit or W % unit:
            raise ValueError(f"image sides must be multiples of {unit}, got {H}×{W}")
        h, w = H // p, W // p
        patches = pixels.view(Fr, 3, h, p, w, p).permute(0, 2, 4, 1, 3, 5).reshape(Fr, h, w, 3 * p * p)
        x = self.patch_embed(patches) + self.pos_emb(Fr, h, w).to(pixels.dtype)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        if Fr > 1:   # temporal pooling: mean over groups of t_pool frames (last group padded by repetition)
            groups = math.ceil(Fr / self.t_pool)
            pad = groups * self.t_pool - Fr
            if pad:
                x = torch.cat([x, x[-1:].expand(pad, -1, -1, -1)], dim=0)
            x = x.view(groups, self.t_pool, h, w, -1).mean(dim=1)
        # 2×2 pixel-shuffle: merge each 2×2 neighbourhood into one token of width 4d
        G, m = x.shape[0], self.merge
        x = x.view(G, h // m, m, w // m, m, -1).permute(0, 1, 3, 2, 4, 5).reshape(G * (h // m) * (w // m), -1)
        return self.projector(x)

    def forward(self, media: List[Tensor]) -> Tensor:
        """A list of images/videos (each [F, 3, H, W], sizes may differ) → concatenated tokens."""
        return torch.cat([self.encode(m) for m in media], dim=0)
