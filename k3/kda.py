"""Kimi Delta Attention (KDA) — §2.1.1, §5.1 and §5.4.2 of the Kimi K3 report.

Recurrence for one head (Eq. 1), state S ∈ R^{dk×dv}:

    S_t = (I − β_t k_t k_tᵀ) Diag(α_t) S_{t−1} + β_t k_t v_tᵀ ,      o_t = S_tᵀ q_t

"Decay each key-channel of the memory by α_t, then take one online-regression step
(the delta rule) that moves S_tᵀ k_t toward v_t with step size β_t."

Kernels (all exactly equivalent; see tests/test_kda.py):

* ``kda_recurrent``  token-by-token reference; also the decoding step.
* ``kda_chunk``      chunkwise-parallel form (Eq. 4) via the WY/UT transform.
    - ``"pairwise"``  decay between positions r ≥ s computed per pair in log space,
                      exp(G_r − G_s) ≤ 1, always safe. This is the explicit position-pair
                      path Kimi Linear needs on diagonal tiles.
    - ``"factored"``  A = (Q ⊙ Γ)(K / Γ)ᵀ as one dense matmul (Tensor-Core friendly).
                      K / Γ = k·exp(−G) is only finite because K3 lower-bounds the
                      log-decay (Eq. 5): |G| < C·|g_min| = 16·5 = 80 < ln(max bf16) ≈ 88.7.
* ``kda_context_parallel``  KCP (Eq. 17): each "rank" computes a transition M and a
                      zero-start state S̃ locally; a prefix scan recovers every rank's
                      incoming state exactly with S ← M S + S̃.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .layers import RMSNorm, ShortConv

#: Largest |cumulative log-decay| the factored kernel may see: e^80 ≈ 5.5e34 < 3.4e38 (bf16/fp32 max).
MAX_SAFE_LOG_RANGE = 80.0


# ============================================================================ kernels

def kda_recurrent(q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor,
                  S0: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
    """Reference recurrence.  q,k: [B,H,T,dk]  v: [B,H,T,dv]  g: [B,H,T,dk] (log α ≤ 0)  beta: [B,H,T]."""
    B, H, T, dk = q.shape
    S = q.new_zeros(B, H, dk, v.shape[-1]) if S0 is None else S0
    outs = []
    for t in range(T):
        S = S * g[:, :, t].exp()[..., None]                                 # Diag(α_t) S_{t−1}
        kt, vt, bt = k[:, :, t], v[:, :, t], beta[:, :, t]
        pred = torch.einsum("bhk,bhkv->bhv", kt, S)                         # memory's current answer for k_t
        S = S + bt[..., None, None] * kt[..., :, None] * (vt - pred)[..., None, :]
        outs.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t], S))
    return torch.stack(outs, dim=2), S


def _unit_lower_inverse(L: Tensor) -> Tensor:
    """(I + L)⁻¹ for strictly-lower-triangular L of size C×C.

    L is nilpotent (L^C = 0), so (I + L)⁻¹ = (I − L)(I + L²)(I + L⁴)… — log₂C rounds of
    small dense matmuls instead of a serial triangular solve.
    """
    C = L.shape[-1]
    inv = torch.eye(C, dtype=L.dtype, device=L.device) - L
    P = L
    for _ in range(max(0, math.ceil(math.log2(C)) - 1)):
        P = P @ P
        inv = inv + inv @ P
    return inv


def kda_chunk(q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor, chunk: int = 16,
              S0: Optional[Tensor] = None, mode: str = "pairwise") -> Tuple[Tensor, Tensor]:
    """Chunkwise-parallel KDA: parallel inside each chunk, recurrent across chunks.

    Per chunk, with γ_r = Π_{i≤r} α_i,  a_r = γ_r ⊙ k_r,  b_r = k_r / γ_r:

        u_r = β_r (v_r − S0ᵀ a_r − Σ_{s<r} (a_r·b_s) u_s)     → u = U − W S0  (UT transform)
              U = T·diag(β)·V,  W = T·diag(β)·A,  T = (I + diag(β)·StrictTril(A Bᵀ))⁻¹
        o_r = S0ᵀ(γ_r ⊙ q_r) + Σ_{s≤r} ((γ_r ⊙ q_r)·b_s) u_s           (Eq. 4)
        S_C = γ_C ⊙ S0 + Σ_s ((γ_C / γ_s) ⊙ k_s) u_sᵀ
    """
    if mode not in ("pairwise", "factored"):
        raise ValueError(f"unknown KDA kernel mode {mode!r}")
    B, H, T, dk = q.shape
    dv = v.shape[-1]
    C = chunk
    N = math.ceil(T / C)
    pad = N * C - T
    if pad:  # k = β = 0 → no write;  g = 0 → no decay;  padded outputs are dropped
        q, k, v, g = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v, g))
        beta = F.pad(beta, (0, pad))

    def chunked(x: Tensor) -> Tensor:
        return x.reshape(B, H, N, C, x.shape[-1])

    q, k, v, g = chunked(q), chunked(k), chunked(v), chunked(g)
    beta = beta.reshape(B, H, N, C)

    G = g.cumsum(dim=-2)                         # log γ_r within the chunk, ≤ 0
    q_dec = q * G.exp()                          # γ ⊙ q   (≤ |q|, safe)
    k_dec = k * G.exp()                          # γ ⊙ k   (≤ |k|, safe)
    causal = torch.ones(C, C, dtype=torch.bool, device=q.device).tril()
    zero = torch.zeros((), dtype=q.dtype, device=q.device)

    if mode == "factored":
        k_inv = k * (-G).exp()                   # k / γ — finite only with bounded decay
        A_kk = torch.where(causal, k_dec @ k_inv.transpose(-1, -2), zero)
        A_qk = torch.where(causal, q_dec @ k_inv.transpose(-1, -2), zero)
    else:
        log_ratio = G[..., :, None, :] - G[..., None, :, :]                   # [..., r, s, dk] = log γ_r/γ_s
        decay = torch.where(causal[..., None], log_ratio, zero - float("inf")).exp()
        A_kk = torch.einsum("...rc,...sc,...rsc->...rs", k, k, decay)
        A_qk = torch.einsum("...rc,...sc,...rsc->...rs", q, k, decay)

    T_inv = _unit_lower_inverse(beta[..., :, None] * A_kk.tril(-1))
    U = T_inv @ (beta[..., None] * v)
    W = T_inv @ (beta[..., None] * k_dec)

    G_end = G[..., -1:, :]                                  # log γ_C, [B,H,N,1,dk]
    k_to_end = k * (G_end - G).exp()                        # (γ_C / γ_s) ⊙ k_s   (safe)
    S = q.new_zeros(B, H, dk, dv) if S0 is None else S0
    outs: List[Tensor] = []
    for n in range(N):                                      # the only serial loop: across chunks
        V_pseudo = U[:, :, n] - W[:, :, n] @ S              # Ṽ = U − W S
        outs.append(q_dec[:, :, n] @ S + A_qk[:, :, n] @ V_pseudo)      # inter-chunk + intra-chunk
        S = G_end[:, :, n].transpose(-1, -2).exp() * S + k_to_end[:, :, n].transpose(-1, -2) @ V_pseudo
    o = torch.stack(outs, dim=2).reshape(B, H, N * C, dv)[:, :, :T]
    return o, S


# ============================================================ KDA Context Parallelism (§5.1.2)

def kda_segment_fragments(k: Tensor, v: Tensor, g: Tensor, beta: Tensor) -> Tuple[Tensor, Tensor]:
    """The two locally-computable fragments of one segment (Eq. 17):
        M = Π_r (I − β_r k_r k_rᵀ) Diag(α_r)   — how the segment transforms an incoming state
        S̃ = the state this segment produces when started from S = 0
    """
    B, H, T, dk = k.shape
    M = torch.eye(dk, dtype=k.dtype, device=k.device).expand(B, H, dk, dk)
    for t in range(T):
        alpha, kt, bt = g[:, :, t].exp(), k[:, :, t], beta[:, :, t]
        M_t = torch.diag_embed(alpha) - bt[..., None, None] * kt[..., :, None] * (kt * alpha)[..., None, :]
        M = M_t @ M
    _, S_tilde = kda_chunk(torch.zeros_like(k), k, v, g, beta)      # q does not affect the state
    return M, S_tilde


def kda_context_parallel(q: Tensor, k: Tensor, v: Tensor, g: Tensor, beta: Tensor,
                         n_ranks: int = 4) -> Tuple[Tensor, Tensor]:
    """Single-process simulation of KCP over ``n_ranks`` sequence shards."""
    T = q.shape[2]
    edges = [round(i * T / n_ranks) for i in range(n_ranks + 1)]
    shards = [slice(edges[i], edges[i + 1]) for i in range(n_ranks)]
    # 1) independent local work (in parallel on separate devices in the real system)
    fragments = [kda_segment_fragments(k[:, :, s], v[:, :, s], g[:, :, s], beta[:, :, s]) for s in shards]
    # 2) one fixed-size all-gather of (M, S̃), then a prefix scan
    incoming, S = [], torch.zeros_like(fragments[0][1])
    for M, S_tilde in fragments:
        incoming.append(S)
        S = M @ S + S_tilde
    # 3) each rank computes its outputs from its exact incoming state
    outs = [kda_chunk(q[:, :, s], k[:, :, s], v[:, :, s], g[:, :, s], beta[:, :, s], S0=S_in)[0]
            for s, S_in in zip(shards, incoming)]
    return torch.cat(outs, dim=2), S


# ============================================================================ the layer

@dataclass
class KDACache:
    """Fixed-size decoding state of one KDA layer — independent of sequence length."""
    S: Optional[Tensor] = None                       # recurrent state [B, H, dk, dv]
    conv: Optional[Tuple[Tensor, Tensor, Tensor]] = None   # ShortConv states for q, k, v


def decay_bias_init(n: int, decay: str, g_min: float, lo: float = 1e-3, hi: float = 0.1) -> Tensor:
    """Bias b_α so the initial per-step log-decay −g is log-uniform in [lo, hi] (α ≈ 0.90…0.999),
    identically for both parameterisations, making the decay ablation a fair comparison."""
    neg_g = torch.exp(torch.rand(n) * (math.log(hi) - math.log(lo)) + math.log(lo))
    if decay == "bounded":                       # g = g_min·σ(z)   →  z = logit(g / g_min)
        p = (neg_g / -g_min).clamp(1e-6, 1 - 1e-6)
        return torch.log(p) - torch.log1p(-p)
    return torch.log(torch.expm1(neg_g))         # g = −softplus(z) →  z = log(e^{−g} − 1)


class KimiDeltaAttention(nn.Module):
    """One KDA layer:  y = W_o [ σ(W_g x) ⊙ RMSNorm(KDA(q, k, v, α, β)) ]   (Eqs. 1, 2, 5, 6).

    ``beta_max`` (experimental, not in the report): β = beta_max·σ(W_β x). K3 uses 1, so the
    write (I − βkkᵀ) only shrinks the state along k. With beta_max = 2 its eigenvalue along k,
    1 − β, can go negative (a reflection), which lets delta-rule models track state such as
    parity (Grazzi et al., "Unlocking State-Tracking in Linear RNNs Through Negative
    Eigenvalues"). All kernels stay exact; β > 2 would make the update expansive.
    """

    def __init__(self, d: int, n_heads: int, head_dim: int, decay: str = "bounded",
                 g_min: float = -5.0, chunk: int = 16, kernel: str = "auto", beta_max: float = 1.0):
        super().__init__()
        if decay not in ("bounded", "softplus"):
            raise ValueError(f"unknown decay {decay!r}")
        if not 0.0 < beta_max <= 2.0:
            raise ValueError(f"beta_max must be in (0, 2]; got {beta_max}")
        self.H, self.dh, self.decay, self.g_min, self.chunk = n_heads, head_dim, decay, g_min, chunk
        self.beta_max = beta_max
        factored_safe = decay == "bounded" and chunk * -g_min <= MAX_SAFE_LOG_RANGE
        if kernel == "auto":
            kernel = "factored" if factored_safe else "pairwise"
        elif kernel == "factored" and not factored_safe:
            warnings.warn("factored KDA kernel without a safe decay bound can overflow to inf/NaN")
        self.kernel = kernel

        hd = n_heads * head_dim
        self.q_proj = nn.Linear(d, hd, bias=False)
        self.k_proj = nn.Linear(d, hd, bias=False)
        self.v_proj = nn.Linear(d, hd, bias=False)
        for w in (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight):
            w.per_head = n_heads                                          # read by Per-Head Muon
        self.q_conv, self.k_conv, self.v_conv = ShortConv(hd), ShortConv(hd), ShortConv(hd)
        self.b_proj = nn.Linear(d, n_heads)                               # β = beta_max · σ(W_β x)
        self.a_down = nn.Linear(d, head_dim, bias=False)                  # z = W_α↑ W_α↓ x + b_α
        self.a_up = nn.Linear(head_dim, hd, bias=False)
        self.a_bias = nn.Parameter(decay_bias_init(hd, decay, g_min))
        self.A_log = nn.Parameter(torch.zeros(n_heads))                   # per-head log-scale A_h, init 0
        self.g_proj = nn.Linear(d, hd, bias=False)                        # full-rank output gate (K3)
        self.o_norm = RMSNorm(head_dim)
        self.o_proj = nn.Linear(hd, d, bias=False)

    def log_decay(self, x: Tensor) -> Tensor:
        """Per-step, per-key-channel log-decay g ∈ (g_min, 0) [bounded] or (−∞, 0) [softplus]."""
        B, T, _ = x.shape
        z = (self.a_up(self.a_down(x)) + self.a_bias).view(B, T, self.H, self.dh)
        scale = self.A_log.exp()[:, None]
        if self.decay == "bounded":
            return self.g_min * torch.sigmoid(scale * z)                  # K3, Eq. 5
        return -scale * F.softplus(z)                                     # Kimi Linear / GDN / Mamba-2

    def forward(self, x: Tensor, cache: Optional[KDACache] = None) -> Tensor:
        """x: [B, T, d]. With ``cache`` the layer continues from (and updates) the cached state."""
        B, T, _ = x.shape
        conv_state = cache.conv if cache is not None and cache.conv is not None else (None, None, None)
        q, sq = self.q_conv(self.q_proj(x), conv_state[0])
        k, sk = self.k_conv(self.k_proj(x), conv_state[1])
        v, sv = self.v_conv(self.v_proj(x), conv_state[2])

        def heads(t: Tensor) -> Tensor:
            return t.view(B, T, self.H, self.dh).transpose(1, 2)

        q, k, v = F.normalize(heads(q), dim=-1), F.normalize(heads(k), dim=-1), heads(v)
        beta = self.beta_max * torch.sigmoid(self.b_proj(x)).transpose(1, 2)   # [B, H, T]
        g = self.log_decay(x).transpose(1, 2)                             # [B, H, T, dk]

        S0 = cache.S if cache is not None else None
        if cache is not None and T == 1:
            o, S = kda_recurrent(q, k, v, g, beta, S0)                    # decoding: one recurrent step
        else:
            o, S = kda_chunk(q, k, v, g, beta, self.chunk, S0, self.kernel)
        if cache is not None:
            cache.S, cache.conv = S, (sq, sk, sv)

        o = self.o_norm(o).transpose(1, 2).reshape(B, T, self.H * self.dh)
        return self.o_proj(torch.sigmoid(self.g_proj(x)) * o)
