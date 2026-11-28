"""Stable LatentMoE (§2.3) with Quantile Balancing (§2.3.3, App. C, App. D).

    z = W↓ x                                   d → ℓ   (K3: ℓ = d/2)
    u = Σ_{i ∈ TopK} p_i · E_i(z)               routed experts operate in the latent R^ℓ
    y = Σ_j Shared_j(x) + W↑ RMSNorm(u)         (Eq. 11; the RMSNorm is the "Stable" part)

Routing (Eq. 13):  s = σ(W_r x),  T = topk(s + b),  p = s_T / Σ s_T.
The bias b only decides *which* experts receive a token — never the mixture weights p
and never the router's gradients.

How b is chosen (``LoadBalancer.mode``):
  "qb_hist"  Quantile Balancing read from per-expert histograms (App. D; what K3 runs at scale)
  "qb_exact" Quantile Balancing with an exact quantile (Eq. 14)
  "sign"     b_j += γ·sign(mean_load − load_j)    (DeepSeek's auxiliary-loss-free update)
  "none"     b stays 0
QB in one line: α_i = (k+1)-th largest biased score of token i (the bar to enter its top-k);
expert j's next bias is the k/n-quantile over tokens of the "required bias" r_ij = α_i − s_ij,
so exactly q = m·k/n tokens clear the bar. It is the exact coordinate-descent step on the
dual of the balanced-assignment LP; the sign rule is SignSGD on the same objective.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from .layers import GLU_ACTIVATIONS, GLUFFN, RMSNorm

BALANCER_MODES = ("qb_hist", "qb_exact", "sign", "none")


class LoadBalancer:
    """Accumulates routing statistics over one optimizer step, then sets the next expert bias.

    The new bias only takes effect from the next step, so a batch is never routed with a
    bias derived from itself (causality, §2.3.3).
    """

    def __init__(self, n_experts: int, top_k: int, mode: str = "qb_hist",
                 gamma: float = 1e-3, n_bins: int = 1000, ema: float = 0.0):
        if mode not in BALANCER_MODES:
            raise ValueError(f"unknown balancer {mode!r}; choose from {BALANCER_MODES}")
        self.n, self.k, self.mode = n_experts, top_k, mode
        self.gamma, self.n_bins, self.ema = gamma, n_bins, ema
        self._reset()

    def _reset(self) -> None:
        self.load: Optional[Tensor] = None                 # tokens routed to each expert this step
        self.m = 0                                         # tokens seen this step
        self.required_bias: List[Tensor] = []              # exact mode: r = α − s, [m, n] per micro-batch
        self.hist: Optional[Tensor] = None                 # hist mode: counts [n, n_bins]
        self.bins: Optional[Tuple[float, float]] = None    # hist mode: (lower edge, bin width)

    @torch.no_grad()
    def observe(self, s: Tensor, cutoff: Tensor, idx: Tensor, bias: Tensor) -> None:
        """s: [m, n] raw router scores; cutoff: [m] (k+1)-th biased score; idx: [m, k] chosen experts."""
        load = torch.bincount(idx.flatten(), minlength=self.n).float()
        self.load = load if self.load is None else self.load + load
        self.m += s.shape[0]
        if self.mode == "qb_exact":
            self.required_bias.append(cutoff[:, None] - s)
        elif self.mode == "qb_hist":
            if self.bins is None:
                # s ∈ (0,1) and α ∈ (b_min, 1 + b_max)  ⇒  r ∈ [b_min − 1, b_max + 1]  (App. D)
                lo, hi = float(bias.min()) - 1.0, float(bias.max()) + 1.0
                self.bins = (lo, (hi - lo) / self.n_bins)
            lo, width = self.bins
            r = cutoff[:, None] - s
            b = ((r - lo) / width).floor().long().clamp_(0, self.n_bins - 1)
            flat = b + torch.arange(self.n, device=s.device) * self.n_bins
            h = torch.bincount(flat.flatten(), minlength=self.n * self.n_bins).view(self.n, self.n_bins)
            self.hist = h if self.hist is None else self.hist + h   # at scale: one integer all-reduce

    @torch.no_grad()
    def update(self, bias: Tensor) -> Dict[str, float]:
        """Write the next bias into ``bias`` in place; return load statistics for this step."""
        if self.load is None:
            return {}
        stats = {"maxvio": float(self.load.max() / self.load.mean() - 1.0),
                 "dead": float((self.load == 0).sum())}
        target = self.m * self.k / self.n
        if self.mode == "sign":
            bias += self.gamma * torch.sign(self.load.mean() - self.load)
        elif self.mode in ("qb_exact", "qb_hist"):
            new = self._exact_quantile() if self.mode == "qb_exact" else self._hist_quantile(target)
            new = new.to(bias) - new.mean()          # a common offset never changes a top-k
            bias.copy_(self.ema * bias + (1 - self.ema) * new if self.ema else new)
        self._reset()
        return stats

    def _exact_quantile(self) -> Tensor:
        r = torch.cat(self.required_bias, dim=0).float()
        return torch.quantile(r.cpu(), self.k / self.n, dim=0)

    def _hist_quantile(self, target: float) -> Tensor:
        lo, width = self.bins
        h = self.hist.float()
        cum = h.cumsum(dim=1)
        j = (cum < math.ceil(target)).sum(dim=1).clamp(max=self.n_bins - 1)   # first bin reaching the target
        before = torch.where(j > 0, cum.gather(1, (j - 1).clamp(min=0)[:, None])[:, 0], torch.zeros_like(h[:, 0]))
        inside = h.gather(1, j[:, None])[:, 0].clamp(min=1.0)
        frac = ((target - before) / inside).clamp(0.0, 1.0)                    # linear interpolation in the bin
        return lo + (j.float() + frac) * width


class RoutedExperts(nn.Module):
    """``n`` GLU experts ℓ → f → ℓ, stored as stacked [n, ·, ·] weights and run as one batched matmul."""

    def __init__(self, n: int, dim: int, d_ff: int, act: str, pad_multiple: int = 128):
        super().__init__()
        self.w_gate = nn.Parameter(torch.randn(n, dim, d_ff) / math.sqrt(dim))
        self.w_up = nn.Parameter(torch.randn(n, dim, d_ff) / math.sqrt(dim))
        self.w_down = nn.Parameter(torch.randn(n, d_ff, dim) / math.sqrt(d_ff) * 0.5)
        self.act = GLU_ACTIVATIONS[act]
        self.pad_multiple = pad_multiple
        self.last_absmax: Optional[Tensor] = None

    def forward(self, z: Tensor, idx: Tensor, weight: Tensor) -> Tensor:
        """z: [m, ℓ], idx / weight: [m, k]  →  u = Σ_k weight · E_idx(z),  [m, ℓ]."""
        m, k = idx.shape
        n, dim = self.w_gate.shape[0], z.shape[1]
        flat = idx.flatten()
        order = flat.argsort(stable=True)
        expert = flat[order]
        token = order // k
        counts = torch.bincount(flat, minlength=n)
        slot = torch.arange(m * k, device=z.device) - (counts.cumsum(0) - counts)[expert]
        # Pad every expert to the busiest one (no token dropping); round up so that the
        # number of distinct shapes stays small (MPS/CUDA-graph friendly).
        cap = -(-int(counts.max()) // self.pad_multiple) * self.pad_multiple
        buf = z.new_zeros(n, cap, dim)
        buf[expert, slot] = z[token]
        h = self.act(torch.bmm(buf, self.w_gate), torch.bmm(buf, self.w_up))
        self.last_absmax = h.detach().abs().amax()
        out = torch.bmm(h, self.w_down)[expert, slot]
        u = torch.zeros_like(z)
        u.index_add_(0, token, out * weight.flatten()[order, None])
        return u


class StableLatentMoE(nn.Module):
    def __init__(self, d: int, latent: int, n_experts: int, top_k: int, d_ff_expert: int,
                 n_shared: int = 2, d_ff_shared: Optional[int] = None, act: str = "situ",
                 latent_norm: bool = True, balancer: str = "qb_hist", balancer_ema: float = 0.0):
        super().__init__()
        if not 0 < top_k < n_experts:
            raise ValueError("need 0 < top_k < n_experts (top-(k+1) supplies the QB cutoff)")
        self.n, self.k = n_experts, top_k
        self.shared = nn.ModuleList(GLUFFN(d, d_ff_shared or d_ff_expert, act) for _ in range(n_shared))
        self.router = nn.Linear(d, n_experts, bias=False)
        self.down = nn.Linear(d, latent, bias=False)                       # W↓
        self.experts = RoutedExperts(n_experts, latent, d_ff_expert, act)
        self.latent_norm = RMSNorm(latent) if latent_norm else nn.Identity()
        self.up = nn.Linear(latent, d, bias=False)                         # W↑
        self.register_buffer("bias", torch.zeros(n_experts))               # frozen at inference
        self.balancer = LoadBalancer(n_experts, top_k, balancer, ema=balancer_ema)

    def route(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Returns (raw scores s, chosen experts, mixture weights p, QB cutoff α)."""
        s = torch.sigmoid(self.router(x))
        top_v, top_i = (s + self.bias).topk(self.k + 1, dim=-1)           # k routes + the (k+1)-th cutoff
        idx, cutoff = top_i[:, : self.k], top_v[:, self.k]
        p = s.gather(1, idx)
        return s, idx, p / p.sum(dim=-1, keepdim=True), cutoff

    def forward(self, x: Tensor) -> Tensor:
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        s, idx, p, cutoff = self.route(x)
        if self.training:
            self.balancer.observe(s.detach(), cutoff.detach(), idx, self.bias)
        y = self.up(self.latent_norm(self.experts(self.down(x), idx, p)))
        for expert in self.shared:
            y = y + expert(x)
        return y.view(shape)
