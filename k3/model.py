"""K3-mini: the Kimi K3 architecture (Fig. 2) with every design choice switchable.

    [text embedding ⊕ MoonViT-V2 visual tokens]
      → blocks of (KDA, KDA, KDA, Gated-MLA), then one extra Gated-MLA
        (every attention layer followed by Stable LatentMoE; the first layer's FFN is dense)
      → depth mixing by Block Attention Residuals
      → output head (+ one MTP layer predicting the token after next)

``K3Config()`` is a laptop-sized model; ``K3Config.kimi_k3()`` is the full 2.8T configuration
(instantiate it only on the ``meta`` device — see scripts/param_count.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .attnres import BlockAttnRes, StandardStream
from .kda import KDACache, KimiDeltaAttention
from .layers import GLUFFN, RMSNorm
from .mla import GatedMLA, MLACache
from .moe import StableLatentMoE
from .mtp import MTPLayer
from .vision import MoonViTV2

LayerCache = Union[KDACache, MLACache]


@dataclass
class K3Config:
    vocab: int = 257                 # 256 bytes + 1 media placeholder
    media_token_id: int = 256
    d: int = 128
    n_heads: int = 4
    head_dim: int = 32
    # token mixing (§2.1)
    attn: str = "hybrid"             # hybrid (3 KDA : 1 MLA) | mla | kda
    n_hybrid_blocks: int = 2
    kda_per_block: int = 3
    final_mla: bool = True           # "an additional Gated MLA layer at the end of the backbone"
    decay: str = "bounded"           # bounded (K3, Eq. 5) | softplus (Kimi Linear)
    g_min: float = -5.0
    chunk: int = 16
    kda_beta_max: float = 1.0        # K3: 1. Experimental: 2 allows negative eigenvalues (state tracking)
    kv_latent: int = 64
    q_latent: int = 0                # 0 = full-rank query projection
    mla_rope: bool = False           # K3: NoPE
    # depth mixing (§2.2)
    residual: str = "attnres"        # attnres | standard
    attnres_block_layers: int = 3
    # channel mixing (§2.3)
    n_dense_layers: int = 1
    dense_ff: int = 384
    latent: int = 64                 # ℓ = d/2
    n_experts: int = 32
    top_k: int = 4
    d_ff_expert: int = 96
    n_shared: int = 2
    d_ff_shared: int = 96
    act: str = "situ"                # situ | swiglu
    latent_norm: bool = True
    balancer: str = "qb_hist"        # qb_hist | qb_exact | sign | none
    balancer_ema: float = 0.0        # EMA on QB biases (App. D suggests it; K3 value not stated)
    # multi-token prediction
    mtp: bool = True
    mtp_weight: float = 0.1
    # vision (§2.4)
    vision: bool = False
    vit_d: int = 64
    vit_layers: int = 2
    vit_heads: int = 4
    vit_head_dim: int = 0            # 0 → vit_d / vit_heads (the release uses 128 with vit_d = 1024)
    vit_ff: int = 128
    vit_patch: int = 14
    vit_t_pool: int = 2

    def __post_init__(self):
        checks = {"attn": ("hybrid", "mla", "kda"), "residual": ("attnres", "standard"),
                  "act": ("situ", "swiglu"), "decay": ("bounded", "softplus")}
        for name, allowed in checks.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name}={getattr(self, name)!r}; expected one of {allowed}")

    def layer_kinds(self) -> List[str]:
        n = self.n_hybrid_blocks * (self.kda_per_block + 1) + int(self.final_mla)
        if self.attn != "hybrid":
            return [self.attn] * n
        return (["kda"] * self.kda_per_block + ["mla"]) * self.n_hybrid_blocks + ["mla"] * self.final_mla

    @classmethod
    def kimi_k3(cls) -> "K3Config":
        """Full size, checked against the released config.json (huggingface.co/moonshotai/Kimi-K3).

        Every value below appears in that file except ``vit_t_pool`` (marked *). The release
        ships no MTP layer (num_nextn_predict_layers = 0) although the report pre-trains one;
        it is kept here and counted separately.
        """
        return cls(vocab=163_840, media_token_id=163_605, d=7168, n_heads=96, head_dim=128,
                   n_hybrid_blocks=23, kda_per_block=3, final_mla=True,      # 69 KDA + 24 MLA = 93 layers
                   kv_latent=512, q_latent=1536,
                   attnres_block_layers=12,                                   # 8 blocks of 12 layers
                   n_dense_layers=1, dense_ff=33_792,
                   latent=3584, n_experts=896, top_k=16, d_ff_expert=3072,
                   n_shared=2, d_ff_shared=3072,
                   vision=True, vit_d=1024, vit_layers=27, vit_heads=12, vit_head_dim=128, vit_ff=4096,
                   vit_patch=14, vit_t_pool=4)                                # t_pool*


class DecoderLayer(nn.Module):
    def __init__(self, attn: nn.Module, ffn: nn.Module, d: int):
        super().__init__()
        self.attn_norm, self.attn = RMSNorm(d), attn
        self.ffn_norm, self.ffn = RMSNorm(d), ffn


@dataclass
class K3Output:
    logits: Tensor
    loss: Optional[Tensor] = None
    lm_loss: Optional[Tensor] = None
    mtp_loss: Optional[Tensor] = None
    hidden: Optional[Tensor] = None                       # final hidden state (pre-norm)
    blocks: List[Tensor] = field(default_factory=list)    # AttnRes block representations b_0…b_N


class K3Mini(nn.Module):
    def __init__(self, cfg: K3Config):
        super().__init__()
        self.cfg = c = cfg
        self.embed = nn.Embedding(c.vocab, c.d)
        self.layers = nn.ModuleList()
        for i, kind in enumerate(c.layer_kinds()):
            attn = (KimiDeltaAttention(c.d, c.n_heads, c.head_dim, c.decay, c.g_min, c.chunk,
                                       beta_max=c.kda_beta_max)
                    if kind == "kda" else self._mla())
            ffn = GLUFFN(c.d, c.dense_ff, c.act) if i < c.n_dense_layers else self._moe()
            self.layers.append(DecoderLayer(attn, ffn, c.d))
        n_sub = 2 * len(self.layers)
        self.attnres = (BlockAttnRes(c.d, n_sub, 2 * c.attnres_block_layers)
                        if c.residual == "attnres" else None)
        self.final_norm = RMSNorm(c.d)
        self.head = nn.Linear(c.d, c.vocab, bias=False)
        self.mtp = MTPLayer(c.d, self._mla(), self._moe()) if c.mtp else None
        self.vision = (MoonViTV2(c.d, c.vit_d, c.vit_layers, c.vit_heads, c.vit_ff, c.vit_patch,
                                 c.vit_t_pool, head_dim=c.vit_head_dim or None)
                       if c.vision else None)
        self.apply(self._init_linear)

    def _mla(self) -> GatedMLA:
        c = self.cfg
        return GatedMLA(c.d, c.n_heads, c.head_dim, c.kv_latent, c.q_latent, c.mla_rope)

    def _moe(self) -> StableLatentMoE:
        c = self.cfg
        return StableLatentMoE(c.d, c.latent, c.n_experts, c.top_k, c.d_ff_expert,
                               c.n_shared, c.d_ff_shared, c.act, c.latent_norm, c.balancer, c.balancer_ema)

    @staticmethod
    def _init_linear(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    # ------------------------------------------------------------------ forward
    def new_cache(self) -> List[LayerCache]:
        return [KDACache() if isinstance(l.attn, KimiDeltaAttention) else MLACache() for l in self.layers]

    def embed_inputs(self, idx: Tensor, media: Optional[List[Tensor]] = None) -> Tensor:
        """Token embeddings, with each media placeholder replaced by one visual token, in order."""
        x = self.embed(idx)
        slots = idx == self.cfg.media_token_id
        if media:
            if self.vision is None:
                raise ValueError("media given but the model was built with vision=False")
            tokens = self.vision(media).to(x.dtype)
            if int(slots.sum()) != tokens.shape[0]:
                raise ValueError(f"{int(slots.sum())} media placeholders but {tokens.shape[0]} visual tokens; "
                                 f"use model.vision.num_tokens(F, H, W) placeholders per item")
            x = x.masked_scatter(slots[..., None], tokens)
        elif bool(slots.any()):
            raise ValueError("media placeholders present but no media given")
        return x

    def forward(self, idx: Tensor, targets: Optional[Tensor] = None,
                media: Optional[List[Tensor]] = None, cache: Optional[List[LayerCache]] = None) -> K3Output:
        """idx: [B, T] token ids. targets: [B, T] next-token ids (−100 = ignore, e.g. media slots).
        cache: from ``new_cache()`` for incremental decoding (prefill, then one token at a time)."""
        x = self.embed_inputs(idx, media)
        stream = (self.attnres.stream(x, two_phase=not self.training) if self.attnres is not None
                  else StandardStream(x))
        for i, layer in enumerate(self.layers):
            h = layer.attn(layer.attn_norm(stream.read(2 * i)), None if cache is None else cache[i])
            stream.write(2 * i, h)
            stream.write(2 * i + 1, layer.ffn(layer.ffn_norm(stream.read(2 * i + 1))))
        hidden, blocks = stream.finish()
        logits = self.head(self.final_norm(hidden))
        out = K3Output(logits=logits, hidden=hidden, blocks=blocks)
        if targets is None:
            return out
        out.lm_loss = F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten())
        out.loss = out.lm_loss
        if self.mtp is not None and idx.shape[1] > 1:
            # position t sees h_t and Emb(x_{t+1}) and predicts x_{t+2} = targets[t+1]
            mtp_logits = self.head(self.mtp(hidden[:, :-1], x[:, 1:]))
            out.mtp_loss = F.cross_entropy(mtp_logits.flatten(0, 1).float(), targets[:, 1:].flatten())
            out.loss = out.lm_loss + self.cfg.mtp_weight * out.mtp_loss
        return out

    @torch.no_grad()
    def generate(self, idx: Tensor, max_new_tokens: int, temperature: float = 1.0,
                 top_k: Optional[int] = None, media: Optional[List[Tensor]] = None) -> Tensor:
        """Prefill the prompt once, then decode with O(1) KDA state + growing MLA latent cache."""
        was_training = self.training
        self.eval()
        cache = self.new_cache()
        logits = self(idx, media=media, cache=cache).logits[:, -1]
        out = [idx]
        for _ in range(max_new_tokens):
            logits = logits / max(temperature, 1e-6)
            if top_k is not None:
                kth = logits.topk(top_k, dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, -float("inf"))
            nxt = torch.multinomial(logits.softmax(dim=-1), 1)
            out.append(nxt)
            logits = self(nxt, cache=cache).logits[:, -1]
        self.train(was_training)
        return torch.cat(out, dim=1)

    @torch.no_grad()
    def depth_attention_map(self, idx: Tensor, media: Optional[List[Tensor]] = None) -> List[Tensor]:
        """Which earlier blocks each sub-layer reads from (AttnRes only).

        Returns one tensor per sub-layer read, in order (attention 0, FFN 0, attention 1, …,
        final readout). Entry j holds the mean AttnRes weight over the sources that read saw:
        [embedding, finished block 1, …, current partial block]; each entry sums to 1.
        """
        if self.attnres is None:
            raise ValueError("depth_attention_map needs residual='attnres'")
        was_training = self.training
        self.eval()
        self.attnres.recorder = []
        try:
            self(idx, media=media)
            return self.attnres.recorder
        finally:
            self.attnres.recorder = None
            self.train(was_training)

    # ------------------------------------------------------------------ training hooks
    def moe_layers(self) -> List[StableLatentMoE]:
        return [m for m in self.modules() if isinstance(m, StableLatentMoE)]

    def mla_layers(self) -> List[GatedMLA]:
        return [m for m in self.modules() if isinstance(m, GatedMLA)]

    @torch.no_grad()
    def update_balancers(self) -> dict:
        """Call once per optimizer step: QB/sign bias update; returns mean max-violation."""
        stats = [s for s in (m.balancer.update(m.bias) for m in self.moe_layers()) if s]
        if not stats:
            return {}
        return {"maxvio": sum(s["maxvio"] for s in stats) / len(stats),
                "dead_experts": sum(s["dead"] for s in stats)}

    def set_qk_clip_tracking(self, enabled: bool) -> None:
        for m in self.mla_layers():
            m.track_max_logit = enabled

    @torch.no_grad()
    def qk_clip(self, tau: float) -> None:
        for m in self.mla_layers():
            m.apply_qk_clip(tau)

    @torch.no_grad()
    def activation_peak(self) -> float:
        peaks = [m.last_absmax for m in self.modules()
                 if hasattr(m, "last_absmax") and m.last_absmax is not None]
        return float(torch.stack(peaks).max()) if peaks else 0.0

    def param_counts(self) -> dict:
        """Backbone total/activated parameters; MTP, ViT and projector reported separately (as in Table 1)."""
        def count(mod):
            return sum(p.numel() for p in mod.parameters()) if mod is not None else 0
        mtp, vision = count(self.mtp), count(self.vision)
        projector = count(self.vision.projector) if self.vision is not None else 0
        total = count(self) - mtp - vision
        routed = sum(count(m.experts) for m in self.moe_layers() if not self._in(m, self.mtp))
        active = total - routed + routed * self.cfg.top_k // self.cfg.n_experts
        return {"total": total, "active": active, "mtp": mtp,
                "vision": vision - projector, "projector": projector}

    @staticmethod
    def _in(module: nn.Module, parent: Optional[nn.Module]) -> bool:
        return parent is not None and any(module is m for m in parent.modules())
