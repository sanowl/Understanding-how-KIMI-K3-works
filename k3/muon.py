"""Muon and Per-Head Muon (§2.5), and the rule for which optimizer owns which parameter.

Muon: momentum → Newton-Schulz orthogonalisation (≈ U Vᵀ of the momentum) → update.
Per-Head Muon: for Q/K/V projections, split the [H·dh, d] momentum into H blocks of
[dh, d] and orthogonalise each block separately, so every head gets an equally-scaled
update instead of loud heads dominating one shared direction.
Routed-expert weights ([E, in, out]) are orthogonalised per expert.
"""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
from torch import Tensor

from .layers import ShortConv

OPTIM_MODES = ("muon_perhead", "muon", "adamw")


def newton_schulz(G: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """Quintic NS iteration (batched over leading dims) → approximately orthogonal matrix."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    tall = X.shape[-2] > X.shape[-1]
    if tall:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return (X.mT if tall else X).to(G.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, weight_decay: float = 0.1,
                 per_head: bool = True, nesterov: bool = True):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                                      per_head=per_head, nesterov=nesterov))
        for group in self.param_groups:
            for p in group["params"]:
                if p.dim() < 2:
                    raise ValueError(f"Muon needs matrices; got a parameter of shape {tuple(p.shape)}")

    @torch.no_grad()
    def step(self) -> None:
        for gr in self.param_groups:
            for p in gr["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(p)
                buf = st["buf"].mul_(gr["momentum"]).add_(p.grad)
                g = p.grad.add(buf, alpha=gr["momentum"]) if gr["nesterov"] else buf
                H = getattr(p, "per_head", None)
                if gr["per_head"] and H and p.dim() == 2:
                    blocks = g.view(H, p.shape[0] // H, p.shape[1])          # [H, dh, d_in]
                    O = newton_schulz(blocks).view_as(p)
                    rows, cols = blocks.shape[-2:]
                else:
                    O = newton_schulz(g)                                     # 2-D, or batched 3-D experts
                    rows, cols = g.shape[-2:]
                scale = 0.2 * max(rows, cols) ** 0.5                         # match AdamW update RMS (Kimi/Moonlight)
                p.mul_(1 - gr["lr"] * gr["weight_decay"])
                p.add_(O, alpha=-gr["lr"] * scale)


def param_groups(model: nn.Module) -> Dict[str, List[nn.Parameter]]:
    """Split parameters by what they *are*, not by their names:

    muon            hidden weight matrices (2-D) and stacked expert matrices (3-D)
    adamw_decay     token embedding, output head, depthwise conv kernels
    adamw_no_decay  vectors: norm gains, biases, KDA decay parameters (A_log, a_bias),
                    and stacks of independent vectors tagged ``vector_param`` (AttnRes
                    pseudo-queries). Decaying these would pull norm gains toward 0 and
                    shorten KDA's memory, and Muon would wrongly couple the stacked vectors.
    """
    groups: Dict[str, List[nn.Parameter]] = {"muon": [], "adamw_decay": [], "adamw_no_decay": []}
    head = getattr(model, "head", None)
    seen = set()
    for module in model.modules():
        for p in module.parameters(recurse=False):
            if id(p) in seen:            # shared parameters are owned once
                continue
            seen.add(id(p))
            if p.dim() < 2 or getattr(p, "vector_param", False):
                groups["adamw_no_decay"].append(p)
            elif isinstance(module, (nn.Embedding, ShortConv)) or module is head:
                groups["adamw_decay"].append(p)
            else:
                groups["muon"].append(p)
    return groups


def build_optimizers(model: nn.Module, lr_muon: float = 0.02, lr_adam: float = 3e-3,
                     wd: float = 0.1, mode: str = "muon_perhead") -> List[torch.optim.Optimizer]:
    """Muon (or per-head Muon) for hidden matrices, AdamW for the rest; ``mode="adamw"``
    hands the matrices to AdamW with weight decay instead."""
    if mode not in OPTIM_MODES:
        raise ValueError(f"unknown optimizer mode {mode!r}; choose from {OPTIM_MODES}")
    g = param_groups(model)
    decay = g["adamw_decay"] + (g["muon"] if mode == "adamw" else [])
    adam_groups = [dict(params=decay, weight_decay=wd), dict(params=g["adamw_no_decay"], weight_decay=0.0)]
    opts: List[torch.optim.Optimizer] = [
        torch.optim.AdamW([gr for gr in adam_groups if gr["params"]], lr=lr_adam, betas=(0.9, 0.95))]
    if mode != "adamw" and g["muon"]:
        opts.append(Muon(g["muon"], lr=lr_muon, weight_decay=wd, per_head=mode == "muon_perhead"))
    return opts
