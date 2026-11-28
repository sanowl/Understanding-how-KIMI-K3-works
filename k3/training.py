"""One training step, shared by train.py and the synthetic-task bench.

Per step: set the learning rate (cosine, 1% warm-up, §3.3) → forward/backward → clip →
optimizer step (Muon + AdamW) → QK-Clip → Quantile-Balancing bias update (takes effect
from the next step).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
from torch import Tensor

from .model import K3Mini
from .muon import build_optimizers


def lr_factor(step: int, total: int, final: float = 0.1) -> float:
    """Linear warm-up over the first 1% of steps, then cosine decay to ``final`` × peak."""
    warm = max(1, total // 100)
    if step <= warm:
        return step / warm
    progress = (step - warm) / max(1, total - warm)
    return final + (1 - final) * 0.5 * (1 + math.cos(math.pi * progress))


class Trainer:
    def __init__(self, model: K3Mini, total_steps: int, optim: str = "muon_perhead",
                 lr_muon: float = 0.02, lr_adam: float = 3e-3, weight_decay: float = 0.1,
                 qk_clip_tau: float = 100.0, grad_clip: float = 1.0):
        self.model, self.total_steps = model, total_steps
        self.qk_clip_tau, self.grad_clip = qk_clip_tau, grad_clip
        self.step_num = 0
        self.optimizers = build_optimizers(model, lr_muon, lr_adam, weight_decay, optim)
        self._base_lrs = [[g["lr"] for g in o.param_groups] for o in self.optimizers]
        model.set_qk_clip_tracking(qk_clip_tau > 0)

    def step(self, x: Tensor, y: Tensor, media: Optional[List[Tensor]] = None) -> Dict[str, float]:
        self.model.train()
        self.step_num += 1
        f = lr_factor(self.step_num, self.total_steps)
        for opt, lrs in zip(self.optimizers, self._base_lrs):
            for group, lr in zip(opt.param_groups, lrs):
                group["lr"] = lr * f
        out = self.model(x, y, media=media)
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=True)
        out.loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        for opt in self.optimizers:
            opt.step()
        if self.qk_clip_tau > 0:
            self.model.qk_clip(self.qk_clip_tau)       # MuonClip: rescale heads whose logits exceeded τ
        stats = self.model.update_balancers()          # new expert bias applies from the next step
        stats.update(loss=float(out.lm_loss), gnorm=float(gnorm), lr_factor=f)
        if out.mtp_loss is not None:
            stats["mtp_loss"] = float(out.mtp_loss)
        return stats
