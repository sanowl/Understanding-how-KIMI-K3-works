"""Residual streams: the standard residual and Block Attention Residuals (§2.2, §5.4.2).

Standard residual:  h_{l+1} = h_l + f_l(h_l)  — all of depth squashed into one running sum.
AttnRes:            h_l = Σ_i α_{i→l} v_i,  α = softmax_i( w_lᵀ RMSNorm(v_i) )
                    — each sub-layer *attends over depth* with its own pseudo-query w_l
                    (initialised to 0 ⇒ a uniform average at the start of training).

Block AttnRes (Eq. 10): sub-layers are grouped into blocks; within a block outputs are
summed into a partial b_n. The sources for a sub-layer in block n are
    [b_0 = embedding, b_1 … b_{n−1} (finished blocks), b_n^partial (if non-empty)]
so the state kept alive is O(N·d) rather than O(L·d). The final readout attends over all blocks.

Two-phase schedule (§5.4.2, inference): the finished-block sources are identical for every
sub-layer in a block, so one batched pass computes their softmax statistics (max, sum,
weighted sum) for all of the block's pseudo-queries at once; each sub-layer then folds in
its own partial sum with an online-softmax merge. Same result as the naive form.

Both streams share one interface:   read(j) → input of sub-layer j,   write(j, out),   finish().
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from .layers import rms_norm


class StandardStream:
    def __init__(self, emb: Tensor):
        self.h = emb

    def read(self, j: int) -> Tensor:
        return self.h

    def write(self, j: int, out: Tensor) -> None:
        self.h = self.h + out

    def finish(self) -> Tuple[Tensor, List[Tensor]]:
        return self.h, []


class BlockAttnRes(nn.Module):
    """Holds the pseudo-queries; ``stream(emb)`` creates the per-forward bookkeeping."""

    def __init__(self, d: int, n_sublayers: int, block_sublayers: int):
        super().__init__()
        self.n_sublayers, self.block = n_sublayers, block_sublayers
        self.queries = nn.Parameter(torch.zeros(n_sublayers + 1, d))   # one per sub-layer + final readout
        self.queries.vector_param = True    # independent vectors, not a matrix: AdamW, no weight decay
        # When set to a list, every read appends its mean weight per source (forces the naive form).
        self.recorder: Optional[List[Tensor]] = None

    def stream(self, emb: Tensor, two_phase: bool = False) -> "_BlockAttnResStream":
        return _BlockAttnResStream(self, emb, two_phase and self.recorder is None)

    def attend(self, j: int, sources: List[Tensor]) -> Tensor:
        """Naive depth attention for pseudo-query j over a list of [B, T, d] sources."""
        V = torch.stack(sources, dim=0)                                 # [S, B, T, d]
        a = (rms_norm(V) @ self.queries[j]).softmax(dim=0)              # [S, B, T]; RMSNorm stops loud layers dominating
        if self.recorder is not None:
            self.recorder.append(a.detach().mean(dim=(1, 2)))
        return torch.einsum("sbt,sbtd->btd", a, V)


class _BlockAttnResStream:
    def __init__(self, owner: BlockAttnRes, emb: Tensor, two_phase: bool):
        self.owner = owner
        self.q, self.block, self.n = owner.queries, owner.block, owner.n_sublayers
        self.blocks: List[Tensor] = [emb]          # b_0 = token embedding
        self.partial: Optional[Tensor] = None
        self.two_phase = two_phase
        self._stats: Optional[Tuple[int, Tensor, Tensor, Tensor]] = None  # (first j, max, sum, acc)

    # -- naive form ---------------------------------------------------------------
    def _sources(self) -> List[Tensor]:
        return self.blocks + ([self.partial] if self.partial is not None else [])

    # -- two-phase form -----------------------------------------------------------
    def _inter_block_pass(self, j0: int) -> None:
        """Phase 1: softmax statistics of all of this block's queries over the finished blocks."""
        j1 = min(j0 + self.block, self.n)
        V = torch.stack(self.blocks, dim=0)                             # [S, B, T, d]
        logits = torch.einsum("sbtd,jd->jsbt", rms_norm(V), self.q[j0:j1])
        m = logits.amax(dim=1)                                          # [J, B, T]
        e = (logits - m[:, None]).exp()
        self._stats = (j0, m, e.sum(dim=1), torch.einsum("jsbt,sbtd->jbtd", e, V))

    def _merge_partial(self, j: int) -> Tensor:
        """Phase 2: fold the intra-block partial sum into the cached statistics (online softmax)."""
        j0, m, l, acc = self._stats
        m, l, acc = m[j - j0], l[j - j0], acc[j - j0]
        if self.partial is None:
            return acc / l[..., None]
        lp = rms_norm(self.partial) @ self.q[j]
        m_new = torch.maximum(m, lp)
        old, new = (m - m_new).exp(), (lp - m_new).exp()
        return (acc * old[..., None] + self.partial * new[..., None]) / (l * old + new)[..., None]

    # -- interface ----------------------------------------------------------------
    def read(self, j: int) -> Tensor:
        if not self.two_phase:
            return self.owner.attend(j, self._sources())
        if j % self.block == 0:
            self._inter_block_pass(j)
        return self._merge_partial(j)

    def write(self, j: int, out: Tensor) -> None:
        self.partial = out if self.partial is None else self.partial + out
        if (j + 1) % self.block == 0:
            self.blocks.append(self.partial)
            self.partial = None

    def finish(self) -> Tuple[Tensor, List[Tensor]]:
        """Close the last (possibly partial) block and read out with the final pseudo-query.
        Returns (output, block representations [b_0, b_1, …])."""
        if self.partial is not None:
            self.blocks.append(self.partial)
            self.partial = None
        return self.owner.attend(self.n, self.blocks), self.blocks
