"""Synthetic tasks that probe what the architecture choices are *for*.

Text loss on a tiny model barely separates design choices. These tasks have exact answers,
known chance levels, and evaluation sets longer than anything seen in training:

* ``MQARTask``   multi-query associative recall: key→value pairs, then queries for earlier
                 keys. Tests how much a layer can *store*: KDA's memory is a fixed dk×dv
                 matrix per head, softmax attention keeps every token.
* ``ParityTask`` running parity of a bit stream. Tests *state tracking*: a delta rule with
                 β ∈ (0, 1) cannot represent the needed sign flip; β ∈ (0, 2) can.

Each task gives training batches (from a caller-seeded generator) and a fixed evaluation
suite (always generated from the same seed, so every variant and seed sees identical data).
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
from torch import Tensor

IGNORE = -100          # target value that the loss and the accuracy skip
EVAL_SEED = 1234

Batch = Tuple[Tensor, Tensor]


def accuracy(logits: Tensor, targets: Tensor) -> Tuple[int, int]:
    """(correct, scored) over the positions whose target is not IGNORE."""
    scored = targets != IGNORE
    correct = (logits.argmax(dim=-1) == targets) & scored
    return int(correct.sum()), int(scored.sum())


# ------------------------------------------------------------------------- recall

def mqar_batch(batch: int, n_pairs: int, n_queries: int, gen: torch.Generator,
               n_keys: int = 128, n_values: int = 128) -> Batch:
    """k1 v1 k2 v2 … kN vN  q1 a1 q2 a2 …   (keys distinct; each query repeats an earlier key).

    Keys use token ids [0, n_keys), values [n_keys, n_keys + n_values). Only the answer
    after each query key is scored.
    """
    if not 0 < n_queries <= n_pairs <= n_keys:
        raise ValueError("need 0 < n_queries <= n_pairs <= n_keys")
    keys = torch.rand(batch, n_keys, generator=gen).argsort(dim=1)[:, :n_pairs]
    values = torch.randint(n_values, (batch, n_pairs), generator=gen) + n_keys
    asked = torch.rand(batch, n_pairs, generator=gen).argsort(dim=1)[:, :n_queries]
    q_keys, q_values = keys.gather(1, asked), values.gather(1, asked)
    context = torch.stack([keys, values], dim=2).flatten(1)               # [B, 2N]
    queries = torch.stack([q_keys, q_values], dim=2).flatten(1)           # [B, 2Q]
    seq = torch.cat([context, queries], dim=1)
    x = seq[:, :-1]
    y = torch.full_like(x, IGNORE)
    y[:, 2 * n_pairs + 2 * torch.arange(n_queries)] = q_values            # predict the value after each query key
    return x, y


class MQARTask:
    name = "mqar"
    chance = 1 / 128

    def __init__(self, train_pairs: Sequence[int] = (4, 8, 16, 32, 64),
                 eval_pairs: Sequence[int] = (8, 16, 32, 64, 96), n_queries: int = 16):
        self.train_pairs, self.eval_pairs, self.n_queries = tuple(train_pairs), tuple(eval_pairs), n_queries

    def train_batch(self, batch: int, gen: torch.Generator) -> Batch:
        n = self.train_pairs[int(torch.randint(len(self.train_pairs), (1,), generator=gen))]
        return mqar_batch(batch, n, min(self.n_queries, n), gen)

    def eval_suite(self, batch: int) -> Dict[str, Batch]:
        gen = torch.Generator().manual_seed(EVAL_SEED)
        return {f"pairs={n}": mqar_batch(batch, n, min(self.n_queries, n), gen) for n in self.eval_pairs}


# ------------------------------------------------------------------------- state tracking

def parity_batch(batch: int, length: int, gen: torch.Generator) -> Batch:
    """Bits in, running parity out: y_t = (x_1 + … + x_t) mod 2, scored at every position."""
    bits = torch.randint(2, (batch, length), generator=gen)
    return bits, bits.cumsum(dim=1) % 2


class ParityTask:
    name = "parity"
    chance = 0.5

    def __init__(self, train_lengths: Sequence[int] = (16, 32, 48, 64),
                 eval_lengths: Sequence[int] = (64, 128, 256)):
        self.train_lengths, self.eval_lengths = tuple(train_lengths), tuple(eval_lengths)

    def train_batch(self, batch: int, gen: torch.Generator) -> Batch:
        length = self.train_lengths[int(torch.randint(len(self.train_lengths), (1,), generator=gen))]
        return parity_batch(batch, length, gen)

    def eval_suite(self, batch: int) -> Dict[str, Batch]:
        gen = torch.Generator().manual_seed(EVAL_SEED)
        suite = {}
        for n in self.eval_lengths:
            x, y = parity_batch(batch, n, gen)
            suite[f"len={n}"] = (x, y)
            last = torch.full_like(y, IGNORE)
            last[:, -1] = y[:, -1]                                          # the hardest position
            suite[f"len={n}:last"] = (x, last)
        return suite


TASKS = {"mqar": MQARTask, "parity": ParityTask}
