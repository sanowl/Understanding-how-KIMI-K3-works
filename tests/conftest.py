"""Tests run on CPU with tiny shapes and few threads: seconds, not minutes, and no GPU."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.set_num_threads(2)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def kda_inputs(B=2, H=3, T=50, dk=8, dv=6, g_min=-5.0, dtype=torch.float64):
    """Random but valid KDA inputs: L2-normalised q/k, β ∈ (0,1), bounded log-decay."""
    import torch.nn.functional as F
    q = F.normalize(torch.randn(B, H, T, dk, dtype=dtype), dim=-1)
    k = F.normalize(torch.randn(B, H, T, dk, dtype=dtype), dim=-1)
    v = torch.randn(B, H, T, dv, dtype=dtype)
    beta = torch.rand(B, H, T, dtype=dtype)
    g = g_min * torch.sigmoid(torch.randn(B, H, T, dk, dtype=dtype))
    return q, k, v, g, beta
