import pytest
import torch

from k3.mla import GatedMLA, MLACache


@pytest.mark.parametrize("use_rope", [False, True])
@pytest.mark.parametrize("q_latent", [0, 12])
def test_cached_decoding_matches_full_forward(use_rope, q_latent):
    """NoPE path uses absorbed W_uk / W_uv and attends over cached latents only."""
    layer = GatedMLA(16, 2, 8, kv_latent=6, q_latent=q_latent, use_rope=use_rope).double().eval()
    x = torch.randn(2, 15, 16, dtype=torch.float64)
    full = layer(x)
    cache = MLACache()
    out = [layer(x[:, :9], cache)] + [layer(x[:, t:t + 1], cache) for t in range(9, 15)]
    torch.testing.assert_close(torch.cat(out, dim=1), full)
    assert cache.c.shape == (2, 15, 6)            # only the d_c-dim latent is cached


def test_qk_clip_caps_max_logit():
    layer = GatedMLA(16, 2, 8, kv_latent=6).train()
    layer.track_max_logit = True
    with torch.no_grad():
        layer.q_up.weight.mul_(40)
        layer.k_up.weight.mul_(40)
    x = torch.randn(2, 12, 16)
    layer(x)
    before = layer.max_logit.clone()
    tau = float(before.min()) / 2
    layer.apply_qk_clip(tau)
    layer(x)
    torch.testing.assert_close(layer.max_logit, torch.full_like(before, tau), rtol=1e-4, atol=1e-4)


def test_blocked_max_logit_tracking_matches_full_matrix():
    layer = GatedMLA(16, 2, 8, kv_latent=6).train()
    layer.track_max_logit = True
    x = torch.randn(2, 37, 16)
    layer(x)
    full = layer.max_logit
    layer.max_logit, layer.logit_block = None, 5      # 37 rows in blocks of 5 (last block partial)
    layer(x)
    torch.testing.assert_close(layer.max_logit, full)
