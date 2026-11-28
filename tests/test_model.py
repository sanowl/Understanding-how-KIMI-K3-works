import pytest
import torch

from k3 import K3Config, K3Mini, build_optimizers
from k3.mtp import EagleFeatureFusion, lk_loss

TINY = dict(d=32, n_heads=2, head_dim=16, n_hybrid_blocks=1, kv_latent=16, dense_ff=64, latent=16,
            n_experts=8, top_k=2, d_ff_expert=24, d_ff_shared=24, attnres_block_layers=2,
            vit_d=32, vit_layers=1, vit_heads=2, vit_ff=48)


def tiny(**kw):
    return K3Mini(K3Config(**{**TINY, **kw})).double()


def test_layout_matches_k3_pattern():
    assert K3Config(n_hybrid_blocks=2).layer_kinds() == ["kda"] * 3 + ["mla"] + ["kda"] * 3 + ["mla", "mla"]
    full = K3Config.kimi_k3().layer_kinds()
    assert (len(full), full.count("kda"), full.count("mla")) == (93, 69, 24)


@pytest.mark.parametrize("residual", ["attnres", "standard"])
def test_incremental_decoding_matches_full_forward(residual):
    model = tiny(residual=residual).eval()
    idx = torch.randint(0, 256, (2, 19))
    full = model(idx).logits
    cache = model.new_cache()
    logits = [model(idx[:, :11], cache=cache).logits]
    logits += [model(idx[:, t:t + 1], cache=cache).logits for t in range(11, 19)]
    torch.testing.assert_close(torch.cat(logits, dim=1), full)


def test_training_step_with_mtp_and_balancing():
    model = tiny().train()
    model.set_qk_clip_tracking(True)
    opts = build_optimizers(model)
    idx = torch.randint(0, 256, (2, 24))
    out = model(idx[:, :-1], idx[:, 1:])
    assert out.mtp_loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    for o in opts:
        o.step()
    model.qk_clip(100.0)
    stats = model.update_balancers()
    assert "maxvio" in stats
    assert all(m.balancer.m == 0 for m in model.moe_layers())   # accumulators reset each step


def test_generate_extends_prompt():
    model = tiny(mtp=False)
    out = model.generate(torch.randint(0, 256, (1, 5)), max_new_tokens=6, top_k=10)
    assert out.shape == (1, 11)


def test_multimodal_image_and_video_tokens_are_spliced_in():
    model = tiny(vision=True).eval()
    image, video = torch.randn(1, 3, 56, 28, dtype=torch.float64), torch.randn(3, 3, 28, 28, dtype=torch.float64)
    n_img, n_vid = model.vision.num_tokens(1, 56, 28), model.vision.num_tokens(3, 28, 28)
    assert (n_img, n_vid) == (2, 2)               # 2×2 pixel-shuffle; 3 frames pooled in groups of 2
    mid = model.cfg.media_token_id
    idx = torch.tensor([[65] + [mid] * n_img + [66, 67] + [mid] * n_vid + [68]])
    out = model(idx, media=[image, video])
    assert out.logits.shape == (1, idx.shape[1], model.cfg.vocab)
    with pytest.raises(ValueError):
        model(idx, media=[image])                  # placeholder / token count mismatch


def test_eagle_fusion_starts_as_high_level_feature_and_lk_loss():
    fuse = EagleFeatureFusion(8)
    lo, mid, hi = torch.randn(3, 2, 4, 8).unbind(0)
    torch.testing.assert_close(fuse(lo, mid, hi), hi)
    logits = torch.randn(5, 11)
    assert lk_loss(logits, logits).abs() < 1e-6     # identical draft ⇒ acceptance rate 1
    assert lk_loss(logits, -logits) > 0


def test_full_size_config_matches_table_1_on_meta_device():
    with torch.device("meta"):
        counts = K3Mini(K3Config.kimi_k3()).param_counts()
    assert abs(counts["total"] / 2.78e12 - 1) < 0.01
    assert abs(counts["active"] / 104.2e9 - 1) < 0.01
    assert abs(counts["vision"] / 401e6 - 1) < 0.05


def test_depth_attention_map_shapes_and_normalisation():
    model = tiny()
    maps = model.depth_attention_map(torch.randint(0, 256, (2, 12)))
    n_sub = 2 * len(model.layers)
    assert len(maps) == n_sub + 1                      # every sub-layer read + the final readout
    for w in maps:
        torch.testing.assert_close(w.sum(), torch.tensor(1.0, dtype=w.dtype))
    assert maps[0].shape == (1,)                       # the first read sees only the embedding
    assert model.attnres.recorder is None              # recording switched off again


def test_new_config_fields_reach_the_layers():
    model = tiny(kda_beta_max=2.0, balancer_ema=0.5)
    assert all(l.attn.beta_max == 2.0 for l in model.layers if hasattr(l.attn, "beta_max"))
    assert all(m.balancer.ema == 0.5 for m in model.moe_layers())
