import pytest
import torch

from k3.layers import situ_glu, swiglu
from k3.moe import LoadBalancer, RoutedExperts, StableLatentMoE


def test_batched_experts_match_per_token_loop():
    experts = RoutedExperts(8, 16, 24, "situ")
    z, w = torch.randn(50, 16), torch.rand(50, 3)
    idx = torch.rand(50, 8).argsort(dim=1)[:, :3]
    ref = torch.stack([sum(w[t, j] * (experts.act(z[t] @ experts.w_gate[e], z[t] @ experts.w_up[e])
                                      @ experts.w_down[e]) for j, e in enumerate(idx[t])) for t in range(50)])
    torch.testing.assert_close(experts(z, idx, w), ref)


def skewed_scores(m, n, generator=None):
    """Router scores with strongly preferred experts (what an untrained router looks like)."""
    logits = torch.randn(m, n, generator=generator) + torch.linspace(-3, 3, n)
    return torch.sigmoid(logits)


def run_balancer(mode, n=64, k=4, m=4096, steps=6, **kw):
    bal, bias = LoadBalancer(n, k, mode, **kw), torch.zeros(n)
    gen = torch.Generator().manual_seed(0)
    history = []
    for _ in range(steps):
        s = skewed_scores(m, n, gen)
        top_v, top_i = (s + bias).topk(k + 1, dim=-1)
        bal.observe(s, top_v[:, k], top_i[:, :k], bias)
        history.append(bal.update(bias)["maxvio"])
    return history


@pytest.mark.parametrize("mode", ["qb_exact", "qb_hist"])
def test_quantile_balancing_equilibrates_within_a_few_steps(mode):
    """Each QB step is exact for the cutoffs it saw; cutoffs then shift a little, so it settles
    in 2–3 steps (App. C: "equilibrates within a few update steps") down to sampling noise."""
    vio = run_balancer(mode, m=16384)
    assert vio[0] > 2.0          # badly imbalanced at the start
    assert vio[1] < 0.5          # most of the imbalance removed by the first update
    assert max(vio[3:]) < 0.3    # then only per-batch sampling noise remains


def test_sign_update_is_much_slower():
    assert run_balancer("sign", m=16384, gamma=1e-3)[-1] > 1.0   # fixed small steps: still far off


def test_histogram_quantile_close_to_exact():
    n, k, m = 32, 4, 8192
    s = skewed_scores(m, n)
    bias = torch.zeros(n)
    top_v, top_i = s.topk(k + 1, dim=-1)
    exact, hist = LoadBalancer(n, k, "qb_exact"), LoadBalancer(n, k, "qb_hist")
    b_exact, b_hist = bias.clone(), bias.clone()
    for bal, b in ((exact, b_exact), (hist, b_hist)):
        bal.observe(s, top_v[:, k], top_i[:, :k], b)
        bal.update(b)
    width = 4.0 / 1000                            # bin width = (b_max − b_min + 2) / B
    assert (b_exact - b_hist).abs().max() < 2 * width


def test_bias_changes_selection_but_not_mixture_weights():
    moe = StableLatentMoE(16, 8, 8, 2, 12, n_shared=1)
    x = torch.randn(30, 16)
    s, idx, p, _ = moe.route(x)
    torch.testing.assert_close(p, s.gather(1, idx) / s.gather(1, idx).sum(-1, keepdim=True))
    moe.bias.copy_(torch.arange(8.0) * 10)        # huge bias toward the last experts
    _, idx_b, p_b, _ = moe.route(x)
    assert set(idx_b.flatten().tolist()) == {6, 7}
    torch.testing.assert_close(p_b, s.gather(1, idx_b) / s.gather(1, idx_b).sum(-1, keepdim=True))


def test_situ_glu_is_bounded_and_matches_swiglu_near_zero():
    g, u = torch.randn(10000) * 1e3, torch.randn(10000) * 1e3
    assert situ_glu(g, u).abs().max() <= 100.0
    small_g, small_u = torch.randn(1000) * 1e-2, torch.randn(1000) * 1e-2
    torch.testing.assert_close(situ_glu(small_g, small_u), swiglu(small_g, small_u), rtol=1e-3, atol=1e-7)
    big = torch.tensor([1e3])
    assert swiglu(big, big) > 1e5                 # SwiGLU is unbounded


def test_moe_layer_shapes_and_balancer_observation():
    moe = StableLatentMoE(16, 8, 8, 2, 12).train()
    y = moe(torch.randn(2, 10, 16))
    assert y.shape == (2, 10, 16)
    assert moe.balancer.m == 20
