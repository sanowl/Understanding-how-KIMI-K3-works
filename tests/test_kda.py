import pytest
import torch

from conftest import kda_inputs
from k3.kda import (KDACache, KimiDeltaAttention, kda_chunk, kda_context_parallel, kda_recurrent)


@pytest.mark.parametrize("mode", ["pairwise", "factored"])
@pytest.mark.parametrize("chunk", [8, 16])
@pytest.mark.parametrize("T", [1, 16, 37])
def test_chunkwise_matches_recurrence(mode, chunk, T):
    q, k, v, g, beta = kda_inputs(T=T)
    o_ref, S_ref = kda_recurrent(q, k, v, g, beta)
    o, S = kda_chunk(q, k, v, g, beta, chunk=chunk, mode=mode)
    torch.testing.assert_close(o, o_ref)
    torch.testing.assert_close(S, S_ref)


def test_chunkwise_continues_from_initial_state():
    q, k, v, g, beta = kda_inputs(T=40)
    S0 = torch.randn(2, 3, 8, 6, dtype=torch.float64)
    torch.testing.assert_close(kda_chunk(q, k, v, g, beta, S0=S0)[0], kda_recurrent(q, k, v, g, beta, S0)[0])


@pytest.mark.parametrize("n_ranks", [2, 3, 5])
def test_context_parallel_matches_full_sequence(n_ranks):
    q, k, v, g, beta = kda_inputs(T=45)
    o_ref, S_ref = kda_recurrent(q, k, v, g, beta)
    o, S = kda_context_parallel(q, k, v, g, beta, n_ranks=n_ranks)
    torch.testing.assert_close(o, o_ref)
    torch.testing.assert_close(S, S_ref)


def test_bounded_decay_keeps_factored_kernel_finite_but_unbounded_overflows():
    """The reason for Eq. 5: with g ∈ (−5, 0), a 16-token tile has |Σg| < 80 and k/γ < e^80 —
    finite in fp32/bf16. An unbounded decay can push k/γ past the float range."""
    q, k, v, _, beta = kda_inputs(T=64, dtype=torch.float32)
    g_bounded = torch.full_like(q, -4.99)
    g_sharp = torch.full_like(q, -8.0)            # possible with softplus, impossible with the bound
    assert torch.isfinite(kda_chunk(q, k, v, g_bounded, beta, chunk=16, mode="factored")[0]).all()
    assert not torch.isfinite(kda_chunk(q, k, v, g_sharp, beta, chunk=16, mode="factored")[0]).all()
    assert torch.isfinite(kda_chunk(q, k, v, g_sharp, beta, chunk=16, mode="pairwise")[0]).all()


@pytest.mark.parametrize("decay", ["bounded", "softplus"])
def test_log_decay_range(decay):
    layer = KimiDeltaAttention(16, 2, 8, decay=decay)
    g = layer.log_decay(torch.randn(2, 10, 16) * 50)
    assert (g < 0).all()
    if decay == "bounded":   # (g_min, 0) mathematically; σ saturates to 1 in fp32, so g ≥ g_min
        assert (g >= layer.g_min).all()


def test_kernel_auto_selection():
    assert KimiDeltaAttention(16, 2, 8, decay="bounded").kernel == "factored"
    assert KimiDeltaAttention(16, 2, 8, decay="softplus").kernel == "pairwise"
    assert KimiDeltaAttention(16, 2, 8, decay="bounded", chunk=32).kernel == "pairwise"   # 32·5 > 80
    with pytest.warns(UserWarning):
        KimiDeltaAttention(16, 2, 8, decay="softplus", kernel="factored")


def test_layer_incremental_decoding_matches_full_forward():
    layer = KimiDeltaAttention(16, 2, 8).double()
    x = torch.randn(2, 21, 16, dtype=torch.float64)
    full = layer(x)
    cache = KDACache()
    prefill = layer(x[:, :13], cache)
    steps = [layer(x[:, t:t + 1], cache) for t in range(13, 21)]
    torch.testing.assert_close(torch.cat([prefill, *steps], dim=1), full)
    assert cache.S.shape == (2, 2, 8, 8)          # O(1) state, independent of length


@pytest.mark.parametrize("mode", ["pairwise", "factored"])
def test_kernels_stay_exact_with_beta_up_to_two(mode):
    """β ∈ (0, 2) (negative eigenvalues) changes no algebra: all kernels still match."""
    q, k, v, g, beta = kda_inputs(T=40)
    o_ref, S_ref = kda_recurrent(q, k, v, g, 2 * beta)
    o, S = kda_chunk(q, k, v, g, 2 * beta, mode=mode)
    torch.testing.assert_close(o, o_ref)
    torch.testing.assert_close(S, S_ref)
    torch.testing.assert_close(kda_context_parallel(q, k, v, g, 2 * beta, n_ranks=3)[0], o_ref)


def test_beta_max_scales_the_write_strength_and_is_validated():
    x = torch.randn(2, 9, 16)
    one, two = KimiDeltaAttention(16, 2, 8), KimiDeltaAttention(16, 2, 8, beta_max=2.0)
    two.load_state_dict(one.state_dict())
    assert torch.allclose(2 * torch.sigmoid(one.b_proj(x)), two.beta_max * torch.sigmoid(two.b_proj(x)))
    assert not torch.allclose(one(x), two(x))
    for bad in (0.0, 2.5):
        with pytest.raises(ValueError):
            KimiDeltaAttention(16, 2, 8, beta_max=bad)
