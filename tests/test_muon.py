import torch

from k3.muon import Muon, newton_schulz


def test_newton_schulz_approximately_orthogonalises():
    X = newton_schulz(torch.randn(16, 48))
    sv = torch.linalg.svdvals(X)
    assert sv.min() > 0.6 and sv.max() < 1.25       # quintic NS targets singular values ≈ 1, not exactly


def test_per_head_update_equalises_head_scales():
    """A loud head must not dominate: each head block gets a similarly-sized update."""
    H, dh, d = 4, 8, 32
    w = torch.nn.Parameter(torch.zeros(H * dh, d))
    w.per_head = H
    w.grad = torch.randn(H * dh, d) * torch.tensor([100.0, 1.0, 1.0, 0.01]).repeat_interleave(dh)[:, None]
    for per_head, expect_balanced in ((True, True), (False, False)):
        with torch.no_grad():
            w.zero_()
        opt = Muon([w], lr=1.0, momentum=0.0, weight_decay=0.0, per_head=per_head, nesterov=False)
        opt.step()
        norms = w.detach().view(H, dh, d).norm(dim=(1, 2))
        ratio = float(norms.max() / norms.min())
        assert (ratio < 2.0) == expect_balanced, (per_head, ratio)


def _groups_by_name(model):
    from k3.muon import param_groups
    ids = {k: {id(p) for p in v} for k, v in param_groups(model).items()}
    return {name: next(k for k, s in ids.items() if id(p) in s) for name, p in model.named_parameters()}


def test_every_parameter_has_exactly_one_owner_with_the_right_treatment():
    from k3 import K3Config, K3Mini
    from k3.muon import param_groups
    model = K3Mini(K3Config(d=32, n_heads=2, head_dim=16, n_hybrid_blocks=1, kv_latent=16, latent=16,
                            n_experts=4, top_k=2, d_ff_expert=16, d_ff_shared=16, dense_ff=32,
                            vision=True, vit_d=16, vit_layers=1, vit_heads=2, vit_ff=16))
    groups = param_groups(model)
    owned = [id(p) for ps in groups.values() for p in ps]
    assert len(owned) == len(set(owned)) == len(list(model.parameters()))
    where = _groups_by_name(model)
    for name, p in model.named_parameters():
        if p.dim() == 1:
            assert where[name] == "adamw_no_decay", name  # every vector: norm gains, biases, decay params
    for name, group in where.items():
        if name.endswith(("norm.weight", ".bias", "A_log", "a_bias")) or name == "attnres.queries":
            assert group == "adamw_no_decay", name        # vectors: no decay, not Muon
        elif name in ("embed.weight", "head.weight") or "conv" in name:
            assert group == "adamw_decay", name
        elif "experts.w_" in name or name.endswith(("q_proj.weight", "k_up.weight", "o_proj.weight")):
            assert group == "muon", name


def test_adamw_mode_moves_matrices_to_adamw_with_decay_and_keeps_vectors_undecayed():
    from k3 import K3Config, K3Mini, build_optimizers
    model = K3Mini(K3Config(d=32, n_heads=2, head_dim=16, n_hybrid_blocks=1, kv_latent=16, latent=16,
                            n_experts=4, top_k=2, d_ff_expert=16, d_ff_shared=16, dense_ff=32))
    (adam,) = build_optimizers(model, mode="adamw")
    decays = {id(p): g["weight_decay"] for g in adam.param_groups for p in g["params"]}
    assert len(decays) == len(list(model.parameters()))
    assert decays[id(model.attnres.queries)] == 0.0
    assert decays[id(model.layers[0].attn.q_proj.weight)] == 0.1


def test_muon_rejects_vectors():
    import pytest
    with pytest.raises(ValueError):
        Muon([torch.nn.Parameter(torch.zeros(4))])
