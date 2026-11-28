# Understanding how Kimi K3 works

A readable, laptop-scale re-implementation of the **Kimi K3** architecture in plain PyTorch,
written from the public technical report. Each idea from the report is one file, and each
file is checked against a slow reference implementation in `tests/`.

> Unofficial. Not affiliated with Moonshot AI. This is an educational re-implementation,
> not their code, and not a way to load the released weights.

## The architecture in one picture

```
pixels ─ MoonViT-V2 ─ pixel-shuffle ─ projector ┐
text ─────────────────────── embedding ──────────┴─► [ KDA · KDA · KDA · Gated-MLA ] × N ─► Gated-MLA ─► head
                                                       each followed by Stable LatentMoE        (+ MTP layer)
                                                       depth mixed by Block Attention Residuals
```

| Report | Idea | File |
|---|---|---|
| §2.1.1 | **Kimi Delta Attention**: delta-rule linear attention with per-channel decay; **bounded decay** `g = −5·σ(eᴬz)` so the chunk kernel is pure dense matmuls; full-rank output gate | `k3/kda.py` |
| §5.1.2 | **KDA Context Parallelism**: sequence shards exchange a fixed-size (transition, state) pair | `k3/kda.py` |
| §2.1.2 | **Gated MLA with NoPE**: only a small latent is cached, and decoding attends over it directly (absorbed projections) | `k3/mla.py` |
| §2.2, §5.4.2 | **Block Attention Residuals**: each sub-layer attends over earlier blocks instead of a running sum; two-phase inference schedule | `k3/attnres.py` |
| §2.3 | **Stable LatentMoE**: routed experts in a half-width latent space, RMSNorm before W↑, 2 shared experts | `k3/moe.py` |
| §2.3.2, App. B | **SiTU-GLU**: SwiGLU with smooth caps, \|out\| ≤ 100 | `k3/layers.py` |
| §2.3.3, App. C–D | **Quantile Balancing**: expert bias = quantile of "required bias", exact or by histogram | `k3/moe.py` |
| §2.4 | **MoonViT-V2**: from-scratch ViT, no biases, spatial + temporal attention, temporal pooling | `k3/vision.py` |
| Table 1, §4.1.4 | **MTP layer**, EAGLE-3 feature fusion (`[0 0 I]` init), LK loss | `k3/mtp.py` |
| §2.5, K2 | **Per-Head Muon** and **QK-Clip** (MuonClip) | `k3/muon.py`, `k3/mla.py` |
| Table 1 | Full 2.8T configuration | `K3Config.kimi_k3()` |

## Quick start

```bash
pip install -r requirements.txt
python3 -m pytest -q tests          # 48 tests, ~1 s on CPU
python3 scripts/param_count.py      # builds the full 2.8T config on the meta device (no memory)
scripts/download_data.sh            # tiny Shakespeare, ~1 MB
python3 train.py --name k3          # ~5 min on an Apple-silicon GPU
python3 train.py --name base --residual standard --act swiglu --decay softplus   # ablate anything
./run_ablations.sh                  # one run per design choice switched off (~1 h)
```

## What the tests check

- The chunkwise KDA kernels (pairwise and factored) and KCP match the token-by-token recurrence to float64 precision.
- The factored kernel stays finite with bounded decay and overflows without it, which is the reason Eq. 5 exists.
- Incremental decoding (KDA state + MLA latent cache) gives the same logits as a full forward pass, for the whole model.
- The two-phase AttnRes schedule equals the naive softmax.
- Quantile Balancing removes a 6.6× imbalance in 2–3 steps; the sign rule barely moves in that time.
- The full configuration has 93 layers (69 KDA + 24 MLA), **2.779T** total and **104.8B** active parameters, against **2.78T / 104.2B** in Table 1.

## Assumptions and limits

The report does not state every detail. Where it is silent, this code follows Kimi K2, Kimi
Linear or MoonViT, and marks the choice in the source as `ASSUMPTION` or `*`: head dim 128,
MLA latent sizes, shared-expert width, the ViT width and MLP, the RoPE scheme inside the ViT,
and the MTP layer being one Gated-MLA + MoE layer.

Not included (systems and training work rather than architecture): fused kernels (FlashKDA),
expert parallelism (MoonEP), MXFP4 quantization-aware training, speculative-decoding state
replay, prefix caching, and the whole post-training pipeline (SFT, RL, multi-teacher
distillation). Results at this scale (~6M parameters) do not necessarily carry over to 2.8T.
