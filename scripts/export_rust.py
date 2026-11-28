"""Export K3-mini weights to the ``.k3w`` file read by the Rust engine (rust/k3-infer).

    python3 scripts/export_rust.py --checkpoint runs/k3.pt --out runs/k3.k3w   # a trained model
    python3 scripts/export_rust.py --fixtures                                  # regenerate Rust test fixtures

Format (little-endian), deliberately simple so the Rust side needs no dependencies:

    b"K3W1"
    u32 header_len, header: UTF-8 "key=value" lines (the model configuration)
    u32 n_tensors, then per tensor:
        u16 name_len, name (the PyTorch state_dict key)
        u8 dtype (0 = f32, 1 = i32), u8 ndim, u32 × ndim shape, raw data

Only the text backbone is exported (the MTP layer and vision tower are not used for
generation). Fixtures also store ``ref.tokens`` and ``ref.logits``: PyTorch's logits for
a token sequence, which the Rust parity test must reproduce.
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path
from typing import Dict

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from k3 import K3Config, K3Mini  # noqa: E402

MAGIC = b"K3W1"
SKIP_PREFIXES = ("mtp.", "vision.")
FIXTURE_DIR = ROOT / "rust" / "k3-infer" / "tests" / "fixtures"

#: Two tiny models that together exercise every branch of the Rust engine.
FIXTURES = {
    "tiny_k3": dict(d=16, n_heads=2, head_dim=8, n_hybrid_blocks=1, kv_latent=8, dense_ff=16, latent=8,
                    n_experts=4, top_k=2, d_ff_expert=8, d_ff_shared=8, attnres_block_layers=2),
    "tiny_variant": dict(d=16, n_heads=2, head_dim=8, n_hybrid_blocks=1, final_mla=False, kv_latent=8,
                         q_latent=8, latent=8, n_experts=4, top_k=2, d_ff_expert=8, d_ff_shared=8,
                         n_dense_layers=0, residual="standard", act="swiglu", decay="softplus",
                         latent_norm=False, kda_beta_max=2.0),
}


def engine_config(cfg: K3Config) -> Dict[str, object]:
    """The configuration values the Rust engine needs (shapes come from the tensors)."""
    if cfg.mla_rope:
        raise ValueError("the Rust engine implements K3's NoPE MLA only (mla_rope=False)")
    return {"vocab": cfg.vocab, "d": cfg.d, "n_heads": cfg.n_heads, "head_dim": cfg.head_dim,
            "layer_kinds": ",".join(cfg.layer_kinds()), "decay": cfg.decay, "g_min": cfg.g_min,
            "kda_beta_max": cfg.kda_beta_max, "residual": cfg.residual,
            "attnres_block_layers": cfg.attnres_block_layers, "top_k": cfg.top_k, "act": cfg.act}


def write_k3w(path: Path, cfg: K3Config, tensors: Dict[str, torch.Tensor]) -> None:
    header = "\n".join(f"{k}={v}" for k, v in engine_config(cfg).items()).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<I", len(header)) + header + struct.pack("<I", len(tensors)))
        for name, t in tensors.items():
            t = t.detach().cpu().contiguous()
            if t.is_floating_point():
                dtype, raw = 0, t.to(torch.float32).numpy().astype("<f4").tobytes()
            else:
                dtype, raw = 1, t.to(torch.int32).numpy().astype("<i4").tobytes()
            key = name.encode()
            f.write(struct.pack("<H", len(key)) + key + struct.pack("<BB", dtype, t.dim()))
            f.write(struct.pack(f"<{t.dim()}I", *t.shape) + raw)


def backbone_tensors(model: K3Mini) -> Dict[str, torch.Tensor]:
    return {k: v for k, v in model.state_dict().items() if not k.startswith(SKIP_PREFIXES)}


def export_checkpoint(checkpoint: Path, out: Path) -> None:
    ckpt = torch.load(checkpoint, map_location="cpu")
    cfg = K3Config(**ckpt["cfg"])
    model = K3Mini(cfg)
    model.load_state_dict(ckpt["state"])
    write_k3w(out, cfg, backbone_tensors(model))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


@torch.no_grad()
def export_fixtures(seq_len: int = 40) -> None:
    for name, overrides in FIXTURES.items():
        torch.manual_seed(0)
        cfg = K3Config(**overrides)
        model = K3Mini(cfg).eval()
        # Move parameters that start at a trivial value (zero queries, zero expert bias, A = 0)
        # so the parity test exercises the real code paths.
        if model.attnres is not None:
            model.attnres.queries.normal_()
        for moe in model.moe_layers():
            moe.bias.normal_(std=0.1)
        for m in model.modules():
            if hasattr(m, "A_log"):
                m.A_log.normal_(std=0.5)
        tokens = torch.randint(0, 256, (1, seq_len))
        logits = model(tokens).logits[0]
        tensors = backbone_tensors(model)
        tensors["ref.tokens"] = tokens[0].to(torch.int32)
        tensors["ref.logits"] = logits
        path = FIXTURE_DIR / f"{name}.k3w"
        write_k3w(path, cfg, tensors)
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1e3:.0f} KB, layers {cfg.layer_kinds()})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, help="a .pt file written by train.py")
    ap.add_argument("--out", type=Path, help="where to write the .k3w file")
    ap.add_argument("--fixtures", action="store_true", help="regenerate the Rust parity-test fixtures")
    a = ap.parse_args()
    if a.fixtures:
        export_fixtures()
    elif a.checkpoint and a.out:
        export_checkpoint(a.checkpoint, a.out)
    else:
        ap.error("give --checkpoint and --out, or --fixtures")


if __name__ == "__main__":
    main()
