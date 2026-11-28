"""Train K3-mini (byte-level) on tiny Shakespeare.

    python3 train.py --name k3                          # the full K3 recipe
    python3 train.py --name std_residual --residual standard
    python3 train.py --name swiglu --act swiglu --optim adamw

Every ``K3Config`` field is a flag. Needs data/tinyshakespeare.txt (scripts/download_data.sh).
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from k3 import K3Mini
from k3.training import Trainer, add_config_args, config_from_args

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "tinyshakespeare.txt"


def log(msg: str) -> None:
    print(msg, flush=True)


def get_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="k3")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--optim", default="muon_perhead", choices=["muon_perhead", "muon", "adamw"])
    ap.add_argument("--lr_muon", type=float, default=0.02)
    ap.add_argument("--lr_adam", type=float, default=3e-3)
    ap.add_argument("--qk_clip_tau", type=float, default=100.0, help="MuonClip threshold; <=0 disables")
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    add_config_args(ap)
    return ap.parse_args()


def main() -> None:
    a = get_args()
    if not DATA.exists():
        raise SystemExit(f"missing {DATA}; run scripts/download_data.sh first")
    torch.manual_seed(a.seed)
    cfg = config_from_args(a)

    data = torch.frombuffer(bytearray(DATA.read_bytes()), dtype=torch.uint8).long()
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]

    def batch(d: torch.Tensor, gen: torch.Generator = None):
        ix = torch.randint(len(d) - a.seq - 1, (a.batch,), generator=gen)
        x = torch.stack([d[i:i + a.seq] for i in ix])
        y = torch.stack([d[i + 1:i + a.seq + 1] for i in ix])
        return x.to(a.device), y.to(a.device)

    model = K3Mini(cfg).to(a.device)
    pc = model.param_counts()
    log(f"[{a.name}] layers={cfg.layer_kinds()}\n  params: total {pc['total']/1e6:.2f}M, "
        f"active {pc['active']/1e6:.2f}M, mtp {pc['mtp']/1e6:.2f}M")
    trainer = Trainer(model, a.steps, a.optim, a.lr_muon, a.lr_adam, qk_clip_tau=a.qk_clip_tau)

    @torch.no_grad()
    def evaluate(iters: int = 10) -> float:
        model.eval()
        gen = torch.Generator().manual_seed(1234)          # same validation batches every time
        losses = [model(*batch(val_data, gen)).lm_loss.item() for _ in range(iters)]
        model.train()
        return sum(losses) / len(losses)

    history = {"name": a.name, "config": asdict(cfg), "args": vars(a), "train": [], "val": []}
    t0 = time.time()
    for step in range(1, a.steps + 1):
        stats = trainer.step(*batch(train_data))
        if step % 10 == 0 or step == 1:
            rec = {"step": step, **stats, "act_peak": model.activation_peak(), "time": time.time() - t0}
            history["train"].append(rec)
            if step % 50 == 0 or step == 1:
                log(f"  step {step:5d}  loss {rec['loss']:.3f}  gnorm {rec['gnorm']:.2f}  "
                    f"maxvio {rec.get('maxvio', 0):.3f}  act_peak {rec['act_peak']:.1f}  ({rec['time']:.0f}s)")
        if step % a.eval_every == 0 or step == a.steps:
            v = evaluate()
            history["val"].append({"step": step, "loss": v})
            log(f"  step {step:5d}  VAL {v:.4f}")

    out_dir = ROOT / "runs"
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"{a.name}.json").write_text(json.dumps(history, indent=1))
    torch.save({"cfg": asdict(cfg), "state": model.state_dict()}, out_dir / f"{a.name}.pt")
    log(f"[{a.name}] final val {history['val'][-1]['loss']:.4f}  time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
