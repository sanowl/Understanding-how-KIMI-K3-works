"""Train small K3 variants on a synthetic task over several seeds; report mean ± spread.

    python3 -m bench.run --task parity --variants k3 k3_beta2 --plan     # print the plan only
    python3 -m bench.run --task parity --variants k3 k3_beta2 --seeds 0 1 2
    python3 -m bench.run --task mqar --summary                           # table from saved results

Results go to runs/bench/<task>/<variant>__seed<seed>.json; finished runs are skipped,
so an interrupted sweep resumes where it stopped. Any K3Config field can be overridden on
the command line (e.g. --d 96) and applies to every variant.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import torch

from bench.tasks import TASKS, accuracy
from k3 import K3Config, K3Mini
from k3.training import Trainer, add_config_args, config_overrides

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "bench"

#: A deliberately small model: layers KDA·KDA·KDA·MLA·MLA, d=64, 8 experts.
BENCH_MODEL = dict(d=64, n_heads=2, head_dim=32, n_hybrid_blocks=1, kv_latent=32, dense_ff=128,
                   latent=32, n_experts=8, top_k=2, d_ff_expert=64, d_ff_shared=64,
                   attnres_block_layers=2, mtp=False)

#: Each variant changes as little as possible relative to "k3".
VARIANTS: Dict[str, dict] = {
    "k3": {},
    "k3_beta2": {"kda_beta_max": 2.0},
    "all_kda": {"attn": "kda"},
    "all_kda_beta2": {"attn": "kda", "kda_beta_max": 2.0},
    "all_mla": {"attn": "mla"},
    "std_residual": {"residual": "standard"},
}


def log(msg: str) -> None:
    print(msg, flush=True)


def result_path(task: str, variant: str, seed: int) -> Path:
    return OUT / task / f"{variant}__seed{seed}.json"


@torch.no_grad()
def evaluate(model: K3Mini, suite: Dict[str, tuple], device: str, micro_batch: int = 64) -> Dict[str, float]:
    model.eval()
    scores = {}
    for name, (x, y) in suite.items():
        correct = scored = 0
        for i in range(0, x.shape[0], micro_batch):
            c, s = accuracy(model(x[i:i + micro_batch].to(device)).logits, y[i:i + micro_batch].to(device))
            correct, scored = correct + c, scored + s
        scores[name] = correct / scored
    return scores


def run_one(task_name: str, variant: str, seed: int, args: argparse.Namespace) -> dict:
    task = TASKS[task_name]()
    cfg = K3Config(**{**BENCH_MODEL, **VARIANTS[variant], **config_overrides(args)})
    torch.manual_seed(seed)
    model = K3Mini(cfg).to(args.device)
    trainer = Trainer(model, args.steps, args.optim, args.lr_muon, args.lr_adam)
    gen = torch.Generator().manual_seed(seed)
    curve, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        x, y = task.train_batch(args.batch, gen)
        stats = trainer.step(x.to(args.device), y.to(args.device))
        if step % 50 == 0 or step == args.steps:
            curve.append({"step": step, "loss": stats["loss"]})
    scores = evaluate(model, task.eval_suite(args.eval_size), args.device)
    return {"task": task_name, "variant": variant, "seed": seed, "steps": args.steps, "batch": args.batch,
            "config": asdict(cfg), "eval": scores, "curve": curve, "seconds": time.time() - t0}


def summarize(task_name: str, variants: List[str]) -> None:
    rows = {}
    for v in variants:
        runs = [json.loads(p.read_text()) for p in sorted((OUT / task_name).glob(f"{v}__seed*.json"))]
        if runs:
            rows[v] = runs
    if not rows:
        log(f"no saved results for task {task_name!r}")
        return
    names = list(next(iter(rows.values()))[0]["eval"])
    log(f"\n{task_name}: accuracy, mean ± half-range over seeds (chance {TASKS[task_name].chance:.3f})")
    log(f"{'variant':>15} {'seeds':>5} " + " ".join(f"{n:>15}" for n in names))
    for v, runs in rows.items():
        cells = []
        for n in names:
            vals = [r["eval"][n] for r in runs]
            spread = (max(vals) - min(vals)) / 2
            cells.append(f"{statistics.mean(vals):.3f} ± {spread:.3f}".rjust(15))
        log(f"{v:>15} {len(runs):>5} " + " ".join(cells))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=sorted(TASKS), required=True)
    ap.add_argument("--variants", nargs="+", default=["k3", "k3_beta2"], choices=sorted(VARIANTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--eval_size", type=int, default=256, help="sequences per evaluation set")
    ap.add_argument("--optim", default="muon_perhead", choices=["muon_perhead", "muon", "adamw"])
    ap.add_argument("--lr_muon", type=float, default=0.02)
    ap.add_argument("--lr_adam", type=float, default=3e-3)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--plan", action="store_true", help="list the runs that would execute, then stop")
    ap.add_argument("--summary", action="store_true", help="only print the table from saved results")
    ap.add_argument("--force", action="store_true", help="re-run even if a result file exists")
    add_config_args(ap)
    args = ap.parse_args()

    if not args.summary:
        todo = [(v, s) for v in args.variants for s in args.seeds
                if args.force or not result_path(args.task, v, s).exists()]
        log(f"{len(todo)} run(s) to do on {args.device}, {args.steps} steps each: "
            + ", ".join(f"{v}/seed{s}" for v, s in todo))
        if args.plan:
            return
        for v, s in todo:
            res = run_one(args.task, v, s, args)
            path = result_path(args.task, v, s)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(res, indent=1))
            log(f"  {v}/seed{s}: " + "  ".join(f"{k} {a:.3f}" for k, a in res["eval"].items())
                + f"  ({res['seconds']:.0f}s)")
    summarize(args.task, args.variants)


if __name__ == "__main__":
    main()
