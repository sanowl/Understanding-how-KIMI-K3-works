"""Instantiate the full Kimi K3 configuration on the meta device (no memory, no compute)
and compare its parameter counts with Table 1 of the report.

    python3 scripts/param_count.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from k3 import K3Config, K3Mini  # noqa: E402

REPORTED = {"total": 2.78e12, "active": 104.2e9, "vision": 401e6}


def main() -> None:
    cfg = K3Config.kimi_k3()
    with torch.device("meta"):
        model = K3Mini(cfg)
    counts = model.param_counts()
    kinds = cfg.layer_kinds()
    print(f"layers: {len(kinds)}  ({kinds.count('kda')} KDA + {kinds.count('mla')} MLA)   [report: 93 = 69 + 24]")
    for key, reported in REPORTED.items():
        ours = counts[key]
        print(f"{key:>7}: {ours / 1e9:9.1f}B   report {reported / 1e9:9.1f}B   ({100 * (ours / reported - 1):+.1f}%)")
    print(f"    mtp: {counts['mtp'] / 1e9:9.1f}B   (not included in the report's totals)")
    print(f"   proj: {counts['projector'] / 1e9:9.2f}B   (vision→LLM projector, not in the ViT count)")


if __name__ == "__main__":
    main()
