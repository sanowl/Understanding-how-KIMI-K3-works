"""K3-mini: a readable, laptop-scale re-implementation of the Kimi K3 architecture.

Unofficial and not affiliated with Moonshot AI; written from the public technical report.
"""
from .model import K3Config, K3Mini, K3Output
from .muon import Muon, build_optimizers

__all__ = ["K3Config", "K3Mini", "K3Output", "Muon", "build_optimizers"]
