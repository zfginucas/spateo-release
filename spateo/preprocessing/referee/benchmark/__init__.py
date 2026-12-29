"""Unified deterministic perturbation generator, downstream 3D utility oracles, and exact evaluator."""

from .downstream_oracle import evaluate_window_utility
from .perturb import PerturbSpec, apply_perturbation

__all__ = ["PerturbSpec", "apply_perturbation", "evaluate_window_utility"]
