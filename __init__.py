"""
Rare Behavior Estimation via Logit Interpolation

A technique for estimating the probability of rare behaviors in language models
without needing to observe them directly through extensive sampling.
"""

from .config import ExperimentConfig, EXPERIMENTS
from .model import load_model, interpolated_generation_batched
from .detectors import create_detector, HaikuJudge
from .estimator import estimate_behavior_probability, extrapolate_to_alpha_1

__all__ = [
    "ExperimentConfig",
    "EXPERIMENTS",
    "load_model",
    "interpolated_generation_batched",
    "create_detector",
    "HaikuJudge",
    "estimate_behavior_probability",
    "extrapolate_to_alpha_1",
]
