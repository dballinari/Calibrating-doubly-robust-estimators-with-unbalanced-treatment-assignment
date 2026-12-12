"""Calibrated doubly robust estimators for unbalanced treatment assignment.

Implements the method of Ballinari (2024), "Calibrating doubly-robust
estimators with unbalanced treatment assignment", Economics Letters 241,
111838 (https://doi.org/10.1016/j.econlet.2024.111838).
"""

from ._core import (
    aipw_scores,
    calibrate_propensity,
    make_folds,
    mean_and_standard_error,
    treated_to_control_ratio,
    undersample_indices,
    undersample_majority,
)
from ._estimator import DoublyRobustATE
from .datasets import make_synthetic_data

__version__ = "0.1.0"

__all__ = [
    "DoublyRobustATE",
    "aipw_scores",
    "calibrate_propensity",
    "make_folds",
    "make_synthetic_data",
    "mean_and_standard_error",
    "treated_to_control_ratio",
    "undersample_indices",
    "undersample_majority",
]
