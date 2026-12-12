"""Benchmark adjustment of the paper that is not part of the package."""

import numpy as np


def trimmed_aipw_scores(y, w, mu1, mu0, propensity, trimming=0.04, clip=1e-10):
    """AIPW pseudo-outcomes with trimmed inverse probability weights.

    Weights whose share of their group's total weight exceeds ``trimming`` are
    set to the value ``trimming`` (not to ``trimming`` times the total), and the
    weights are then normalised to mean one. Since typical inverse probability
    weights are far larger than 0.04, this effectively discards those
    observations, i.e. it reproduces the trimming rule of Huber, Lechner and
    Wunsch (2013), which sets such weights to zero. This is the exact rule used
    for the "trimmed" estimator in the paper's simulations.
    """
    e = np.clip(propensity, clip, 1 - clip)
    weight_treated = w / e
    weight_control = (1 - w) / (1 - e)
    weight_treated[weight_treated / np.nansum(weight_treated) > trimming] = trimming
    weight_control[weight_control / np.nansum(weight_control) > trimming] = trimming
    weight_treated = weight_treated / np.nanmean(weight_treated)
    weight_control = weight_control / np.nanmean(weight_control)
    return mu1 - mu0 + weight_treated * (y - mu1) - weight_control * (y - mu0)
