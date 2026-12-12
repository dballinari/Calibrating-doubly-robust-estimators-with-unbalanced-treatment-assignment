"""Building blocks of the calibrated doubly robust estimator.

These functions are public so that they can be combined freely, e.g. to
reproduce the comparisons of the paper or to plug the calibration step into
another cross-fitting routine.
"""

from __future__ import annotations

from typing import List, Tuple, Union

import numpy as np

RandomState = Union[None, int, np.random.Generator]


def _as_generator(random_state: RandomState) -> np.random.Generator:
    if isinstance(random_state, np.random.Generator):
        return random_state
    return np.random.default_rng(random_state)


def treated_to_control_ratio(w: np.ndarray) -> float:
    """Return the ratio ``n_treated / n_control`` of a binary treatment vector."""
    w = np.asarray(w)
    n_treated = np.sum(w == 1)
    n_control = np.sum(w == 0)
    if n_treated == 0 or n_control == 0:
        raise ValueError("The treatment vector must contain treated and control units.")
    return float(n_treated / n_control)


def undersample_indices(w: np.ndarray, random_state: RandomState = None) -> np.ndarray:
    """Indices of a balanced sub-sample obtained by under-sampling the majority group.

    All units of the minority treatment group are kept, and the same number of
    units is drawn without replacement from the majority group.

    Parameters
    ----------
    w : array-like of shape (n,)
        Binary treatment indicator.
    random_state : None, int or numpy.random.Generator
        Controls the random draw.

    Returns
    -------
    numpy.ndarray
        Indices into ``w`` of the balanced sub-sample. Minority units come
        first, followed by the drawn majority units.
    """
    w = np.asarray(w)
    rng = _as_generator(random_state)
    idx_treated = np.flatnonzero(w == 1)
    idx_control = np.flatnonzero(w == 0)
    if len(idx_treated) > len(idx_control):
        minority, majority = idx_control, idx_treated
    else:
        minority, majority = idx_treated, idx_control
    drawn = rng.choice(majority, size=len(minority), replace=False)
    return np.concatenate((minority, drawn))


def undersample_majority(
    y: np.ndarray,
    w: np.ndarray,
    X: np.ndarray,
    random_state: RandomState = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Under-sample the majority treatment group so that both groups have equal size.

    Returns the sub-sampled ``(y, w, X)``. See :func:`undersample_indices`.
    """
    idx = undersample_indices(w, random_state)
    return np.asarray(y)[idx], np.asarray(w)[idx], np.asarray(X)[idx]


def calibrate_propensity(propensity: np.ndarray, ratio: float) -> np.ndarray:
    """Map propensity scores estimated on a balanced sample back to the original scale.

    If a classifier is trained on a sample in which the majority treatment
    group was under-sampled to the size of the minority group, its predicted
    probabilities ``p_s`` correspond to a 50/50 treatment share. With
    ``ratio = n_treated / n_control`` in the original sample, Bayes' rule gives
    the calibrated score

    .. math:: p = \\frac{r p_s}{r p_s + 1 - p_s}.

    The formula holds whether the treated or the control group was the
    majority.

    Parameters
    ----------
    propensity : array-like
        Propensity scores estimated on the under-sampled data.
    ratio : float
        Ratio of treated to control units in the original (not under-sampled)
        sample.

    Returns
    -------
    numpy.ndarray
        Calibrated propensity scores.
    """
    if ratio <= 0:
        raise ValueError("ratio must be strictly positive.")
    p = np.asarray(propensity, dtype=float)
    return ratio * p / (ratio * p + 1.0 - p)


def make_folds(n: int, n_folds: int, random_state: RandomState = None) -> List[np.ndarray]:
    """Randomly split ``range(n)`` into ``n_folds`` folds of (almost) equal size."""
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2.")
    rng = _as_generator(random_state)
    return np.array_split(rng.permutation(n), n_folds)


def aipw_scores(
    y: np.ndarray,
    w: np.ndarray,
    mu1: np.ndarray,
    mu0: np.ndarray,
    propensity: np.ndarray,
    clip: float = 1e-10,
    normalize: bool = False,
) -> np.ndarray:
    """Doubly robust (AIPW) pseudo-outcomes for the average treatment effect.

    .. math::
        \\psi_i = \\hat\\mu_1(x_i) - \\hat\\mu_0(x_i)
        + \\frac{w_i}{\\hat e(x_i)}(y_i - \\hat\\mu_1(x_i))
        - \\frac{1-w_i}{1-\\hat e(x_i)}(y_i - \\hat\\mu_0(x_i))

    Parameters
    ----------
    y, w : array-like of shape (n,)
        Outcome and binary treatment.
    mu1, mu0 : array-like of shape (n,)
        Predicted outcomes under treatment and under control.
    propensity : array-like of shape (n,)
        Predicted treatment probabilities.
    clip : float, default=1e-10
        Propensity scores are clipped to ``[clip, 1 - clip]``.
    normalize : bool, default=False
        If True, the inverse probability weights of each group are divided by
        their mean (Hajek-type normalisation).

    Returns
    -------
    numpy.ndarray
        Pseudo-outcomes whose mean is the ATE estimate. Entries are NaN where
        any input is NaN.
    """
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    e = np.clip(np.asarray(propensity, dtype=float), clip, 1.0 - clip)
    weight_treated = w / e
    weight_control = (1.0 - w) / (1.0 - e)
    if normalize:
        weight_treated = weight_treated / np.nanmean(weight_treated)
        weight_control = weight_control / np.nanmean(weight_control)
    return mu1 - mu0 + weight_treated * (y - mu1) - weight_control * (y - mu0)


def mean_and_standard_error(scores: np.ndarray) -> Tuple[float, float]:
    """Mean of the pseudo-outcomes and its standard error, ignoring NaNs."""
    scores = np.asarray(scores, dtype=float)
    n = np.sum(~np.isnan(scores))
    if n == 0:
        return float("nan"), float("nan")
    return float(np.nanmean(scores)), float(np.sqrt(np.nanvar(scores) / n))
