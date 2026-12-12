"""Synthetic data with an unbalanced treatment assignment."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy import stats

from ._core import RandomState, _as_generator

MIN_COVARIATES = 6
TRUE_ATE = 1.0


def make_synthetic_data(
    n: int,
    p: int = MIN_COVARIATES,
    share_treated: float = 0.5,
    sigma: float = 1.0,
    random_state: RandomState = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw a sample from the synthetic design of the paper. The true ATE is 1.

    Covariates are uniform on ``[0, 1]^p``. The propensity score follows
    Kuenzel et al. (2019), scaled so that on average ``share_treated`` of the
    units are treated. The baseline outcome is a scaled Friedman (1991)
    function and the individual effect is ``x0 + x1`` (setup A of Nie and
    Wager, 2017).

    Parameters
    ----------
    n : int
        Sample size.
    p : int, default=6
        Number of covariates; at least 6.
    share_treated : float, default=0.5
        Expected share of treated units.
    sigma : float, default=1.0
        Standard deviation of the outcome noise.
    random_state : None, int or numpy.random.Generator
        Seed or generator.

    Returns
    -------
    X : numpy.ndarray of shape (n, p)
    w : numpy.ndarray of shape (n,)
    y : numpy.ndarray of shape (n,)
    """
    if p < MIN_COVARIATES:
        raise ValueError(f"p must be at least {MIN_COVARIATES}.")
    if not 0 < share_treated < 1:
        raise ValueError("share_treated must lie strictly between 0 and 1.")
    rng = _as_generator(random_state)
    X = rng.uniform(size=(n, p))
    alpha = share_treated * 21 / 31
    e = alpha * (1 + stats.beta.cdf(np.min(X[:, :2], axis=1), 2, 4))
    w = rng.binomial(1, np.clip(e, 0, 1))
    baseline = np.sin(np.pi * X[:, 0] * X[:, 1]) + 2 * (X[:, 2] - 0.5) ** 2 + X[:, 3] + 0.5 * X[:, 4]
    tau = X[:, 0] + X[:, 1]
    y = baseline + (w - 0.5) * tau + sigma * rng.normal(size=n)
    return X, w, y
