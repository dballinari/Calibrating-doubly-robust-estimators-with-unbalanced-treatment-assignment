"""Cross-fitted doubly robust ATE estimator with calibrated under-sampling."""

from __future__ import annotations

import warnings
from statistics import NormalDist
from typing import Tuple

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from ._core import (
    RandomState,
    aipw_scores,
    calibrate_propensity,
    make_folds,
    mean_and_standard_error,
    treated_to_control_ratio,
    undersample_indices,
)


def _seed_sequences(random_state: RandomState, n: int):
    if isinstance(random_state, np.random.Generator):
        random_state = int(random_state.integers(2**63))
    return np.random.SeedSequence(random_state).spawn(n)


class DoublyRobustATE(BaseEstimator):
    """Cross-fitted doubly robust (AIPW / DML) estimator of the average treatment effect.

    With ``undersample=True`` (the default) the propensity model is trained, in
    every fold, on a balanced sample obtained by under-sampling the majority
    treatment group. Its predictions are then mapped back to the original
    treatment share with :func:`calibrate_propensity`. This is the estimator
    proposed in Ballinari (2024), "Calibrating doubly-robust estimators with
    unbalanced treatment assignment", Economics Letters 241, 111838
    (https://doi.org/10.1016/j.econlet.2024.111838), and
    it stabilises the estimator when few units are treated (or few are not).

    With ``undersample=False`` the class is a standard cross-fitted AIPW
    estimator.

    Parameters
    ----------
    outcome_model : regressor, default=None
        Model for ``E[Y | X, W=1]``. Cloned before fitting. Defaults to
        ``RandomForestRegressor()``.
    propensity_model : classifier, default=None
        Model for ``P(W=1 | X)``; must implement ``predict_proba``. Cloned
        before fitting. Defaults to ``RandomForestClassifier()``.
    outcome_model_control : regressor, default=None
        Model for ``E[Y | X, W=0]``. If None, a clone of ``outcome_model`` is used.
    n_folds : int, default=2
        Number of cross-fitting folds.
    undersample : bool, default=True
        Train the propensity model on an under-sampled, balanced version of
        each training fold and calibrate its predictions.
    clip : float, default=1e-10
        Propensity scores are clipped to ``[clip, 1 - clip]``.
    normalize : bool, default=False
        Normalise the inverse probability weights of each group to mean one.
    random_state : None, int or numpy.random.Generator, default=None
        Controls the fold split and the under-sampling. The randomness of the
        nuisance models themselves is set through their own ``random_state``.

    Attributes
    ----------
    ate_ : float
        Estimated average treatment effect.
    stderr_ : float
        Standard error of ``ate_``.
    scores_ : numpy.ndarray of shape (n,)
        Doubly robust pseudo-outcomes; ``ate_`` is their mean.
    mu1_, mu0_ : numpy.ndarray of shape (n,)
        Out-of-fold outcome predictions under treatment and control.
    propensity_ : numpy.ndarray of shape (n,)
        Out-of-fold propensity scores (calibrated if ``undersample=True``).
    fold_ids_ : numpy.ndarray of shape (n,)
        Fold of each observation.
    n_skipped_folds_ : int
        Folds skipped because a training or test fold lacked treated or
        control units. Their observations get NaN predictions and are ignored.

    Examples
    --------
    >>> from calibrated_dml import DoublyRobustATE, make_synthetic_data
    >>> X, w, y = make_synthetic_data(n=1000, share_treated=0.1, random_state=0)
    >>> est = DoublyRobustATE(random_state=0).fit(y, w, X)
    >>> lower, upper = est.conf_int()
    """

    def __init__(
        self,
        outcome_model=None,
        propensity_model=None,
        outcome_model_control=None,
        n_folds: int = 2,
        undersample: bool = True,
        clip: float = 1e-10,
        normalize: bool = False,
        random_state: RandomState = None,
    ):
        self.outcome_model = outcome_model
        self.propensity_model = propensity_model
        self.outcome_model_control = outcome_model_control
        self.n_folds = n_folds
        self.undersample = undersample
        self.clip = clip
        self.normalize = normalize
        self.random_state = random_state

    def _models(self):
        outcome_treated = (
            RandomForestRegressor() if self.outcome_model is None else self.outcome_model
        )
        outcome_control = (
            outcome_treated if self.outcome_model_control is None else self.outcome_model_control
        )
        propensity = (
            RandomForestClassifier() if self.propensity_model is None else self.propensity_model
        )
        if not hasattr(propensity, "predict_proba"):
            raise TypeError("propensity_model must implement predict_proba.")
        return outcome_treated, outcome_control, propensity

    def fit(self, y, w, X) -> "DoublyRobustATE":
        """Estimate the average treatment effect.

        Parameters
        ----------
        y : array-like of shape (n,)
            Outcome.
        w : array-like of shape (n,)
            Binary treatment indicator (0/1).
        X : array-like of shape (n, p)
            Covariates.

        Returns
        -------
        self
        """
        y, w, X = _validate_inputs(y, w, X)
        n = len(y)
        outcome_treated, outcome_control, propensity_model = self._models()
        fold_ss, undersample_ss = _seed_sequences(self.random_state, 2)
        undersample_rng = np.random.default_rng(undersample_ss)
        ratio = treated_to_control_ratio(w)

        folds = make_folds(n, self.n_folds, np.random.default_rng(fold_ss))
        mu1 = np.full(n, np.nan)
        mu0 = np.full(n, np.nan)
        e = np.full(n, np.nan)
        fold_ids = np.empty(n, dtype=int)
        skipped = 0

        for k, idx_test in enumerate(folds):
            fold_ids[idx_test] = k
            idx_train = np.concatenate([f for j, f in enumerate(folds) if j != k])
            w_train, w_test = w[idx_train], w[idx_test]
            if not (_has_both_groups(w_train) and _has_both_groups(w_test)):
                skipped += 1
                continue
            X_train, y_train, X_test = X[idx_train], y[idx_train], X[idx_test]

            treated = w_train == 1
            mu1[idx_test] = clone(outcome_treated).fit(X_train[treated], y_train[treated]).predict(X_test)
            mu0[idx_test] = clone(outcome_control).fit(X_train[~treated], y_train[~treated]).predict(X_test)

            if self.undersample:
                idx_bal = undersample_indices(w_train, undersample_rng)
                model = clone(propensity_model).fit(X_train[idx_bal], w_train[idx_bal])
                e[idx_test] = calibrate_propensity(_prob_treated(model, X_test), ratio)
            else:
                model = clone(propensity_model).fit(X_train, w_train)
                e[idx_test] = _prob_treated(model, X_test)

        if skipped == self.n_folds:
            raise ValueError(
                "Every fold lacks treated or control units; reduce n_folds or use more data."
            )
        if skipped:
            warnings.warn(
                f"{skipped} of {self.n_folds} folds lacked treated or control units and "
                "were left out of the estimate.",
                RuntimeWarning,
                stacklevel=2,
            )

        self.mu1_, self.mu0_, self.propensity_ = mu1, mu0, e
        self.fold_ids_ = fold_ids
        self.n_skipped_folds_ = skipped
        self.scores_ = aipw_scores(y, w, mu1, mu0, e, clip=self.clip, normalize=self.normalize)
        self.ate_, self.stderr_ = mean_and_standard_error(self.scores_)
        return self

    def conf_int(self, alpha: float = 0.05) -> Tuple[float, float]:
        """Normal-approximation ``(1 - alpha)`` confidence interval for the ATE."""
        self._check_fitted()
        z = NormalDist().inv_cdf(1 - alpha / 2)
        return self.ate_ - z * self.stderr_, self.ate_ + z * self.stderr_

    def summary(self, alpha: float = 0.05) -> dict:
        """ATE, standard error and confidence interval as a dictionary."""
        lower, upper = self.conf_int(alpha)
        return {
            "ate": self.ate_,
            "stderr": self.stderr_,
            "ci_lower": lower,
            "ci_upper": upper,
            "alpha": alpha,
            "n": int(np.sum(~np.isnan(self.scores_))),
        }

    def _check_fitted(self):
        if not hasattr(self, "ate_"):
            raise RuntimeError("Call fit before using this method.")


def _prob_treated(model, X: np.ndarray) -> np.ndarray:
    classes = list(model.classes_)
    return model.predict_proba(X)[:, classes.index(1)]


def _has_both_groups(w: np.ndarray) -> bool:
    return bool(np.any(w == 1) and np.any(w == 0))


def _validate_inputs(y, w, X):
    y = np.asarray(y, dtype=float).ravel()
    w = np.asarray(w).ravel()
    X = np.asarray(X)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")
    if not (len(y) == len(w) == X.shape[0]):
        raise ValueError("y, w and X must have the same number of observations.")
    if not np.isin(w, (0, 1)).all():
        raise ValueError("w must be a binary 0/1 treatment indicator.")
    w = w.astype(int)
    if not _has_both_groups(w):
        raise ValueError("The sample must contain treated and control units.")
    return y, w, X
