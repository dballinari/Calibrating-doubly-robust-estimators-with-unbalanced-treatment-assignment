"""Random forest hyperparameter tuning used in the simulation study."""

from typing import Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import GridSearchCV

from calibrated_dml import undersample_majority

PARAM_GRID = {
    "max_depth": [10, 20, 50, 100],
    "min_samples_leaf": [1, 5, 10],
}


def _grid_search(estimator, x, target, n_folds, n_jobs) -> Tuple[int, int]:
    grid = GridSearchCV(estimator, PARAM_GRID, cv=n_folds, n_jobs=n_jobs)
    grid.fit(x, target)
    return grid.best_params_["min_samples_leaf"], grid.best_params_["max_depth"]


def tune_nuisances(y, w, x, n_folds=2, under_sample=False, rng=None, n_jobs=-1, **rf_kwargs):
    """Return (min_samples_leaf, max_depth) for the treated outcome, control outcome and propensity models."""
    if under_sample:
        y, w, x = undersample_majority(y, w, x, random_state=rng)
    # parallelise the grid search, not the forests
    reg_treated = _grid_search(RandomForestRegressor(**rf_kwargs), x[w == 1], y[w == 1], n_folds, n_jobs)
    reg_not_treated = _grid_search(RandomForestRegressor(**rf_kwargs), x[w == 0], y[w == 0], n_folds, n_jobs)
    propensity = _grid_search(RandomForestClassifier(**rf_kwargs), x, w, n_folds, n_jobs)
    return reg_treated, reg_not_treated, propensity


def most_frequent(values):
    return max(set(values), key=values.count)
