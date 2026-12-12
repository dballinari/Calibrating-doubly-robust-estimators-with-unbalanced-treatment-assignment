"""Data generating processes used in the simulation study of the paper."""

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from calibrated_dml import make_synthetic_data
from calibrated_dml.datasets import MIN_COVARIATES, TRUE_ATE


class SyntheticData:
    """Simulation 1: synthetic DGP (see ``calibrated_dml.make_synthetic_data``). True ATE is 1."""

    def __init__(self, p: int = None, sigma: float = 1):
        self.p = MIN_COVARIATES if p is None else p
        if self.p < MIN_COVARIATES:
            raise ValueError(f"Number of covariates must be at least {MIN_COVARIATES}")
        self.sigma = sigma

    def generate_sample(self, n: int, share_treated: float, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return make_synthetic_data(n=n, p=self.p, share_treated=share_treated, sigma=self.sigma, random_state=rng)

    def get_true_ate(self) -> float:
        return TRUE_ATE


class EmpiricalMonteCarlo:
    """Simulation 2: empirical Monte Carlo study.

    Follows Huber et al. (2013, https://www.sciencedirect.com/science/article/abs/pii/S0304407613000390)
    and Lechner and Wunsch (2013, https://www.sciencedirect.com/science/article/abs/pii/S0927537113000134).
    Placebo treatments are assigned among the non-treated, so the true ATE is 0.
    """

    _ATE = 0
    _MIN_PROPENSITY = 0.05

    def __init__(self, data: pd.DataFrame, y_col: str, w_col: str, X_cols: List[str]):
        self.data = data
        self.y_col = y_col
        self.w_col = w_col
        self.X_cols = X_cols
        self._initialize_components()

    def _standardize(self, df: pd.DataFrame) -> pd.DataFrame:
        return (df[self.X_cols] - self.mean_x) / self.std_x

    def _initialize_components(self):
        self.data_non_treated = self.data.loc[self.data[self.w_col] == 0].copy()
        self.mean_x = self.data[self.X_cols].mean()
        self.std_x = self.data[self.X_cols].std()
        # logistic regression for the treatment assignment
        self.propensity_model = LogisticRegression(penalty=None, solver="lbfgs")
        self.propensity_model.fit(self._standardize(self.data), self.data[self.w_col])
        # remove observations with extreme propensity scores
        p = self.propensity_model.predict_proba(self._standardize(self.data_non_treated))[:, 1]
        self.data_non_treated = self.data_non_treated.loc[(p >= self._MIN_PROPENSITY) & (p <= 1 - self._MIN_PROPENSITY)]
        self.non_treated_avg_propensity = self.propensity_model.predict_proba(self._standardize(self.data_non_treated))[:, 1].mean()

    def generate_sample(self, n: int, share_treated: float, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        random_data = self.data_non_treated.sample(n=n, replace=True, random_state=rng)
        propensity_scores = self.propensity_model.predict_proba(self._standardize(random_data))[:, 1]
        scaling_factor = self.non_treated_avg_propensity / share_treated
        random_data[self.w_col] = (propensity_scores / scaling_factor > rng.uniform(size=n)).astype(int)
        return random_data[self.X_cols].values, random_data[self.w_col].values, random_data[self.y_col].values

    def get_true_ate(self) -> float:
        return self._ATE
