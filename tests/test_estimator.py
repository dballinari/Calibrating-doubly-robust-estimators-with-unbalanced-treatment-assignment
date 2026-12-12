import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from calibrated_dml import DoublyRobustATE, make_synthetic_data
from calibrated_dml.datasets import TRUE_ATE


def _linear_estimator(**kwargs):
    return DoublyRobustATE(
        outcome_model=LinearRegression(),
        propensity_model=LogisticRegression(),
        **kwargs,
    )


@pytest.mark.parametrize("undersample", [True, False])
def test_estimate_is_close_to_truth(undersample):
    X, w, y = make_synthetic_data(n=4000, share_treated=0.2, random_state=0)
    est = _linear_estimator(undersample=undersample, random_state=0).fit(y, w, X)
    assert abs(est.ate_ - TRUE_ATE) < 4 * est.stderr_ + 0.1
    lower, upper = est.conf_int()
    assert lower < est.ate_ < upper
    assert est.summary()["n"] == len(y)


def test_default_random_forests_run():
    X, w, y = make_synthetic_data(n=300, share_treated=0.1, random_state=1)
    est = DoublyRobustATE(random_state=0).fit(y, w, X)
    assert np.isfinite(est.ate_) and est.stderr_ > 0
    assert np.all((est.propensity_ > 0) & (est.propensity_ < 1))


def test_same_seed_gives_same_folds_and_outcome_predictions():
    X, w, y = make_synthetic_data(n=500, share_treated=0.1, random_state=2)
    a = _linear_estimator(undersample=False, random_state=5).fit(y, w, X)
    b = _linear_estimator(undersample=True, random_state=5).fit(y, w, X)
    np.testing.assert_array_equal(a.fold_ids_, b.fold_ids_)
    np.testing.assert_allclose(a.mu1_, b.mu1_)
    np.testing.assert_allclose(a.mu0_, b.mu0_)
    c = _linear_estimator(undersample=True, random_state=5).fit(y, w, X)
    np.testing.assert_allclose(b.ate_, c.ate_)


def test_calibrated_propensity_matches_treatment_share():
    X, w, y = make_synthetic_data(n=5000, share_treated=0.05, random_state=3)
    est = _linear_estimator(undersample=True, random_state=0).fit(y, w, X)
    assert np.mean(est.propensity_) == pytest.approx(np.mean(w), abs=0.01)


def test_majority_treated_is_supported():
    X, w, y = make_synthetic_data(n=2000, share_treated=0.2, random_state=4)
    est = _linear_estimator(random_state=0).fit(-y, 1 - w, X)  # flip roles
    assert abs(est.ate_ - TRUE_ATE) < 4 * est.stderr_ + 0.1


def test_input_validation():
    X, w, y = make_synthetic_data(n=100, random_state=0)
    with pytest.raises(ValueError):
        _linear_estimator().fit(y, w * 2, X)
    with pytest.raises(ValueError):
        _linear_estimator().fit(y[:-1], w, X)
    with pytest.raises(ValueError):
        _linear_estimator().fit(y, np.zeros_like(w), X)
    with pytest.raises(RuntimeError):
        _linear_estimator().conf_int()


def test_skipped_folds_warn():
    X, w, y = make_synthetic_data(n=200, random_state=0)
    w = np.zeros_like(w)
    w[:3] = 1
    with pytest.warns(RuntimeWarning):
        est = _linear_estimator(n_folds=10, random_state=0).fit(y, w, X)
    assert est.n_skipped_folds_ > 0
    assert np.isnan(est.scores_).any()
