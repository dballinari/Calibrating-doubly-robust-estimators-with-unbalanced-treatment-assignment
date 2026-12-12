import numpy as np
import pytest

from calibrated_dml import (
    aipw_scores,
    calibrate_propensity,
    make_folds,
    mean_and_standard_error,
    treated_to_control_ratio,
    undersample_indices,
    undersample_majority,
)


@pytest.mark.parametrize("w_majority", [0, 1])
def test_undersample_balances_groups(w_majority):
    w = np.array([w_majority] * 90 + [1 - w_majority] * 10)
    idx = undersample_indices(w, random_state=0)
    assert len(idx) == 20
    assert len(set(idx)) == 20
    assert np.sum(w[idx] == 1) == np.sum(w[idx] == 0) == 10


def test_undersample_majority_keeps_rows_aligned():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 3))
    w = (np.arange(50) < 8).astype(int)
    y = X[:, 0] + 10 * w
    y_u, w_u, X_u = undersample_majority(y, w, X, random_state=2)
    np.testing.assert_allclose(y_u, X_u[:, 0] + 10 * w_u)


@pytest.mark.parametrize("share", [0.05, 0.2, 0.8, 0.95])
def test_calibration_recovers_true_propensity(share):
    # If p is the true propensity in the population and the majority group is
    # under-sampled to the size of the minority, the balanced-sample propensity
    # is p_s = p / (p + r (1 - p)); calibration must invert this map.
    r = share / (1 - share)
    p = np.linspace(0.01, 0.99, 50)
    p_balanced = p / (p + r * (1 - p))
    np.testing.assert_allclose(calibrate_propensity(p_balanced, r), p)


def test_calibration_identity_when_balanced():
    p = np.linspace(0, 1, 11)
    np.testing.assert_allclose(calibrate_propensity(p, 1.0), p)


def test_calibrated_scores_stay_in_unit_interval():
    p = np.linspace(0, 1, 101)
    for r in [0.01, 0.5, 2.0, 100.0]:
        out = calibrate_propensity(p, r)
        assert np.all((out >= 0) & (out <= 1))


def test_ratio():
    assert treated_to_control_ratio([1, 0, 0, 0]) == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        treated_to_control_ratio([0, 0])


def test_make_folds_partition():
    folds = make_folds(11, 3, random_state=0)
    assert len(folds) == 3
    np.testing.assert_array_equal(np.sort(np.concatenate(folds)), np.arange(11))


def test_aipw_scores_with_oracle_nuisances():
    y = np.array([3.0, 1.0, 2.0, 0.0])
    w = np.array([1, 0, 1, 0])
    mu1 = np.array([3.0, 2.0, 2.0, 1.0])
    mu0 = np.array([1.0, 1.0, 0.0, 0.0])
    e = np.full(4, 0.5)
    # residuals are zero, so the scores equal mu1 - mu0
    np.testing.assert_allclose(aipw_scores(y, w, mu1, mu0, e), mu1 - mu0)


def test_mean_and_standard_error_ignores_nan():
    mean, se = mean_and_standard_error(np.array([1.0, 3.0, np.nan]))
    assert mean == pytest.approx(2.0)
    assert se == pytest.approx(np.sqrt(1.0 / 2))
