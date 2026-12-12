"""Compare standard and calibrated DML when only 5% of units are treated."""

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from calibrated_dml import DoublyRobustATE, make_synthetic_data

X, w, y = make_synthetic_data(n=2000, share_treated=0.05, random_state=0)
print(f"treated units: {w.sum()} of {len(w)} (true ATE = 1)")

for undersample in (False, True):
    est = DoublyRobustATE(
        outcome_model=RandomForestRegressor(min_samples_leaf=5, random_state=0),
        propensity_model=RandomForestClassifier(min_samples_leaf=5, random_state=0),
        undersample=undersample,
        random_state=0,
    ).fit(y, w, X)
    lower, upper = est.conf_int()
    label = "calibrated (under-sampled)" if undersample else "standard DML"
    print(f"{label:<28} ATE = {est.ate_:7.3f}  SE = {est.stderr_:.3f}  95% CI = [{lower:.3f}, {upper:.3f}]")
