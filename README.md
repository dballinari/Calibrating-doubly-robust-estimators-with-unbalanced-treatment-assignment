# calibrated-dml

[![tests](https://github.com/dballinari/Calibrating-doubly-robust-estimators-with-unbalanced-treatment-assignment/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/dballinari/Calibrating-doubly-robust-estimators-with-unbalanced-treatment-assignment/actions/workflows/tests.yml)
[![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/dballinari/Calibrating-doubly-robust-estimators-with-unbalanced-treatment-assignment/badges/coverage.json)](https://github.com/dballinari/Calibrating-doubly-robust-estimators-with-unbalanced-treatment-assignment/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/calibrated-dml)](https://pypi.org/project/calibrated-dml/)
[![Python versions](https://img.shields.io/pypi/pyversions/calibrated-dml)](https://pypi.org/project/calibrated-dml/)
[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue)](https://github.com/dballinari/Calibrating-doubly-robust-estimators-with-unbalanced-treatment-assignment/blob/main/LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.econlet.2024.111838-blue)](https://doi.org/10.1016/j.econlet.2024.111838)
[![arXiv](https://img.shields.io/badge/arXiv-2403.01585-b31b1b)](https://arxiv.org/abs/2403.01585)

Calibrated doubly robust (DML / AIPW) estimators of the average treatment effect when the treatment assignment is unbalanced, i.e. when very few (or very many) units are treated.

This package implements the method of the paper ["Calibrating doubly-robust estimators with unbalanced treatment assignment"](https://doi.org/10.1016/j.econlet.2024.111838), *Economics Letters* 241 (2024), 111838 ([preprint](https://arxiv.org/abs/2403.01585)). In each cross-fitting fold, the propensity score model is trained on a balanced sample obtained by under-sampling the majority treatment group, and its predictions are then calibrated back to the original treatment share. This keeps the estimated propensity scores away from zero and stabilises the inverse probability weights.

## Installation

```bash
pip install calibrated-dml
```

or, from a clone of this repository:

```bash
pip install -e .
```

## Quick start

```python
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from calibrated_dml import DoublyRobustATE, make_synthetic_data

X, w, y = make_synthetic_data(n=2000, share_treated=0.05, random_state=0)  # true ATE = 1

est = DoublyRobustATE(
    outcome_model=RandomForestRegressor(min_samples_leaf=5),
    propensity_model=RandomForestClassifier(min_samples_leaf=5),
    n_folds=2,
    undersample=True,   # the calibrated estimator; False gives standard DML
    random_state=0,
).fit(y, w, X)

est.ate_, est.stderr_, est.conf_int(alpha=0.05)
```

Any scikit-learn compatible regressor and classifier (with `predict_proba`) can be used. Separate models for the treated and control outcomes can be given with `outcome_model` and `outcome_model_control`. After fitting, the out-of-fold nuisance predictions (`mu1_`, `mu0_`, `propensity_`) and the doubly robust pseudo-outcomes (`scores_`) are available.

See [`examples/quickstart.py`](https://github.com/dballinari/Calibrating-doubly-robust-estimators-with-unbalanced-treatment-assignment/blob/main/examples/quickstart.py) for a comparison with standard DML.

### Building blocks

The steps of the estimator are also exposed as functions:

| Function | Purpose |
| --- | --- |
| `undersample_majority(y, w, X)` / `undersample_indices(w)` | Balanced sub-sample by under-sampling the majority treatment group |
| `calibrate_propensity(p, ratio)` | Map propensity scores from the balanced sample back to the original treatment share |
| `aipw_scores(y, w, mu1, mu0, propensity, clip, normalize)` | Doubly robust pseudo-outcomes |
| `mean_and_standard_error(scores)` | ATE estimate and its standard error |
| `make_folds(n, n_folds)` | Random cross-fitting folds |
| `make_synthetic_data(n, p, share_treated, sigma)` | Synthetic DGP of the paper (true ATE = 1) |

## Replicating the paper's simulation study

The simulation code lives in [`simulation/`](https://github.com/dballinari/Calibrating-doubly-robust-estimators-with-unbalanced-treatment-assignment/tree/main/simulation) and uses the package. It implements two strategies:

- **Simulation 1**: synthetic DGP
- **Simulation 2**: empirical Monte Carlo study

```bash
pip install -e ".[simulation]"
python simulation/run_simulation.py --num_simulations 100 --share_treated 0.1
```

When `--data_path` is not given, the synthetic DGP is used. Otherwise the empirical Monte Carlo study is run on the CSV file, which must contain the columns `y`, `w` and `X0, ..., X{p-1}`. The data used in the paper is available at https://doi.org/10.23662/FORS-DS-1203-1. Results are saved to `results/` as `.npz` files, and a bias / RMSE / coverage table is printed. Installing `scikit-learn-intelex` speeds up the random forests on Intel CPUs and is used automatically when present.

## Development

```bash
pip install -e ".[test]"
pytest
```

### Releasing

1. Bump `__version__` in `src/calibrated_dml/__init__.py` and merge to `main`.
2. Create a GitHub release with tag `v<version>` (e.g. `v0.1.0`). The `release` workflow tests, builds and publishes to PyPI.

To try a release first, run the `release` workflow manually from the Actions tab with target `testpypi`.

## Citation

If you use this package, please cite:

> Ballinari, D. (2024). Calibrating doubly-robust estimators with unbalanced treatment assignment. *Economics Letters*, 241, 111838. https://doi.org/10.1016/j.econlet.2024.111838

```bibtex
@article{ballinari2024calibrating,
  title   = {Calibrating doubly-robust estimators with unbalanced treatment assignment},
  author  = {Ballinari, Daniele},
  journal = {Economics Letters},
  volume  = {241},
  pages   = {111838},
  year    = {2024},
  doi     = {10.1016/j.econlet.2024.111838}
}
```

## License

BSD 3-Clause, see [LICENSE](https://github.com/dballinari/Calibrating-doubly-robust-estimators-with-unbalanced-treatment-assignment/blob/main/LICENSE).
