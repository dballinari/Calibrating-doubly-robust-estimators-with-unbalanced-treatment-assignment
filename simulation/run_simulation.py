"""Simulation study of "Calibrating doubly-robust estimators with unbalanced treatment assignment".

Run from the repository root after ``pip install -e ".[simulation]"``:

    python simulation/run_simulation.py --num_simulations 100 --share_treated 0.1

Without ``--data_path`` the synthetic DGP is used (Simulation 1); with a CSV
file holding columns ``y``, ``w`` and ``X0, ..., X{p-1}`` the empirical Monte
Carlo study is run (Simulation 2).
"""

try:  # optional speed-up used for the paper
    from sklearnex import patch_sklearn

    patch_sklearn()
except ImportError:
    pass

import argparse
import os
import subprocess

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from tqdm import tqdm

from calibrated_dml import DoublyRobustATE, aipw_scores, mean_and_standard_error, undersample_majority

from benchmarks import trimmed_aipw_scores
from data import EmpiricalMonteCarlo, SyntheticData
from tuning import most_frequent, tune_nuisances


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_simulations", type=int, default=100)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--p", type=int, default=None)
    parser.add_argument("--sigma", type=int, default=1)
    parser.add_argument("--share_treated", type=float, default=0.1)
    parser.add_argument("--n_folds", type=int, default=2)
    parser.add_argument("--n_estimators", type=int, default=100)
    parser.add_argument("--seed", type=int, default=256)
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--num_simulations_hyperparam", type=int, default=10)
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--results_dir", type=str, default="results")
    return parser.parse_args()


def build_data_generator(args):
    if args.data_path is None:
        return SyntheticData(p=args.p, sigma=args.sigma)
    import pandas as pd

    if not os.path.exists(args.data_path):
        raise FileNotFoundError(f"Data path {args.data_path} does not exist.")
    empirical_data = pd.read_csv(args.data_path)
    if args.p is None:
        args.p = empirical_data.shape[1] - 2
    x_cols = [f"X{i}" for i in range(args.p)]
    if not {"y", "w"}.issubset(empirical_data.columns):
        raise ValueError("The data must have columns y and w.")
    if not set(x_cols).issubset(empirical_data.columns):
        raise ValueError(f"The data must have columns X0, X1, ..., X{args.p - 1}.")
    return EmpiricalMonteCarlo(data=empirical_data, y_col="y", w_col="w", X_cols=x_cols)


def tune_hyperparameters(args, data_generator, rng):
    found = {k: [] for k in ["regression_treated", "regression_not_treated", "propensity",
                             "regression_treated_under", "regression_not_treated_under", "propensity_under"]}
    rf_kwargs = dict(n_estimators=args.n_estimators, random_state=args.seed)
    for _ in tqdm(range(args.num_simulations_hyperparam), desc="Hyperparameter tuning"):
        x, w, y = data_generator.generate_sample(n=args.n, share_treated=args.share_treated, rng=rng)
        for suffix, under in [("", False), ("_under", True)]:
            reg_t, reg_c, prop = tune_nuisances(y, w, x, args.n_folds, under_sample=under, rng=rng,
                                                n_jobs=args.n_jobs, **rf_kwargs)
            found["regression_treated" + suffix].append(reg_t)
            found["regression_not_treated" + suffix].append(reg_c)
            found["propensity" + suffix].append(prop)
    return {k: most_frequent(v) for k, v in found.items()}


def forest(cls, hyperparameters, key, **kwargs):
    min_samples_leaf, max_depth = hyperparameters[key]
    return cls(min_samples_leaf=min_samples_leaf, max_depth=max_depth, **kwargs)


def mean_and_variance(scores):
    mean, se = mean_and_standard_error(scores)
    return mean, se**2


def run_one(y, w, x, args, hp, seed, rng):
    rf = dict(n_estimators=args.n_estimators, random_state=seed, n_jobs=args.n_jobs)

    def estimator(outcome_suffix, propensity_suffix, undersample):
        return DoublyRobustATE(
            outcome_model=forest(RandomForestRegressor, hp, "regression_treated" + outcome_suffix, **rf),
            outcome_model_control=forest(RandomForestRegressor, hp, "regression_not_treated" + outcome_suffix, **rf),
            propensity_model=forest(RandomForestClassifier, hp, "propensity" + propensity_suffix, **rf),
            n_folds=args.n_folds,
            undersample=undersample,
            random_state=seed,
        )

    # standard DML; the winsorized, reweighted and trimmed variants reuse its nuisances
    dml = estimator("", "", undersample=False).fit(y, w, x)
    # proposed method: same seed, hence same folds and outcome predictions as `dml`;
    # only the propensity model is trained on under-sampled folds and calibrated
    under = estimator("", "_under", undersample=True).fit(y, w, x)
    # benchmark: under-sample the whole data set before estimation
    y_u, w_u, x_u = undersample_majority(y, w, x, random_state=rng)
    under_all = estimator("_under", "_under", undersample=False).fit(y_u, w_u, x_u)

    nuis = (y, w, dml.mu1_, dml.mu0_, dml.propensity_)
    return {
        "dml": mean_and_variance(dml.scores_),
        "under_all": mean_and_variance(under_all.scores_),
        "under": mean_and_variance(under.scores_),
        "winsorized": mean_and_variance(aipw_scores(*nuis, clip=0.01)),
        "reweighted": mean_and_variance(aipw_scores(*nuis, normalize=True)),
        "trimmed": mean_and_variance(trimmed_aipw_scores(*nuis, trimming=0.04)),
    }


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    data_generator = build_data_generator(args)

    hyperparameters = tune_hyperparameters(args, data_generator, rng)
    print("\nHyperparameters:")
    for key, value in hyperparameters.items():
        print(f"{key}: {value}")

    methods = ["dml", "under_all", "under", "winsorized", "reweighted", "trimmed"]
    results = {m: np.zeros((args.num_simulations, 2)) for m in methods}
    for i in tqdm(range(args.num_simulations), desc="Simulations"):
        while True:
            x, w, y = data_generator.generate_sample(n=args.n, share_treated=args.share_treated, rng=rng)
            if 0 < np.sum(w) < len(w):
                break
        for method, value in run_one(y, w, x, args, hyperparameters, args.seed + i, rng).items():
            results[method][i, :] = value

    os.makedirs(args.results_dir, exist_ok=True)
    settings = {k: v for k, v in vars(args).items() if k != "results_dir"}
    file_name = "__".join(f"{k}{str(v).replace('/', '_').replace('.csv', '')}"
                          for k, v in settings.items() if v is not None)
    np.savez(
        os.path.join(args.results_dir, f"{file_name}.npz"),
        **results,
        true_ate=data_generator.get_true_ate(),
        simulation_settings=settings,
        hyperparameters=hyperparameters,
        git_hash=git_hash(),
    )

    print(f"\n{'method':<12}{'bias':>12}{'RMSE':>12}{'coverage95':>12}")
    true_ate = data_generator.get_true_ate()
    for m in methods:
        est, var = results[m][:, 0], results[m][:, 1]
        bias = np.nanmean(est - true_ate)
        rmse = np.sqrt(np.nanmean((est - true_ate) ** 2))
        cover = np.nanmean(np.abs(est - true_ate) <= 1.96 * np.sqrt(var))
        print(f"{m:<12}{bias:>12.4g}{rmse:>12.4g}{cover:>12.2f}")


if __name__ == "__main__":
    main()
