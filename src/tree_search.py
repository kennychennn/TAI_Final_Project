"""Bayesian hyperparameter search helpers for regression-tree surrogates."""

from __future__ import annotations

from typing import Any

import optuna
from sklearn.base import clone
from sklearn.model_selection import KFold, cross_val_score


TREE_SEARCH_METHOD = "Optuna TPE Bayesian optimization"
TREE_SEARCH_SPACE = {
    "max_depth": {"type": "integer", "low": 2, "high": 6},
    "min_samples_split": {"type": "float", "low": 0.01, "high": 0.05},
    "min_samples_leaf": {"type": "float", "low": 0.01, "high": 0.05},
}


def bayesian_search_tree(
    estimator: Any,
    X,
    y,
    *,
    seed: int,
    n_trials: int = 20,
):
    """Tune a tree with five-fold CV on MAE, then refit on all fitting data."""
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    sampler = optuna.samplers.TPESampler(
        seed=seed,
        n_startup_trials=min(8, n_trials),
    )
    study = optuna.create_study(direction="minimize", sampler=sampler)

    def objective(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "min_samples_split": trial.suggest_float(
                "min_samples_split", 0.01, 0.05
            ),
            "min_samples_leaf": trial.suggest_float(
                "min_samples_leaf", 0.01, 0.05
            ),
        }
        candidate = clone(estimator).set_params(**params)
        scores = cross_val_score(
            candidate,
            X,
            y,
            scoring="neg_mean_absolute_error",
            cv=cv,
            n_jobs=1,
        )
        return float(-scores.mean())

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_estimator = clone(estimator).set_params(**study.best_params)
    best_estimator.fit(X, y)
    return best_estimator, study
