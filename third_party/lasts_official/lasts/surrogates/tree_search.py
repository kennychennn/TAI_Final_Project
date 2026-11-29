"""Shared TPE Bayesian search routines for LASTS surrogate trees."""

from __future__ import annotations

from typing import Any, Iterable, Optional

import numpy as np
import optuna
from sklearn.base import clone
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score


TREE_SEARCH_METHOD = "Optuna TPE Bayesian optimization"
TREE_SEARCH_SPACE = {
    "max_depth": {"type": "integer", "low": 2, "high": 6},
    "min_samples_split": {"type": "float", "low": 0.01, "high": 0.05},
    "min_samples_leaf": {"type": "float", "low": 0.01, "high": 0.05},
}
DEFAULT_TREE_SEARCH_TRIALS = 20
CLASSIFIER_CV_RULE = "5-fold StratifiedKFold(shuffle=True) maximizing accuracy"


def _suggest_tree_params(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        "min_samples_split": trial.suggest_float("min_samples_split", 0.01, 0.05),
        "min_samples_leaf": trial.suggest_float("min_samples_leaf", 0.01, 0.05),
    }


def bayesian_search_classifier(
    estimator: Any,
    X,
    y,
    *,
    seed: int,
    n_trials: int = DEFAULT_TREE_SEARCH_TRIALS,
):
    """Tune a classifier on fixed features using stratified CV accuracy."""
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    sampler = optuna.samplers.TPESampler(
        seed=seed, n_startup_trials=min(8, n_trials)
    )
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial):
        params = _suggest_tree_params(trial)
        candidate = clone(estimator)
        if "random_state" in candidate.get_params(deep=False):
            candidate.set_params(random_state=seed)
        candidate.set_params(**params)
        scores = cross_val_score(
            candidate, X, y, scoring="accuracy", cv=cv, n_jobs=1
        )
        return float(scores.mean())

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_estimator = clone(estimator)
    if "random_state" in best_estimator.get_params(deep=False):
        best_estimator.set_params(random_state=seed)
    best_estimator.set_params(**study.best_params)
    best_estimator.fit(X, y)
    study.set_user_attr("cv_rule", CLASSIFIER_CV_RULE)
    study.set_user_attr("search_space", TREE_SEARCH_SPACE)
    return best_estimator, study


def bayesian_search_shapelet_classifier(
    distance_matrix,
    y,
    *,
    seed: int,
    n_trials: int = DEFAULT_TREE_SEARCH_TRIALS,
    tau: Optional[float] = None,
    tau_quantiles: Iterable[float] = (0.3, 0.5, 0.7),
):
    """Select a shapelet threshold and classifier jointly with TPE.

    Threshold quantiles are calculated from each CV training fold and then
    applied to that fold's validation rows. After selection, the chosen
    quantile is recalculated from all fitting rows and the tree is refit on
    all fitting rows. Shapelet templates themselves are fixed from the
    caller's fitting partition and are never learned from held-out rows.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")

    distances = np.asarray(distance_matrix, dtype=float)
    labels = np.asarray(y)
    if distances.ndim != 2 or len(distances) != len(labels):
        raise ValueError("distance_matrix must be 2D and row-aligned with y")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    sampler = optuna.samplers.TPESampler(
        seed=seed, n_startup_trials=min(8, n_trials)
    )
    study = optuna.create_study(direction="maximize", sampler=sampler)
    quantile_values = tuple(float(value) for value in tau_quantiles)
    if tau is None and not quantile_values:
        raise ValueError("tau_quantiles must not be empty when tau is not fixed")

    def objective(trial):
        tree_params = _suggest_tree_params(trial)
        quantile = (
            trial.suggest_categorical("tau_quantile", list(quantile_values))
            if tau is None
            else None
        )
        fold_scores = []
        for train_idx, valid_idx in cv.split(distances, labels):
            threshold = (
                float(np.quantile(distances[train_idx], quantile))
                if tau is None
                else float(tau)
            )
            X_train = (distances[train_idx] < threshold).astype(np.uint8)
            X_valid = (distances[valid_idx] < threshold).astype(np.uint8)
            clf = clone(_classifier_template(seed)).set_params(**tree_params)
            clf.fit(X_train, labels[train_idx])
            fold_scores.append(accuracy_score(labels[valid_idx], clf.predict(X_valid)))
        return float(np.mean(fold_scores))

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_params = dict(study.best_params)
    best_quantile = best_params.pop("tau_quantile", None)
    threshold = (
        float(np.quantile(distances, best_quantile))
        if tau is None
        else float(tau)
    )
    X_binary = (distances < threshold).astype(np.uint8)
    best_estimator = clone(_classifier_template(seed)).set_params(**best_params)
    best_estimator.fit(X_binary, labels)
    study.set_user_attr("cv_rule", CLASSIFIER_CV_RULE)
    study.set_user_attr("search_space", TREE_SEARCH_SPACE)
    study.set_user_attr("threshold_quantiles", list(quantile_values) if tau is None else None)
    study.set_user_attr("selected_threshold_quantile", best_quantile)
    study.set_user_attr("selected_threshold", threshold)
    study.set_user_attr("estimator_best_params", best_params)
    return best_estimator, threshold, X_binary, study


def _classifier_template(seed: int):
    from sklearn.tree import DecisionTreeClassifier

    return DecisionTreeClassifier(random_state=seed)
