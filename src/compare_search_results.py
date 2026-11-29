"""Paired comparison of GridSearchCV and TPE ablation outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "encoding_ablation"
OLD_RESULT = RESULTS / "gridsearch_prior" / "encoding_ablation_result.json"
NEW_RESULT = RESULTS / "encoding_ablation_result.json"
OLD_DATA = RESULTS / "gridsearch_prior" / "encoding_ablation_local_data.npz"
NEW_DATA = RESULTS / "encoding_ablation_local_data.npz"
CSV_OUT = RESULTS / "search_method_comparison.csv"
JSON_OUT = RESULTS / "search_method_comparison.json"

METRICS = {
    "Seven-class probability MAE": (
        "heldout_seven_class_probability_mae",
        "lower",
    ),
    "Seven-class probability MSE": (
        "heldout_seven_class_probability_mse",
        "lower",
    ),
    "Top-1 agreement": ("heldout_top1_agreement", "higher"),
    "Target probability MAE": ("heldout_target_probability_mae", "lower"),
    "Tree depth": ("tree_depth", "descriptive"),
    "Tree leaves": ("tree_leaves", "descriptive"),
}


def verify_shared_data() -> dict[str, object]:
    """Fail unless both searches used identical cases and held-out data."""
    old = np.load(OLD_DATA, allow_pickle=False)
    new = np.load(NEW_DATA, allow_pickle=False)
    if old.files != new.files:
        raise ValueError("GridSearch and TPE data files have different fields.")
    mismatches = [key for key in old.files if not np.array_equal(old[key], new[key])]
    if mismatches:
        raise ValueError(f"GridSearch and TPE data differ: {mismatches}")
    return {
        "exact_match": True,
        "verified_fields": old.files,
        "cases": int(len(old["test_case_indices"])),
        "local_series_shape": list(old["local_series"].shape),
        "probability_targets_shape": list(old["blackbox_probabilities"].shape),
    }


def compare() -> dict[str, object]:
    old = json.loads(OLD_RESULT.read_text(encoding="utf-8"))
    new = json.loads(NEW_RESULT.read_text(encoding="utf-8"))
    old_cases = old["case_results"]
    new_cases = new["case_results"]
    old_ids = [case["test_case_index"] for case in old_cases]
    new_ids = [case["test_case_index"] for case in new_cases]
    if old_ids != new_ids:
        raise ValueError("GridSearch and TPE case lists do not match in order.")
    shared_data = verify_shared_data()
    shared_case_fields = [
        "test_case_index",
        "source_class",
        "target_class",
        "target_class_index",
        "local_samples",
        "fit_samples",
        "heldout_samples",
        "target_rest_counts",
        "feature_metadata",
    ]
    if any(
        any(old_case[field] != new_case[field] for field in shared_case_fields)
        for old_case, new_case in zip(old_cases, new_cases)
    ):
        raise ValueError("GridSearch and TPE case metadata or learned shapelets differ.")
    shared_data["exact_shapelet_threshold_metadata_match"] = True
    shared_data["same_fit_and_holdout_counts_per_case"] = True

    rng = np.random.default_rng(20261129)
    rows = []
    results: dict[str, object] = {
        "status": "completed",
        "comparison": "TPE Bayesian search minus GridSearchCV",
        "n_cases": len(new_cases),
        "bootstrap": {"unit": "test case", "replicates": 20000, "seed": 20261129},
        "shared_data_verification": shared_data,
        "search_protocols": {
            "GridSearchCV": {
                "objective": "five-fold cross-validated MAE",
                "parameter_candidates": 12,
                "max_depth": [2, 4, 6],
                "min_samples_split": [0.01, 0.05],
                "min_samples_leaf": [0.01, 0.05],
            },
            "TPE Bayesian search": new.get("tree_search"),
        },
        "encodings": {},
    }

    for encoding in new["summary"]:
        encoding_result = {}
        for metric_name, (field, direction) in METRICS.items():
            old_values = np.asarray(
                [case["encodings"][encoding][field] for case in old_cases],
                dtype=float,
            )
            new_values = np.asarray(
                [case["encodings"][encoding][field] for case in new_cases],
                dtype=float,
            )
            delta = new_values - old_values
            boot_idx = rng.integers(0, len(delta), size=(20000, len(delta)))
            boot_means = delta[boot_idx].mean(axis=1)
            ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])
            favorable = (
                int(np.sum(delta < 0))
                if direction == "lower"
                else int(np.sum(delta > 0))
                if direction == "higher"
                else None
            )
            old_mean = float(old_values.mean())
            new_mean = float(new_values.mean())
            row = {
                "encoding": encoding,
                "metric": metric_name,
                "direction": direction,
                "gridsearch_mean": old_mean,
                "tpe_mean": new_mean,
                "delta_tpe_minus_gridsearch": float(delta.mean()),
                "relative_change_percent": float(delta.mean() / old_mean * 100)
                if old_mean
                else None,
                "bootstrap_95ci_low": float(ci_low),
                "bootstrap_95ci_high": float(ci_high),
                "cases_favoring_tpe": favorable,
            }
            rows.append(row)
            encoding_result[metric_name] = row
        results["encodings"][encoding] = encoding_result

    with CSV_OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    JSON_OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    comparison = compare()
    print(f"Compared {comparison['n_cases']} paired cases.")
    print("Local series, black-box targets, labels, and fit/holdout splits match exactly.")
    print(f"Wrote {CSV_OUT.relative_to(ROOT)}")
    print(f"Wrote {JSON_OUT.relative_to(ROOT)}")
