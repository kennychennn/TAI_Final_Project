"""Fit a seven-output regression tree on the original LASTS binary shapelet features."""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/electricdevices_mpl")

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from sklearn.tree import DecisionTreeRegressor

PROJECT_DIR = Path(__file__).resolve().parents[1]
LASTS_REPO = PROJECT_DIR / "third_party" / "lasts_official"
sys.path.insert(0, str(LASTS_REPO))

from lasts.surrogates.shapelet_tree import ShapeletTree
from tree_search import TREE_SEARCH_METHOD, TREE_SEARCH_SPACE, bayesian_search_tree


def leaf_paths(regressor: DecisionTreeRegressor):
    """Return each leaf and its root-to-leaf (feature, branch) conditions."""
    tree = regressor.tree_
    paths = []

    def visit(node: int, conditions: list[tuple[int, bool]]) -> None:
        left = int(tree.children_left[node])
        right = int(tree.children_right[node])
        if left == right:
            paths.append((node, conditions.copy()))
            return
        feature = int(tree.feature[node])
        visit(left, conditions + [(feature, False)])
        visit(right, conditions + [(feature, True)])

    visit(0, [])
    return paths


def query_path(regressor: DecisionTreeRegressor, row: np.ndarray):
    indicator = regressor.decision_path(row)
    node_ids = indicator.indices[
        indicator.indptr[0] : indicator.indptr[1]
    ].tolist()
    tree = regressor.tree_
    conditions = []
    for node in node_ids[:-1]:
        feature = int(tree.feature[node])
        threshold = float(tree.threshold[node])
        is_present = bool(row[0, feature] > threshold)
        conditions.append((feature, is_present))
    return int(node_ids[-1]), conditions


def condition_text(conditions: list[tuple[int, bool]]) -> str:
    if not conditions:
        return "No shapelet split"
    return " AND ".join(
        f"S{feature} is {'present' if is_present else 'absent'}"
        for feature, is_present in conditions
    )


def probability_summary(probabilities: np.ndarray, class_labels: list[int]) -> str:
    order = np.argsort(probabilities)[::-1][:3]
    return " · ".join(
        f"C{class_labels[i]} {probabilities[i]:.2f}" for i in order
    )


def extract_explanation(
    regressor: DecisionTreeRegressor,
    query_features: np.ndarray,
    class_labels: list[int],
):
    factual_leaf, factual_conditions = query_path(regressor, query_features)
    factual_probabilities = regressor.tree_.value[factual_leaf].reshape(-1)
    factual_class_index = int(np.argmax(factual_probabilities))

    candidates = []
    for leaf, conditions in leaf_paths(regressor):
        leaf_probabilities = regressor.tree_.value[leaf].reshape(-1)
        leaf_class_index = int(np.argmax(leaf_probabilities))
        if leaf_class_index == factual_class_index:
            continue
        mismatch_count = sum(
            bool(query_features[0, feature] > 0.5) != is_present
            for feature, is_present in conditions
        )
        candidates.append(
            (mismatch_count, len(conditions), leaf, conditions, leaf_probabilities)
        )

    if candidates:
        _, _, counter_leaf, counter_conditions, counter_probabilities = min(
            candidates, key=lambda item: (item[0], item[1])
        )
        counterfactual_rule = (
            f"IF {condition_text(counter_conditions)} THEN "
            f"Class {class_labels[int(np.argmax(counter_probabilities))]}"
        )
        counter_ids = sorted({feature for feature, _ in counter_conditions})
    else:
        counter_leaf = None
        counter_conditions = []
        counter_probabilities = None
        counterfactual_rule = "No leaf with a different top-1 class was found."
        counter_ids = []

    factual_rule = (
        f"IF {condition_text(factual_conditions)} THEN "
        f"Class {class_labels[factual_class_index]}"
    )
    factual_ids = sorted({feature for feature, _ in factual_conditions})
    return {
        "factual_leaf": factual_leaf,
        "factual_conditions": factual_conditions,
        "factual_rule": factual_rule,
        "factual_probabilities": factual_probabilities.astype(float),
        "counterfactual_leaf": counter_leaf,
        "counterfactual_conditions": counter_conditions,
        "counterfactual_rule": counterfactual_rule,
        "counterfactual_probabilities": (
            None
            if counter_probabilities is None
            else counter_probabilities.astype(float)
        ),
        "shapelet_ids": sorted(set(factual_ids + counter_ids)),
    }


def save_figure(
    output_path: Path,
    x_input: np.ndarray,
    x_reconstructed: np.ndarray,
    shapelet_tree: ShapeletTree,
    explanation: dict,
    case_index: int,
    target_class: int,
    factual_summary: str,
    counterfactual_summary: str,
    seven_class_mae: float,
    top1_agreement: float,
    target_rest_accuracy: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colors = ["#587C72", "#C39455", "#7C6A9A", "#4D81A8", "#A76155"]
    locations = shapelet_tree.locate(x_reconstructed)[0]
    feature_ids = explanation["shapelet_ids"]

    fig = plt.figure(figsize=(14, 7.5), facecolor="white")
    grid = fig.add_gridspec(1, 2, width_ratios=[1.4, 1], wspace=0.23)
    ax = fig.add_subplot(grid[0, 0])
    time_steps = np.arange(x_input.shape[1])
    ax.plot(
        time_steps,
        x_input[0, :, 0],
        color="#9B938B",
        lw=1.3,
        alpha=0.8,
        label="Input series",
    )
    ax.plot(
        time_steps,
        x_reconstructed[0, :, 0],
        color="#294663",
        lw=1.8,
        label="VAE reconstruction",
    )
    for color_idx, shapelet_idx in enumerate(feature_ids):
        shapelet = shapelet_tree.get_shapelet_by_idx(shapelet_idx)
        start = int(locations[shapelet_idx])
        end = min(start + len(shapelet), len(time_steps) - 1)
        ax.axvspan(start, end, color=colors[color_idx % len(colors)], alpha=0.16)
        ax.text(
            (start + end) / 2,
            ax.get_ylim()[1],
            f"S{shapelet_idx}",
            color=colors[color_idx % len(colors)],
            ha="center",
            va="top",
            fontsize=9,
            weight="bold",
        )
    ax.set_title("Shared binary shapelet features", loc="left", weight="bold")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Series value")
    ax.grid(axis="y", color="#E6E1DB", lw=0.7)
    legend_handles = [
        Patch(
            facecolor=colors[i % len(colors)],
            alpha=0.24,
            label=f"S{idx} closest-match window",
        )
        for i, idx in enumerate(feature_ids)
    ] + [
        plt.Line2D([], [], color="#9B938B", label="Input series"),
        plt.Line2D([], [], color="#294663", label="VAE reconstruction"),
    ]
    ax.legend(
        handles=legend_handles,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
        fontsize=8,
    )
    ax.text(
        0.01,
        -0.24,
        "Shapelet presence is binary; shaded spans mark each rule shapelet's closest match.",
        transform=ax.transAxes,
        fontsize=8,
        color="#6F6861",
        va="top",
        clip_on=False,
    )

    ax_rule = fig.add_subplot(grid[0, 1])
    ax_rule.axis("off")
    ax_rule.text(
        0,
        0.98,
        f"Multi-output regression tree · Case {case_index}",
        fontsize=15,
        weight="bold",
        color="#294663",
        va="top",
    )
    ax_rule.text(
        0,
        0.88,
        f"Black-box target: Class {target_class} · predicts all 7 probabilities",
        fontsize=11,
        color="#4A4238",
        va="top",
    )
    y = 0.75
    for heading, rule, summary, color in [
        (
            "FACTUAL LEAF",
            explanation["factual_rule"],
            factual_summary,
            "#587C72",
        ),
        (
            "NEAREST CONTRASTING LEAF",
            explanation["counterfactual_rule"],
            counterfactual_summary,
            "#B28768",
        ),
    ]:
        ax_rule.text(0, y, heading, fontsize=10, weight="bold", color=color, va="top")
        y -= 0.075
        body = textwrap.fill(rule, width=42) + "\n" + summary
        ax_rule.text(
            0.02,
            y,
            body,
            fontsize=10.5,
            color="#4A4238",
            va="top",
            bbox={
                "boxstyle": "round,pad=0.55",
                "facecolor": "#F7F5F2",
                "edgecolor": color,
                "alpha": 0.95,
            },
        )
        y -= 0.26
    ax_rule.text(
        0,
        0.17,
        "Held-out local neighborhood (150 samples)",
        fontsize=10,
        weight="bold",
        color="#294663",
        va="top",
    )
    ax_rule.text(
        0,
        0.08,
        f"7-class MAE: {seven_class_mae:.3f} · Top-1 agreement: {top1_agreement:.3f}\n"
        f"Target/rest agreement: {target_rest_accuracy:.3f}",
        fontsize=9.5,
        color="#4A4238",
        va="top",
    )
    fig.suptitle(
        "ElectricDevices · LASTS multi-output pilot",
        x=0.07,
        y=0.99,
        ha="left",
        fontsize=19,
        weight="bold",
        color="#294663",
    )
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--tree-search-trials", type=int, default=20)
    args = parser.parse_args()

    baseline_dir = PROJECT_DIR / "results" / "pilot" / "original_lasts"
    output_dir = PROJECT_DIR / "results" / "pilot" / "multioutput_regression"
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = baseline_dir / "pilot_result.json"
    baseline = json.loads(result_path.read_text(encoding="utf-8"))
    X_local = np.load(baseline_dir / "local_neighborhood.npy")
    blackbox_labels = np.load(baseline_dir / "local_blackbox_labels.npy")
    blackbox_probabilities = np.load(
        baseline_dir / "local_blackbox_probabilities.npy"
    )
    fit_idx = np.load(baseline_dir / "local_fit_indices.npy")
    heldout_idx = np.load(baseline_dir / "local_holdout_indices.npy")
    x_input = np.load(baseline_dir / "explained_input.npy")
    x_reconstructed = np.load(baseline_dir / "explained_reconstruction.npy")
    class_labels = [int(label) for label in baseline["class_labels"]]
    target_class = int(baseline["cnn_predicted_class"])
    target_index = class_labels.index(target_class)

    if blackbox_probabilities.shape != (len(X_local), len(class_labels)):
        raise ValueError("Saved black-box probability matrix has an unexpected shape.")
    if len(fit_idx) + len(heldout_idx) != len(X_local):
        raise ValueError("Saved fit/holdout indices do not partition the neighborhood.")

    # Reuse the exact templates, threshold, neighborhood, and split from the
    # original LASTS baseline. Both tree types use the same TPE parameter bounds;
    # their CV objectives remain appropriate to their different prediction tasks.
    shapelet_tree = ShapeletTree.load(baseline_dir, "pilot_shapelet_tree")
    X_binary = shapelet_tree.transform(X_local)
    y_target_rest = (blackbox_labels == target_index).astype(int)

    regressor, tree_study = bayesian_search_tree(
        DecisionTreeRegressor(random_state=args.seed),
        X_binary[fit_idx],
        blackbox_probabilities[fit_idx],
        seed=args.seed,
        n_trials=args.tree_search_trials,
    )
    predicted_probabilities = regressor.predict(X_binary[heldout_idx])
    true_probabilities = blackbox_probabilities[heldout_idx]

    seven_class_mae = float(mean_absolute_error(true_probabilities, predicted_probabilities))
    seven_class_rmse = float(
        np.sqrt(mean_squared_error(true_probabilities, predicted_probabilities))
    )
    top1_agreement = float(
        np.mean(
            np.argmax(true_probabilities, axis=1)
            == np.argmax(predicted_probabilities, axis=1)
        )
    )
    target_probability_mae = float(
        np.mean(
            np.abs(
                true_probabilities[:, target_index]
                - predicted_probabilities[:, target_index]
            )
        )
    )
    heldout_labels = y_target_rest[heldout_idx]
    # The regression tree predicts a seven-class vector, so derive its
    # target-vs-rest decision from the winning class. A 0.5 cutoff is not
    # appropriate for a multiclass probability vector.
    reg_target_rest_predictions = (
        np.argmax(predicted_probabilities, axis=1) == target_index
    ).astype(int)
    target_rest_accuracy = float(
        accuracy_score(heldout_labels, reg_target_rest_predictions)
    )
    target_rest_f1 = float(
        f1_score(heldout_labels, reg_target_rest_predictions, zero_division=0)
    )

    query_binary = shapelet_tree.transform(x_reconstructed)
    explanation = extract_explanation(regressor, query_binary, class_labels)
    factual_summary = probability_summary(
        explanation["factual_probabilities"], class_labels
    )
    counterfactual_summary = (
        ""
        if explanation["counterfactual_probabilities"] is None
        else probability_summary(explanation["counterfactual_probabilities"], class_labels)
    )
    save_figure(
        output_dir / "multioutput_regression_rule.png",
        x_input,
        x_reconstructed,
        shapelet_tree,
        explanation,
        int(baseline["pilot_test_case_index"]),
        target_class,
        factual_summary,
        counterfactual_summary,
        seven_class_mae,
        top1_agreement,
        target_rest_accuracy,
    )

    model_path = output_dir / "multioutput_regression_tree.joblib"
    joblib.dump(
        {
            "tree": regressor,
            "shapelet_features": "original LASTS binary presence",
            "shapelet_threshold": float(shapelet_tree.tau_),
            "class_labels": class_labels,
            "target_class": target_class,
            "fit_indices": fit_idx,
            "heldout_indices": heldout_idx,
        },
        model_path,
    )
    result = {
        "status": "completed",
        "dataset": baseline["dataset"],
        "pilot_test_case_index": int(baseline["pilot_test_case_index"]),
        "target_class": target_class,
        "class_labels_in_output_order": class_labels,
        "surrogate": "multi-output DecisionTreeRegressor (LIMETREE-inspired prototype)",
        "tree_search_method": TREE_SEARCH_METHOD,
        "tree_search_trials": int(args.tree_search_trials),
        "tree_search_space": TREE_SEARCH_SPACE,
        "target": "black-box seven-class probability vector",
        "shapelet_encoding": "original LASTS binary presence",
        "controlled_against_original": {
            "same_local_samples": True,
            "same_fit_holdout_split": True,
            "same_shapelet_templates_and_threshold": True,
            "same_tree_search_space_bounds": True,
            "same_tree_search_method": True,
            "same_tree_parameter_bounds": True,
            "cv_objectives_match": False,
        },
        "local_samples": int(len(X_local)),
        "fit_samples": int(len(fit_idx)),
        "heldout_samples": int(len(heldout_idx)),
        "target_rest_sample_counts": np.bincount(
            y_target_rest, minlength=2
        ).astype(int).tolist(),
        "cv_best_params": tree_study.best_params,
        "cv_mean_absolute_error": float(tree_study.best_value),
        "heldout_seven_class_probability_mae": seven_class_mae,
        "heldout_seven_class_probability_rmse": seven_class_rmse,
        "heldout_top1_agreement": top1_agreement,
        "heldout_target_probability_mae": target_probability_mae,
        "target_rest_prediction_rule": "argmax over the seven predicted probabilities equals target class",
        "heldout_target_rest_accuracy": target_rest_accuracy,
        "heldout_target_rest_f1": target_rest_f1,
        "tree_depth": int(regressor.get_depth()),
        "tree_leaves": int(regressor.get_n_leaves()),
        "number_of_shapelets": int(shapelet_tree.shapelet_model_.shapelets_.shape[0]),
        "shapelet_threshold": float(shapelet_tree.tau_),
        "factual_rule": explanation["factual_rule"],
        "factual_leaf_probability_vector": explanation[
            "factual_probabilities"
        ].astype(float).tolist(),
        "counterfactual_rule": explanation["counterfactual_rule"],
        "counterfactual_leaf_probability_vector": (
            None
            if explanation["counterfactual_probabilities"] is None
            else explanation["counterfactual_probabilities"].astype(float).tolist()
        ),
        "original_lasts_binary_tree_baseline": {
            "heldout_target_rest_accuracy": baseline[
                "heldout_target_rest_accuracy"
            ],
            "heldout_target_rest_f1": baseline["heldout_target_rest_f1"],
            "heldout_target_probability_mae": baseline[
                "heldout_target_probability_mae"
            ],
            "tree_depth": baseline["surrogate_tree_depth"],
            "tree_leaves": baseline["surrogate_tree_leaves"],
        },
        "note": "Single-instance pilot only. This swaps the surrogate to a seven-output regression tree while holding the original LASTS binary shapelet encoding and local split fixed. It is an in-project prototype, not a claim of exact reproduction of the LIMETREE paper implementation.",
    }
    (output_dir / "multioutput_regression_result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    np.save(output_dir / "local_multioutput_predictions.npy", predicted_probabilities)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
