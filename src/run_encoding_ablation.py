"""Compare binary, position, distance, and order-aware shapelet encodings."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/electricdevices_mpl")

import joblib
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

import run_original_lasts_pilot as pilot

PROJECT_DIR = Path(__file__).resolve().parents[1]
LASTS_REPO = PROJECT_DIR / "third_party" / "lasts_official"
sys.path.insert(0, str(LASTS_REPO))

from lasts.neighgen.counter_generator import CounterGenerator
from lasts.surrogates.shapelet_tree import ShapeletTree
from lasts.wrappers import DecoderWrapper
from lasts.utils import choose_z
from tree_search import TREE_SEARCH_METHOD, TREE_SEARCH_SPACE, bayesian_search_tree


ENCODING_ORDER = [
    "Binary",
    "Binary + Position",
    "Binary + Distance",
    "Binary + Position + Distance",
    "Binary + Position + Distance + Order",
]


class QuietKerasClassifier:
    """LASTS-compatible classifier wrapper without Keras progress bars."""

    def __init__(self, model):
        self.clf = model

    def predict_proba(self, X):
        return np.asarray(
            self.clf(tf.convert_to_tensor(X, dtype=tf.float32), training=False)
        )

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


class QuietPredictModel:
    """Expose Keras model inference through a quiet predict method."""

    def __init__(self, model):
        self.model = model

    def predict(self, X):
        return np.asarray(
            self.model(tf.convert_to_tensor(X, dtype=tf.float32), training=False)
        )


class QuietEncoder:
    def __init__(self, model):
        self.model = model

    def predict(self, X):
        outputs = self.model(tf.convert_to_tensor(X, dtype=tf.float32), training=False)
        return np.asarray(outputs[2])


def train_blackbox_and_vae(args):
    data_dir = PROJECT_DIR / "data" / "raw" / "ElectricDevices"
    X_train, y_train_raw = pilot.load_ucr_txt(data_dir / "ElectricDevices_TRAIN.txt")
    X_test, y_test_raw = pilot.load_ucr_txt(data_dir / "ElectricDevices_TEST.txt")
    classes = np.unique(y_train_raw)
    label_to_index = {int(label): i for i, label in enumerate(classes)}
    y_train = np.asarray([label_to_index[int(y)] for y in y_train_raw])
    y_test = np.asarray([label_to_index[int(y)] for y in y_test_raw])

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.1,
        random_state=args.seed,
        stratify=y_train,
    )
    blackbox_model = pilot.build_blackbox(X_train.shape[1], len(classes))
    blackbox_model.fit(
        X_fit,
        y_fit,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=128,
        verbose=0,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=4, restore_best_weights=True
            )
        ],
    )
    blackbox = QuietKerasClassifier(blackbox_model)

    encoder_raw, decoder, vae = pilot.build_autoencoder(
        X_train.shape[1:], args.latent_dim
    )
    vae.fit(
        X_fit,
        validation_data=(X_val,),
        epochs=args.vae_epochs,
        batch_size=128,
        verbose=0,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_total_loss", patience=10, restore_best_weights=True
            )
        ],
    )
    return (
        blackbox,
        QuietEncoder(encoder_raw),
        DecoderWrapper(QuietPredictModel(decoder)),
        X_test,
        y_test,
        classes,
    )


def select_cases(blackbox, encoder, decoder, X_test, y_test, classes, args):
    predictions = blackbox.predict(X_test)
    rng = np.random.default_rng(args.seed)
    selected = []
    for source_index, source_label in enumerate(classes):
        # Stratify by the dataset label. The explanation target remains the
        # black box's prediction, including when the black box is wrong.
        candidates = np.flatnonzero(y_test == source_index)
        candidates = rng.permutation(candidates)
        accepted = 0
        for case_index in candidates:
            # Isolate the random stream per case for repeatable latent search.
            np.random.seed(args.seed + int(case_index))
            x = X_test[case_index : case_index + 1]
            target_index = int(predictions[case_index])
            z = choose_z(
                x=x,
                encoder=encoder,
                decoder=decoder.decoder,
                n=100,
                x_label=target_index,
                blackbox=blackbox,
                check_label=True,
                verbose=False,
            )
            x_reconstructed = decoder.predict(z)
            if int(blackbox.predict(x_reconstructed)[0]) != target_index:
                continue
            selected.append(
                {
                    "case_index": int(case_index),
                    "target_class_index": target_index,
                    "target_class_label": int(classes[target_index]),
                    "source_class_label": int(source_label),
                    "x": x,
                    "z": z,
                    "x_reconstructed": x_reconstructed,
                }
            )
            accepted += 1
            print(
                f"Selected source class {source_label}: {accepted}/{args.cases_per_class} "
                f"(black-box target {classes[target_index]}) "
                f"(test index {case_index})",
                flush=True,
            )
            if accepted == args.cases_per_class:
                break
        if accepted < args.cases_per_class:
            raise RuntimeError(
                f"Source class {source_label}: found only {accepted} "
                "label-preserving cases; reduce --cases-per-class or adjust the pilot model."
            )
    return selected


def shapelet_features(shapelet_tree, X_local, fit_idx):
    model = shapelet_tree.shapelet_model_
    distances = np.asarray(model.transform(X_local), dtype=float)
    starts = np.asarray(model.locate(X_local), dtype=int)
    binary = (distances < float(shapelet_tree.tau_)).astype(float)

    lengths = np.asarray([len(s) for s in model.shapelets_], dtype=float)
    time_steps = X_local.shape[1]
    denominators = np.maximum(time_steps - lengths, 1.0)
    position = np.clip(starts / denominators[None, :], 0.0, 1.0)

    # Estimate a separate distance scale for each shapelet from fitting cases only.
    q95 = np.quantile(distances[fit_idx], 0.95, axis=0)
    distance = distances / (q95[None, :] + 1e-8)

    position_gated = binary * position
    distance_gated = binary * distance

    order_columns = []
    for first in range(binary.shape[1]):
        for second in range(first + 1, binary.shape[1]):
            both_present = (binary[:, first] > 0) & (binary[:, second] > 0)
            # +1 means S_first starts before S_second; -1 means the reverse.
            precedence = np.sign(starts[:, second] - starts[:, first])
            order_columns.append(np.where(both_present, precedence, 0.0))
    order = np.column_stack(order_columns) if order_columns else np.zeros((len(X_local), 0))

    feature_sets = {
        "Binary": binary,
        "Binary + Position": np.concatenate([binary, position_gated], axis=1),
        "Binary + Distance": np.concatenate([binary, distance_gated], axis=1),
        "Binary + Position + Distance": np.concatenate(
            [binary, position_gated, distance_gated], axis=1
        ),
        "Binary + Position + Distance + Order": np.concatenate(
            [binary, position_gated, distance_gated, order], axis=1
        ),
    }
    return feature_sets, {
        "shapelet_count": int(binary.shape[1]),
        "shapelet_lengths": lengths.astype(int).tolist(),
        "threshold": float(shapelet_tree.tau_),
        "distance_q95_fit": q95.astype(float).tolist(),
        "order_pair_count": int(order.shape[1]),
    }


def fit_and_evaluate(feature_matrix, fit_idx, heldout_idx, probabilities,
                     blackbox_labels, target_index, seed, tree_search_trials):
    tree, study = bayesian_search_tree(
        DecisionTreeRegressor(random_state=seed),
        feature_matrix[fit_idx],
        probabilities[fit_idx],
        seed=seed,
        n_trials=tree_search_trials,
    )
    prediction = tree.predict(feature_matrix[heldout_idx])
    truth = probabilities[heldout_idx]
    pred_classes = np.argmax(prediction, axis=1)
    true_classes = np.argmax(truth, axis=1)
    target_rest_true = (blackbox_labels[heldout_idx] == target_index).astype(int)
    target_rest_pred = (pred_classes == target_index).astype(int)
    return {
        "heldout_seven_class_probability_mae": float(mean_absolute_error(truth, prediction)),
        "heldout_seven_class_probability_mse": float(mean_squared_error(truth, prediction)),
        "heldout_seven_class_probability_rmse": float(np.sqrt(mean_squared_error(truth, prediction))),
        "heldout_top1_agreement": float(np.mean(pred_classes == true_classes)),
        "heldout_target_probability_mae": float(
            np.mean(np.abs(truth[:, target_index] - prediction[:, target_index]))
        ),
        "heldout_target_rest_accuracy": float(accuracy_score(target_rest_true, target_rest_pred)),
        "heldout_target_rest_f1": float(f1_score(target_rest_true, target_rest_pred, zero_division=0)),
        "cv_mean_absolute_error": float(study.best_value),
        "best_params": study.best_params,
        "search_method": TREE_SEARCH_METHOD,
        "search_trials": int(tree_search_trials),
        "tree_depth": int(tree.get_depth()),
        "tree_leaves": int(tree.get_n_leaves()),
        "feature_count": int(feature_matrix.shape[1]),
    }


def aggregate_results(case_results, seed):
    summary = {}
    for encoding in ENCODING_ORDER:
        metrics = [case["encodings"][encoding] for case in case_results]
        summary[encoding] = {
            "n_cases": len(metrics),
            "mean_heldout_seven_class_probability_mae": float(
                np.mean([m["heldout_seven_class_probability_mae"] for m in metrics])
            ),
            "sd_heldout_seven_class_probability_mae": float(
                np.std([m["heldout_seven_class_probability_mae"] for m in metrics], ddof=1)
                if len(metrics) > 1 else 0.0
            ),
            "mean_heldout_seven_class_probability_mse": float(
                np.mean([m["heldout_seven_class_probability_mse"] for m in metrics])
            ),
            "sd_heldout_seven_class_probability_mse": float(
                np.std([m["heldout_seven_class_probability_mse"] for m in metrics], ddof=1)
                if len(metrics) > 1 else 0.0
            ),
            "mean_heldout_top1_agreement": float(
                np.mean([m["heldout_top1_agreement"] for m in metrics])
            ),
            "mean_heldout_target_probability_mae": float(
                np.mean([m["heldout_target_probability_mae"] for m in metrics])
            ),
            "mean_tree_depth": float(np.mean([m["tree_depth"] for m in metrics])),
            "mean_tree_leaves": float(np.mean([m["tree_leaves"] for m in metrics])),
        }

    base = np.asarray(
        [c["encodings"]["Binary"]["heldout_seven_class_probability_mae"] for c in case_results]
    )
    paired = {}
    rng = np.random.default_rng(seed)
    n = len(case_results)
    for encoding in ENCODING_ORDER[1:]:
        variant = np.asarray(
            [c["encodings"][encoding]["heldout_seven_class_probability_mae"] for c in case_results]
        )
        delta = variant - base
        if n > 1:
            samples = rng.integers(0, n, size=(10000, n))
            bootstrap_means = delta[samples].mean(axis=1)
            ci_low, ci_high = np.quantile(bootstrap_means, [0.025, 0.975])
        else:
            ci_low = ci_high = float(delta.mean())
        paired[encoding] = {
            "mean_mae_difference_vs_binary": float(delta.mean()),
            "bootstrap_95ci_mean_mae_difference": [float(ci_low), float(ci_high)],
            "cases_with_lower_mae_than_binary": int(np.sum(delta < 0)),
            "cases_total": int(n),
            "relative_mae_reduction_percent": float(
                100.0 * (base.mean() - variant.mean()) / base.mean()
            ) if base.mean() else 0.0,
        }

    mse_base = np.asarray(
        [c["encodings"]["Binary"]["heldout_seven_class_probability_mse"] for c in case_results]
    )
    paired_mse = {}
    rng_mse = np.random.default_rng(seed + 2)
    for encoding in ENCODING_ORDER[1:]:
        variant = np.asarray(
            [c["encodings"][encoding]["heldout_seven_class_probability_mse"] for c in case_results]
        )
        delta = variant - mse_base
        if n > 1:
            samples = rng_mse.integers(0, n, size=(10000, n))
            bootstrap_means = delta[samples].mean(axis=1)
            ci_low, ci_high = np.quantile(bootstrap_means, [0.025, 0.975])
        else:
            ci_low = ci_high = float(delta.mean())
        paired_mse[encoding] = {
            "mean_mse_difference_vs_binary": float(delta.mean()),
            "bootstrap_95ci_mean_mse_difference": [float(ci_low), float(ci_high)],
            "cases_with_lower_mse_than_binary": int(np.sum(delta < 0)),
            "cases_total": int(n),
            "relative_mse_reduction_percent": float(
                100.0 * (mse_base.mean() - variant.mean()) / mse_base.mean()
            ) if mse_base.mean() else 0.0,
        }
    return summary, paired, paired_mse


def save_mae_figure(summary, paired, output_path, cases_per_class, local_samples):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Binary", "+ Position", "+ Distance", "+ Position\n+ Distance", "+ Order"]
    means = [summary[name]["mean_heldout_seven_class_probability_mae"] for name in ENCODING_ORDER]
    errors = [summary[name]["sd_heldout_seven_class_probability_mae"] for name in ENCODING_ORDER]
    colors = ["#294663", "#7A8B76", "#D2A36C", "#B28768", "#9B8AB8"]
    fig, ax = plt.subplots(figsize=(10.5, 5.8), facecolor="white")
    bars = ax.bar(np.arange(len(labels)), means, color=colors, width=0.68, alpha=0.92)
    ax.errorbar(np.arange(len(labels)), means, yerr=errors, fmt="none", ecolor="#4A4238", capsize=4, lw=1)
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_ylabel("Held-out seven-class probability MAE (lower is better)")
    ax.set_title("Shapelet encoding ablation · multi-output regression tree", loc="left", weight="bold", color="#294663")
    ax.grid(axis="y", color="#E6E1DB", lw=0.8)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.4f}", ha="center", va="bottom", fontsize=9)
    order_delta = paired.get("Binary + Position + Distance + Order", {}).get("mean_mae_difference_vs_binary")
    if order_delta is not None:
        ax.text(
            0.01, -0.23,
            f"{len(labels)} encodings · {cases_per_class} cases/class · {local_samples} local samples/case\n"
            f"Order vs. Position+Distance is reported in the JSON paired comparison.",
            transform=ax.transAxes, fontsize=9, color="#6F6861", va="top",
        )
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_mse_figure(summary, output_path, cases_per_class, local_samples):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Binary", "+ Position", "+ Distance", "+ Position\n+ Distance", "+ Order"]
    means = [summary[name]["mean_heldout_seven_class_probability_mse"] for name in ENCODING_ORDER]
    errors = [summary[name]["sd_heldout_seven_class_probability_mse"] for name in ENCODING_ORDER]
    colors = ["#294663", "#7A8B76", "#D2A36C", "#B28768", "#9B8AB8"]
    fig, ax = plt.subplots(figsize=(10.5, 5.8), facecolor="white")
    bars = ax.bar(np.arange(len(labels)), means, color=colors, width=0.68, alpha=0.92)
    ax.errorbar(np.arange(len(labels)), means, yerr=errors, fmt="none", ecolor="#4A4238", capsize=4, lw=1)
    ax.set_xticks(np.arange(len(labels)), labels)
    ax.set_ylabel("Held-out seven-class probability MSE (lower is better)")
    ax.set_title("Shapelet encoding ablation · multi-output regression tree", loc="left", weight="bold", color="#294663")
    ax.grid(axis="y", color="#E6E1DB", lw=0.8)
    ax.set_axisbelow(True)
    for bar, value in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.5f}", ha="center", va="bottom", fontsize=9)
    ax.text(
        0.01, -0.23,
        f"{len(labels)} encodings · {cases_per_class} cases/class · {local_samples} local samples/case",
        transform=ax.transAxes, fontsize=9, color="#6F6861", va="top",
    )
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_paired_delta_figure(paired, order_increment, output_path):
    """Plot paired MAE changes; negative values indicate improvement."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    comparisons = [
        ("Binary + Position", paired["Binary + Position"]),
        ("Binary + Distance", paired["Binary + Distance"]),
        ("Binary + Position + Distance", paired["Binary + Position + Distance"]),
        ("Binary + Position + Distance + Order", paired["Binary + Position + Distance + Order"]),
        ("Add Order to Position + Distance", order_increment),
    ]
    labels = [item[0] for item in comparisons]
    means = np.asarray([
        item[1]["mean_mae_difference_vs_binary"]
        if "mean_mae_difference_vs_binary" in item[1]
        else item[1]["mean_mae_difference"]
        for item in comparisons
    ])
    intervals = np.asarray([item[1]["bootstrap_95ci_mean_mae_difference"] for item in comparisons])
    lower = means - intervals[:, 0]
    upper = intervals[:, 1] - means
    colors = ["#7A8B76", "#D2A36C", "#B28768", "#9B8AB8", "#294663"]

    fig, ax = plt.subplots(figsize=(10.5, 5.2), facecolor="white")
    y = np.arange(len(labels))
    for yi, mean, lo, hi, color in zip(y, means, lower, upper, colors):
        ax.errorbar(mean, yi, xerr=[[lo], [hi]], fmt="o", color=color,
                    ecolor=color, capsize=4, markersize=7, lw=2)
    ax.axvline(0, color="#4A4238", lw=1.2, linestyle="--")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Paired change in held-out seven-class probability MAE (negative = improvement)")
    ax.set_title("Encoding ablation · paired MAE change with 95% bootstrap CI",
                 loc="left", weight="bold", color="#294663")
    ax.grid(axis="x", color="#E6E1DB", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--cases-per-class", type=int, default=10)
    parser.add_argument("--local-samples", type=int, default=500)
    parser.add_argument("--search-samples", type=int, default=10000)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--vae-epochs", type=int, default=100)
    parser.add_argument("--latent-dim", type=int, default=8)
    parser.add_argument("--upper-threshold", type=float, default=8.0)
    parser.add_argument("--tree-search-trials", type=int, default=20)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    started = time.time()
    output_dir = PROJECT_DIR / "results" / "encoding_ablation"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Training the black box and VAE once...", flush=True)
    blackbox, encoder, decoder, X_test, y_test, classes = train_blackbox_and_vae(args)
    selected_cases = select_cases(blackbox, encoder, decoder, X_test, y_test, classes, args)
    case_results = []
    local_series = []
    local_probabilities = []
    local_labels_all = []
    splits = []
    fit_shapelet_kwargs = {
        "l": 0.1,
        "r": 2,
        "optimizer": "sgd",
        "n_shapelets_per_size": "heuristic",
        "weight_regularizer": 0.01,
        "max_iter": 30,
    }
    for number, case in enumerate(selected_cases, start=1):
        case_index = case["case_index"]
        target_index = case["target_class_index"]
        np.random.seed(args.seed + 100003 * case_index)
        neighborhood = CounterGenerator(
            blackbox=blackbox,
            decoder=decoder,
            n_search=args.search_samples,
            n_batch=500,
            upper_threshold=args.upper_threshold,
            kind="gaussian_matched",
            sampling_kind="gaussian_matched",
            n=args.local_samples,
            forced_balance_ratio=0.5,
            balance=False,
            verbose=False,
        )
        neighborhood.fit(case["z"], z_label=target_index)
        X_local = np.asarray(neighborhood.Z_tilde_, dtype=np.float32)
        blackbox_labels = np.asarray(neighborhood.y_, dtype=int)
        probabilities = np.asarray(blackbox.predict_proba(X_local), dtype=float)
        binary_labels = (blackbox_labels == target_index).astype(int)
        if len(np.unique(binary_labels)) != 2:
            raise RuntimeError(f"Case {case_index} neighborhood did not contain both target/rest labels.")
        all_idx = np.arange(len(X_local))
        fit_idx, heldout_idx = train_test_split(
            all_idx,
            test_size=0.3,
            random_state=args.seed + case_index,
            stratify=binary_labels,
        )

        shapelet_tree = ShapeletTree(
            labels=["not target", "target"],
            random_state=args.seed + case_index,
            tau_quantiles=[0.3, 0.5, 0.7],
            shapelet_model_kwargs=fit_shapelet_kwargs,
            decision_tree_search_trials=args.tree_search_trials,
        )
        shapelet_tree.fit(X_local[fit_idx], binary_labels[fit_idx])
        feature_sets, feature_metadata = shapelet_features(shapelet_tree, X_local, fit_idx)

        metrics = {}
        for encoding in ENCODING_ORDER:
            metrics[encoding] = fit_and_evaluate(
                feature_sets[encoding],
                fit_idx,
                heldout_idx,
                probabilities,
                blackbox_labels,
                target_index,
                args.seed + case_index,
                args.tree_search_trials,
            )
        case_results.append(
            {
                "test_case_index": int(case_index),
                "source_class": int(case["source_class_label"]),
                "target_class": int(case["target_class_label"]),
                "target_class_index": int(target_index),
                "local_samples": int(len(X_local)),
                "fit_samples": int(len(fit_idx)),
                "heldout_samples": int(len(heldout_idx)),
                "target_rest_counts": np.bincount(binary_labels, minlength=2).astype(int).tolist(),
                "feature_metadata": feature_metadata,
                "shapelet_classifier_search": {
                    "method": TREE_SEARCH_METHOD,
                    "objective": "maximize five-fold cross-validated target-vs-rest accuracy",
                    "trials": int(args.tree_search_trials),
                    "best_cv_accuracy": shapelet_tree.tree_search_best_score_,
                    "best_parameters": shapelet_tree.tree_search_study_.best_params,
                    "selected_threshold_quantile": shapelet_tree.tree_search_study_.user_attrs[
                        "selected_threshold_quantile"
                    ],
                    "selected_threshold": float(shapelet_tree.tau_),
                },
                "encodings": metrics,
            }
        )
        local_series.append(X_local.astype(np.float32))
        local_probabilities.append(probabilities.astype(np.float32))
        local_labels_all.append(blackbox_labels.astype(np.int16))
        splits.append({"fit": fit_idx.astype(int).tolist(), "heldout": heldout_idx.astype(int).tolist()})
        print(
            f"Completed {number}/{len(selected_cases)}: test index {case_index}, "
            f"source class {case['source_class_label']} / target class "
            f"{case['target_class_label']}, Binary MAE "
            f"{metrics['Binary']['heldout_seven_class_probability_mae']:.4f}",
            flush=True,
        )

        partial = {
            "status": "running",
            "completed_cases": len(case_results),
            "case_results": case_results,
        }
        (output_dir / "encoding_ablation_progress.json").write_text(
            json.dumps(partial, indent=2), encoding="utf-8"
        )

    summary, paired, paired_mse = aggregate_results(case_results, args.seed)
    order_deltas = np.asarray(
        [
            c["encodings"]["Binary + Position + Distance + Order"][
                "heldout_seven_class_probability_mae"
            ]
            - c["encodings"]["Binary + Position + Distance"][
                "heldout_seven_class_probability_mae"
            ]
            for c in case_results
        ],
        dtype=float,
    )
    if len(order_deltas) > 1:
        order_rng = np.random.default_rng(args.seed + 1)
        order_samples = order_rng.integers(
            0, len(order_deltas), size=(10000, len(order_deltas))
        )
        order_bootstrap_means = order_deltas[order_samples].mean(axis=1)
        order_ci = np.quantile(order_bootstrap_means, [0.025, 0.975])
    else:
        order_ci = np.asarray([order_deltas.mean(), order_deltas.mean()])
    order_increment = {
        "mean_mae_difference": float(order_deltas.mean()),
        "bootstrap_95ci_mean_mae_difference": [float(order_ci[0]), float(order_ci[1])],
        "cases_with_lower_mae_after_adding_order": int(np.sum(order_deltas < 0)),
        "cases_total": int(len(order_deltas)),
        "case_differences": order_deltas.tolist(),
    }
    order_mse_deltas = np.asarray(
        [
            c["encodings"]["Binary + Position + Distance + Order"][
                "heldout_seven_class_probability_mse"
            ]
            - c["encodings"]["Binary + Position + Distance"][
                "heldout_seven_class_probability_mse"
            ]
            for c in case_results
        ],
        dtype=float,
    )
    if len(order_mse_deltas) > 1:
        order_mse_rng = np.random.default_rng(args.seed + 3)
        order_mse_samples = order_mse_rng.integers(
            0, len(order_mse_deltas), size=(10000, len(order_mse_deltas))
        )
        order_mse_bootstrap_means = order_mse_deltas[order_mse_samples].mean(axis=1)
        order_mse_ci = np.quantile(order_mse_bootstrap_means, [0.025, 0.975])
    else:
        order_mse_ci = np.asarray([order_mse_deltas.mean(), order_mse_deltas.mean()])
    order_mse_increment = {
        "mean_mse_difference": float(order_mse_deltas.mean()),
        "bootstrap_95ci_mean_mse_difference": [
            float(order_mse_ci[0]), float(order_mse_ci[1])
        ],
        "cases_with_lower_mse_after_adding_order": int(np.sum(order_mse_deltas < 0)),
        "cases_total": int(len(order_mse_deltas)),
        "case_differences": order_mse_deltas.tolist(),
    }
    result = {
        "status": "completed",
        "dataset": "ElectricDevices",
        "blackbox": "1D CNN; one fit for all cases and encoding arms",
        "surrogate": "multi-output DecisionTreeRegressor; identical TPE Bayesian search protocol per encoding",
        "tree_search": {
            "method": TREE_SEARCH_METHOD,
            "objective": "minimize five-fold cross-validated seven-output probability MAE",
            "trials_per_case_per_encoding": int(args.tree_search_trials),
            "search_space": TREE_SEARCH_SPACE,
            "cv_rule": "5-fold KFold with shuffle=True; split the 350 fitting samples only; seed = global seed + test-case index; select by mean fold MAE; refit best estimator on all 350 fitting samples",
        },
        "shapelet_classifier_search": {
            "method": TREE_SEARCH_METHOD,
            "objective": "maximize five-fold cross-validated target-vs-rest accuracy",
            "trials_per_case": int(args.tree_search_trials),
            "tree_parameter_space": TREE_SEARCH_SPACE,
            "threshold_quantiles": [0.3, 0.5, 0.7],
            "cv_rule": "5-fold StratifiedKFold with shuffle=True on the fitting partition only; each fold calculates its threshold from that fold's training distances, evaluates on its validation fold, then the selected threshold and tree are refit on all fitting samples",
        },
        "case_sampling": {
            "cases_per_class": args.cases_per_class,
            "number_of_cases": len(case_results),
            "selection": "randomly sampled test cases stratified by true dataset class; VAE reconstruction must preserve the black-box predicted class",
            "classes": [int(c) for c in classes],
        },
        "local_protocol": {
            "local_samples_per_case": args.local_samples,
            "fit_fraction": 0.7,
            "heldout_fraction": 0.3,
            "split": "stratified target-vs-rest; same split shared by all five encodings within each case",
            "shared_controls": "same decoded neighborhood, black-box probability targets, fit/holdout indices, fit-only shapelets and threshold per case",
            "position": "best-match start divided by (series length - shapelet length), gated by presence",
            "distance": "minimum shapelet distance divided by its fit-set 95th percentile, gated by presence",
            "order": "+1 if both shapelets are present and the first starts earlier; -1 if the second starts earlier; 0 if either is absent or starts tie",
        },
        "primary_metric": "held-out seven-class probability MAE (lower is better)",
        "secondary_metric": "held-out seven-class probability MSE (lower is better; penalizes larger errors more strongly)",
        "encodings": ENCODING_ORDER,
        "summary": summary,
        "paired_comparisons_vs_binary": paired,
        "paired_mse_comparisons_vs_binary": paired_mse,
        "paired_order_increment_vs_position_distance": order_increment,
        "paired_order_mse_increment_vs_position_distance": order_mse_increment,
        "case_results": case_results,
        "runtime_seconds": float(time.time() - started),
        "limitations": [
            "Results apply to this balanced subset of test cases stratified by true dataset class, not the full test set; misclassified cases are included and explained according to the black-box prediction.",
            "Pairwise order features are descriptive precedence indicators, not causal evidence.",
        ],
    }
    result_path = output_dir / "encoding_ablation_result.json"
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "encoding_ablation_progress.json").unlink(missing_ok=True)

    with (output_dir / "encoding_ablation_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "encoding", "n_cases", "mean_seven_class_mae", "sd_seven_class_mae",
                "mean_seven_class_mse", "sd_seven_class_mse",
                "mean_top1_agreement", "mean_target_probability_mae", "mean_tree_depth", "mean_tree_leaves",
            ],
        )
        writer.writeheader()
        for name in ENCODING_ORDER:
            row = summary[name]
            writer.writerow({
                "encoding": name,
                "n_cases": row["n_cases"],
                "mean_seven_class_mae": row["mean_heldout_seven_class_probability_mae"],
                "sd_seven_class_mae": row["sd_heldout_seven_class_probability_mae"],
                "mean_seven_class_mse": row["mean_heldout_seven_class_probability_mse"],
                "sd_seven_class_mse": row["sd_heldout_seven_class_probability_mse"],
                "mean_top1_agreement": row["mean_heldout_top1_agreement"],
                "mean_target_probability_mae": row["mean_heldout_target_probability_mae"],
                "mean_tree_depth": row["mean_tree_depth"],
                "mean_tree_leaves": row["mean_tree_leaves"],
            })

    save_mae_figure(
        summary,
        paired,
        output_dir / "encoding_ablation_mae.png",
        args.cases_per_class,
        args.local_samples,
    )
    save_mse_figure(
        summary,
        output_dir / "encoding_ablation_mse.svg",
        args.cases_per_class,
        args.local_samples,
    )
    save_paired_delta_figure(
        paired,
        order_increment,
        output_dir / "encoding_ablation_paired_delta.svg",
    )
    np.savez_compressed(
        output_dir / "encoding_ablation_local_data.npz",
        test_case_indices=np.asarray([c["test_case_index"] for c in case_results], dtype=int),
        target_classes=np.asarray([c["target_class"] for c in case_results], dtype=int),
        local_series=np.stack(local_series),
        blackbox_probabilities=np.stack(local_probabilities),
        blackbox_labels=np.stack(local_labels_all),
        splits_json=np.asarray(json.dumps(splits)),
    )
    print(json.dumps({"summary": summary, "paired_comparisons_vs_binary": paired,
                      "paired_mse_comparisons_vs_binary": paired_mse,
                      "paired_order_increment_vs_position_distance": result["paired_order_increment_vs_position_distance"],
                      "paired_order_mse_increment_vs_position_distance": result["paired_order_mse_increment_vs_position_distance"],
                      "result_file": str(result_path)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
