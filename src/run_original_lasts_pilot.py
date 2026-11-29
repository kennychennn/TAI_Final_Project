"""Run an original LASTS pilot on the UCR/UEA ElectricDevices dataset."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/electricdevices_mpl")

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

REPO_ROOT = Path(__file__).resolve().parents[1]
LASTS_REPO = REPO_ROOT / "third_party" / "lasts_official"
sys.path.insert(0, str(LASTS_REPO))

from lasts.autoencoders.variational_autoencoder import EncoderWrapper, VAE, build_vae
from lasts.explainers.lasts import Lasts
from lasts.neighgen.counter_generator import CounterGenerator
from lasts.surrogates.shapelet_tree import ShapeletTree
from lasts.surrogates.tree_search import (
    DEFAULT_TREE_SEARCH_TRIALS,
    TREE_SEARCH_METHOD,
    TREE_SEARCH_SPACE,
)
from lasts.wrappers import DecoderWrapper, KerasClassifierWrapper
from lasts.utils import choose_z


def load_ucr_txt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    rows = np.loadtxt(path, dtype=np.float32)
    labels = rows[:, 0].astype(np.int64)
    series = rows[:, 1:, np.newaxis]
    return series, labels


def build_blackbox(timesteps: int, n_classes: int) -> tf.keras.Model:
    inputs = tf.keras.layers.Input(shape=(timesteps, 1))
    x = tf.keras.layers.Conv1D(16, 7, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.Conv1D(32, 5, padding="same", activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="electricdevices_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_autoencoder(input_shape: tuple[int, int], latent_dim: int):
    kwargs = {
        "filters": [8, 8, 8, 8],
        "kernel_size": [3, 3, 3, 3],
        "padding": ["same", "same", "same", "same"],
        "activation": ["relu", "relu", "relu", "relu"],
        "pooling": [1, 1, 1, 1],
        "n_layers": 4,
        "optimizer": "adam",
        "n_layers_residual": None,
        "batch_normalization": None,
    }
    encoder, decoder, _ = build_vae(input_shape, latent_dim, kwargs, verbose=False)
    vae = SequenceScaledVAE(encoder, decoder)
    vae.compile(optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=1e-3))
    vae(tf.zeros((1,) + input_shape))
    return encoder, decoder, vae


def save_pilot_figure(
    output_path: Path,
    x: np.ndarray,
    x_reconstructed: np.ndarray,
    surrogate: ShapeletTree,
    rule_explanation,
    case_index: int,
    predicted_label: int,
    holdout_accuracy: float,
    holdout_mae: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colors = ["#587C72", "#C39455", "#7C6A9A", "#4D81A8"]
    locations = surrogate.locate(x_reconstructed)[0]
    feature_ids = list(rule_explanation.factual_rule.premises_attributes)
    feature_ids = sorted(set(feature_ids))

    fig = plt.figure(figsize=(14, 7.5), facecolor="white")
    grid = fig.add_gridspec(1, 2, width_ratios=[1.4, 1], wspace=0.23)
    ax = fig.add_subplot(grid[0, 0])
    t = np.arange(x.shape[1])
    ax.plot(t, x[0, :, 0], color="#9B938B", lw=1.3, alpha=0.8, label="Input series")
    ax.plot(
        t,
        x_reconstructed[0, :, 0],
        color="#294663",
        lw=1.8,
        label="VAE reconstruction",
    )
    for color_idx, shapelet_idx in enumerate(feature_ids):
        shapelet = surrogate.get_shapelet_by_idx(shapelet_idx)
        start = int(locations[shapelet_idx])
        end = min(start + len(shapelet), len(t) - 1)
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
    ax.set_title("Explained series and rule shapelets", loc="left", weight="bold")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Series value")
    ax.grid(axis="y", color="#E6E1DB", lw=0.7)
    if feature_ids:
        ax.legend(
            handles=[
                Patch(
                    facecolor=colors[i % len(colors)],
                    alpha=0.24,
                    label=f"S{idx} closest-match window",
                )
                for i, idx in enumerate(feature_ids)
            ]
            + [
                plt.Line2D([], [], color="#9B938B", label="Input series"),
                plt.Line2D([], [], color="#294663", label="VAE reconstruction"),
            ],
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            ncol=2,
            fontsize=8,
        )
        ax.text(
            0.01,
            -0.24,
            "Shaded windows show each rule shapelet's closest match; absence is determined by LASTS's threshold.",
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
        f"Original LASTS · Case {case_index}",
        fontsize=16,
        weight="bold",
        color="#294663",
        va="top",
    )
    ax_rule.text(
        0,
        0.88,
        f"Black-box prediction: Class {predicted_label}",
        fontsize=12,
        color="#4A4238",
        va="top",
    )
    y = 0.75
    for heading, rule, color in [
        ("FACTUAL RULE", rule_explanation.factual_rule, "#587C72"),
        ("NEAREST COUNTERFACTUAL RULE", rule_explanation.counterfactual_rule, "#B28768"),
    ]:
        ax_rule.text(0, y, heading, fontsize=10, weight="bold", color=color, va="top")
        y -= 0.08
        ax_rule.text(
            0.02,
            y,
            str(rule),
            fontsize=12,
            color="#4A4238",
            va="top",
            wrap=True,
            bbox={"boxstyle": "round,pad=0.55", "facecolor": "#F7F5F2", "edgecolor": color, "alpha": 0.95},
        )
        y -= 0.24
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
        f"Target/rest agreement: {holdout_accuracy:.3f}    Probability MAE: {holdout_mae:.3f}",
        fontsize=10,
        color="#4A4238",
        va="top",
    )
    fig.suptitle(
        "ElectricDevices · LASTS single-case pilot",
        x=0.07,
        y=0.99,
        ha="left",
        fontsize=19,
        weight="bold",
        color="#294663",
    )
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


class SequenceScaledVAE(VAE):
    """LASTS VAE with sequence-summed reconstruction loss for long series."""

    def _loss_terms(self, data):
        z_mean, z_log_var, z = self.encoder(data)
        reconstruction = self.decoder(z)
        # Sum over time/features, then average over the batch, to match the
        # scale of the KL term in the standard sequence ELBO.
        reconstruction_loss = tf.reduce_mean(
            tf.reduce_sum(tf.square(data - reconstruction), axis=[1, 2])
        )
        kl_loss = -0.5 * (1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
        kl_loss = tf.reduce_mean(tf.reduce_sum(kl_loss, axis=1))
        return reconstruction_loss + kl_loss, reconstruction_loss, kl_loss

    def train_step(self, data):
        with tf.GradientTape() as tape:
            total_loss, reconstruction_loss, kl_loss = self._loss_terms(data)
        gradients = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_weights))
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {metric.name: metric.result() for metric in self.metrics}

    def test_step(self, data):
        total_loss, reconstruction_loss, kl_loss = self._loss_terms(data)
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {metric.name: metric.result() for metric in self.metrics}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--latent-dim", type=int, default=8)
    parser.add_argument("--vae-epochs", type=int, default=100)
    parser.add_argument("--local-samples", type=int, default=500)
    parser.add_argument("--search-samples", type=int, default=10000)
    parser.add_argument("--upper-threshold", type=float, default=8.0)
    parser.add_argument("--case-index", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--tree-search-trials", type=int, default=DEFAULT_TREE_SEARCH_TRIALS)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    data_dir = REPO_ROOT / "data" / "raw" / "ElectricDevices"
    output_dir = REPO_ROOT / "results" / "pilot" / "original_lasts"
    output_dir.mkdir(parents=True, exist_ok=True)
    X_train, y_train_raw = load_ucr_txt(data_dir / "ElectricDevices_TRAIN.txt")
    X_test, y_test_raw = load_ucr_txt(data_dir / "ElectricDevices_TEST.txt")
    classes = np.unique(y_train_raw)
    label_to_index = {int(label): index for index, label in enumerate(classes)}
    y_train = np.array([label_to_index[int(y)] for y in y_train_raw])
    y_test = np.array([label_to_index[int(y)] for y in y_test_raw])

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.1,
        random_state=args.seed,
        stratify=y_train,
    )
    blackbox_model = build_blackbox(X_train.shape[1], len(classes))
    blackbox_model.fit(
        X_fit,
        y_fit,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=128,
        verbose=2,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=4, restore_best_weights=True
            )
        ],
    )
    blackbox = KerasClassifierWrapper(blackbox_model)
    blackbox_accuracy = float(accuracy_score(y_test, blackbox.predict(X_test)))

    encoder_raw, decoder, vae = build_autoencoder(X_train.shape[1:], args.latent_dim)
    vae.fit(
        X_fit,
        validation_data=(X_val,),
        epochs=args.vae_epochs,
        batch_size=128,
        verbose=2,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_total_loss", patience=10, restore_best_weights=True
            )
        ],
    )
    encoder = EncoderWrapper(encoder_raw)
    reconstructed_train = decoder.predict(encoder.predict(X_fit), verbose=0)
    vae_train_mse = float(np.mean((X_fit - reconstructed_train) ** 2))
    zero_baseline_mse = float(np.mean(X_fit**2))
    print(
        f"VAE reconstruction MSE: {vae_train_mse:.4f} "
        f"(zero baseline: {zero_baseline_mse:.4f})"
    )

    decoder_wrapper = DecoderWrapper(decoder)
    test_predictions = blackbox.predict(X_test)
    correctly_classified = np.flatnonzero(test_predictions == y_test)
    if len(correctly_classified) == 0:
        raise RuntimeError("The preliminary CNN has no correctly classified test cases.")
    test_probabilities = blackbox.predict_proba(X_test)
    confidence = np.max(test_probabilities[correctly_classified], axis=1)
    candidate_indices = (
        [args.case_index]
        if args.case_index >= 0
        else correctly_classified[np.argsort(confidence)].tolist()
    )

    # LASTS compares neighborhoods around the decoded latent point with the
    # black-box label of the original series. Reject candidates whose VAE
    # reconstruction changes that label; otherwise the binary target/rest
    # neighborhood is mislabeled before the surrogate is even fitted.
    selected = None
    for candidate_index in candidate_indices:
        x_candidate = X_test[candidate_index : candidate_index + 1]
        y_candidate = int(y_test_raw[candidate_index])
        predicted_index_candidate = int(blackbox.predict(x_candidate)[0])
        predicted_label_candidate = int(classes[predicted_index_candidate])
        if predicted_label_candidate != y_candidate:
            if args.case_index >= 0:
                raise RuntimeError(
                    f"Pilot case {candidate_index} was misclassified by the preliminary CNN."
                )
            continue
        z_candidate = choose_z(
            x=x_candidate,
            encoder=encoder,
            decoder=decoder,
            n=100,
            x_label=predicted_index_candidate,
            blackbox=blackbox,
            check_label=True,
            verbose=False,
        )
        reconstructed_label = int(
            blackbox.predict(decoder_wrapper.predict(z_candidate))[0]
        )
        if reconstructed_label == predicted_index_candidate:
            selected = (
                candidate_index,
                x_candidate,
                y_candidate,
                predicted_index_candidate,
                predicted_label_candidate,
                z_candidate,
                test_probabilities[candidate_index].astype(float).tolist(),
            )
            break

    if selected is None:
        raise RuntimeError(
            "No correctly classified test series had a label-preserving VAE reconstruction. "
            "Train the VAE longer or adjust its architecture before running LASTS."
        )
    (
        case_index,
        x,
        y_true,
        predicted_index,
        predicted_label,
        z_fixed,
        predicted_probabilities,
    ) = selected
    print(
        f"Selected test case {case_index}: true/predicted class {y_true}/"
        f"{predicted_label}; VAE reconstruction preserves class."
    )
    neighborhood = CounterGenerator(
        blackbox=blackbox,
        decoder=decoder_wrapper,
        n_search=args.search_samples,
        n_batch=500,
        upper_threshold=args.upper_threshold,
        kind="gaussian_matched",
        sampling_kind="gaussian_matched",
        n=args.local_samples,
        forced_balance_ratio=0.5,
        balance=False,
        verbose=True,
    )
    surrogate = ShapeletTree(
        labels=[f"Class {int(c)}" for c in classes],
        random_state=args.seed,
        tau_quantiles=[0.3, 0.5, 0.7],
        shapelet_model_kwargs={
            "l": 0.1,
            "r": 2,
            "optimizer": "sgd",
            "n_shapelets_per_size": "heuristic",
            "weight_regularizer": 0.01,
            "max_iter": 30,
        },
        decision_tree_search_trials=args.tree_search_trials,
    )
    explainer = Lasts(
        blackbox=blackbox,
        encoder=encoder,
        decoder=decoder_wrapper,
        neighgen=neighborhood,
        surrogate=surrogate,
        labels=[f"Class {int(c)}" for c in classes],
        verbose=True,
        binarize_surrogate_labels=True,
    )

    start = time.time()
    explainer.fit_partial(x, z_fixed)
    local_binary_labels = 1 * (neighborhood.y_ == predicted_index)
    local_label_counts = np.bincount(local_binary_labels, minlength=2)
    print("Local target-vs-rest label counts:", local_label_counts.tolist())
    if np.count_nonzero(local_label_counts) < 2:
        raise RuntimeError(
            "The generated neighborhood contains only one target-vs-rest label. "
            "LASTS cannot fit a binary rule tree until the local neighborhood spans both sides."
        )
    fit_idx, heldout_idx = train_test_split(
        np.arange(args.local_samples),
        test_size=0.3,
        random_state=args.seed,
        stratify=local_binary_labels,
    )
    surrogate.set_labels([f"not Class {predicted_label}", f"Class {predicted_label}"])
    surrogate.fit(
        explainer.Z_tilde_[fit_idx], local_binary_labels[fit_idx]
    )
    heldout_series = explainer.Z_tilde_[heldout_idx]
    heldout_labels = local_binary_labels[heldout_idx]
    heldout_predictions = surrogate.predict(heldout_series)
    heldout_accuracy = float(accuracy_score(heldout_labels, heldout_predictions))
    heldout_f1 = float(f1_score(heldout_labels, heldout_predictions, zero_division=0))
    blackbox_target_probability = blackbox.predict_proba(heldout_series)[:, predicted_index]
    tree_class_one_idx = int(np.flatnonzero(surrogate.decision_tree_.classes_ == 1)[0])
    tree_target_probability = surrogate.decision_tree_.predict_proba(
        surrogate.transform(heldout_series)
    )[:, tree_class_one_idx]
    heldout_probability_mae = float(
        np.mean(np.abs(blackbox_target_probability - tree_target_probability))
    )
    local_blackbox_probabilities = blackbox.predict_proba(explainer.Z_tilde_)
    explanation = explainer.explain()
    runtime_seconds = time.time() - start
    rule_explanation = explanation.surrogate_explanation
    rule_text = str(rule_explanation)
    x_reconstructed = explainer.z_tilde_
    save_pilot_figure(
        output_dir / "pilot_rule.png",
        x,
        x_reconstructed,
        surrogate,
        rule_explanation,
        case_index,
        predicted_label,
        heldout_accuracy,
        heldout_probability_mae,
    )
    result = {
        "status": "completed",
        "dataset": "ElectricDevices",
        "official_train_size": int(len(X_train)),
        "official_test_size": int(len(X_test)),
        "time_steps": int(X_train.shape[1]),
        "number_of_classes": int(len(classes)),
        "class_labels": classes.astype(int).tolist(),
        "cnn_test_accuracy": blackbox_accuracy,
        "pilot_test_case_index": case_index,
        "true_class": y_true,
        "cnn_predicted_class": predicted_label,
        "target_class_index": predicted_index,
        "cnn_probabilities_by_class_order": predicted_probabilities,
        "local_sample_budget": args.local_samples,
        "search_sample_budget": args.search_samples,
        "latent_dimension": args.latent_dim,
        "vae_train_reconstruction_mse": vae_train_mse,
        "vae_zero_baseline_mse": zero_baseline_mse,
        "seed": args.seed,
        "lasts_surrogate_label_mode": "target class vs. rest",
        "tree_search": {
            "method": TREE_SEARCH_METHOD,
            "objective": "maximize five-fold cross-validated target-vs-rest accuracy",
            "trials": int(args.tree_search_trials),
            "tree_parameter_space": TREE_SEARCH_SPACE,
            "threshold_quantiles": [0.3, 0.5, 0.7],
            "cv_rule": surrogate.tree_search_study_.user_attrs["cv_rule"],
            "best_cv_accuracy": surrogate.tree_search_best_score_,
            "best_parameters": surrogate.tree_search_study_.best_params,
            "selected_threshold_quantile": surrogate.tree_search_study_.user_attrs[
                "selected_threshold_quantile"
            ],
        },
        "counterfactual_search_threshold": float(neighborhood.best_threshold_),
        "vae_reconstruction_objective": "sum squared error over sequence + KL divergence",
        "local_target_rest_counts": local_label_counts.astype(int).tolist(),
        "local_fit_size": int(len(fit_idx)),
        "local_holdout_size": int(len(heldout_idx)),
        "heldout_target_rest_accuracy": heldout_accuracy,
        "heldout_target_rest_f1": heldout_f1,
        "heldout_target_probability_mae": heldout_probability_mae,
        "surrogate_tree_depth": int(surrogate.decision_tree_.get_depth()),
        "surrogate_tree_leaves": int(surrogate.decision_tree_.get_n_leaves()),
        "shapelet_count": int(surrogate.shapelet_model_.shapelets_.shape[0]),
        "shapelet_threshold": float(surrogate.tau_),
        "lasts_explanation": rule_text,
        "runtime_seconds": runtime_seconds,
        "note": "Single-case feasibility pilot using the original LASTS binary shapelet-tree surrogate. This is not the proposed multiclass regression-tree or position/distance extension; one case is insufficient for a comparative conclusion.",
    }
    (output_dir / "pilot_result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    np.save(output_dir / "local_neighborhood.npy", neighborhood.Z_tilde_)
    np.save(output_dir / "local_blackbox_labels.npy", neighborhood.y_)
    np.save(
        output_dir / "local_blackbox_probabilities.npy",
        local_blackbox_probabilities,
    )
    np.save(output_dir / "local_fit_indices.npy", fit_idx)
    np.save(output_dir / "local_holdout_indices.npy", heldout_idx)
    np.save(output_dir / "explained_input.npy", x)
    np.save(output_dir / "explained_reconstruction.npy", x_reconstructed)
    surrogate.save(output_dir, "pilot_shapelet_tree")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
