"""Create README examples showing why position and distance matter."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/electricdevices_mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "ElectricDevices" / "ElectricDevices_TRAIN.txt"
OUTPUT_PATH = ROOT / "results" / "figures" / "electricdevices_position_distance_examples.png"

# Curated one-based row numbers in the official training file.
SHAPELET_ROW = 1011
SHAPELET_START = 35  # one-based time step
POSITION_ROWS = (8739, 2783)
DISTANCE_ROWS = (1011, 7456)
LENGTH = 10
THRESHOLD_QUANTILE = 0.35

NAVY = "#294663"
TEAL = "#587C72"
GOLD = "#C39455"
INK = "#343B42"
MUTED = "#65727E"
GRID = "#E4E8EB"
WASH = "#F7F8F8"


def best_match(series: np.ndarray, shapelet: np.ndarray):
    windows = sliding_window_view(series, len(shapelet))
    distances = np.linalg.norm(windows - shapelet[None, :], axis=1)
    start = int(np.argmin(distances))
    return float(distances[start]), start, windows[start]


def main() -> None:
    data = np.loadtxt(DATA_PATH, dtype=np.float32)
    labels = data[:, 0].astype(int)
    series = data[:, 1:]
    shapelet = series[SHAPELET_ROW - 1, SHAPELET_START - 1 : SHAPELET_START - 1 + LENGTH]

    all_windows = sliding_window_view(series, LENGTH, axis=1)
    all_distances = np.linalg.norm(all_windows - shapelet[None, None, :], axis=2)
    min_distances = all_distances.min(axis=1)
    threshold = float(np.quantile(min_distances, THRESHOLD_QUANTILE))

    matches = {}
    for row_number in set(POSITION_ROWS + DISTANCE_ROWS):
        distance, start, window = best_match(series[row_number - 1], shapelet)
        matches[row_number] = {
            "distance": distance,
            "start": start,
            "position": start / (series.shape[1] - LENGTH),
            "window": window,
            "label": int(labels[row_number - 1]),
        }

    pos_a, pos_b = (matches[row] for row in POSITION_ROWS)
    dist_a, dist_b = (matches[row] for row in DISTANCE_ROWS)
    assert abs(pos_a["distance"] - pos_b["distance"]) < 1e-5
    assert pos_a["position"] < 0.01 and pos_b["position"] > 0.99
    assert dist_a["distance"] < 1e-5 and abs(dist_b["position"] - dist_a["position"]) < 0.1
    assert max(pos_a["distance"], pos_b["distance"], dist_a["distance"], dist_b["distance"]) <= threshold

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    fig = plt.figure(figsize=(15.5, 7.8), facecolor="white")
    fig.text(
        0.055,
        0.95,
        "Why position and distance matter",
        fontsize=20,
        fontweight="bold",
        color=NAVY,
        va="top",
    )
    fig.text(
        0.055,
        0.905,
        (
            f"One 10-point shapelet from training row #{SHAPELET_ROW} (class 4); "
            f"binary presence is 1 when d ≤ τ = {threshold:.2f}."
        ),
        fontsize=11,
        color=MUTED,
        va="top",
    )

    ax_pos = fig.add_axes([0.065, 0.30, 0.42, 0.49], facecolor=WASH)
    ax_dist = fig.add_axes([0.545, 0.30, 0.39, 0.49], facecolor=WASH)
    fig.text(
        0.065,
        0.83,
        "POSITION  ·  Same presence and distance, different location",
        color=NAVY,
        fontsize=12,
        fontweight="bold",
    )
    fig.text(
        0.545,
        0.83,
        "DISTANCE  ·  Same presence, similar location, different match quality",
        color=NAVY,
        fontsize=12,
        fontweight="bold",
    )

    time = np.arange(1, series.shape[1] + 1)
    pos_colors = [TEAL, GOLD]
    for row, color in zip(POSITION_ROWS, pos_colors):
        info = matches[row]
        ax_pos.plot(
            time,
            series[row - 1],
            lw=1.4,
            color=color,
            alpha=0.92,
            label=f"row #{row}, class {info['label']}",
        )
        left = info["start"] + 0.5
        right = info["start"] + LENGTH + 0.5
        ax_pos.axvspan(left, right, color=color, alpha=0.15, lw=0)
        ax_pos.axvline(info["start"] + 1, color=color, ls="--", lw=1.1, alpha=0.9)
    ax_pos.set_xlim(1, 96)
    ax_pos.set_xticks([1, 24, 48, 72, 96])
    ax_pos.set_xlabel("Time step")
    ax_pos.set_ylabel("Normalized signal")
    ax_pos.grid(axis="y", color=GRID, lw=0.7)
    ax_pos.set_axisbelow(True)
    ax_pos.legend(frameon=False, loc="upper right", fontsize=8)
    pos_note = (
        f"#{POSITION_ROWS[0]}: d={pos_a['distance']:.2f}, ρ={pos_a['position']:.2f}     "
        f"#{POSITION_ROWS[1]}: d={pos_b['distance']:.2f}, ρ={pos_b['position']:.2f}"
    )
    ax_pos.text(
        0.02,
        0.97,
        pos_note,
        transform=ax_pos.transAxes,
        fontsize=8.5,
        color=INK,
        va="top",
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": GRID, "alpha": 0.95},
    )

    relative_time = np.arange(1, LENGTH + 1)
    ax_dist.plot(
        relative_time,
        shapelet,
        color=NAVY,
        lw=2.0,
        ls="--",
        marker="o",
        ms=4,
        label=f"Reference shapelet S (row #{SHAPELET_ROW})",
        zorder=3,
    )
    ax_dist.plot(
        relative_time,
        dist_a["window"],
        color=TEAL,
        lw=1.5,
        marker="s",
        ms=4,
        label=f"row #{DISTANCE_ROWS[0]}, d={dist_a['distance']:.2f}, ρ={dist_a['position']:.2f}",
        zorder=4,
    )
    ax_dist.plot(
        relative_time,
        dist_b["window"],
        color=GOLD,
        lw=1.7,
        marker="^",
        ms=4.5,
        label=f"row #{DISTANCE_ROWS[1]}, d={dist_b['distance']:.2f}, ρ={dist_b['position']:.2f}",
        zorder=2,
    )
    ax_dist.set_xticks(relative_time)
    ax_dist.set_xlabel("Within-window step")
    ax_dist.set_ylabel("Normalized signal")
    ax_dist.grid(color=GRID, lw=0.7)
    ax_dist.set_axisbelow(True)
    ax_dist.legend(frameon=False, loc="best", fontsize=8)

    fig.text(
        0.065,
        0.205,
        "Binary view: both position examples are present (b=1) and equally close, but one starts at the beginning and one at the end.",
        fontsize=10,
        color=INK,
        wrap=True,
    )
    fig.text(
        0.545,
        0.145,
        "Binary view: both distance examples are present (b=1); the near-threshold match is much less similar than the exact match.",
        fontsize=10,
        color=INK,
        wrap=True,
    )
    fig.text(
        0.065,
        0.07,
        (
            "Illustration: raw Euclidean distance over every valid 10-point window; "
            "ρ = t*/(96−10). τ is the 35th percentile of minimum distances in the official training split. "
            "This illustrative threshold is not the threshold learned in the project experiments."
        ),
        fontsize=8.5,
        color=MUTED,
        wrap=True,
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUTPUT_PATH)
    print(f"threshold={threshold:.8f}; position rows={POSITION_ROWS}; distance rows={DISTANCE_ROWS}")


if __name__ == "__main__":
    main()
