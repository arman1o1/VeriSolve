"""Headless Pareto frontier computation and plotting for VeriSolve profiles."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

LABELS_MAP: dict[str, str] = {
    "single_pass": "Single Pass (Baseline)",
    "self_consistency": "Self-Consistency (Majority Vote)",
    "self_correction": "VeriSolve (Self-Correction)",
}


def compute_pareto_frontier(
    points: Sequence[tuple[str, float, float]],
) -> list[tuple[str, float, float]]:
    """Return non-dominated ``(name, latency, accuracy)`` points sorted by latency.

    Lower latency and higher accuracy are preferred. A point ``A`` is dominated by ``B``
    when ``B.latency <= A.latency`` and ``B.accuracy >= A.accuracy`` with at least one
    strict inequality.
    """
    sorted_pts = sorted(points, key=lambda item: (item[1], -item[2]))
    frontier: list[tuple[str, float, float]] = []
    best_accuracy = float("-inf")

    for name, latency, accuracy in sorted_pts:
        if accuracy > best_accuracy:
            frontier.append((name, latency, accuracy))
            best_accuracy = accuracy

    return frontier


def plot_pareto_frontier(
    summary_path: str | Path = "profile_summary.json",
    output_path: str | Path = "pareto_frontier.png",
) -> Path:
    """Render an accuracy-vs-latency Pareto frontier chart from a profile summary JSON."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            'Matplotlib is required for plotting. Install it with: pip install "verisolve[plot]"'
        ) from exc

    in_file = Path(summary_path)
    if not in_file.exists():
        raise FileNotFoundError(f"Profile summary not found: {in_file}")

    stats: dict[str, dict[str, Any]] = json.loads(in_file.read_text(encoding="utf-8"))
    if not stats:
        raise ValueError("Profile summary contains no configurations to plot.")

    configs = list(stats.keys())
    latencies = [float(stats[c]["p50_latency"]) for c in configs]
    accuracies = [float(stats[c]["accuracy"]) * 100.0 for c in configs]
    costs = [float(stats[c].get("avg_cost", 0.0)) for c in configs]

    points = list(zip(configs, latencies, accuracies, strict=True))
    frontier = compute_pareto_frontier(points)
    frontier_names = {name for name, _, _ in frontier}

    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    for name, lat, acc, cost in zip(configs, latencies, accuracies, costs, strict=True):
        is_optimal = name in frontier_names
        color = "#1f77b4" if is_optimal else "#7f7f7f"
        marker = "o" if is_optimal else "s"
        ax.scatter([lat], [acc], color=color, s=180, zorder=5, marker=marker)

        label = f"{LABELS_MAP.get(name, name)}\n(${cost:.5f}/q)"
        ax.annotate(
            label,
            (lat, acc),
            textcoords="offset points",
            xytext=(0, 12),
            ha="center",
            fontweight="bold" if is_optimal else "normal",
            fontsize=8.5,
        )

    if len(frontier) >= 2:
        ax.plot(
            [pt[1] for pt in frontier],
            [pt[2] for pt in frontier],
            linestyle="--",
            color="#9467bd",
            linewidth=2.0,
            alpha=0.85,
            label="Pareto Frontier",
        )
        ax.legend(loc="lower right")

    ax.set_xlabel("Median Latency (seconds)", fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontweight="bold")
    ax.set_title(
        "VeriSolve Accuracy vs. Latency Pareto Frontier", fontsize=13, fontweight="bold", pad=14
    )
    ax.grid(True, linestyle=":", alpha=0.6)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_file, dpi=300)
    plt.close(fig)
    return out_file
