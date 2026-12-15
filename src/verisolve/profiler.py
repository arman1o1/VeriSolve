"""Latency, accuracy, token, and cost profiler for VeriSolve evaluation results."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


def compute_stats(
    samples: Sequence[dict[str, Any]],
    *,
    input_cost_per_1m: float = 0.15,
    output_cost_per_1m: float = 0.60,
) -> dict[str, float]:
    """Compute accuracy, latency percentiles, average tokens, and estimated query cost."""
    total = len(samples)
    if total == 0:
        return {
            "accuracy": 0.0,
            "p50_latency": 0.0,
            "p95_latency": 0.0,
            "avg_tokens": 0.0,
            "avg_cost": 0.0,
        }

    latencies = [
        float(
            s["metrics"]["latency"]
            if "latency" in s["metrics"]
            else s["metrics"]["total_latency_seconds"]
        )
        for s in samples
    ]
    tokens = [float(s["metrics"]["total_tokens"]) for s in samples]
    correct = sum(1 for s in samples if s.get("correct"))

    costs: list[float] = []
    for sample in samples:
        metrics = sample["metrics"]
        if "output_tokens" in metrics and (
            "billed_input_tokens" in metrics or "input_tokens" in metrics
        ):
            in_tok = float(metrics.get("billed_input_tokens", metrics.get("input_tokens", 0.0)))
            out_tok = float(metrics["output_tokens"])
            cost = (in_tok / 1_000_000.0) * input_cost_per_1m + (
                out_tok / 1_000_000.0
            ) * output_cost_per_1m
        else:
            cost = (float(metrics["total_tokens"]) / 1_000_000.0) * input_cost_per_1m
        costs.append(cost)

    return {
        "accuracy": float(correct / total),
        "p50_latency": float(np.percentile(latencies, 50)),
        "p95_latency": float(np.percentile(latencies, 95)),
        "avg_tokens": float(np.mean(tokens)),
        "avg_cost": float(np.mean(costs)),
    }


def profile_results(
    input_path: str | Path = "evaluation_results.json",
    output_path: str | Path = "profile_summary.json",
    *,
    input_cost_per_1m: float = 0.15,
    output_cost_per_1m: float = 0.60,
) -> dict[str, dict[str, float]]:
    """Load evaluation results JSON, compute per-configuration stats, and save summary JSON."""
    in_file = Path(input_path)
    if not in_file.exists():
        raise FileNotFoundError(f"Evaluation results not found: {in_file}")

    data: dict[str, Any] = json.loads(in_file.read_text(encoding="utf-8"))
    stats: dict[str, dict[str, float]] = {}

    for config_name in ("single_pass", "self_consistency", "self_correction"):
        section = data.get(config_name)
        if isinstance(section, dict) and section.get("samples"):
            stats[config_name] = compute_stats(
                section["samples"],
                input_cost_per_1m=input_cost_per_1m,
                output_cost_per_1m=output_cost_per_1m,
            )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
