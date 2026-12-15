"""Tests for profiler statistics, Pareto frontier calculation, and headless plotting."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from verisolve.profiler import compute_stats, profile_results
from verisolve.visualize import compute_pareto_frontier, plot_pareto_frontier


def test_compute_stats_empty_and_populated() -> None:
    empty = compute_stats([])
    assert empty["accuracy"] == 0.0
    assert empty["p50_latency"] == 0.0

    samples = [
        {
            "correct": True,
            "metrics": {
                "latency": 1.0,
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 150,
            },
        },
        {
            "correct": False,
            "metrics": {
                "total_latency_seconds": 3.0,
                "billed_input_tokens": 200,
                "output_tokens": 100,
                "total_tokens": 300,
            },
        },
    ]
    stats = compute_stats(samples)
    assert stats["accuracy"] == pytest.approx(0.5)
    assert stats["p50_latency"] == pytest.approx(2.0)
    assert stats["avg_tokens"] == pytest.approx(225.0)
    assert stats["avg_cost"] > 0.0
    # Ensure pure Python floats for JSON serialization
    assert json.dumps(stats)


def test_compute_pareto_frontier_filters_dominated_points() -> None:
    points = [
        ("fast_low", 1.0, 60.0),
        ("dominated", 2.0, 55.0),  # Slower AND less accurate than fast_low
        ("mid_high", 2.5, 85.0),
        ("slow_same", 4.0, 85.0),  # Slower with equal accuracy -> dominated by mid_high
        ("slow_best", 5.0, 95.0),
    ]
    frontier = compute_pareto_frontier(points)
    assert [name for name, _, _ in frontier] == ["fast_low", "mid_high", "slow_best"]


def test_profile_results_and_plot_pareto_frontier(tmp_path: Path) -> None:
    eval_file = tmp_path / "eval.json"
    summary_file = tmp_path / "summary.json"
    plot_file = tmp_path / "pareto.png"

    eval_payload = {
        "single_pass": {
            "samples": [
                {
                    "correct": True,
                    "metrics": {
                        "latency": 0.5,
                        "input_tokens": 50,
                        "output_tokens": 30,
                        "total_tokens": 80,
                    },
                },
                {
                    "correct": False,
                    "metrics": {
                        "latency": 0.7,
                        "input_tokens": 50,
                        "output_tokens": 40,
                        "total_tokens": 90,
                    },
                },
            ]
        },
        "self_consistency": {
            "samples": [
                {
                    "correct": True,
                    "metrics": {
                        "latency": 1.5,
                        "input_tokens": 150,
                        "output_tokens": 90,
                        "total_tokens": 240,
                    },
                },
                {
                    "correct": False,
                    "metrics": {
                        "latency": 1.7,
                        "input_tokens": 150,
                        "output_tokens": 100,
                        "total_tokens": 250,
                    },
                },
            ]
        },
        "self_correction": {
            "samples": [
                {
                    "correct": True,
                    "metrics": {
                        "total_latency_seconds": 1.2,
                        "billed_input_tokens": 120,
                        "output_tokens": 80,
                        "total_tokens": 200,
                    },
                },
                {
                    "correct": True,
                    "metrics": {
                        "total_latency_seconds": 1.4,
                        "billed_input_tokens": 140,
                        "output_tokens": 90,
                        "total_tokens": 230,
                    },
                },
            ]
        },
    }
    eval_file.write_text(json.dumps(eval_payload), encoding="utf-8")

    stats = profile_results(eval_file, summary_file)
    assert summary_file.exists()
    assert stats["self_correction"]["accuracy"] == pytest.approx(1.0)

    out_png = plot_pareto_frontier(summary_file, plot_file)
    assert out_png.exists()
    assert out_png.stat().st_size > 1000
