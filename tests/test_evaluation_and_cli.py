"""End-to-end offline evaluation and CLI smoke tests."""

from __future__ import annotations

import json
from pathlib import Path

from verisolve import MockGenerator, VerifierEngine
from verisolve.cli import main as cli_main
from verisolve.evaluation import (
    build_demo_mock_generator,
    default_mock_samples,
    evaluate_self_consistency,
    evaluate_single_pass,
    run_benchmark,
)


def test_evaluate_single_pass_and_self_consistency() -> None:
    verifier = VerifierEngine()

    sp_gen = MockGenerator(responses=["<think>6*7=42</think><answer>42</answer>"])
    sp = evaluate_single_pass("6*7?", "#### 42", sp_gen, verifier)
    assert sp["correct"] is True
    assert sp["pred_ans"] == 42.0

    sc_gen = MockGenerator(
        responses=[
            "<answer>41</answer>",
            "<answer>42</answer>",
            "<answer>42</answer>",
        ]
    )
    sc = evaluate_self_consistency("6*7?", "#### 42", sc_gen, verifier, num_samples=3)
    assert sc["correct"] is True
    assert sc["pred_ans"] == 42.0


def test_run_benchmark_mock_demonstrates_self_correction(tmp_path: Path) -> None:
    out_file = tmp_path / "results.json"
    results = run_benchmark(
        default_mock_samples(),
        build_demo_mock_generator(),
        VerifierEngine(),
        model_name="mock-generator",
        max_turns=3,
        require_code=True,
        oracle_verifier=False,
        output_file=out_file,
    )

    assert out_file.exists()
    # Single pass misses the 2nd problem (40 vs 42), while self-correction catches the assertion failure
    assert results["single_pass"]["correct"] == 2
    assert results["self_correction"]["correct"] == 3


def test_cli_end_to_end_pipeline(tmp_path: Path) -> None:
    eval_json = tmp_path / "evaluation_results.json"
    summary_json = tmp_path / "profile_summary.json"
    chart_png = tmp_path / "pareto_frontier.png"

    assert cli_main(["eval", "--mock", "--require-code", "--output-file", str(eval_json)]) == 0
    assert eval_json.exists()
    data = json.loads(eval_json.read_text(encoding="utf-8"))
    assert data["self_correction"]["correct"] == 3

    assert cli_main(["profile", "--input", str(eval_json), "--output", str(summary_json)]) == 0
    assert summary_json.exists()

    assert cli_main(["plot", "--input", str(summary_json), "--output", str(chart_png)]) == 0
    assert chart_png.exists()
    assert chart_png.stat().st_size > 1000
