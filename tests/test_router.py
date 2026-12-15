"""Tests for VeriSolveRouter multi-turn self-correction and token accounting."""

from __future__ import annotations

import pytest

from verisolve import MockGenerator, VerifierEngine, VeriSolveRouter


def test_router_self_corrects_on_second_turn() -> None:
    generator = MockGenerator(
        responses=[
            "<think>2 + 2 = 5</think>\n```python\nassert 2 + 2 == 5\n```\n<answer>5</answer>",
            "<think>2 + 2 = 4</think>\n```python\nassert 2 + 2 == 4\n```\n<answer>4</answer>",
        ]
    )
    router = VeriSolveRouter(generator, VerifierEngine())

    result = router.solve("What is 2 + 2?", max_turns=3, require_code=True)

    assert result["success"] is True
    assert result["turns_taken"] == 2
    assert "<answer>4</answer>" in result["final_response"]
    assert len(generator.calls) == 2
    # Turn 1 is greedy (0.0), Turn 2 explores at correction_temperature (0.5)
    assert generator.calls[0][1] == 0.0
    assert generator.calls[1][1] == 0.5
    # Billed input tokens on multi-turn exceed single-pass incremental input tokens
    metrics = result["metrics"]
    assert metrics["billed_input_tokens"] > metrics["input_tokens"]
    assert metrics["total_tokens"] == metrics["billed_input_tokens"] + metrics["output_tokens"]


def test_router_exhausts_max_turns_on_persistent_failure() -> None:
    generator = MockGenerator(
        responses=[
            "<think>guess</think><answer>10</answer>",
            "<think>guess again</think><answer>11</answer>",
        ]
    )
    router = VeriSolveRouter(generator, VerifierEngine())

    result = router.solve("What is 6 * 7?", ground_truth="#### 42", max_turns=2)

    assert result["success"] is False
    assert result["turns_taken"] == 2
    assert "incorrect" in result["verifier_feedback"].lower()


def test_router_rejects_invalid_max_turns() -> None:
    router = VeriSolveRouter(MockGenerator(responses=["<answer>1</answer>"]), VerifierEngine())
    with pytest.raises(ValueError, match="max_turns"):
        router.solve("1?", max_turns=0)
