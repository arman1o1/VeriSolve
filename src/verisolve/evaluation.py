"""Benchmark evaluation harness for single-pass, self-consistency, and self-correction."""

from __future__ import annotations

import collections
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from verisolve.engine import VerifierEngine
from verisolve.router import VeriSolveRouter
from verisolve.types import GeneratorBackend, Message, MockGenerator

DEFAULT_SOLVE_PROMPT = (
    "Problem:\n{problem}\n\n"
    "Please solve this problem step-by-step. Put your step-by-step thinking process inside <think>...</think> tags. "
    "Put your final numerical answer inside <answer>number</answer> tags at the very end of your response."
)


def evaluate_single_pass(
    problem: str,
    ground_truth: str,
    generator: GeneratorBackend,
    verifier: VerifierEngine,
) -> dict[str, Any]:
    """Run baseline greedy single-pass generation without verifier feedback."""
    prompt = DEFAULT_SOLVE_PROMPT.format(problem=problem)
    messages: list[Message] = [Message(role="user", content=prompt)]

    start = time.perf_counter()
    response = generator.generate(messages, temperature=0.0)
    latency = time.perf_counter() - start

    pred_ans = verifier.extract_numerical_answer(response)
    true_ans = verifier.extract_numerical_answer(ground_truth)
    is_correct = (
        pred_ans is not None
        and true_ans is not None
        and verifier.is_numerically_close(pred_ans, true_ans)
    )

    input_tokens = generator.count_tokens(prompt)
    output_tokens = generator.count_tokens(response)

    return {
        "response": response,
        "pred_ans": pred_ans,
        "true_ans": true_ans,
        "correct": is_correct,
        "metrics": {
            "latency": latency,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    }


def evaluate_self_consistency(
    problem: str,
    ground_truth: str,
    generator: GeneratorBackend,
    verifier: VerifierEngine,
    *,
    num_samples: int = 3,
    temperature: float = 0.7,
) -> dict[str, Any]:
    """Run multi-sample majority voting (self-consistency)."""
    if num_samples < 1:
        raise ValueError("num_samples must be at least 1.")

    prompt = DEFAULT_SOLVE_PROMPT.format(problem=problem)
    messages: list[Message] = [Message(role="user", content=prompt)]

    start = time.perf_counter()
    responses: list[str] = []
    answers: list[float | None] = []
    total_input = 0
    total_output = 0
    input_tokens = generator.count_tokens(prompt)

    for _ in range(num_samples):
        resp = generator.generate(messages, temperature=temperature)
        responses.append(resp)
        answers.append(verifier.extract_numerical_answer(resp))
        total_input += input_tokens
        total_output += generator.count_tokens(resp)

    latency = time.perf_counter() - start

    valid_answers = [ans for ans in answers if ans is not None]
    majority_ans = (
        collections.Counter(valid_answers).most_common(1)[0][0] if valid_answers else None
    )

    true_ans = verifier.extract_numerical_answer(ground_truth)
    is_correct = (
        majority_ans is not None
        and true_ans is not None
        and verifier.is_numerically_close(majority_ans, true_ans)
    )

    return {
        "responses": responses,
        "answers": answers,
        "pred_ans": majority_ans,
        "true_ans": true_ans,
        "correct": is_correct,
        "metrics": {
            "latency": latency,
            "input_tokens": total_input,
            "output_tokens": total_output,
            "total_tokens": total_input + total_output,
        },
    }


def load_gsm8k_samples(limit: int) -> list[tuple[str, str]]:
    """Load (question, answer) pairs from the GSM8K test split."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            'The "datasets" package is required to load GSM8K. Install with: pip install "verisolve[hf]"'
        ) from exc

    dataset = load_dataset("gsm8k", "main", split=f"test[:{limit}]")
    return [(str(item["question"]), str(item["answer"])) for item in dataset]


def default_mock_samples() -> list[tuple[str, str]]:
    """Built-in offline math problems for smoke testing without Hugging Face downloads."""
    return [
        ("What is 12 * 7?", "12 * 7 = 84\n#### 84"),
        (
            "A book costs $15 and a pen costs $3. What is the total for 2 books and 4 pens?",
            "30 + 12 = 42\n#### 42",
        ),
        ("Solve for x: 3x + 5 = 20.", "3x = 15, x = 5\n#### 5"),
    ]


def build_demo_mock_generator() -> MockGenerator:
    """Create a deterministic mock generator that demonstrates self-correction."""

    def _respond(messages: Sequence[Message], temperature: float) -> str:
        del temperature
        first_user = messages[0]["content"]
        is_retry = len(messages) > 1

        if "12 * 7" in first_user:
            return "<think>12 * 7 = 84</think>\n```python\nassert 12 * 7 == 84\n```\n<answer>84</answer>"
        if "2 books and 4 pens" in first_user:
            if not is_retry:
                return "<think>2*15 + 4*3 = 40</think>\n```python\nassert 2 * 15 + 4 * 3 == 40\n```\n<answer>40</answer>"
            return "<think>2*15 + 4*3 = 30 + 12 = 42</think>\n```python\nassert 2 * 15 + 4 * 3 == 42\n```\n<answer>42</answer>"
        return "<think>3x = 15 so x = 5</think>\n```python\nx = (20 - 5) / 3\nassert x == 5\n```\n<answer>5</answer>"

    return MockGenerator(responder=_respond)


def run_benchmark(
    samples: Sequence[tuple[str, str]],
    generator: GeneratorBackend,
    verifier: VerifierEngine,
    *,
    model_name: str = "custom",
    max_turns: int = 3,
    num_consistency_samples: int = 3,
    require_code: bool = False,
    oracle_verifier: bool = False,
    output_file: str | Path | None = None,
) -> dict[str, Any]:
    """Run single-pass, self-consistency, and VeriSolve self-correction benchmarks."""
    router = VeriSolveRouter(generator, verifier)

    results: dict[str, Any] = {
        "metadata": {
            "model_name": model_name,
            "limit": len(samples),
            "max_turns": max_turns,
            "require_code": require_code,
            "oracle_verifier": oracle_verifier,
        },
        "single_pass": {"correct": 0, "total_latency": 0.0, "total_tokens": 0, "samples": []},
        "self_consistency": {"correct": 0, "total_latency": 0.0, "total_tokens": 0, "samples": []},
        "self_correction": {"correct": 0, "total_latency": 0.0, "total_tokens": 0, "samples": []},
    }

    for problem, ground_truth in samples:
        # 1. Single Pass
        sp_res = evaluate_single_pass(problem, ground_truth, generator, verifier)
        results["single_pass"]["samples"].append(
            {
                "problem": problem,
                "ground_truth": ground_truth,
                "pred_answer": sp_res["pred_ans"],
                "correct": sp_res["correct"],
                "metrics": sp_res["metrics"],
            }
        )
        if sp_res["correct"]:
            results["single_pass"]["correct"] += 1
        results["single_pass"]["total_latency"] += sp_res["metrics"]["latency"]
        results["single_pass"]["total_tokens"] += sp_res["metrics"]["total_tokens"]

        # 2. Self-Consistency
        sc_res = evaluate_self_consistency(
            problem,
            ground_truth,
            generator,
            verifier,
            num_samples=num_consistency_samples,
        )
        results["self_consistency"]["samples"].append(
            {
                "problem": problem,
                "ground_truth": ground_truth,
                "pred_answer": sc_res["pred_ans"],
                "correct": sc_res["correct"],
                "metrics": sc_res["metrics"],
            }
        )
        if sc_res["correct"]:
            results["self_consistency"]["correct"] += 1
        results["self_consistency"]["total_latency"] += sc_res["metrics"]["latency"]
        results["self_consistency"]["total_tokens"] += sc_res["metrics"]["total_tokens"]

        # 3. VeriSolve Self-Correction
        verisolve_res = router.solve(
            problem,
            ground_truth=ground_truth if oracle_verifier else None,
            max_turns=max_turns,
            require_code=require_code,
        )
        pred_ans = verifier.extract_numerical_answer(verisolve_res["final_response"])
        true_ans = verifier.extract_numerical_answer(ground_truth)
        is_correct = (
            pred_ans is not None
            and true_ans is not None
            and verifier.is_numerically_close(pred_ans, true_ans)
        )
        results["self_correction"]["samples"].append(
            {
                "problem": problem,
                "ground_truth": ground_truth,
                "pred_answer": pred_ans,
                "correct": is_correct,
                "turns_taken": verisolve_res["turns_taken"],
                "success_verified": verisolve_res["success"],
                "metrics": verisolve_res["metrics"],
            }
        )
        if is_correct:
            results["self_correction"]["correct"] += 1
        results["self_correction"]["total_latency"] += verisolve_res["metrics"][
            "total_latency_seconds"
        ]
        results["self_correction"]["total_tokens"] += verisolve_res["metrics"]["total_tokens"]

    if output_file is not None:
        out_path = Path(output_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return results
