"""Unified command-line interface for VeriSolve."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from verisolve.engine import VerifierEngine
from verisolve.evaluation import (
    build_demo_mock_generator,
    default_mock_samples,
    load_gsm8k_samples,
    run_benchmark,
)
from verisolve.generator import GeneratorLLM
from verisolve.profiler import profile_results
from verisolve.types import GeneratorBackend
from verisolve.visualize import plot_pareto_frontier


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verisolve",
        description="VeriSolve: programmatic verification and self-correction engine for LLMs.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # eval subcommand
    eval_parser = subparsers.add_parser("eval", help="Run benchmark evaluation suite.")
    eval_parser.add_argument(
        "--model-name",
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="Hugging Face model identifier.",
    )
    eval_parser.add_argument("--limit", type=int, default=10, help="Number of samples to evaluate.")
    eval_parser.add_argument(
        "--max-turns", type=int, default=3, help="Maximum self-correction turns."
    )
    eval_parser.add_argument(
        "--require-code",
        action="store_true",
        help="Require a Python verification block in generated solutions.",
    )
    eval_parser.add_argument(
        "--oracle-verifier",
        action="store_true",
        help="Pass ground truth into the verifier during self-correction (oracle upper-bound mode).",
    )
    eval_parser.add_argument("--use-cpu", action="store_true", help="Force CPU execution.")
    eval_parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow executing custom Hugging Face model code.",
    )
    eval_parser.add_argument(
        "--mock",
        action="store_true",
        help="Run an offline dry-run benchmark using the built-in mock generator and sample problems.",
    )
    eval_parser.add_argument(
        "--output-file",
        default="evaluation_results.json",
        help="Path to write evaluation results JSON.",
    )

    # profile subcommand
    prof_parser = subparsers.add_parser(
        "profile", help="Compute latency, accuracy, and cost metrics."
    )
    prof_parser.add_argument(
        "--input",
        default="evaluation_results.json",
        help="Input evaluation results JSON path.",
    )
    prof_parser.add_argument(
        "--output",
        default="profile_summary.json",
        help="Output profile summary JSON path.",
    )
    prof_parser.add_argument(
        "--input-cost-per-1m",
        type=float,
        default=0.15,
        help="Input token price in USD per 1M tokens.",
    )
    prof_parser.add_argument(
        "--output-cost-per-1m",
        type=float,
        default=0.60,
        help="Output token price in USD per 1M tokens.",
    )

    # plot subcommand
    plot_parser = subparsers.add_parser("plot", help="Generate the Pareto frontier chart.")
    plot_parser.add_argument(
        "--input",
        default="profile_summary.json",
        help="Input profile summary JSON path.",
    )
    plot_parser.add_argument(
        "--output",
        default="pareto_frontier.png",
        help="Output PNG image path.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``verisolve`` console script."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "eval":
        verifier = VerifierEngine()
        if args.mock:
            samples = default_mock_samples()[: args.limit]
            generator: GeneratorBackend = build_demo_mock_generator()
            model_name = "mock-generator"
        else:
            samples = load_gsm8k_samples(args.limit)
            generator = GeneratorLLM(
                model_name=args.model_name,
                use_cpu=args.use_cpu,
                trust_remote_code=args.trust_remote_code,
            )
            model_name = args.model_name

        results = run_benchmark(
            samples,
            generator,
            verifier,
            model_name=model_name,
            max_turns=args.max_turns,
            require_code=args.require_code,
            oracle_verifier=args.oracle_verifier,
            output_file=args.output_file,
        )

        total = len(samples)
        print("\n================ EVALUATION SUMMARY ================")
        for config_name in ("single_pass", "self_consistency", "self_correction"):
            sec = results[config_name]
            acc = (sec["correct"] / total) * 100.0 if total > 0 else 0.0
            avg_lat = sec["total_latency"] / total if total > 0 else 0.0
            avg_tok = sec["total_tokens"] / total if total > 0 else 0.0
            print(
                f"{config_name.upper():<20} | Accuracy: {acc:6.2f}% | "
                f"Avg Latency: {avg_lat:5.2f}s | Avg Tokens: {avg_tok:6.1f}"
            )
        print("====================================================")
        print(f"Results saved to {args.output_file}")
        return 0

    if args.command == "profile":
        stats = profile_results(
            input_path=args.input,
            output_path=args.output,
            input_cost_per_1m=args.input_cost_per_1m,
            output_cost_per_1m=args.output_cost_per_1m,
        )
        print("\n================ PROFILING REPORT ================")
        print(
            f"{'Configuration':<20} | {'Acc (%)':<7} | {'P50 Lat':<7} | "
            f"{'P95 Lat':<7} | {'Avg Tok':<7} | {'Cost/Q ($)':<10}"
        )
        print("-" * 72)
        for config, s in stats.items():
            print(
                f"{config.upper():<20} | {s['accuracy'] * 100:6.1f}% | "
                f"{s['p50_latency']:6.2f}s | {s['p95_latency']:6.2f}s | "
                f"{s['avg_tokens']:6.1f} | ${s['avg_cost']:.6f}"
            )
        print("==================================================")
        print(f"Profiling summary saved to {args.output}")
        return 0

    if args.command == "plot":
        out = plot_pareto_frontier(summary_path=args.input, output_path=args.output)
        print(f"Pareto frontier visualization saved to {out}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
