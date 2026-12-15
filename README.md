# VeriSolve

Programmatic verification and multi-turn self-correction engine for LLM mathematical and logical reasoning.

VeriSolve intercepts model generations, executes embedded verification code inside a **process-isolated AST interpreter sandbox**, validates numerical and symbolic (SymPy) answers, and feeds structured error diagnostics back into multi-turn self-correction loops.

## Architecture

```text
src/verisolve/
├── sandbox.py      # Process-isolated AST interpreter with hard timeouts & import allowlist
├── engine.py       # VerifierEngine: answer extraction, safe SymPy equivalence, code checks
├── router.py       # VeriSolveRouter: multi-turn self-correction loop & token accounting
├── generator.py    # Lazy-loaded Hugging Face Transformers backend (GeneratorLLM)
├── types.py        # GeneratorBackend protocol, Message TypedDict, offline MockGenerator
├── evaluation.py   # Single-pass, self-consistency, and self-correction benchmark harness
├── profiler.py     # Accuracy, P50/P95 latency, token, and USD cost summary calculator
├── visualize.py    # True non-dominated Pareto frontier calculation & headless plotting
└── cli.py          # Unified `verisolve` CLI (`eval`, `profile`, `plot`)
```

## Installation

Requires Python 3.10+.

```bash
# Core verification, routing, and profiling (lightweight: SymPy + NumPy)
pip install -e .

# With plotting support
pip install -e ".[plot]"

# With Hugging Face / GSM8K benchmarking dependencies
pip install -e ".[hf,plot]"

# For development (pytest, ruff, mypy, matplotlib)
pip install -e ".[dev]"
```

Using `uv`:

```bash
uv venv
uv pip install -e ".[dev]"
```

## Quick Start (Python API)

```python
from verisolve import MockGenerator, VerifierEngine, VeriSolveRouter

generator = MockGenerator(
    responses=[
        "<think>2 + 2 = 5</think>\n```python\nassert 2 + 2 == 5\n```\n<answer>5</answer>",
        "<think>2 + 2 = 4</think>\n```python\nassert 2 + 2 == 4\n```\n<answer>4</answer>",
    ]
)
router = VeriSolveRouter(generator, VerifierEngine())
result = router.solve("What is 2 + 2?", max_turns=3, require_code=True)

print(result["success"], result["turns_taken"])  # True 2
```

## CLI Usage

Run an offline dry-run benchmark, profile the results, and render the Pareto frontier chart without downloading any model weights:

```bash
verisolve eval --mock --require-code --output-file evaluation_results.json
verisolve profile --input evaluation_results.json --output profile_summary.json
verisolve plot --input profile_summary.json --output pareto_frontier.png
```

Run against GSM8K with a Hugging Face model (requires `pip install -e ".[hf,plot]"`):

```bash
verisolve eval --model-name Qwen/Qwen2.5-1.5B-Instruct --limit 10 --require-code
verisolve profile
verisolve plot
```

Pass `--oracle-verifier` to `verisolve eval` if you want to measure the oracle upper bound where ground truth is supplied to the verifier during self-correction (disabled by default for realistic test-time verification).

## Development & Testing

```bash
ruff check src tests
ruff format --check src tests
mypy src
pytest
```

## License

MIT License – see [LICENSE](LICENSE).
