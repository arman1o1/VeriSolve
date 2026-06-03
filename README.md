# VeriSolve: Production Self-Correction and Verification Engine

VeriSolve is a framework designed to enhance the mathematical and logical reasoning capabilities of Large Language Models. It intercepts model generations, runs them through programmatic verifiers (including symbolic checks and secure python execution), and automatically orchestrates multi-turn self-correction loops when errors are found.

## Overview
The project implements a complete request routing pipeline featuring regex answer extraction, restricted namespace code evaluation, and symbolic algebra equivalence checking using SymPy. It also provides a benchmark harness to profile and visualize the Pareto frontier of accuracy, latency, and cost trade-offs across different model configurations.

## Project Structure
- `generator.py`: Hugging Face wrapper class for model initialization, prompt formatting, and token generation.
- `verifier.py`: Verification engine implementing numerical, symbolic (SymPy), and Python sandbox code execution checks.
- `router.py`: Core orchestrator directing the iterative self-correction loop and generating prompt feedback.
- `run_eval.py`: Benchmark runner evaluating Single-Pass, Self-Consistency, and Self-Correction modes on GSM8K data.
- `profiler.py`: Performance calculator computing P50/P95 latency percentiles, token counts, and query costs.
- `visualize.py`: Analysis plotting script mapping the Pareto performance frontier.
- `tests/`: Integration and unit test suite verifying the verifier sandbox and algebra functions.
- `requirements.txt`: Python package dependencies.
- `.gitignore`: Files and directories ignored by Git.

## Setup and Installation

1. Clone this repository and navigate to the project directory:
   ```bash
   cd VeriSolve
   ```

2. Create and activate a Python virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

To run the benchmarking suite comparing single-pass baseline, self-consistency, and iterative self-correction:
```bash
python run_eval.py --limit 10 --model_name Qwen/Qwen2.5-1.5B-Instruct
```

To compile metrics (latency, token consumption, query cost) and generate the Pareto frontier chart:
```bash
python profiler.py
python visualize.py
```
This generates `profile_summary.json` and a plot image `pareto_frontier.png`.

## Testing

Run the unit tests to verify sandbox execution, timeout handling, AST security controls, and SymPy algebra logic:
```bash
python -m unittest discover -s tests -p "test_*.py"
```
