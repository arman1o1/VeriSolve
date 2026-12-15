"""VeriSolve: programmatic verification and self-correction engine for LLMs."""

from verisolve.engine import VerifierEngine
from verisolve.generator import GeneratorLLM
from verisolve.profiler import compute_stats, profile_results
from verisolve.router import VeriSolveRouter
from verisolve.types import GeneratorBackend, Message, MockGenerator
from verisolve.visualize import compute_pareto_frontier, plot_pareto_frontier

__all__ = [
    "GeneratorBackend",
    "GeneratorLLM",
    "Message",
    "MockGenerator",
    "VeriSolveRouter",
    "VerifierEngine",
    "compute_pareto_frontier",
    "compute_stats",
    "plot_pareto_frontier",
    "profile_results",
]

__version__ = "0.2.0"
