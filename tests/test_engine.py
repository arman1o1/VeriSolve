"""Unit and regression tests for VerifierEngine and the isolated AST sandbox."""

from __future__ import annotations

import pytest

from verisolve import VerifierEngine


@pytest.fixture
def verifier() -> VerifierEngine:
    return VerifierEngine()


def test_numerical_answer_extraction_formats(verifier: VerifierEngine) -> None:
    assert verifier.extract_numerical_answer("The result is <answer>42</answer>") == 42.0
    assert verifier.extract_numerical_answer(r"The result is \boxed{3.14}") == 3.14
    assert verifier.extract_numerical_answer(r"Fraction: \boxed{\frac{3}{4}}") == 0.75
    assert verifier.extract_numerical_answer("The result is #### -5") == -5.0
    assert verifier.extract_numerical_answer("Total cost: <answer>$1,234.56</answer>") == 1234.56
    assert verifier.extract_numerical_answer("GSM8K: #### $2,500") == 2500.0
    assert verifier.extract_numerical_answer("The answer is 1,234.56") == 1234.56
    assert verifier.extract_numerical_answer(
        "Scientific: <answer>1.5e-2</answer>"
    ) == pytest.approx(0.015)
    assert verifier.extract_numerical_answer("No numbers here") is None
    assert verifier.extract_numerical_answer("") is None


def test_code_extraction(verifier: VerifierEngine) -> None:
    text = """
Some description here.
```python
def check():
    assert 2 + 2 == 4
check()
```
Concluding text.
"""
    code = verifier.extract_code(text)
    assert code is not None
    assert "assert 2 + 2 == 4" in code
    assert verifier.extract_code("no code block") is None


def test_sandbox_success_and_math_features(verifier: VerifierEngine) -> None:
    code = """
import math
from fractions import Fraction

def square(n):
    return n * n

vals = [square(i) for i in range(1, 5)]
assert vals == [1, 4, 9, 16]
assert math.isclose(math.sqrt(16), 4.0)
assert Fraction(1, 2) + Fraction(1, 3) == Fraction(5, 6)
x = sympy.Symbol("x")
assert sympy.solve(x - 7, x) == [7]
print("All matched!")
"""
    success, output = verifier.run_code_sandbox(code)
    assert success is True
    assert output == "All matched!"


def test_sandbox_assertion_failure(verifier: VerifierEngine) -> None:
    code = """
x = 5
assert x == 10, "expected 10"
"""
    success, output = verifier.run_code_sandbox(code)
    assert success is False
    assert "AssertionError" in output
    assert "expected 10" in output


def test_sandbox_runtime_error(verifier: VerifierEngine) -> None:
    success, output = verifier.run_code_sandbox("x = 1 / 0")
    assert success is False
    assert "ZeroDivisionError" in output


def test_sandbox_timeout_terminates_infinite_loop(verifier: VerifierEngine) -> None:
    code = """
x = 0
while True:
    x += 1
"""
    success, output = verifier.run_code_sandbox(code, timeout_seconds=1.0)
    assert success is False
    assert "TimeoutError" in output


def test_sandbox_large_stdout_does_not_deadlock(verifier: VerifierEngine) -> None:
    success, output = verifier.run_code_sandbox('print("x" * 65536)', timeout_seconds=5.0)
    assert success is True
    assert len(output) == 65536


@pytest.mark.parametrize(
    "blocked_snippet",
    [
        "().__class__.__base__.__subclasses__()",
        "import sys",
        "from pathlib import Path",
        "x = math._private",
        "__builtins__",
        "class Blocked: pass",
    ],
)
def test_sandbox_security_blocks(verifier: VerifierEngine, blocked_snippet: str) -> None:
    success, output = verifier.run_code_sandbox(blocked_snippet)
    assert success is False
    assert "SecurityError" in output


def test_symbolic_verification_and_safety(verifier: VerifierEngine) -> None:
    assert verifier.verify_symbolic("(x - y)*(x + y)", "x**2 - y**2") is True
    assert verifier.verify_symbolic("sin(x)**2 + cos(x)**2", "1") is True
    assert verifier.verify_symbolic("2x + 3x", "5*x") is True
    assert verifier.verify_symbolic("x + y", "x - y") is False
    assert verifier.verify_symbolic("unknown_func(x)", "x") is False
    assert verifier.verify_symbolic("__private__", "0") is False


def test_verify_routing_paths(verifier: VerifierEngine) -> None:
    ok, msg = verifier.verify("1+1?", "<think>working... <answer>2</answer>")
    assert ok is False
    assert "Malformed" in msg

    gen_ok = "<think>ok</think>\n```python\nassert 6 * 7 == 42\n```\n<answer>42</answer>"
    ok, msg = verifier.verify("6*7?", gen_ok, ground_truth="#### 42")
    assert ok is True

    gen_wrong = "<think>ok</think>\n```python\nassert 6 * 7 == 42\n```\n<answer>41</answer>"
    ok, msg = verifier.verify("6*7?", gen_wrong, ground_truth="#### 42")
    assert ok is False
    assert "41.0" in msg

    ok, msg = verifier.verify("simplify", "x**2 - y**2", ground_truth="(x - y)*(x + y)")
    assert ok is True
    assert "Symbolic" in msg
