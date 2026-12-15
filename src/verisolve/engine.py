"""Programmatic numerical, symbolic, and sandboxed-code verification engine."""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable
from typing import Any

import sympy

from verisolve.sandbox import run_code_in_sandbox

_SAFE_SYMPY_CONSTANTS: dict[str, Any] = {
    "pi": sympy.pi,
    "E": sympy.E,
    "e": sympy.E,
    "I": sympy.I,
    "oo": sympy.oo,
}

_SAFE_SYMPY_FUNCS: dict[str, Callable[..., Any]] = {
    "Abs": sympy.Abs,
    "abs": sympy.Abs,
    "sin": sympy.sin,
    "cos": sympy.cos,
    "tan": sympy.tan,
    "asin": sympy.asin,
    "acos": sympy.acos,
    "atan": sympy.atan,
    "sinh": sympy.sinh,
    "cosh": sympy.cosh,
    "tanh": sympy.tanh,
    "exp": sympy.exp,
    "log": sympy.log,
    "ln": sympy.log,
    "sqrt": sympy.sqrt,
    "factorial": sympy.factorial,
    "binomial": sympy.binomial,
    "gcd": sympy.gcd,
    "lcm": sympy.lcm,
    "Rational": sympy.Rational,
}

_SYMPY_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_SYMPY_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_NUMBER_PATTERN = (
    r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?|"
    r"[+-]?\.\d+(?:[eE][+-]?\d+)?"
)
_VALUE_TOKEN_PATTERN = (
    rf"\$?\s*(?:\\frac\s*\{{[^{{}}]+\}}\s*\{{[^{{}}]+\}}|"
    rf"{_NUMBER_PATTERN}(?:\s*/\s*{_NUMBER_PATTERN})?)"
)


def _extract_boxed_contents(text: str) -> list[str]:
    """Extract all ``\\boxed{...}`` contents supporting balanced nested braces."""
    results: list[str] = []
    marker = r"\boxed{"
    start = 0
    while True:
        idx = text.find(marker, start)
        if idx == -1:
            break
        cursor = idx + len(marker)
        depth = 1
        while cursor < len(text) and depth > 0:
            ch = text[cursor]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            cursor += 1
        if depth == 0:
            results.append(text[idx + len(marker) : cursor - 1].strip())
        start = cursor
    return results


def _parse_numeric_token(raw: str) -> float | None:
    """Parse numeric strings supporting commas, currency signs, fractions, and ``\\frac{a}{b}``."""
    cleaned = raw.strip().lstrip("$").rstrip("%").strip()
    if not cleaned:
        return None

    frac_match = re.fullmatch(r"\\frac\s*\{\s*([^{}]+)\s*\}\s*\{\s*([^{}]+)\s*\}", cleaned)
    if frac_match:
        num = _parse_numeric_token(frac_match.group(1))
        den = _parse_numeric_token(frac_match.group(2))
        if num is not None and den is not None and den != 0:
            return num / den
        return None

    if "/" in cleaned:
        parts = cleaned.split("/")
        if len(parts) == 2:
            num = _parse_numeric_token(parts[0])
            den = _parse_numeric_token(parts[1])
            if num is not None and den is not None and den != 0:
                return num / den

    normalized = cleaned.replace(",", "").replace(" ", "")
    try:
        return float(normalized)
    except ValueError:
        return None


def _ast_to_sympy(node: ast.AST) -> Any:
    """Recursively convert a restricted math AST into a SymPy expression."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            raise ValueError("Booleans are not valid symbolic math constants.")
        if isinstance(node.value, int):
            return sympy.Integer(node.value)
        if isinstance(node.value, float):
            return sympy.Float(node.value)
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")
    if isinstance(node, ast.Name):
        if node.id.startswith("_"):
            raise ValueError("Private symbol names are not permitted.")
        if node.id in _SAFE_SYMPY_CONSTANTS:
            return _SAFE_SYMPY_CONSTANTS[node.id]
        return sympy.Symbol(node.id)
    if isinstance(node, ast.BinOp):
        op_fn = _SYMPY_BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        return op_fn(_ast_to_sympy(node.left), _ast_to_sympy(node.right))
    if isinstance(node, ast.UnaryOp):
        u_fn = _SYMPY_UNARY_OPS.get(type(node.op))
        if u_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return u_fn(_ast_to_sympy(node.operand))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_SYMPY_FUNCS:
            raise ValueError("Only allowlisted mathematical functions may be called.")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported in symbolic expressions.")
        fn = _SAFE_SYMPY_FUNCS[node.func.id]
        args = [_ast_to_sympy(arg) for arg in node.args]
        return fn(*args)
    raise ValueError(f"Unsupported expression node: {type(node).__name__}")


def _parse_symbolic_expr(expr_str: str) -> Any:
    """Safely parse a mathematical string into a SymPy expression."""
    stripped = expr_str.strip()
    if not stripped or len(stripped) > 500:
        raise ValueError("Empty or overly long symbolic expression.")
    normalized = stripped.replace("^", "**")
    normalized = re.sub(r"(\d)\s*([a-zA-Z(])", r"\1*\2", normalized)
    normalized = re.sub(r"(\))\s*([a-zA-Z0-9(])", r"\1*\2", normalized)
    module = ast.parse(normalized)
    if len(module.body) != 1 or not isinstance(module.body[0], ast.Expr):
        raise ValueError("Expected a single mathematical expression.")
    return _ast_to_sympy(module.body[0].value)


class VerifierEngine:
    """Verify LLM generations via sandboxed Python, SymPy equivalence, and answer extraction."""

    def __init__(self, *, rel_tol: float = 1e-4, abs_tol: float = 1e-2) -> None:
        self.rel_tol = rel_tol
        self.abs_tol = abs_tol

    def is_numerically_close(self, pred: float, truth: float) -> bool:
        """Compare two numerical answers within configured tolerances."""
        return math.isclose(pred, truth, rel_tol=self.rel_tol, abs_tol=self.abs_tol)

    def extract_numerical_answer(self, text: str | None) -> float | None:
        """Extract a numerical answer from model output or ground-truth text."""
        if not text:
            return None

        answer_matches = re.findall(
            r"<answer>\s*(.*?)\s*</answer>", text, re.IGNORECASE | re.DOTALL
        )
        if answer_matches:
            val = _parse_numeric_token(answer_matches[-1])
            if val is not None:
                return val

        boxed_matches = _extract_boxed_contents(text)
        if boxed_matches:
            val = _parse_numeric_token(boxed_matches[-1])
            if val is not None:
                return val

        gsm_match = re.search(rf"####\s*({_VALUE_TOKEN_PATTERN})", text)
        if gsm_match:
            val = _parse_numeric_token(gsm_match.group(1))
            if val is not None:
                return val

        numbers = re.findall(_NUMBER_PATTERN, text)
        if numbers:
            return _parse_numeric_token(numbers[-1])

        return None

    def extract_code(self, text: str | None) -> str | None:
        """Extract the first fenced Python code block from text."""
        if not text:
            return None
        match = re.search(r"```python\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1)
        return None

    def run_code_sandbox(self, code: str | None, timeout_seconds: float = 5.0) -> tuple[bool, str]:
        """Run Python code in the AST-interpreted, process-isolated sandbox."""
        return run_code_in_sandbox(code, timeout_seconds=timeout_seconds)

    def verify_symbolic(self, expr_str1: str, expr_str2: str) -> bool:
        """Verify if two math expressions are symbolically equivalent using safe AST parsing."""
        try:
            expr1 = _parse_symbolic_expr(expr_str1)
            expr2 = _parse_symbolic_expr(expr_str2)
            diff = sympy.simplify(expr1 - expr2)
            return bool(diff == 0)
        except Exception:
            return False

    def verify(
        self,
        problem: str,
        generation: str,
        ground_truth: str | None = None,
        *,
        timeout_seconds: float = 5.0,
    ) -> tuple[bool, str]:
        """Verify an LLM generation via formatting, sandboxed code, and numerical/symbolic checks."""
        del problem

        open_think = "<" + "think>"
        close_think = "</" + "think>"
        if open_think in generation and close_think not in generation:
            return (
                False,
                "Malformed reflection tags: Opened reflection tag without closing it.",
            )
        if "<answer>" in generation and "</answer>" not in generation:
            return (
                False,
                "Malformed answer tags: Opened <answer> tag but did not close with </answer> tag.",
            )

        code = self.extract_code(generation)
        if code is not None:
            code_success, code_output = self.run_code_sandbox(code, timeout_seconds=timeout_seconds)
            if not code_success:
                feedback = (
                    "Verification code execution failed.\n"
                    f"Error Details:\n{code_output}\n"
                    "Please correct the error, revise your logical steps, and generate a new corrected solution."
                )
                return False, feedback

            if ground_truth is not None:
                pred_ans = self.extract_numerical_answer(generation)
                true_ans = self.extract_numerical_answer(ground_truth)
                if (
                    pred_ans is not None
                    and true_ans is not None
                    and not self.is_numerically_close(pred_ans, true_ans)
                ):
                    feedback = (
                        f"The code ran successfully but the final answer ({pred_ans}) does not match "
                        "the expected constraints. Double-check your calculations, reasoning steps, "
                        "and make sure the logic matches the problem statement."
                    )
                    return False, feedback
            return True, "Verification succeeded."

        if ground_truth is not None:
            pred_ans = self.extract_numerical_answer(generation)
            true_ans = self.extract_numerical_answer(ground_truth)

            if pred_ans is not None and true_ans is not None:
                if self.is_numerically_close(pred_ans, true_ans):
                    return True, "Numerical verification succeeded."
                return (
                    False,
                    f"Numerical answer {pred_ans} is incorrect. The expected constraints or value was not met.",
                )

            clean_gen = (
                generation.split("####")[-1].strip() if "####" in generation else generation.strip()
            )
            clean_gt = (
                ground_truth.split("####")[-1].strip()
                if "####" in ground_truth
                else ground_truth.strip()
            )
            if self.verify_symbolic(clean_gen, clean_gt):
                return True, "Symbolic verification succeeded."

            return (
                False,
                "Could not extract or verify a valid final answer matching constraints. "
                "Please format your final answer clearly.",
            )

        return True, "No verification targets violated."
