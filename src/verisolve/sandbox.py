"""Process-isolated, AST-interpreted Python sandbox for mathematical verification."""

from __future__ import annotations

import ast
import decimal
import fractions
import functools
import io
import itertools
import math
import multiprocessing
import operator
import statistics
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import sympy

ALLOWED_MODULES: frozenset[str] = frozenset(
    {"math", "fractions", "decimal", "statistics", "itertools", "functools"}
)

MAX_STEPS = 100_000
MAX_CALL_DEPTH = 64


class SandboxSecurityError(Exception):
    """Raised when sandboxed code attempts a disallowed operation."""


class SandboxRuntimeError(Exception):
    """Raised when sandboxed code encounters a runtime error with line info."""

    def __init__(self, exc_type: str, message: str, lineno: int | str = "unknown") -> None:
        self.exc_type = exc_type
        self.lineno = lineno
        super().__init__(message)


class _BreakSignal(Exception):
    pass


class _ContinueSignal(Exception):
    pass


class _ReturnSignal(Exception):
    def __init__(self, value: Any) -> None:
        self.value = value


def _build_safe_sympy_namespace() -> SimpleNamespace:
    return SimpleNamespace(
        Symbol=sympy.Symbol,
        symbols=sympy.symbols,
        Integer=sympy.Integer,
        Float=sympy.Float,
        Rational=sympy.Rational,
        Eq=sympy.Eq,
        simplify=sympy.simplify,
        expand=sympy.expand,
        factor=sympy.factor,
        solve=sympy.solve,
        diff=sympy.diff,
        integrate=sympy.integrate,
        limit=sympy.limit,
        Matrix=sympy.Matrix,
        Abs=sympy.Abs,
        sqrt=sympy.sqrt,
        sin=sympy.sin,
        cos=sympy.cos,
        tan=sympy.tan,
        exp=sympy.exp,
        log=sympy.log,
        pi=sympy.pi,
        E=sympy.E,
        I=sympy.I,
        oo=sympy.oo,
        factorial=sympy.factorial,
        binomial=sympy.binomial,
        gcd=sympy.gcd,
        lcm=sympy.lcm,
    )


def _get_allowed_module(name: str) -> Any:
    mapping: dict[str, Any] = {
        "math": math,
        "fractions": fractions,
        "decimal": decimal,
        "statistics": statistics,
        "itertools": itertools,
        "functools": functools,
    }
    return mapping[name]


def validate_code_ast(code: str) -> tuple[ast.Module | None, str | None]:
    """Parse and statically validate Python code before execution."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return None, f"SyntaxError: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                return (
                    None,
                    f"SecurityError: Access to private or dunder attribute '{node.attr}' "
                    "is restricted in the sandbox.",
                )
        elif isinstance(node, ast.Name):
            if node.id.startswith("__"):
                return None, "SecurityError: Double underscores (__) are restricted in the sandbox."
        elif isinstance(node, ast.Import):
            for alias in node.names:
                top_mod = alias.name.split(".", 1)[0]
                if top_mod not in ALLOWED_MODULES:
                    return (
                        None,
                        f"SecurityError: Importing '{alias.name}' is not allowed in the sandbox.",
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return None, "SecurityError: Relative imports are not allowed in the sandbox."
            top_mod = (node.module or "").split(".", 1)[0]
            if top_mod not in ALLOWED_MODULES:
                return (
                    None,
                    f"SecurityError: Importing from '{node.module}' is not allowed in the sandbox.",
                )
        elif isinstance(
            node,
            (
                ast.ClassDef,
                ast.AsyncFunctionDef,
                ast.AsyncFor,
                ast.AsyncWith,
                ast.With,
                ast.Global,
                ast.Nonlocal,
            ),
        ):
            return (
                None,
                f"SecurityError: Statement '{type(node).__name__}' is not allowed in the sandbox.",
            )

    return tree, None


_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
    ast.Invert: operator.invert,
}

_CMP_OPS: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


class _UserFunction:
    """Callable representing a def/lambda created inside the sandbox."""

    def __init__(
        self,
        interpreter: _SafeInterpreter,
        params: list[str],
        defaults: list[Any],
        body: list[ast.stmt] | ast.expr,
        closure_env: dict[str, Any],
        *,
        is_expr: bool = False,
    ) -> None:
        self._interpreter = interpreter
        self._params = params
        self._defaults = defaults
        self._body = body
        self._closure_env = closure_env
        self._is_expr = is_expr

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self._interpreter.call_depth >= MAX_CALL_DEPTH:
            raise RecursionError("Maximum recursion depth exceeded in sandbox.")

        local_env: dict[str, Any] = dict(self._closure_env)
        num_required = len(self._params) - len(self._defaults)
        for idx, default_val in enumerate(self._defaults):
            local_env[self._params[num_required + idx]] = default_val

        if len(args) > len(self._params):
            raise TypeError(f"Expected at most {len(self._params)} arguments, got {len(args)}")
        for param, val in zip(self._params, args, strict=False):
            local_env[param] = val
        for key, val in kwargs.items():
            if key not in self._params:
                raise TypeError(f"Unexpected keyword argument '{key}'")
            local_env[key] = val

        missing = [p for p in self._params if p not in local_env]
        if missing:
            raise TypeError(f"Missing required argument(s): {', '.join(missing)}")

        self._interpreter.call_depth += 1
        try:
            if self._is_expr:
                assert isinstance(self._body, ast.expr)
                return self._interpreter.eval_expr(self._body, local_env)
            assert isinstance(self._body, list)
            try:
                for stmt in self._body:
                    self._interpreter.exec_stmt(stmt, local_env)
            except _ReturnSignal as ret:
                return ret.value
            return None
        finally:
            self._interpreter.call_depth -= 1


class _SafeInterpreter:
    """Direct AST interpreter for safe mathematical verification scripts."""

    def __init__(self) -> None:
        self.stdout = io.StringIO()
        self.steps = 0
        self.call_depth = 0
        self.globals: dict[str, Any] = {
            "abs": abs,
            "all": all,
            "any": any,
            "bin": bin,
            "bool": bool,
            "complex": complex,
            "dict": dict,
            "divmod": divmod,
            "enumerate": enumerate,
            "filter": filter,
            "float": float,
            "format": format,
            "frozenset": frozenset,
            "hash": hash,
            "hex": hex,
            "int": int,
            "isinstance": isinstance,
            "len": len,
            "list": list,
            "map": map,
            "max": max,
            "min": min,
            "next": next,
            "oct": oct,
            "pow": pow,
            "print": self._safe_print,
            "range": range,
            "reversed": reversed,
            "round": round,
            "set": set,
            "slice": slice,
            "sorted": sorted,
            "str": str,
            "sum": sum,
            "tuple": tuple,
            "zip": zip,
            "True": True,
            "False": False,
            "None": None,
            "math": math,
            "fractions": fractions,
            "decimal": decimal,
            "statistics": statistics,
            "sympy": _build_safe_sympy_namespace(),
        }

    def _safe_print(self, *args: Any, sep: str = " ", end: str = "\n") -> None:
        self.stdout.write(sep.join(str(a) for a in args) + end)

    def _tick(self) -> None:
        self.steps += 1
        if self.steps > MAX_STEPS:
            raise TimeoutError("Execution exceeded maximum allowed operation steps.")

    def run(self, tree: ast.Module) -> None:
        env: dict[str, Any] = dict(self.globals)
        for stmt in tree.body:
            self.exec_stmt(stmt, env)

    def _assign_target(self, target: ast.expr, value: Any, env: dict[str, Any]) -> None:
        if isinstance(target, ast.Name):
            env[target.id] = value
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            values = list(value)
            if len(values) != len(target.elts):
                raise ValueError(
                    f"Cannot unpack {len(values)} values into {len(target.elts)} targets"
                )
            for sub_target, sub_val in zip(target.elts, values, strict=True):
                self._assign_target(sub_target, sub_val, env)
            return
        if isinstance(target, ast.Subscript):
            container = self.eval_expr(target.value, env)
            index = self.eval_expr(target.slice, env)
            container[index] = value
            return
        raise SandboxSecurityError(f"Unsupported assignment target: {type(target).__name__}")

    def exec_stmt(self, stmt: ast.stmt, env: dict[str, Any]) -> None:
        self._tick()
        lineno = getattr(stmt, "lineno", "unknown")
        try:
            if isinstance(stmt, ast.Pass):
                return
            if isinstance(stmt, ast.Expr):
                self.eval_expr(stmt.value, env)
                return
            if isinstance(stmt, ast.Assign):
                val = self.eval_expr(stmt.value, env)
                for target in stmt.targets:
                    self._assign_target(target, val, env)
                return
            if isinstance(stmt, ast.AnnAssign):
                if stmt.value is not None:
                    val = self.eval_expr(stmt.value, env)
                    self._assign_target(stmt.target, val, env)
                return
            if isinstance(stmt, ast.AugAssign):
                cur = self.eval_expr(stmt.target, env)
                rhs = self.eval_expr(stmt.value, env)
                op_fn = _BIN_OPS.get(type(stmt.op))
                if op_fn is None:
                    raise SandboxSecurityError(f"Unsupported operator: {type(stmt.op).__name__}")
                self._assign_target(stmt.target, op_fn(cur, rhs), env)
                return
            if isinstance(stmt, ast.Assert):
                cond = self.eval_expr(stmt.test, env)
                if not cond:
                    msg = (
                        str(self.eval_expr(stmt.msg, env))
                        if stmt.msg is not None
                        else "Assertion failed"
                    )
                    raise AssertionError(msg)
                return
            if isinstance(stmt, ast.If):
                branch = stmt.body if self.eval_expr(stmt.test, env) else stmt.orelse
                for sub in branch:
                    self.exec_stmt(sub, env)
                return
            if isinstance(stmt, ast.For):
                iterable = self.eval_expr(stmt.iter, env)
                broke = False
                for item in iterable:
                    self._tick()
                    self._assign_target(stmt.target, item, env)
                    try:
                        for sub in stmt.body:
                            self.exec_stmt(sub, env)
                    except _ContinueSignal:
                        continue
                    except _BreakSignal:
                        broke = True
                        break
                if not broke:
                    for sub in stmt.orelse:
                        self.exec_stmt(sub, env)
                return
            if isinstance(stmt, ast.While):
                broke = False
                while self.eval_expr(stmt.test, env):
                    self._tick()
                    try:
                        for sub in stmt.body:
                            self.exec_stmt(sub, env)
                    except _ContinueSignal:
                        continue
                    except _BreakSignal:
                        broke = True
                        break
                if not broke:
                    for sub in stmt.orelse:
                        self.exec_stmt(sub, env)
                return
            if isinstance(stmt, ast.Break):
                raise _BreakSignal()
            if isinstance(stmt, ast.Continue):
                raise _ContinueSignal()
            if isinstance(stmt, ast.Return):
                val = self.eval_expr(stmt.value, env) if stmt.value is not None else None
                raise _ReturnSignal(val)
            if isinstance(stmt, ast.FunctionDef):
                params = [arg.arg for arg in stmt.args.args]
                defaults = [self.eval_expr(d, env) for d in stmt.args.defaults]
                fn = _UserFunction(self, params, defaults, stmt.body, env)
                env[stmt.name] = fn
                return
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    mod = _get_allowed_module(alias.name.split(".", 1)[0])
                    env[alias.asname or alias.name] = mod
                return
            if isinstance(stmt, ast.ImportFrom):
                mod = _get_allowed_module((stmt.module or "").split(".", 1)[0])
                for alias in stmt.names:
                    if alias.name.startswith("_"):
                        raise SandboxSecurityError(f"Cannot import private symbol '{alias.name}'.")
                    env[alias.asname or alias.name] = getattr(mod, alias.name)
                return
            if isinstance(stmt, ast.Delete):
                for target in stmt.targets:
                    if isinstance(target, ast.Name) and target.id in env:
                        del env[target.id]
                return
            raise SandboxSecurityError(f"Unsupported statement: {type(stmt).__name__}")
        except (
            SandboxSecurityError,
            SandboxRuntimeError,
            _BreakSignal,
            _ContinueSignal,
            _ReturnSignal,
        ):
            raise
        except AssertionError as exc:
            raise SandboxRuntimeError(
                "AssertionError", str(exc) or "Assertion failed", lineno
            ) from exc
        except Exception as exc:
            raise SandboxRuntimeError(type(exc).__name__, str(exc), lineno) from exc

    def _eval_comprehension(
        self,
        generators: list[ast.comprehension],
        env: dict[str, Any],
        idx: int,
        collect: Callable[[dict[str, Any]], None],
    ) -> None:
        if idx == len(generators):
            collect(env)
            return
        gen = generators[idx]
        iterable = self.eval_expr(gen.iter, env)
        for item in iterable:
            self._tick()
            sub_env = dict(env)
            self._assign_target(gen.target, item, sub_env)
            if all(self.eval_expr(if_clause, sub_env) for if_clause in gen.ifs):
                self._eval_comprehension(generators, sub_env, idx + 1, collect)

    def eval_expr(self, expr: ast.expr, env: dict[str, Any]) -> Any:
        self._tick()
        if isinstance(expr, ast.Constant):
            return expr.value
        if isinstance(expr, ast.Name):
            if expr.id in env:
                return env[expr.id]
            raise NameError(f"name '{expr.id}' is not defined")
        if isinstance(expr, ast.List):
            return [self.eval_expr(e, env) for e in expr.elts]
        if isinstance(expr, ast.Tuple):
            return tuple(self.eval_expr(e, env) for e in expr.elts)
        if isinstance(expr, ast.Set):
            return {self.eval_expr(e, env) for e in expr.elts}
        if isinstance(expr, ast.Dict):
            return {
                self.eval_expr(k, env): self.eval_expr(v, env)
                for k, v in zip(expr.keys, expr.values, strict=True)
                if k is not None
            }
        if isinstance(expr, ast.JoinedStr):
            return "".join(str(self.eval_expr(v, env)) for v in expr.values)
        if isinstance(expr, ast.FormattedValue):
            val = self.eval_expr(expr.value, env)
            if expr.format_spec is not None:
                spec = str(self.eval_expr(expr.format_spec, env))
                return format(val, spec)
            return str(val)
        if isinstance(expr, ast.BinOp):
            op_fn = _BIN_OPS.get(type(expr.op))
            if op_fn is None:
                raise SandboxSecurityError(f"Unsupported binary operator: {type(expr.op).__name__}")
            return op_fn(self.eval_expr(expr.left, env), self.eval_expr(expr.right, env))
        if isinstance(expr, ast.UnaryOp):
            u_fn = _UNARY_OPS.get(type(expr.op))
            if u_fn is None:
                raise SandboxSecurityError(f"Unsupported unary operator: {type(expr.op).__name__}")
            return u_fn(self.eval_expr(expr.operand, env))
        if isinstance(expr, ast.BoolOp):
            if isinstance(expr.op, ast.And):
                result: Any = True
                for v in expr.values:
                    result = self.eval_expr(v, env)
                    if not result:
                        return result
                return result
            result = False
            for v in expr.values:
                result = self.eval_expr(v, env)
                if result:
                    return result
            return result
        if isinstance(expr, ast.Compare):
            left = self.eval_expr(expr.left, env)
            for op, comparator in zip(expr.ops, expr.comparators, strict=True):
                right = self.eval_expr(comparator, env)
                cmp_fn = _CMP_OPS.get(type(op))
                if cmp_fn is None:
                    raise SandboxSecurityError(f"Unsupported comparison: {type(op).__name__}")
                if not cmp_fn(left, right):
                    return False
                left = right
            return True
        if isinstance(expr, ast.IfExp):
            return (
                self.eval_expr(expr.body, env)
                if self.eval_expr(expr.test, env)
                else self.eval_expr(expr.orelse, env)
            )
        if isinstance(expr, ast.Subscript):
            container = self.eval_expr(expr.value, env)
            if isinstance(expr.slice, ast.Slice):
                lower = self.eval_expr(expr.slice.lower, env) if expr.slice.lower else None
                upper = self.eval_expr(expr.slice.upper, env) if expr.slice.upper else None
                step = self.eval_expr(expr.slice.step, env) if expr.slice.step else None
                return container[slice(lower, upper, step)]
            return container[self.eval_expr(expr.slice, env)]
        if isinstance(expr, ast.Attribute):
            if expr.attr.startswith("_"):
                raise SandboxSecurityError(f"Access to '{expr.attr}' is restricted.")
            obj = self.eval_expr(expr.value, env)
            return getattr(obj, expr.attr)
        if isinstance(expr, ast.Call):
            fn = self.eval_expr(expr.func, env)
            args = [self.eval_expr(a, env) for a in expr.args]
            kwargs = {
                kw.arg: self.eval_expr(kw.value, env) for kw in expr.keywords if kw.arg is not None
            }
            return fn(*args, **kwargs)
        if isinstance(expr, ast.Lambda):
            params = [arg.arg for arg in expr.args.args]
            defaults = [self.eval_expr(d, env) for d in expr.args.defaults]
            return _UserFunction(self, params, defaults, expr.body, env, is_expr=True)
        if isinstance(expr, ast.ListComp):
            out_list: list[Any] = []
            self._eval_comprehension(
                expr.generators, env, 0, lambda e: out_list.append(self.eval_expr(expr.elt, e))
            )
            return out_list
        if isinstance(expr, ast.SetComp):
            out_set: set[Any] = set()
            self._eval_comprehension(
                expr.generators, env, 0, lambda e: out_set.add(self.eval_expr(expr.elt, e))
            )
            return out_set
        if isinstance(expr, ast.GeneratorExp):
            out_gen: list[Any] = []
            self._eval_comprehension(
                expr.generators, env, 0, lambda e: out_gen.append(self.eval_expr(expr.elt, e))
            )
            return iter(out_gen)
        if isinstance(expr, ast.DictComp):
            out_dict: dict[Any, Any] = {}
            self._eval_comprehension(
                expr.generators,
                env,
                0,
                lambda e: out_dict.__setitem__(
                    self.eval_expr(expr.key, e), self.eval_expr(expr.value, e)
                ),
            )
            return out_dict
        raise SandboxSecurityError(f"Unsupported expression: {type(expr).__name__}")


def _sandbox_process_entry(code: str, result_conn: Any) -> None:
    """Child-process entry point executing the AST interpreter."""
    try:
        tree, err = validate_code_ast(code)
        if err is not None or tree is None:
            result_conn.send({"success": False, "error_msg": err or "Invalid code", "stdout": ""})
            return

        interpreter = _SafeInterpreter()
        try:
            interpreter.run(tree)
            result_conn.send(
                {"success": True, "error_msg": "", "stdout": interpreter.stdout.getvalue()}
            )
        except SandboxSecurityError as exc:
            result_conn.send(
                {
                    "success": False,
                    "error_msg": f"SecurityError: {exc}",
                    "stdout": interpreter.stdout.getvalue(),
                }
            )
        except SandboxRuntimeError as exc:
            if exc.exc_type == "AssertionError":
                msg = f"AssertionError on line {exc.lineno}: {exc}"
            elif exc.exc_type == "TimeoutError":
                msg = f"TimeoutError: {exc}"
            else:
                msg = f"RuntimeError [{exc.exc_type}] on line {exc.lineno}: {exc}"
            result_conn.send(
                {"success": False, "error_msg": msg, "stdout": interpreter.stdout.getvalue()}
            )
        except Exception as exc:
            result_conn.send(
                {
                    "success": False,
                    "error_msg": f"RuntimeError [{type(exc).__name__}]: {exc}",
                    "stdout": interpreter.stdout.getvalue(),
                }
            )
    finally:
        result_conn.close()


def run_code_in_sandbox(code: str | None, *, timeout_seconds: float = 5.0) -> tuple[bool, str]:
    """Execute Python verification code in an AST-interpreted, process-isolated sandbox."""
    if not code or not code.strip():
        return False, "No Python code found to run."
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive.")

    _, ast_error = validate_code_ast(code)
    if ast_error is not None:
        return False, ast_error

    ctx = multiprocessing.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_sandbox_process_entry, args=(code, child_conn))
    proc.start()
    child_conn.close()

    try:
        if not parent_conn.poll(timeout_seconds):
            proc.terminate()
            proc.join(timeout=1.0)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=1.0)
            return (
                False,
                f"TimeoutError: Execution exceeded time limit of {timeout_seconds} seconds.",
            )

        try:
            payload: dict[str, Any] = parent_conn.recv()
        except EOFError:
            proc.join(timeout=1.0)
            return (
                False,
                f"RuntimeError: Sandbox process exited unexpectedly with code {proc.exitcode}.",
            )
    finally:
        parent_conn.close()

    proc.join(timeout=1.0)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=1.0)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=1.0)

    if not payload["success"]:
        parts = [str(payload["error_msg"])]
        if payload["stdout"]:
            parts.append(f"Stdout:\n{payload['stdout']}")
        return False, "\n".join(parts).strip()

    return True, str(payload["stdout"]).strip()
