"""Sandboxed tool execution for math, algebra, and Python verification."""

from __future__ import annotations

import ast
import json
import math
import operator
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any


@dataclass
class ToolResult:
    """Structured output returned by any Flow-AI tool."""

    success: bool
    output: str
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class Tool:
    """Base interface for tools exposed to ``FlowAgent``."""

    name: str = "tool"
    description: str = ""

    def run(self, argument: str) -> ToolResult:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# AST-safe Calculator Tool
# ---------------------------------------------------------------------------

_BINARY_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_MATH_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "sqrt": math.sqrt,
    "isqrt": math.isqrt,
    "gcd": math.gcd,
    "lcm": math.lcm,
    "factorial": lambda n: math.factorial(int(n)) if 0 <= int(n) <= 500 else (_ for _ in ()).throw(ValueError("factorial arg out of [0, 500]")),
    "comb": math.comb,
    "perm": math.perm,
    "floor": math.floor,
    "ceil": math.ceil,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "Fraction": Fraction,
}

_SAFE_CONSTANTS: dict[str, Any] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def safe_eval_math(expression: str) -> int | float | Fraction:
    """Safely evaluate a mathematical expression via AST walking (no ``eval``)."""
    expr_clean = expression.strip().replace("^", "**")
    if not expr_clean:
        raise ValueError("Empty expression.")
    tree = ast.parse(expr_clean, mode="eval")

    def _eval_node(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError(f"Unsupported constant: {node.value!r}")
        if isinstance(node, ast.Name):
            if node.id in _SAFE_CONSTANTS:
                return _SAFE_CONSTANTS[node.id]
            raise ValueError(f"Unknown identifier: {node.id}")
        if isinstance(node, ast.BinOp):
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if isinstance(node.op, ast.Pow):
                if isinstance(right, (int, float)) and abs(right) > 1000:
                    raise ValueError("Exponent magnitude limited to 1000.")
                if isinstance(left, (int, float)) and abs(left) > 1e12 and isinstance(right, (int, float)) and abs(right) > 10:
                    raise ValueError("Power magnitude exceeds safe limit.")
                return left**right
            op_fn = _BINARY_OPS.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
            return op_fn(left, right)
        if isinstance(node, ast.UnaryOp):
            u_fn = _UNARY_OPS.get(type(node.op))
            if u_fn is None:
                raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
            return u_fn(_eval_node(node.operand))
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_MATH_FUNCS:
                raise ValueError("Only safe math functions are permitted.")
            if node.keywords:
                raise ValueError("Keyword arguments are not supported.")
            args = [_eval_node(a) for a in node.args]
            return _SAFE_MATH_FUNCS[node.func.id](*args)
        if isinstance(node, (ast.Tuple, ast.List)):
            return [_eval_node(el) for el in node.elts]
        raise ValueError(f"Disallowed AST node: {type(node).__name__}")

    val = _eval_node(tree)
    if isinstance(val, bool) or not isinstance(val, (int, float, Fraction)):
        raise ValueError(f"Expression did not evaluate to a number: {val!r}")
    return val


class CalculatorTool(Tool):
    name = "calculator"
    description = "Evaluate arithmetic, combinatorics, gcd/lcm, logs, trig, and fractions accurately."

    def run(self, argument: str) -> ToolResult:
        try:
            val = safe_eval_math(argument)
            if isinstance(val, float) and val.is_integer():
                formatted = str(int(val))
            elif isinstance(val, float):
                formatted = f"{val:.12g}"
            else:
                formatted = str(val)
            return ToolResult(success=True, output=formatted, metadata={"raw": formatted})
        except Exception as exc:
            return ToolResult(success=False, output="", error=str(exc))


# ---------------------------------------------------------------------------
# AST-Validated + Subprocess-Isolated Python Tool
# ---------------------------------------------------------------------------

_FORBIDDEN_MODULES = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "http",
        "urllib",
        "requests",
        "pathlib",
        "shutil",
        "ctypes",
        "importlib",
        "multiprocessing",
        "threading",
        "pty",
        "fcntl",
        "signal",
        "pickle",
        "marshal",
        "tempfile",
        "builtins",
    }
)

_FORBIDDEN_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "input",
        "breakpoint",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
    }
)


def validate_safe_python_ast(code: str) -> None:
    """Reject unsafe imports, dunder attribute escapes, and file/process/network calls."""
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_MODULES:
                    raise ValueError(f"Import of '{root}' is blocked in SafePythonTool.")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in _FORBIDDEN_MODULES:
                raise ValueError(f"Import from '{root}' is blocked in SafePythonTool.")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                raise ValueError(f"Access to dunder attribute '{node.attr}' is blocked.")
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_CALLS:
                raise ValueError(f"Use of '{node.id}' is blocked in SafePythonTool.")


_RUNNER_WRAPPER = r"""
import ast, collections, decimal, fractions, itertools, json, math, re, resource, statistics, sys

# Cap address space / CPU time defensively where OS supports it
try:
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
except Exception:
    pass

code = sys.stdin.read()
env = {
    "math": math,
    "fractions": fractions,
    "Fraction": fractions.Fraction,
    "decimal": decimal,
    "Decimal": decimal.Decimal,
    "itertools": itertools,
    "collections": collections,
    "statistics": statistics,
    "re": re,
    "json": json,
}
tree = ast.parse(code, mode="exec")
if tree.body and isinstance(tree.body[-1], ast.Expr):
    last_expr = ast.Expression(tree.body.pop().value)
    exec(compile(tree, "<flow_sandbox>", "exec"), env, env)
    val = eval(compile(last_expr, "<flow_sandbox>", "eval"), env, env)
    if val is not None:
        print(repr(val))
else:
    exec(compile(tree, "<flow_sandbox>", "exec"), env, env)
"""


class SafePythonTool(Tool):
    name = "python"
    description = "Execute pure Python algorithms, math, and test assertions in an isolated sandbox."

    def __init__(self, timeout_seconds: float = 3.0) -> None:
        self.timeout_seconds = timeout_seconds

    def run(self, argument: str) -> ToolResult:
        code = argument.strip()
        if code.startswith("```"):
            lines = code.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            code = "\n".join(lines).strip()

        if not code:
            return ToolResult(success=False, output="", error="Empty Python snippet.")

        try:
            validate_safe_python_ast(code)
        except Exception as exc:
            return ToolResult(success=False, output="", error=f"Sandbox validation failed: {exc}")

        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _RUNNER_WRAPPER],
                input=code,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return ToolResult(
                success=False,
                output="",
                error=f"Execution timed out after {self.timeout_seconds:.1f}s.",
            )

        stdout = proc.stdout.strip()
        stderr = proc.stderr.strip()
        if proc.returncode != 0:
            return ToolResult(
                success=False,
                output=stdout,
                error=stderr or f"Exited with code {proc.returncode}",
            )
        return ToolResult(success=True, output=stdout or "(executed with no output)")


# ---------------------------------------------------------------------------
# Symbolic Algebra Solver Tool (uses SymPy if available, linear/quadratic fallback)
# ---------------------------------------------------------------------------


class SymbolicSolverTool(Tool):
    name = "solver"
    description = "Solve algebraic equations (e.g. '2*x + 5 = 17' or 'x^2 - 5*x + 6 = 0')."

    def run(self, argument: str) -> ToolResult:
        text = argument.strip().replace("^", "**")
        if not text:
            return ToolResult(success=False, output="", error="Empty equation.")
        try:
            import sympy as sp

            parts = [p.strip() for p in text.split(";") if p.strip()]
            eqs = []
            for p in parts:
                if "=" in p:
                    lhs_s, rhs_s = p.split("=", 1)
                    eqs.append(sp.Eq(sp.sympify(lhs_s), sp.sympify(rhs_s)))
                else:
                    eqs.append(sp.sympify(p))
            sol = sp.solve(eqs if len(eqs) > 1 else eqs[0])
            return ToolResult(success=True, output=str(sol))
        except Exception as exc:
            return ToolResult(success=False, output="", error=f"Solver error: {exc}")


class ToolRegistry:
    """Registry holding available tools and parsing tool call invocations."""

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    @classmethod
    def default(cls) -> ToolRegistry:
        return cls([CalculatorTool(), SafePythonTool(), SymbolicSolverTool()])

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def describe(self) -> str:
        return "\n".join(f"- {t.name}: {t.description}" for t in self._tools.values())

    def execute(self, name: str, argument: str) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(success=False, output="", error=f"Unknown tool '{name}'.")
        return tool.run(argument)

    @staticmethod
    def parse_tool_call(text: str) -> tuple[str, str] | None:
        """Extract first ``<|tool_call|>...<|/tool_call|>`` JSON or ``TOOL: name(arg)`` call."""
        start_tag = "<|tool_call|>"
        end_tag = "<|/tool_call|>"
        if start_tag in text:
            after = text.split(start_tag, 1)[1]
            body = after.split(end_tag, 1)[0].strip() if end_tag in after else after.strip()
            try:
                payload = json.loads(body)
                if isinstance(payload, dict) and "name" in payload:
                    arg = payload.get("argument", payload.get("args", payload.get("input", "")))
                    if not isinstance(arg, str):
                        arg = json.dumps(arg)
                    return str(payload["name"]).strip(), arg
            except json.JSONDecodeError:
                if ":" in body:
                    name, arg = body.split(":", 1)
                    return name.strip(), arg.strip()

        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("TOOL:"):
                rest = stripped[len("TOOL:") :].strip()
                if "(" in rest and rest.endswith(")"):
                    name, arg = rest.split("(", 1)
                    return name.strip(), arg[:-1].strip().strip("\"'")
                if ":" in rest:
                    name, arg = rest.split(":", 1)
                    return name.strip(), arg.strip()
        return None
