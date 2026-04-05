from __future__ import annotations

import ast
import math
import operator
from typing import Any

from app.agent.tools.base import Tool

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_SAFE_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "ceil": math.ceil,
    "floor": math.floor,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "pi": math.pi,
    "e": math.e,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _SAFE_FUNCS:
        val = _SAFE_FUNCS[node.id]
        if isinstance(val, (int, float)):
            return val
        raise ValueError(f"Not a number: {node.id}")
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.operand))
    if isinstance(node, ast.Call):
        fn = node.func.id if isinstance(node.func, ast.Name) else None
        if fn in _SAFE_FUNCS and callable(_SAFE_FUNCS[fn]):
            args = [_safe_eval(a) for a in node.args]
            return _SAFE_FUNCS[fn](*args)  # type: ignore
    raise ValueError(f"Unsafe or unsupported expression: {ast.dump(node)}")


class CalculatorTool(Tool):
    """Calculator: safe arithmetic and math expression evaluator.

    Uses Python's ast module to parse and evaluate expressions without eval(),
    so no arbitrary code execution is possible.
    Supports: +, -, *, /, //, **, %, parentheses, and common math functions.
    """

    name = "calculate"
    description = (
        "Evaluate a mathematical expression. Use for arithmetic, unit conversions, "
        "or any numeric computation. Examples: '2 ** 10', 'sqrt(144)', '(100 * 1.18)'."
    )
    parameters = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "A math expression to evaluate, e.g. '42 * 1.5 + 10'.",
            }
        },
        "required": ["expression"],
    }

    async def execute(self, params: dict[str, Any]) -> str:
        expr: str = params["expression"].strip()
        try:
            tree = ast.parse(expr, mode="eval")
            result = _safe_eval(tree.body)
            # Format nicely: drop .0 for whole numbers
            if isinstance(result, float) and result.is_integer():
                return str(int(result))
            return str(round(result, 10)).rstrip("0").rstrip(".")
        except ZeroDivisionError:
            return "Error: division by zero."
        except Exception as e:
            return f"Could not evaluate '{expr}': {e}"
