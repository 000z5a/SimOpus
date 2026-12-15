"""Shape expression-tree evaluator for the Unified Model Description (UMD).

See ``docs/developer/architecture/umd.md`` §5.1.1. A shape value is a *structured
expression tree* (never a string to ``eval``):

- **Leaf** — a variable name (``str``, resolved from the binding env) or a numeric literal.
- **Node** — a prefix (Lisp-style) array ``[fn, arg, arg, ...]``.

The grammar is intentionally small and statically checkable. Unknown functions or unbound
variables raise immediately (fail fast, before collection/prediction).

Categorical passthroughs (e.g. ``"quant"``, ``"kv_dtype"``) are leaf var refs: they resolve
to their bound value (a string) and are returned as-is.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, TypeAlias

from simopus.schema import SimOpusError

# Recursive payloads are validated by :func:`validate_expr`; the broad element type keeps
# this alias usable on Python 3.10 without a runtime recursive-type dependency.
Expr: TypeAlias = str | int | float | bool | list[Any] | tuple[Any, ...]


class UmdExprError(SimOpusError, ValueError):
    """Raised on an unknown function, unbound variable, or illegal operation."""

    code = "umd_expression_invalid"


class NonIntegralShapeError(UmdExprError):
    """A valid integer expression is not divisible at this scan point."""


_DTYPE_BYTES = {
    "bfloat16": 2,
    "bf16": 2,
    "float16": 2,
    "fp16": 2,
    "half": 2,
    "float32": 4,
    "fp32": 4,
    "fp8": 1,
    "fp8_block": 1,
    "fp8_static": 1,
    "fp8_ootb": 1,
    "int8": 1,
    "int4": 1,
}

DTYPE_BYTES: Mapping[str, int] = MappingProxyType(_DTYPE_BYTES)

_EXACT_ARITY: Mapping[str, int] = {
    "sub": 2,
    "div": 2,
    "floor_div": 2,
    "ceil_div": 2,
    "dtype_bytes": 1,
    "gt": 2,
    "ge": 2,
    "lt": 2,
    "le": 2,
    "eq": 2,
    "ne": 2,
    "not": 1,
}
_VARIADIC_NONEMPTY = frozenset({"add", "mul", "min", "max", "and", "or"})


def validate_expr(expr: Expr) -> None:
    """Statically validate the version-1 expression grammar and operator arity."""
    if isinstance(expr, (bool, str)) or _is_number(expr):
        return
    if not isinstance(expr, (list, tuple)) or not expr:
        raise UmdExprError(f"unsupported expression: {expr!r}")
    fn = expr[0]
    if not isinstance(fn, str):
        raise UmdExprError(
            f"first element of a node must be a function name, got {fn!r}"
        )
    args = expr[1:]
    if fn == "lit":
        if len(args) != 1:
            raise UmdExprError("'lit' needs exactly one argument")
        literal = args[0]
        if not isinstance(literal, (str, int, float, bool)) and literal is not None:
            raise UmdExprError(f"'lit' requires a JSON scalar, got {literal!r}")
        return
    if fn in _EXACT_ARITY:
        expected = _EXACT_ARITY[fn]
        if len(args) != expected:
            raise UmdExprError(
                f"{fn!r} needs exactly {expected} argument"
                f"{'s' if expected != 1 else ''}"
            )
    elif fn in _VARIADIC_NONEMPTY:
        if not args:
            raise UmdExprError(f"{fn!r} needs at least one argument")
    else:
        raise UmdExprError(f"unknown function {fn!r} in expression tree")
    for arg in args:
        validate_expr(arg)


def _is_number(x: Any) -> bool:
    # bool is an int subclass; exclude it so comparisons return real bools, not 0/1 numbers.
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _as_int_pair(fn: str, a: Any, b: Any) -> tuple[int, int]:
    if not (isinstance(a, int) and not isinstance(a, bool)):
        raise UmdExprError(f"{fn!r} requires integer operands, got {a!r}")
    if not (isinstance(b, int) and not isinstance(b, bool)):
        raise UmdExprError(f"{fn!r} requires integer operands, got {b!r}")
    return a, b


def _apply(fn: str, args: list[Any]) -> Any:
    if fn == "add":
        if not args:
            raise UmdExprError("'add' needs at least one argument")
        total = args[0]
        for v in args[1:]:
            total = total + v
        return total
    if fn == "mul":
        if not args:
            raise UmdExprError("'mul' needs at least one argument")
        prod = args[0]
        for v in args[1:]:
            prod = prod * v
        return prod
    if fn == "sub":
        if len(args) != 2:
            raise UmdExprError("'sub' needs exactly two arguments")
        return args[0] - args[1]
    if fn == "div":
        if len(args) != 2:
            raise UmdExprError("'div' needs exactly two arguments")
        a, b = args
        if b == 0:
            raise UmdExprError("division by zero in 'div'")
        if (
            isinstance(a, int)
            and isinstance(b, int)
            and not isinstance(a, bool)
            and not isinstance(b, bool)
        ):
            if a % b != 0:
                raise NonIntegralShapeError(
                    f"'div' not integer-divisible: {a} / {b} (use floor_div/ceil_div)"
                )
            return a // b
        return a / b
    if fn == "floor_div":
        if len(args) != 2:
            raise UmdExprError("'floor_div' needs exactly two arguments")
        a, b = _as_int_pair(fn, args[0], args[1])
        if b == 0:
            raise UmdExprError("division by zero in 'floor_div'")
        return a // b
    if fn == "ceil_div":
        if len(args) != 2:
            raise UmdExprError("'ceil_div' needs exactly two arguments")
        a, b = _as_int_pair(fn, args[0], args[1])
        if b == 0:
            raise UmdExprError("division by zero in 'ceil_div'")
        return -(-a // b)
    if fn == "min":
        if not args:
            raise UmdExprError("'min' needs at least one argument")
        return min(args)
    if fn == "max":
        if not args:
            raise UmdExprError("'max' needs at least one argument")
        return max(args)
    if fn == "dtype_bytes":
        if len(args) != 1:
            raise UmdExprError("'dtype_bytes' needs exactly one argument")
        key = str(args[0]).lower()
        if key not in DTYPE_BYTES:
            raise UmdExprError(f"unknown dtype for 'dtype_bytes': {args[0]!r}")
        return DTYPE_BYTES[key]
    if fn in ("gt", "ge", "lt", "le", "eq", "ne"):
        if len(args) != 2:
            raise UmdExprError(f"{fn!r} needs exactly two arguments")
        a, b = args
        return {
            "gt": a > b,
            "ge": a >= b,
            "lt": a < b,
            "le": a <= b,
            "eq": a == b,
            "ne": a != b,
        }[fn]
    if fn == "and":
        if not args:
            raise UmdExprError("'and' needs at least one argument")
        return all(bool(a) for a in args)
    if fn == "or":
        if not args:
            raise UmdExprError("'or' needs at least one argument")
        return any(bool(a) for a in args)
    if fn == "not":
        if len(args) != 1:
            raise UmdExprError("'not' needs exactly one argument")
        return not bool(args[0])
    raise UmdExprError(f"unknown function {fn!r} in expression tree")


def evaluate(expr: Expr, env: Mapping[str, Any]) -> Any:
    """Fold an expression tree to a concrete value under ``env`` (geometry ∪ runtime vars)."""
    if isinstance(expr, bool):
        return expr
    if _is_number(expr):
        return expr
    if isinstance(expr, str):
        if expr not in env:
            raise UmdExprError(f"unbound variable {expr!r} (env keys: {sorted(env)})")
        return env[expr]
    if isinstance(expr, (list, tuple)):
        if not expr:
            raise UmdExprError("empty expression node")
        fn = expr[0]
        if not isinstance(fn, str):
            raise UmdExprError(
                f"first element of a node must be a function name, got {fn!r}"
            )
        # ``lit`` is a special form: return its single argument verbatim (no var lookup).
        # Used for constant categoricals (e.g. a fixed dtype ``["lit", "bfloat16"]``).
        if fn == "lit":
            if len(expr) != 2:
                raise UmdExprError("'lit' needs exactly one argument")
            return expr[1]
        args = [evaluate(a, env) for a in expr[1:]]
        return _apply(fn, args)
    raise UmdExprError(f"unsupported expression: {expr!r}")


def evaluate_shape(shape: Mapping[str, Expr], env: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate every value in a node's ``shape`` mapping."""
    return {key: evaluate(value, env) for key, value in shape.items()}
