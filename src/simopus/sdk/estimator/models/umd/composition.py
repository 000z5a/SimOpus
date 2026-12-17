"""Declarative latency composition for UMD execution plans.

The op graph declares *which* operator latencies exist and their shapes. A composition
expression declares *how* those values become a model-forward latency. Keeping both in the
UMD lets prediction and op-trace consume the same max/sum/repeat/select semantics.

Grammar (prefix arrays, like :mod:`simopus.sdk.estimator.models.umd.expr`):

``["node", id]``
    Resolve one op-graph node.
``["const", expr]``
    Numeric latency from a normal UMD expression.
``["sum", expr, ...]`` / ``["max", expr, ...]``
    Serial composition or overlap.
``["repeat", layer_group, expr]``
    Add the expression once per layer in the group's ``layer_repeat`` count.
``["scale", factor_expr, expr]``
    Multiply latency by a runtime/geometry expression.
``["select", condition_expr, true_expr, false_expr]``
    Runtime-dependent composition (for example eager vs cuda_graph correction).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, TypeAlias

from simopus.sdk.estimator.models.umd.expr import evaluate, validate_expr
from simopus.sdk.estimator.results.performance_result import PerformanceResult

CompositionExpr: TypeAlias = list[Any] | tuple[Any, ...]
ResolveNode = Callable[[str], PerformanceResult]


def validate_composition_contract(
    expr: CompositionExpr,
    *,
    node_ids: set[str],
    layer_repeat: Mapping[str, int],
    phase: str,
) -> None:
    """Require a composition to reference every phase node and only declared groups."""
    referenced_nodes: set[str] = set()
    referenced_groups: set[str] = set()

    def walk(node: CompositionExpr) -> None:
        if not isinstance(node, (list, tuple)) or not node:
            raise ValueError(f"{phase}: invalid composition expression: {node!r}")
        op = node[0]
        if op == "node":
            if len(node) != 2:
                raise ValueError(f"{phase}: 'node' composition needs exactly one id")
            referenced_nodes.add(str(node[1]))
            return
        if op == "const":
            if len(node) != 2:
                raise ValueError(
                    f"{phase}: 'const' composition needs exactly one expression"
                )
            validate_expr(node[1])
            return
        if op in ("sum", "max"):
            if op == "max" and len(node) < 2:
                raise ValueError(f"{phase}: 'max' composition needs at least one child")
            for child in node[1:]:
                walk(child)
            return
        if op == "repeat":
            if len(node) != 3:
                raise ValueError(
                    f"{phase}: 'repeat' composition needs layer_group and child"
                )
            referenced_groups.add(str(node[1]))
            walk(node[2])
            return
        if op == "scale":
            if len(node) != 3:
                raise ValueError(f"{phase}: 'scale' composition needs factor and child")
            validate_expr(node[1])
            walk(node[2])
            return
        if op == "select":
            if len(node) != 4:
                raise ValueError(
                    f"{phase}: 'select' composition needs condition, true child, false child"
                )
            validate_expr(node[1])
            walk(node[2])
            walk(node[3])
            return
        raise ValueError(f"{phase}: unknown composition operator {op!r}")

    walk(expr)
    unknown_nodes = referenced_nodes - node_ids
    missing_nodes = node_ids - referenced_nodes
    unknown_groups = referenced_groups - set(layer_repeat)
    if unknown_nodes or missing_nodes or unknown_groups:
        raise ValueError(
            f"{phase}: graph/composition mismatch: "
            f"unknown_nodes={sorted(unknown_nodes)}, missing_nodes={sorted(missing_nodes)}, "
            f"unknown_layer_groups={sorted(unknown_groups)}"
        )


def evaluate_composition(
    expr: CompositionExpr,
    *,
    env: Mapping[str, Any],
    layer_repeat: Mapping[str, int],
    resolve_node: ResolveNode,
) -> PerformanceResult:
    """Evaluate one composition expression while preserving repeated-addition order."""
    if not isinstance(expr, (list, tuple)) or not expr:
        raise ValueError(f"invalid composition expression: {expr!r}")
    op = expr[0]
    if op == "node":
        if len(expr) != 2:
            raise ValueError("'node' composition needs exactly one id")
        return resolve_node(str(expr[1]))
    if op == "const":
        if len(expr) != 2:
            raise ValueError("'const' composition needs exactly one UMD expression")
        latency_ms = float(evaluate(expr[1], env))
        return PerformanceResult(
            latency_ms, source="empirical" if latency_ms else "silicon"
        )
    if op == "sum":
        total = PerformanceResult(0.0, source="silicon")
        for child in expr[1:]:
            total += evaluate_composition(
                child, env=env, layer_repeat=layer_repeat, resolve_node=resolve_node
            )
        return total
    if op == "max":
        if len(expr) < 2:
            raise ValueError("'max' composition needs at least one child")
        values = [
            evaluate_composition(
                child, env=env, layer_repeat=layer_repeat, resolve_node=resolve_node
            )
            for child in expr[1:]
        ]
        winner = max(values, key=float)
        return PerformanceResult(
            float(winner), energy_mj=winner.energy_mj, source=winner.source
        )
    if op == "repeat":
        if len(expr) != 3:
            raise ValueError("'repeat' composition needs layer_group and child")
        group = str(expr[1])
        if group not in layer_repeat:
            raise KeyError(f"composition references unknown layer_group {group!r}")
        total = PerformanceResult(0.0, source="silicon")
        count = int(layer_repeat[group])
        if count <= 0:
            return total
        # Every repetition sees the same env and resolved nodes, so evaluate the
        # child once and keep adding it to preserve the repeated-addition order.
        layer = evaluate_composition(
            expr[2], env=env, layer_repeat=layer_repeat, resolve_node=resolve_node
        )
        for _ in range(count):
            total += layer
        return total
    if op == "scale":
        if len(expr) != 3:
            raise ValueError("'scale' composition needs factor and child")
        factor = float(evaluate(expr[1], env))
        return factor * evaluate_composition(
            expr[2], env=env, layer_repeat=layer_repeat, resolve_node=resolve_node
        )
    if op == "select":
        if len(expr) != 4:
            raise ValueError(
                "'select' composition needs condition, true child, false child"
            )
        branch = expr[2] if bool(evaluate(expr[1], env)) else expr[3]
        return evaluate_composition(
            branch, env=env, layer_repeat=layer_repeat, resolve_node=resolve_node
        )
    raise ValueError(f"unknown composition operator {op!r}")


def resolve_composition(
    expr: CompositionExpr,
    *,
    env: Mapping[str, Any],
    layer_repeat: Mapping[str, int],
) -> dict[str, Any]:
    """Resolve runtime choices/counts/factors into a JSON-serializable explanation."""
    if not isinstance(expr, (list, tuple)) or not expr:
        raise ValueError(f"invalid composition expression: {expr!r}")
    op = expr[0]
    if op == "node":
        return {"kind": "node", "id": str(expr[1])}
    if op == "const":
        return {"kind": "const", "latency_ms": float(evaluate(expr[1], env))}
    if op in ("sum", "max"):
        return {
            "kind": op,
            "children": [
                resolve_composition(child, env=env, layer_repeat=layer_repeat)
                for child in expr[1:]
            ],
        }
    if op == "repeat":
        group = str(expr[1])
        return {
            "kind": "repeat",
            "layer_group": group,
            "count": int(layer_repeat[group]),
            "child": resolve_composition(expr[2], env=env, layer_repeat=layer_repeat),
        }
    if op == "scale":
        return {
            "kind": "scale",
            "factor": float(evaluate(expr[1], env)),
            "child": resolve_composition(expr[2], env=env, layer_repeat=layer_repeat),
        }
    if op == "select":
        condition = bool(evaluate(expr[1], env))
        return {
            "kind": "select",
            "condition": condition,
            "chosen": resolve_composition(
                expr[2] if condition else expr[3], env=env, layer_repeat=layer_repeat
            ),
        }
    raise ValueError(f"unknown composition operator {op!r}")
