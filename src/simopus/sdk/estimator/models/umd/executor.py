"""Single declarative composition executor for every UMD family."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from simopus.sdk.estimator.results.recorder import (
    evidence_active,
    prediction_node,
    record_phase_result,
    record_node,
    record_runtime,
)
from simopus.sdk.estimator.models.umd.composition import (
    CompositionExpr,
    evaluate_composition,
)
from simopus.sdk.estimator.models.umd.description import OpNode
from simopus.sdk.estimator.models.umd.expr import evaluate
from simopus.sdk.estimator.operations.execution import (
    phase_execution_mode,
    phase_query_active,
)
from simopus.sdk.estimator.models.umd.op_factory import (
    _bind_operation_kwargs,
    _operation_kwargs_binding_current,
    _resolve_node_with_bound_options,
    resolve_node,
    resolve_prediction_shape,
    validate_operation_kwargs,
)
from simopus.sdk.perfdb.database import PerfDB
from simopus.sdk.estimator.results.performance_result import PerformanceResult


_SDK_RESOLVE_NODE = resolve_node


def evaluate_phase_composition(
    database: PerfDB,
    nodes: Sequence[OpNode],
    composition: CompositionExpr,
    *,
    phase: str,
    env: Mapping[str, Any],
    layer_repeat: Mapping[str, int],
    operation_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
) -> PerformanceResult:
    """Resolve phase nodes once and evaluate their declared composition."""
    options = validate_operation_kwargs(operation_kwargs)
    binding = (
        _bind_operation_kwargs(operation_kwargs, options, validate_operation_kwargs)
        if options
        else None
    )
    nodes_by_id = {node.id: node for node in nodes}
    resolved: dict[str, PerformanceResult] = {}
    record_runtime(env)

    def resolve_once(node_id: str) -> PerformanceResult:
        if node_id not in resolved:
            node = nodes_by_id[node_id]
            if node.cond is not None and not evaluate(node.cond, env):
                resolved[node_id] = PerformanceResult(0.0, source="silicon")
                status = "skipped"
            else:
                with prediction_node(node.id, phase):
                    if (
                        binding is not None
                        and resolve_node is _SDK_RESOLVE_NODE
                        and _operation_kwargs_binding_current(binding)
                    ):
                        resolved[node_id] = _resolve_node_with_bound_options(
                            database, node, env, binding
                        )
                    elif options is None:
                        resolved[node_id] = resolve_node(database, node, env)
                    else:
                        resolved[node_id] = resolve_node(
                            database, node, env, operation_kwargs=options
                        )
                status = "resolved"
            if evidence_active():
                record_node(
                    node_id=node.id,
                    phase=phase,
                    op=node.op,
                    shape=resolve_prediction_shape(node, env, database=database),
                    layer_group=node.layer_group,
                    repeat=int(layer_repeat[node.layer_group]),
                    count=int(node.count),
                    result=resolved[node_id],
                    status=status,
                )
        return resolved[node_id]

    exec_mode = env.get("exec_mode")
    # The phase query of an estimation prices its nodes as it always did: a strict scope
    # names their mode, and a record without phase modes reads rows without a mode only.
    of_phase = None if exec_mode is None or phase_query_active() else str(exec_mode)
    with phase_execution_mode(of_phase):
        result = evaluate_composition(
            composition,
            env=env,
            layer_repeat=layer_repeat,
            resolve_node=resolve_once,
        )
    record_phase_result(result)
    return result
