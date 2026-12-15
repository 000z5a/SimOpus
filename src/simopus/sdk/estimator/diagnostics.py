"""Recheck recorded MLA selections against a materialized PerfDB."""

from __future__ import annotations

import math
from pathlib import Path

from simopus.sdk.estimator.results.recorder import (
    capture_prediction_evidence,
    prediction_node,
)
from simopus.sdk.perfdb.op_registry import spec_by_plan_op
from simopus.sdk.estimator.operations.base import clear_all_op_caches
from simopus.sdk.estimator.operations.compute.mla import MLAModule
from simopus.sdk.perfdb import DatabaseMode, open_runs
from simopus.sdk.perfdb.row_schema import (
    require_latency_ms,
    row_kernel_source,
    row_query_identity,
)


def inspect_mla_provenance(root: Path) -> dict:
    """Recheck every stored SGLang MLA module row of a PerfDB against its operation's lookup.

    ``root`` is a PerfDB directory or the database file. Every row of a run must be found
    again, exactly, by a query for its own point among the rows of that run.
    ``kv_substitution_buckets`` lists the layouts measured with a BF16 KV cache that an
    FP8 request would be served from. The result names data as ``<gpu> run <run id>``.
    """
    from simopus.sdk.perfdb import store
    from simopus.sdk.perfdb.engine import use_database
    from simopus.sdk.perfdb.location import perfdb_storage

    database = perfdb_storage(root)
    with use_database(database):
        runs = store.completed_runs()
    checked = 0
    substitutions = []
    for run in sorted(runs, key=lambda run: run["run_id"]):
        if run["stack"]["framework"] != "sglang":
            continue
        data_name = f"{run['gpu']} run {run['run_id']}"
        db = open_runs(
            [run["run_id"]], perfdb_dir=database, database_mode=DatabaseMode.SILICON
        )
        for is_prefill in (True, False):
            phase = "prefill" if is_prefill else "decode"
            spec = spec_by_plan_op(
                "mla_prefill_module" if is_prefill else "mla_decode_module"
            )
            sequence_field = "extend_len" if is_prefill else "prefix_len"
            seen = set()
            for stored in db.read_rows(spec.plan_op) or []:
                # What the model determines is not stored: the operation names it, and
                # here it is the operation's defaults for the model of the row.
                op = MLAModule(
                    "audit",
                    1.0,
                    is_prefill,
                    stored["num_heads"],
                    kv_cache_dtype=stored["kv_cache_dtype"],
                    kernel_source=stored["kernel_source"],
                    exec_mode=stored["exec_mode"],
                    model_path=stored["model_path"],
                )
                fill = {
                    "attention_type": op.attention_type,
                    "attn_dtype": op.attn_dtype,
                    "quant": op.gemm_quant_mode.value,
                }
                # Use the same named row identity as the operation's loader;
                # private cache tuple layouts are not the audit's contract.
                identity = row_query_identity(spec, stored, fill=fill)
                source = row_kernel_source(spec, stored)
                mode = identity["exec_mode"]
                kv = identity["kv_cache_dtype"]
                heads = identity["num_heads"]
                sequence = identity[sequence_field]
                query_args = {"batch_size": identity["batch_size"], "s": sequence}
                if is_prefill:
                    query_args["prefix"] = identity["prefix_len"]
                with capture_prediction_evidence() as recorder:
                    with prediction_node("audit", phase):
                        result = op.query(db, **query_args)
                query = recorder._queries[(phase, None, "audit")][0]
                expected_key = dict(identity)
                assert math.isclose(
                    float(result), require_latency_ms(stored), rel_tol=1e-12
                ), (data_name, identity)
                assert query["requested_key"] == expected_key, (
                    data_name,
                    identity,
                    query,
                )
                assert query["resolved_key"] == expected_key, (
                    data_name,
                    identity,
                    query,
                )
                assert query["kernel_source"] == source, (data_name, identity, query)
                assert query["exec_mode"] == mode, (data_name, identity, query)
                assert (
                    query["source"] == "silicon" and query["resolution"] == "exact"
                ), (data_name, identity, query)
                assert not query["substitutions"], (data_name, identity, query)
                checked += 1
                # Prefix is an independent prefill axis: one prefix's dtype
                # availability cannot stand in for a different prefix.
                bucket = (stored["model_path"], source) + tuple(
                    identity[name]
                    for name in spec.query_key_fields
                    if name not in {"batch_size", sequence_field}
                )
                if bucket in seen or kv != "bfloat16":
                    continue
                seen.add(bucket)
                op.kv_cache_dtype = "fp8"
                with capture_prediction_evidence() as recorder:
                    with prediction_node("audit", phase):
                        op.query(db, **query_args)
                query = recorder._queries[(phase, None, "audit")][0]
                if query["resolved_key"]["kv_cache_dtype"] != "fp8":
                    assert any(
                        entry["field"] == "kv_cache_dtype"
                        for entry in query["substitutions"]
                    )
                    substitutions.append(
                        {
                            "database": data_name,
                            "phase": phase,
                            "kernel_source": source,
                            "exec_mode": mode,
                            "num_heads": heads,
                            "requested_kv": "fp8",
                            "used_kv": query["resolved_key"]["kv_cache_dtype"],
                            "requested_key": query["requested_key"],
                            "resolved_key": query["resolved_key"],
                            "substitutions": query["substitutions"],
                        }
                    )
        clear_all_op_caches()
    return {"checked_rows": checked, "kv_substitution_buckets": substitutions}
