"""Row classes that carry a vector.

A vector of a row (the requests of one measured batch, the captured sizes of a run) is a
child table. In the view the vector is a JSON array, which the trigger expands with
``json_each``. The derivation of :mod:`simopus.sdk.perfdb.schema.derive` does not cover
this shape, so the tables, views and triggers below are written by hand.

* :class:`MlaRaggedExtend` - MLA module extending cached prefixes, one request shape per
  request of the batch;
* :class:`DsparkSegmentPrefill`, :class:`DsparkSegmentDecode` - the segments of one call of
  the DSpark worker. Only a decode call has decode facts, so the two phases are two row
  classes.

A request of a vector is ``[prefix_len, extend_len]``: the tokens it has in the KV cache
before the forward and the tokens the forward adds to it.
"""

from __future__ import annotations

from typing import Any, Optional

from sqlalchemy import (
    REAL,
    CheckConstraint,
    Column,
    ForeignKey,
    ForeignKeyConstraint,
    Integer,
    Table,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from simopus.sdk.perfdb.schema.derive import (
    MODEL_DIFFERS,
    CollectionRow,
    insert_once,
    key,
    same_or_abort,
    value,
)
from simopus.sdk.perfdb.schema.types import TABLES, JsonText

# A DSpark run has one Engine: its facts are those of the run.
RUN_DIFFERS = "run-level columns differ within one run"

_STRICT: dict[str, Any] = {"sqlite_strict": True}
_KEYED: dict[str, Any] = {"sqlite_strict": True, "sqlite_with_rowid": False}


def _flag(name: str) -> Column:
    return Column(name, Integer, CheckConstraint(f"{name} IN (0, 1)"), nullable=False)


# ------------------------------------------------------------------------ MLA ragged extend

mla_ragged_extend = Table(
    "mla_ragged_extend",
    TABLES,
    Column("run_id", Integer, ForeignKey("run_model.run_id"), primary_key=True),
    Column("point", Integer, primary_key=True),
    Column("kernel_source", Text, nullable=False),
    Column("kv_cache_dtype", Text, nullable=False),
    Column("exec_mode", Text, nullable=False),
    Column("num_heads", Integer, nullable=False),
    Column(
        "forward_mode",
        Text,
        CheckConstraint("forward_mode IN ('EXTEND', 'MIXED')"),
        nullable=False,
    ),
    Column("latency_ms", REAL, CheckConstraint("latency_ms >= 0"), nullable=False),
    **_KEYED,
)
mla_ragged_extend_request = Table(
    "mla_ragged_extend_request",
    TABLES,
    Column("run_id", Integer, primary_key=True),
    Column("point", Integer, primary_key=True),
    Column("position", Integer, primary_key=True),
    Column("prefix_len", Integer, nullable=False),
    Column("extend_len", Integer, nullable=False),
    ForeignKeyConstraint(
        ["run_id", "point"], ["mla_ragged_extend.run_id", "mla_ragged_extend.point"]
    ),
    **_KEYED,
)


class MlaRaggedExtend(CollectionRow):
    """MLA module extending cached prefixes; ``requests`` is ``[[prefix_len, extend_len], ...]``."""

    __row__ = "mla_ragged_extend"
    __collections__ = ("deepseek-r1/mla_ragged_extend",)
    __derive__ = False

    model_path: Mapped[str] = mapped_column(doc="model the run measured")
    point: Mapped[int] = key("index of the run point")
    kernel_source: Mapped[str]
    kv_cache_dtype: Mapped[str]
    exec_mode: Mapped[str]
    num_heads: Mapped[int] = mapped_column(doc="attention heads per rank")
    forward_mode: Mapped[str] = mapped_column(
        doc="EXTEND / MIXED, as the plan names it"
    )
    requests: Mapped[list] = mapped_column(
        JsonText, doc="[[prefix_len, extend_len], ...]"
    )
    latency_ms: Mapped[float] = value()


MlaRaggedExtend.storage = mla_ragged_extend
MlaRaggedExtend.ddl = (
    """CREATE VIEW collection_mla_ragged_extend AS
SELECT t.run_id, m.model_path, t.point, t.kernel_source, t.kv_cache_dtype, t.exec_mode,
       t.num_heads, t.forward_mode,
       (SELECT json_group_array(json_array(prefix_len, extend_len))
          FROM (SELECT prefix_len, extend_len FROM mla_ragged_extend_request q
                 WHERE q.run_id = t.run_id AND q.point = t.point ORDER BY position)) AS requests,
       t.latency_ms
FROM mla_ragged_extend t JOIN run_model m USING (run_id)""",
    "CREATE TRIGGER collection_mla_ragged_extend_insert INSTEAD OF INSERT ON collection_mla_ragged_extend\n"
    "BEGIN\n  "
    + "\n  ".join(
        [
            "SELECT RAISE(ABORT, 'collection_mla_ragged_extend: a row needs its requests')\n"
            "   WHERE NEW.requests IS NULL OR json_array_length(NEW.requests) = 0;",
            insert_once("run_model", ["run_id"], ["model_path"]),
            same_or_abort(
                "collection_mla_ragged_extend",
                "run_model",
                ["run_id", "model_path"],
                MODEL_DIFFERS,
            ),
            "INSERT INTO mla_ragged_extend (run_id, point, kernel_source, kv_cache_dtype, exec_mode,\n"
            "                               num_heads, forward_mode, latency_ms)\n"
            "  VALUES (NEW.run_id, NEW.point, NEW.kernel_source, NEW.kv_cache_dtype, NEW.exec_mode,\n"
            "          NEW.num_heads, NEW.forward_mode, NEW.latency_ms);",
            "INSERT INTO mla_ragged_extend_request (run_id, point, position, prefix_len, extend_len)\n"
            "  SELECT NEW.run_id, NEW.point, j.key, json_extract(j.value, '$[0]'),\n"
            "         json_extract(j.value, '$[1]')\n"
            "    FROM json_each(NEW.requests) j;",
        ]
    )
    + "\nEND",
)
# Among the runs a prediction names, the run that ended last answers for a batch.
MlaRaggedExtend.prediction_columns = (
    "model_path",
    "run_id",
    "point",
    "kernel_source",
    "kv_cache_dtype",
    "exec_mode",
    "num_heads",
    "forward_mode",
    "requests",
    "latency_ms",
)
MlaRaggedExtend.prediction_key = (
    "model_path",
    "kernel_source",
    "kv_cache_dtype",
    "exec_mode",
    "num_heads",
    "forward_mode",
    "requests",
)

# ------------------------------------------------------------------ DSpark worker segments

dspark_run = Table(
    "dspark_run",
    TABLES,
    Column("run_id", Integer, ForeignKey("run_model.run_id"), primary_key=True),
    Column("tp_size", Integer, nullable=False),
    Column("request_pool_capacity", Integer, nullable=False),
    Column("sampler_capacity", Integer, nullable=False),
    _flag("padding_disabled"),
    _flag("has_cpu_seq_lens"),
    Column("acceptance_law", Text, nullable=False),
    _flag("supports_source_work"),
    **_STRICT,
)
dspark_run_capture = Table(
    "dspark_run_capture",
    TABLES,
    Column("run_id", Integer, ForeignKey("dspark_run.run_id"), primary_key=True),
    Column("capture_size", Integer, primary_key=True),
    **_KEYED,
)
dspark_work = Table(
    "dspark_work",
    TABLES,
    Column("run_id", Integer, ForeignKey("dspark_run.run_id"), primary_key=True),
    Column("point", Integer, primary_key=True),
    Column(
        "phase", Text, CheckConstraint("phase IN ('prefill', 'decode')"), nullable=False
    ),
    **_KEYED,
)
_WORK = ["dspark_work.run_id", "dspark_work.point"]
dspark_work_decode = Table(
    "dspark_work_decode",
    TABLES,
    Column("run_id", Integer, primary_key=True),
    Column("point", Integer, primary_key=True),
    Column("target_seq_len_upper_bound", Integer, nullable=False),
    Column("buffer_capacity", Integer, nullable=False),
    _flag("buffer_device_matches"),
    Column("capture_size", Integer, nullable=False),
    Column("target_attention_variant", Text, nullable=False),
    # NULL when the scheduler keeps no host copy of the sequence lengths.
    Column("verify_plan_cpu_max_seq_len", Integer),
    ForeignKeyConstraint(["run_id", "point"], _WORK),
    **_KEYED,
)
dspark_work_request = Table(
    "dspark_work_request",
    TABLES,
    Column("run_id", Integer, primary_key=True),
    Column("point", Integer, primary_key=True),
    Column("position", Integer, primary_key=True),
    Column("prefix_len", Integer, nullable=False),
    Column("extend_len", Integer, nullable=False),
    Column("max_new_tokens", Integer, nullable=False),
    ForeignKeyConstraint(["run_id", "point"], _WORK),
    **_KEYED,
)
dspark_work_segment = Table(
    "dspark_work_segment",
    TABLES,
    Column("run_id", Integer, primary_key=True),
    Column("point", Integer, primary_key=True),
    Column("segment_kind", Text, primary_key=True),
    Column("latency_ms", REAL, CheckConstraint("latency_ms >= 0"), nullable=False),
    ForeignKeyConstraint(["run_id", "point"], _WORK),
    **_KEYED,
)


class _DsparkRun:
    """The engine set-up of a run and the point: one work of the DSpark worker.

    A work is what a call of the worker had to do, its requests and, for a decode call, its
    decode facts. The calls of a run that have the same work are one point.
    """

    model_path: Mapped[str] = mapped_column(doc="model the run measured")
    tp_size: Mapped[int]
    request_pool_capacity: Mapped[int] = mapped_column(
        doc="largest batch the request pool accepts"
    )
    sampler_capacity: Mapped[int] = mapped_column(
        doc="largest batch the draft sampler accepts"
    )
    padding_disabled: Mapped[int] = mapped_column(doc="0 / 1")
    has_cpu_seq_lens: Mapped[int] = mapped_column(
        doc="0 / 1: the scheduler keeps a host copy of the sequence lengths"
    )
    acceptance_law: Mapped[str] = mapped_column(
        doc="law the acceptance of draft tokens follows"
    )
    supports_source_work: Mapped[int] = mapped_column(
        doc="0 / 1: source-work lookups are supported"
    )
    capture_sizes: Mapped[list] = mapped_column(
        JsonText, doc="batch sizes the engine captured graphs for"
    )
    point: Mapped[int] = key("number of the work among the distinct works of the run")
    requests: Mapped[list] = mapped_column(
        JsonText, doc="[[prefix_len, extend_len, max_new_tokens], ...]"
    )
    segment_kind: Mapped[str] = key("prefill_target, decode_proposal, ...")
    latency_ms: Mapped[float] = value()


class DsparkSegmentPrefill(_DsparkRun, CollectionRow):
    """One segment of a prefill call of the DSpark worker."""

    __row__ = "dspark_segment_prefill"
    __collections__ = ("deepseek-v4.1-flash/dspark_segments",)
    __derive__ = False


class DsparkSegmentDecode(_DsparkRun, CollectionRow):
    """One segment of a decode call of the DSpark worker, with the facts only a decode call has."""

    __row__ = "dspark_segment_decode"
    __collections__ = ("deepseek-v4.1-flash/dspark_segments",)
    __derive__ = False

    target_seq_len_upper_bound: Mapped[int]
    buffer_capacity: Mapped[int]
    buffer_device_matches: Mapped[int] = mapped_column(doc="0 / 1")
    capture_size: Mapped[int] = mapped_column(doc="batch size of the replayed graphs")
    target_attention_variant: Mapped[str] = mapped_column(
        doc="attention variant of the replayed target graph"
    )
    verify_plan_cpu_max_seq_len: Mapped[Optional[int]] = mapped_column(
        doc="NULL when the scheduler keeps no host copy of the sequence lengths"
    )


_RUN_COLUMNS = (
    "tp_size",
    "request_pool_capacity",
    "sampler_capacity",
    "padding_disabled",
    "has_cpu_seq_lens",
    "acceptance_law",
    "supports_source_work",
)
_DECODE_COLUMNS = (
    "target_seq_len_upper_bound",
    "buffer_capacity",
    "buffer_device_matches",
    "capture_size",
    "target_attention_variant",
    "verify_plan_cpu_max_seq_len",
)


def _segment_view(phase: str) -> str:
    decode = phase == "decode"
    name = f"collection_dspark_segment_{phase}"
    return (
        f"CREATE VIEW {name} AS\n"
        f"SELECT g.run_id, m.model_path, {', '.join('r.' + c for c in _RUN_COLUMNS)},\n"
        "       (SELECT json_group_array(capture_size) FROM (SELECT capture_size FROM dspark_run_capture c\n"
        "         WHERE c.run_id = g.run_id ORDER BY capture_size)) AS capture_sizes,\n"
        "       g.point,\n"
        "       (SELECT json_group_array(json_array(prefix_len, extend_len, max_new_tokens))\n"
        "          FROM (SELECT prefix_len, extend_len, max_new_tokens FROM dspark_work_request q\n"
        "                 WHERE q.run_id = g.run_id AND q.point = g.point ORDER BY position)) AS requests,\n"
        + (
            f"       {', '.join('d.' + c for c in _DECODE_COLUMNS)},\n"
            if decode
            else ""
        )
        + "       g.segment_kind, g.latency_ms\n"
        "FROM dspark_work_segment g\n"
        "JOIN dspark_work w USING (run_id, point)\n"
        + ("JOIN dspark_work_decode d USING (run_id, point)\n" if decode else "")
        + "JOIN dspark_run r USING (run_id)\n"
        "JOIN run_model m USING (run_id)\n"
        f"WHERE w.phase = '{phase}'"
    )


# The JSON arrays a segment row repeats, as SQLite builds them from the stored rows.
_STORED_CAPTURES = (
    "(SELECT json_group_array(capture_size) FROM (SELECT capture_size FROM dspark_run_capture\n"
    "       WHERE run_id = NEW.run_id ORDER BY capture_size))"
)
_STORED_REQUESTS = (
    "(SELECT json_group_array(json_array(prefix_len, extend_len, max_new_tokens))\n"
    "       FROM (SELECT prefix_len, extend_len, max_new_tokens FROM dspark_work_request\n"
    "              WHERE run_id = NEW.run_id AND point = NEW.point ORDER BY position))"
)


def _segment_trigger(phase: str) -> str:
    """Return the trigger that splits one segment row into the tables of its run and work.

    The first row of a run stores the engine set-up and the captured sizes, and the first
    row of a work its requests (and decode facts); every later row must repeat them.
    """
    decode = phase == "decode"
    name = f"collection_dspark_segment_{phase}"
    run, work = ["run_id"], ["run_id", "point"]
    steps = [
        f"SELECT RAISE(ABORT, '{name}: a row needs its requests and captured sizes')\n"
        "   WHERE NEW.requests IS NULL OR json_array_length(NEW.requests) = 0\n"
        "      OR NEW.capture_sizes IS NULL OR json_array_length(NEW.capture_sizes) = 0;",
        insert_once("run_model", run, ["model_path"]),
        same_or_abort(name, "run_model", ["run_id", "model_path"], MODEL_DIFFERS),
        insert_once("dspark_run", run, list(_RUN_COLUMNS)),
        same_or_abort(name, "dspark_run", [*run, *_RUN_COLUMNS], RUN_DIFFERS),
        "INSERT INTO dspark_run_capture (run_id, capture_size)\n"
        "  SELECT NEW.run_id, value FROM json_each(NEW.capture_sizes)\n"
        "   WHERE NOT EXISTS (SELECT 1 FROM dspark_run_capture WHERE run_id = NEW.run_id);",
        f"SELECT RAISE(ABORT, '{name}: captured sizes differ within one run')\n"
        f"   WHERE {_STORED_CAPTURES}\n"
        "      IS NOT (SELECT json_group_array(value) FROM\n"
        "               (SELECT value FROM json_each(NEW.capture_sizes) ORDER BY value));",
        "INSERT INTO dspark_work (run_id, point, phase)\n"
        f"  SELECT NEW.run_id, NEW.point, '{phase}' WHERE NOT EXISTS\n"
        "    (SELECT 1 FROM dspark_work WHERE run_id = NEW.run_id AND point = NEW.point);",
        f"SELECT RAISE(ABORT, '{name}: the work has another phase') WHERE NOT EXISTS\n"
        "    (SELECT 1 FROM dspark_work WHERE run_id = NEW.run_id AND point = NEW.point\n"
        f"       AND phase = '{phase}');",
        "INSERT INTO dspark_work_request (run_id, point, position, prefix_len, extend_len, max_new_tokens)\n"
        "  SELECT NEW.run_id, NEW.point, key, json_extract(value, '$[0]'), json_extract(value, '$[1]'),\n"
        "         json_extract(value, '$[2]') FROM json_each(NEW.requests)\n"
        "   WHERE NOT EXISTS (SELECT 1 FROM dspark_work_request\n"
        "                      WHERE run_id = NEW.run_id AND point = NEW.point);",
        f"SELECT RAISE(ABORT, '{name}: requests differ within one work')\n"
        f"   WHERE {_STORED_REQUESTS}\n"
        "      IS NOT (SELECT json_group_array(json_array(json_extract(value, '$[0]'),\n"
        "                json_extract(value, '$[1]'), json_extract(value, '$[2]')))\n"
        "                FROM json_each(NEW.requests));",
    ]
    if decode:
        steps += [
            insert_once("dspark_work_decode", work, list(_DECODE_COLUMNS)),
            same_or_abort(
                name,
                "dspark_work_decode",
                [*work, *_DECODE_COLUMNS],
                "decode facts differ within one work",
            ),
        ]
    steps.append(
        "INSERT INTO dspark_work_segment (run_id, point, segment_kind, latency_ms)\n"
        "  VALUES (NEW.run_id, NEW.point, NEW.segment_kind, NEW.latency_ms);"
    )
    return (
        f"CREATE TRIGGER {name}_insert INSTEAD OF INSERT ON {name}\nBEGIN\n  "
        + "\n  ".join(steps)
        + "\nEND"
    )


DsparkSegmentPrefill.storage = dspark_work_segment
DsparkSegmentDecode.storage = dspark_work_segment
for _cls, _phase in (
    (DsparkSegmentPrefill, "prefill"),
    (DsparkSegmentDecode, "decode"),
):
    _cls.ddl = (_segment_view(_phase), _segment_trigger(_phase))
    # A run is read as it is: every row of the runs a prediction names, with the
    # columns in the order of the view.
    _cls.prediction_columns = (
        "run_id",
        "model_path",
        *_RUN_COLUMNS,
        "capture_sizes",
        "point",
        "requests",
        *(_DECODE_COLUMNS if _phase == "decode" else ()),
        "segment_kind",
        "latency_ms",
    )

__all__ = [
    "DsparkSegmentDecode",
    "DsparkSegmentPrefill",
    "MlaRaggedExtend",
]
