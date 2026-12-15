"""The operation registry and the dispatch contract: metadata every PerfDB carries.

An operation is known at each boundary (the collector, a UMD op-graph, a CollectPlan), and
the kernel that realizes it is selected per quantization and execution mode. Both facts
are authored once, as rows of these tables; ``simopus perfdb --init`` writes them into a
new PerfDB.

* :class:`OpSpec` (``op``) - one operation: its names, its row and how its kernel source is
  to be read;
* :class:`PlanField` (``op_field``) - one CollectPlan shape field of an operation;
* :class:`OpExecMode`, :class:`OpQuantAlias`, :class:`OpFixedField` - the execution modes a
  plan expands, the quantization names dispatch treats alike, and the filter and constants
  of the operation's rows;
* :class:`KernelSource` (``kernel_source``) - one value of ``kernel_source``: what it names
  and, when dispatch can select it, the environment that routes SGLang to it;
* :class:`DispatchEntry` (``dispatch``) and :class:`DispatchSource` (``dispatch_source``) -
  for one operation, quantization and execution mode: the kernel sources a collection
  sweeps and the one a prediction reads by default.

The database keeps the relations: a dispatch row names an existing operation and existing
kernel sources, its default source is one of the sources it sweeps, and two rows cannot
share an identity. What a foreign key cannot say is said by the triggers of
:data:`TRIGGERS`: a dispatch row selects only kernel sources of the operation's kind that
have a routing environment.

Example::

    from simopus.sdk.perfdb.op_registry import spec_by_plan_op

    spec = spec_by_plan_op("attn_prefill")
    spec.name                                             # -> "attn_prefill"
    spec.row_name                                         # -> "attn"
    [field.name for field in spec.plan_fields][:2]        # -> ["batch_size", "extend_len"]
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import Any, Optional

from sqlalchemy import (
    CheckConstraint,
    Column,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Table,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from simopus.sdk.perfdb.schema.types import TABLES, Flag, JsonText, TableBase

STRICT = {"sqlite_strict": True}

KERNEL_SOURCE_KINDS = ("operator_library", "framework_module", "profiler_component")
EXEC_MODES = ("eager", "cuda_graph")
VALUE_TYPES = ("int", "float", "str")

# The tables of this module, parents first: the metadata a new PerfDB is filled with.
REGISTRY_TABLES = (
    "kernel_source",
    "op",
    "op_field",
    "op_exec_mode",
    "op_quant_alias",
    "op_fixed_field",
    "dispatch",
    "dispatch_source",
)


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN ({', '.join(repr(value) for value in values)})"


class KernelSource(TableBase):
    """One value of ``kernel_source``: what it names and how dispatch selects it.

    ``kind`` says what the name stands for: an operator library (``aiter``), a framework
    module (``sglang``) or the label of a profiler component (``rocprof``). ``env`` is the
    environment that routes SGLang to the source during collection, ``{}`` when nothing has
    to be set; it is NULL for a source dispatch cannot select.
    """

    __tablename__ = "kernel_source"
    __table_args__ = (
        CheckConstraint(_in("kind", KERNEL_SOURCE_KINDS), name="kernel_source_kind"),
        CheckConstraint(
            "env IS NULL OR json_type(env) = 'object'", name="kernel_source_env"
        ),
        CheckConstraint(
            "kind <> 'profiler_component' OR env IS NULL",
            name="kernel_source_profiler_label",
        ),
        STRICT,
    )

    name: Mapped[str] = mapped_column(primary_key=True, doc="aiter, hipblaslt, sglang")
    kind: Mapped[str] = mapped_column(doc="what the name stands for")
    env: Mapped[Optional[dict[str, str]]] = mapped_column(
        JsonText, doc="environment that selects the source (JSON object); NULL: none"
    )


class OpSpec:
    """One operation: its name at every layer boundary, and how its rows are read.

    ``name`` is the name the collector knows the operation by and its primary key.
    ``graph_op`` is the name of its node in a UMD op-graph and ``plan_op`` its name in a
    CollectPlan and in a dispatch lookup; either is ``None`` for an operation that has no
    such name. ``row_name`` names the row class that holds the points of the operation,
    ``row_filter`` selects its rows in a row class several operations share and
    ``row_constants`` are fields every row has and does not store.

    The dispatch table selects the kernel source of an operation that has dispatch rows
    (:attr:`dispatch_routed`); ``dispatch_exempt_reason`` says why a collected operation
    has none. ``kernel_source_kind`` is what ``kernel_source`` means for the operation: an
    operator library, a framework module, or the label of a profiler component.

    The class is mapped to the table ``op`` at the end of this module. Objects a lookup
    returns are shared by the process: change the registry through
    :mod:`simopus.sdk.perfdb.store`, not by assigning to them.

    Example::

        OpSpec("gemm", graph_op="gemm", plan_op="gemm", collected=True, row_name="gemm",
               plan_fields=(PlanField("m", "int"), PlanField("quant", "str")),
               token_fields=("m",), plan_exec_modes=("eager", "cuda_graph"))
    """

    name: Mapped[str]
    graph_op: Mapped[Optional[str]]
    plan_op: Mapped[Optional[str]]
    collected: Mapped[bool]
    row_name: Mapped[Optional[str]]
    kernel_source_kind: Mapped[str]
    dispatch_exempt_reason: Mapped[str]
    dispatch_quant: Mapped[Optional[str]]
    fields: Mapped[list[PlanField]]
    exec_modes: Mapped[list[OpExecMode]]
    quant_aliases: Mapped[list[OpQuantAlias]]
    fixed_fields: Mapped[list[OpFixedField]]
    dispatch_entries: Mapped[list[DispatchEntry]]

    def __init__(
        self,
        name: str,
        graph_op: str | None = None,
        plan_op: str | None = None,
        collected: bool = False,
        row_name: str | None = None,
        row_filter: Sequence[tuple[str, Any]] = (),
        row_constants: Sequence[tuple[str, Any]] = (),
        dispatch_exempt_reason: str = "",
        plan_fields: Sequence[PlanField] = (),
        token_fields: Sequence[str] = (),
        dispatch_quant: str | None = None,
        dispatch_quant_aliases: Sequence[tuple[str, str]] = (),
        plan_exec_modes: Sequence[str] = (),
        kernel_source_kind: str = "operator_library",
    ) -> None:
        self.name = name
        self.graph_op = graph_op
        self.plan_op = plan_op
        self.collected = collected
        self.row_name = row_name
        self.kernel_source_kind = kernel_source_kind
        self.dispatch_exempt_reason = dispatch_exempt_reason
        self.dispatch_quant = dispatch_quant
        unknown = set(token_fields) - {field.name for field in plan_fields}
        if unknown:
            raise ValueError(
                f"OpSpec {name!r}: token fields are not plan fields: {sorted(unknown)}"
            )
        self.fields = [
            PlanField(
                field.name,
                field.value_type,
                required=field.required,
                default_value=field.default_value,
                override_value=field.override_value,
                in_query_key=field.in_query_key,
                in_identity=field.in_identity,
                in_token_count=field.name in token_fields,
                position=position,
            )
            for position, field in enumerate(plan_fields)
        ]
        self.exec_modes = [
            OpExecMode(position=position, exec_mode=mode)
            for position, mode in enumerate(plan_exec_modes)
        ]
        self.quant_aliases = [
            OpQuantAlias(position=position, quant=quant, dispatch_quant=target)
            for position, (quant, target) in enumerate(dispatch_quant_aliases)
        ]
        self.fixed_fields = [
            OpFixedField(role=role, position=position, name=field, value=value)
            for role, pairs in (
                ("filter", row_filter),
                ("constant", row_constants),
            )
            for position, (field, value) in enumerate(pairs)
        ]

    def replace(self, **changes: Any) -> OpSpec:
        """Return a new operation like this one, with ``changes`` to the constructor's
        arguments; store it with ``simopus.sdk.perfdb.store.put_operation``.

        Example:
            ``spec_by_plan_op("gemm").replace(plan_exec_modes=("eager",))``
        """
        values: dict[str, Any] = {
            "name": self.name,
            "graph_op": self.graph_op,
            "plan_op": self.plan_op,
            "collected": self.collected,
            "row_name": self.row_name,
            "row_filter": self.row_filter,
            "row_constants": self.row_constants,
            "dispatch_exempt_reason": self.dispatch_exempt_reason,
            "plan_fields": self.plan_fields,
            "token_fields": self.token_fields,
            "dispatch_quant": self.dispatch_quant,
            "dispatch_quant_aliases": self.dispatch_quant_aliases,
            "plan_exec_modes": self.plan_exec_modes,
            "kernel_source_kind": self.kernel_source_kind,
        }
        unknown = sorted(set(changes) - set(values))
        if unknown:
            raise TypeError(f"OpSpec has no field {unknown}")
        values.update(changes)
        return OpSpec(**values)

    @cached_property
    def plan_fields(self) -> tuple[PlanField, ...]:
        """Typed CollectPlan shape fields, in plan order."""
        return tuple(self.fields)

    @cached_property
    def token_fields(self) -> tuple[str, ...]:
        """Plan fields whose product is the token count of a shape."""
        return tuple(field.name for field in self.fields if field.in_token_count)

    @cached_property
    def plan_exec_modes(self) -> tuple[str, ...]:
        """Execution modes a generated plan expands a shape into; ``()`` for none."""
        return tuple(mode.exec_mode for mode in self.exec_modes)

    @cached_property
    def dispatch_quant_aliases(self) -> tuple[tuple[str, str], ...]:
        """``(quant, dispatch quant)`` pairs dispatch treats alike."""
        return tuple(
            (alias.quant, alias.dispatch_quant) for alias in self.quant_aliases
        )

    @cached_property
    def row_filter(self) -> tuple[tuple[str, Any], ...]:
        """``(column, value)`` pairs that select the operation's rows in ``row_name``."""
        return tuple(
            (field.name, field.value)
            for field in self.fixed_fields
            if field.role == "filter"
        )

    @cached_property
    def row_constants(self) -> tuple[tuple[str, Any], ...]:
        """``(field, value)`` pairs every row of the operation has and does not store."""
        return tuple(
            (field.name, field.value)
            for field in self.fixed_fields
            if field.role == "constant"
        )

    @cached_property
    def dispatch_routed(self) -> bool:
        """Whether the dispatch table selects this operation's ``kernel_source``."""
        return bool(self.dispatch_entries)

    def normalize_plan_shape(self, shape: Mapping[str, Any]) -> dict[str, Any]:
        """Coerce known plan fields and apply canonical collector overrides."""
        normalized = dict(shape)
        for field in self.plan_fields:
            if field.name in shape and shape[field.name] not in (None, ""):
                value = field.coerce(
                    shape[field.name], origin=f"{self.plan_op} plan shape"
                )
            elif not field.required:
                if field.default_value is None:
                    continue
                value = field.coerce(
                    field.default_value, origin=f"{self.plan_op} plan default"
                )
            else:
                raise ValueError(
                    f"{self.plan_op} plan shape missing field {field.name!r}"
                )
            normalized[field.name] = (
                field.override_value if field.override_value is not None else value
            )
        return normalized

    def plan_identity(self, shape: Mapping[str, Any]) -> dict[str, Any]:
        normalized = self.normalize_plan_shape(shape)
        return {
            field.name: normalized[field.name]
            for field in self.plan_fields
            if field.in_identity and normalized.get(field.name) is not None
        }

    @cached_property
    def plan_key_fields(self) -> tuple[str, ...]:
        """Persisted plan fields participating in exact coverage."""
        return tuple(field.name for field in self.plan_fields if field.in_identity)

    @cached_property
    def query_key_fields(self) -> tuple[str, ...]:
        """Runtime lookup fields; always a subset of :attr:`plan_key_fields`."""
        return tuple(
            field.name
            for field in self.plan_fields
            if field.in_identity and field.in_query_key
        )

    def token_count(self, shape: Mapping[str, Any]) -> int | None:
        if not self.token_fields:
            return None
        normalized = self.normalize_plan_shape(shape)
        count = 1
        for name in self.token_fields:
            count *= int(normalized[name])
        return count

    def resolve_dispatch_quant(self, quant: str | None) -> str:
        """Return the canonical dispatch-table quant for collect and predict."""
        if self.dispatch_quant is not None:
            return self.dispatch_quant
        value = quant or ""
        return dict(self.dispatch_quant_aliases).get(value, value)

    def __repr__(self) -> str:
        return f"OpSpec({self.name!r})"


class PlanField(TableBase):
    """One CollectPlan shape field of an operation.

    A field has one name: in the plan, in a stored row and in the table column.
    ``in_identity`` is 0 for a field that only steers collection and identifies no measured
    point. ``in_query_key`` says whether a prediction keys its lookup on the field.
    ``in_token_count`` marks a field that multiplies into the token count of a shape.
    """

    __tablename__ = "op_field"
    __table_args__ = (
        UniqueConstraint("op", "name"),
        CheckConstraint(_in("value_type", VALUE_TYPES), name="op_field_value_type"),
        CheckConstraint(
            "required IN (0, 1) AND in_query_key IN (0, 1) AND in_identity IN (0, 1) "
            "AND in_token_count IN (0, 1)",
            name="op_field_flags",
        ),
        CheckConstraint(
            "required = 0 OR default_value IS NULL",
            name="op_field_required_has_no_default",
        ),
        CheckConstraint(
            "in_query_key = 0 OR in_identity = 1", name="op_field_query_key_is_identity"
        ),
        CheckConstraint(
            "default_value IS NULL OR json_valid(default_value)",
            name="op_field_default_value",
        ),
        CheckConstraint(
            "override_value IS NULL OR json_valid(override_value)",
            name="op_field_override_value",
        ),
        STRICT,
    )

    op: Mapped[str] = mapped_column(ForeignKey("op.name"), primary_key=True)
    position: Mapped[int] = mapped_column(
        primary_key=True, doc="order of the field in the plan shape"
    )
    name: Mapped[str] = mapped_column(doc="field name, e.g. batch_size")
    value_type: Mapped[str] = mapped_column(doc="int, float or str")
    required: Mapped[bool] = mapped_column(Flag)
    default_value: Mapped[Any] = mapped_column(
        JsonText, nullable=True, doc="value of an absent optional field (JSON)"
    )
    override_value: Mapped[Any] = mapped_column(
        JsonText, nullable=True, doc="value the plan always carries (JSON)"
    )
    in_query_key: Mapped[bool] = mapped_column(Flag)
    in_identity: Mapped[bool] = mapped_column(Flag)
    in_token_count: Mapped[bool] = mapped_column(
        Flag, doc="1: the field multiplies into the token count"
    )

    def __init__(
        self,
        name: str,
        value_type: str,
        required: bool = True,
        default_value: Any = None,
        override_value: Any = None,
        in_query_key: bool = True,
        in_identity: bool = True,
        *,
        in_token_count: bool = False,
        position: int | None = None,
    ) -> None:
        self.name = name
        self.value_type = value_type
        self.required = required
        self.default_value = default_value
        self.override_value = override_value
        self.in_query_key = in_query_key
        self.in_identity = in_identity
        self.in_token_count = in_token_count
        if position is not None:
            self.position = position

    def coerce(self, value: Any, *, origin: str) -> int | float | str:
        try:
            if self.value_type == "int":
                if isinstance(value, bool) or (
                    isinstance(value, float) and not value.is_integer()
                ):
                    raise ValueError
                return int(value)
            if self.value_type == "float":
                if isinstance(value, bool):
                    raise ValueError
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError
                return number
            if isinstance(value, bool):
                raise ValueError
            text_value = str(value)
            if not text_value:
                raise ValueError
            return text_value
        except (TypeError, ValueError):
            raise ValueError(
                f"{origin} field {self.name!r} must be {self.value_type}, got {value!r}"
            ) from None

    def __repr__(self) -> str:
        return f"PlanField({self.name!r}, {self.value_type!r})"


class OpExecMode(TableBase):
    """One execution mode a generated plan expands a shape of the operation into."""

    __tablename__ = "op_exec_mode"
    __table_args__ = (
        UniqueConstraint("op", "exec_mode"),
        CheckConstraint(_in("exec_mode", EXEC_MODES), name="op_exec_mode_value"),
        STRICT,
    )

    op: Mapped[str] = mapped_column(ForeignKey("op.name"), primary_key=True)
    position: Mapped[int] = mapped_column(primary_key=True)
    exec_mode: Mapped[str] = mapped_column(doc="eager or cuda_graph")


class OpQuantAlias(TableBase):
    """A quantization name whose dispatch rows are those of another name."""

    __tablename__ = "op_quant_alias"
    __table_args__ = (UniqueConstraint("op", "position"), STRICT)

    op: Mapped[str] = mapped_column(ForeignKey("op.name"), primary_key=True)
    quant: Mapped[str] = mapped_column(primary_key=True, doc="e.g. fp8_block")
    position: Mapped[int]
    dispatch_quant: Mapped[str] = mapped_column(doc="the name dispatch rows use")


class OpFixedField(TableBase):
    """A field of the operation's rows that is fixed: a filter of a shared row class, or a constant.

    A ``filter`` selects the operation's rows in a row class that holds those of several operations
    (``layer_group = 'c128'``). A ``constant`` is a field every row of the operation has and
    the rows do not store (``kernel_source = 'aiter'``).
    """

    __tablename__ = "op_fixed_field"
    __table_args__ = (
        UniqueConstraint("op", "role", "name"),
        CheckConstraint("role IN ('filter', 'constant')", name="op_fixed_field_role"),
        CheckConstraint("json_valid(value)", name="op_fixed_field_value"),
        STRICT,
    )

    op: Mapped[str] = mapped_column(ForeignKey("op.name"), primary_key=True)
    role: Mapped[str] = mapped_column(primary_key=True, doc="filter or constant")
    position: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(doc="column or field name")
    value: Mapped[Any] = mapped_column(JsonText, doc="its value (JSON)")


class DispatchEntry(TableBase):
    """The kernel sources of one operation at one quantization.

    ``exec_mode`` is NULL for a row that answers every execution mode; a row with an
    explicit mode answers that mode only and takes precedence. ``default_kernel_source``
    is one of the row's :attr:`collect_kernel_sources`: the foreign key to
    ``dispatch_source`` is checked when the transaction commits, so a row without sources
    cannot be stored.
    """

    __tablename__ = "dispatch"
    __table_args__ = (
        ForeignKeyConstraint(
            ["dispatch_id", "default_kernel_source"],
            ["dispatch_source.dispatch_id", "dispatch_source.kernel_source"],
            name="dispatch_default_is_collected",
            deferrable=True,
            initially="DEFERRED",
            use_alter=True,
        ),
        CheckConstraint(
            "exec_mode IS NULL OR " + _in("exec_mode", EXEC_MODES),
            name="dispatch_exec_mode",
        ),
        Index(
            "ux_dispatch_identity",
            "op",
            "quant",
            text("coalesce(exec_mode, '')"),
            unique=True,
        ),
        STRICT,
    )

    # The key is also a member of the foreign key to its default source, so the database
    # is told explicitly to number the rows.
    dispatch_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    op: Mapped[str] = mapped_column(
        ForeignKey("op.name"), doc="registry name of the operation"
    )
    quant: Mapped[str] = mapped_column(doc="quantization, e.g. fp8")
    exec_mode: Mapped[Optional[str]] = mapped_column(
        doc="eager or cuda_graph; NULL: every mode"
    )
    default_kernel_source: Mapped[str] = mapped_column(
        doc="the source a prediction reads by default"
    )

    spec: Mapped[OpSpec] = relationship(lambda: OpSpec, viewonly=True)
    sources: Mapped[list[DispatchSource]] = relationship(
        order_by="DispatchSource.position",
        cascade="all, delete-orphan",
        foreign_keys="DispatchSource.dispatch_id",
    )

    @cached_property
    def plan_op(self) -> str:
        """The plan name of the operation."""
        return str(self.spec.plan_op)

    @cached_property
    def collect_kernel_sources(self) -> tuple[str, ...]:
        """The kernel sources a collection sweeps, in order."""
        return tuple(source.kernel_source for source in self.sources)

    def __repr__(self) -> str:
        return f"DispatchEntry({self.op!r}, {self.quant!r}, {self.exec_mode!r})"


class DispatchSource(TableBase):
    """One kernel source a collection sweeps for a dispatch row."""

    __tablename__ = "dispatch_source"
    __table_args__ = (UniqueConstraint("dispatch_id", "kernel_source"), STRICT)

    dispatch_id: Mapped[int] = mapped_column(
        ForeignKey("dispatch.dispatch_id"), primary_key=True
    )
    position: Mapped[int] = mapped_column(primary_key=True)
    kernel_source: Mapped[str] = mapped_column(ForeignKey("kernel_source.name"))


op = Table(
    "op",
    TABLES,
    Column("name", Text, primary_key=True, doc="collector name, e.g. attn_prefill"),
    Column("graph_op", Text, unique=True, doc="UMD op-graph name"),
    Column("plan_op", Text, unique=True, doc="CollectPlan and dispatch name"),
    Column(
        "collected", Flag, nullable=False, doc="1: a Collection measures the operation"
    ),
    Column("row_name", Text, doc="row class that holds its points, e.g. gemm"),
    Column(
        "kernel_source_kind",
        Text,
        nullable=False,
        doc="what kernel_source means for the operation",
    ),
    Column(
        "dispatch_exempt_reason",
        Text,
        nullable=False,
        doc="why a collected operation has no dispatch row",
    ),
    Column(
        "dispatch_quant",
        Text,
        doc="the one quantization its dispatch rows are keyed by",
    ),
    CheckConstraint("collected IN (0, 1)", name="op_collected"),
    CheckConstraint(
        _in("kernel_source_kind", KERNEL_SOURCE_KINDS),
        name="op_kernel_source_kind",
    ),
    CheckConstraint("row_name IS NULL OR collected = 1", name="op_rows_are_collected"),
    CheckConstraint(
        "kernel_source_kind <> 'profiler_component' OR "
        "(collected = 1 AND row_name IS NOT NULL AND dispatch_exempt_reason <> '')",
        name="op_profiler_component",
    ),
    sqlite_strict=True,
)

TableBase.registry.map_imperatively(
    OpSpec,
    op,
    properties={
        "fields": relationship(
            PlanField, order_by=PlanField.position, cascade="all, delete-orphan"
        ),
        "exec_modes": relationship(
            OpExecMode,
            order_by=OpExecMode.position,
            cascade="all, delete-orphan",
        ),
        "quant_aliases": relationship(
            OpQuantAlias,
            order_by=OpQuantAlias.position,
            cascade="all, delete-orphan",
        ),
        "fixed_fields": relationship(
            OpFixedField,
            order_by=(OpFixedField.role, OpFixedField.position),
            cascade="all, delete-orphan",
        ),
        "dispatch_entries": relationship(
            DispatchEntry, order_by=DispatchEntry.dispatch_id, viewonly=True
        ),
    },
)


def _abort(message: str, condition: str) -> str:
    return f"SELECT RAISE(ABORT, '{message}') WHERE {condition};"


_SOURCE_KIND = "(SELECT kind FROM kernel_source WHERE name = {source})"
_SOURCE_ENV = "(SELECT env FROM kernel_source WHERE name = {source})"
_OPERATION_KIND = (
    "(SELECT op.kernel_source_kind FROM dispatch "
    "JOIN op ON op.name = dispatch.op "
    "WHERE dispatch.dispatch_id = {dispatch})"
)
_UNROUTABLE = "dispatch selects a kernel source that has no routing environment"
_OTHER_KIND = "dispatch selects a kernel source of another kind than the operation"


def _selection_trigger(event: str) -> str:
    """A dispatch row selects sources of the operation's kind that have an environment."""
    source = _SOURCE_KIND.format(source="NEW.kernel_source")
    operation = _OPERATION_KIND.format(dispatch="NEW.dispatch_id")
    return (
        f"CREATE TRIGGER dispatch_source_{event.split()[0].lower()} "
        f"BEFORE {event} ON dispatch_source\nBEGIN\n  "
        + _abort(
            _UNROUTABLE,
            _SOURCE_ENV.format(source="NEW.kernel_source") + " IS NULL",
        )
        + "\n  "
        + _abort(_OTHER_KIND, f"{source} IS NOT {operation}")
        + "\nEND"
    )


# What a foreign key cannot say. The first two guard the rows of ``dispatch_source``; the
# others keep a selected kernel source and a dispatched operation as they were selected.
TRIGGERS = (
    _selection_trigger("INSERT"),
    _selection_trigger("UPDATE"),
    "CREATE TRIGGER kernel_source_update BEFORE UPDATE OF kind, env ON kernel_source\n"
    "WHEN EXISTS (SELECT 1 FROM dispatch_source WHERE kernel_source = OLD.name)\n"
    "BEGIN\n  "
    + _abort(_UNROUTABLE, "NEW.env IS NULL")
    + "\n  "
    + _abort(_OTHER_KIND, "NEW.kind IS NOT OLD.kind")
    + "\nEND",
    "CREATE TRIGGER op_update BEFORE UPDATE OF kernel_source_kind ON op\n"
    "WHEN EXISTS (SELECT 1 FROM dispatch WHERE op = OLD.name)\n"
    "BEGIN\n  "
    + _abort(_OTHER_KIND, "NEW.kernel_source_kind IS NOT OLD.kernel_source_kind")
    + "\nEND",
    "CREATE TRIGGER dispatch_update BEFORE UPDATE OF op ON dispatch\n"
    "BEGIN\n  "
    + _abort(
        _OTHER_KIND,
        "(SELECT kernel_source_kind FROM op WHERE name = NEW.op) "
        "IS NOT "
        "(SELECT kernel_source_kind FROM op WHERE name = OLD.op)",
    )
    + "\nEND",
)


__all__ = [
    "EXEC_MODES",
    "KERNEL_SOURCE_KINDS",
    "REGISTRY_TABLES",
    "TRIGGERS",
    "VALUE_TYPES",
    "DispatchEntry",
    "DispatchSource",
    "KernelSource",
    "OpExecMode",
    "OpFixedField",
    "OpQuantAlias",
    "OpSpec",
    "PlanField",
]
