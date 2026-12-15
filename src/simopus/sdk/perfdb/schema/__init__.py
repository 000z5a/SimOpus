"""The PerfDB schema: mapped classes, row classes, views.

* :mod:`~simopus.sdk.perfdb.schema.core` - metadata, the run core and calibration;
* :mod:`~simopus.sdk.perfdb.schema.registry` - the operation registry and dispatch;
* :mod:`~simopus.sdk.perfdb.schema.derive` - how a row class gives its tables and views;
* :mod:`~simopus.sdk.perfdb.schema.rows` - the row classes whose DDL is derived;
* :mod:`~simopus.sdk.perfdb.schema.vectors` - the row classes that carry a vector;
* :mod:`~simopus.sdk.perfdb.schema.ddl` - creating the schema and rendering ``schema.sql``.
"""

from simopus.sdk.perfdb.schema.core import (
    Calibration,
    Gpu,
    Invocation,
    Run,
    RunGpuCheck,
    RunModel,
    RunWorker,
    Stack,
)
from simopus.sdk.perfdb.schema.derive import (
    ROW_CLASSES,
    CollectionRow,
    key,
    model,
    run_level,
    value,
)
from simopus.sdk.perfdb.schema.registry import (
    DispatchEntry,
    DispatchSource,
    KernelSource,
    OpExecMode,
    OpFixedField,
    OpQuantAlias,
    OpSpec,
    PlanField,
)
from simopus.sdk.perfdb.schema.rows import (
    UNRECORDED,
    Allreduce,
    Attn,
    FfnBlock,
    FusedMoe,
    Gemm,
    KdaModule,
    MlaExtend,
    MlaModule,
    MoeModule,
    ServerAttnModule,
    ServerPrompt,
    TraceDecode,
)
from simopus.sdk.perfdb.schema.types import SCHEMA_VERSION
from simopus.sdk.perfdb.schema.vectors import (
    DsparkSegmentDecode,
    DsparkSegmentPrefill,
    MlaRaggedExtend,
)

__all__ = [
    "ROW_CLASSES",
    "SCHEMA_VERSION",
    "UNRECORDED",
    "Allreduce",
    "Attn",
    "Calibration",
    "CollectionRow",
    "DispatchEntry",
    "DispatchSource",
    "DsparkSegmentDecode",
    "DsparkSegmentPrefill",
    "FfnBlock",
    "FusedMoe",
    "Gemm",
    "Gpu",
    "KdaModule",
    "KernelSource",
    "MlaExtend",
    "MlaModule",
    "MlaRaggedExtend",
    "Invocation",
    "MoeModule",
    "OpExecMode",
    "OpFixedField",
    "OpQuantAlias",
    "OpSpec",
    "PlanField",
    "Run",
    "RunGpuCheck",
    "RunModel",
    "RunWorker",
    "ServerAttnModule",
    "ServerPrompt",
    "Stack",
    "TraceDecode",
    "key",
    "model",
    "run_level",
    "value",
]
