"""What a server does with a prompt before its scheduler sees the request."""

from __future__ import annotations

from typing import ClassVar

from simopus.sdk.estimator.operations.base import Operation
from simopus.sdk.estimator.results.recorder import linear_axis, linear_resolution
from simopus.sdk.perfdb.database import PerfDB
from simopus.sdk.estimator.operations.interpolation import (
    bracket_1d_linear,
    interp_1d_linear,
)
from simopus.sdk.perfdb.op_registry import spec_by_plan_op, validate_kernel_source
from simopus.sdk.estimator.results.performance_result import PerformanceResult

OP = "server_prompt"


class ServerPrompt(Operation):
    """The time a server needs for prompts before its scheduler has their requests.

    ``batch_size`` prompts of ``seq_len`` tokens are in handling at once.
    ``kernel_source`` is how they reach the server (``sglang_chat`` or
    ``sglang_generate``) and ``model_path`` names their tokenizer.

    A stored point costs its row. Another point is interpolated linearly along
    ``seq_len`` among the rows of each stored batch size, and then along ``batch_size``.
    Outside the stored values of a coordinate the nearest stored value answers, and the
    query is ``extrapolated``.

    Example:
        ``ServerPrompt("prompt", model_path="deepseek-ai/DeepSeek-V4.1-Flash",
        kernel_source="sglang_chat", batch_size=3, seq_len=20000).query(db)``
    """

    _data_cache: ClassVar[dict] = {}

    def __init__(
        self,
        name: str,
        *,
        model_path: str,
        kernel_source: str,
        batch_size: int,
        seq_len: int,
    ) -> None:
        super().__init__(name)
        self.model_path = model_path
        self.kernel_source = kernel_source
        self.batch_size = batch_size
        self.seq_len = seq_len

    @classmethod
    def load_data(cls, database: PerfDB) -> None:
        key = cls._cache_key(database)
        if key in cls._data_cache:
            return
        # The latency of a point by kernel source, batch size and prompt length.
        points: dict[str, dict[int, dict[int, float]]] = {}
        for row in database.read_rows(OP) or ():
            lengths = points.setdefault(row["kernel_source"], {}).setdefault(
                row["batch_size"], {}
            )
            lengths[row["seq_len"]] = row["latency_ms"]
        cls._data_cache[key] = points

    def query(self, database: PerfDB) -> PerformanceResult:
        """Return the cost of the prompts.

        Raises:
            ValueError: ``kernel_source`` is no way a prompt reaches an SGLang server.
            PerfDataNotAvailableError: the runs hold no prompt of the model that reached
                the server this way.
        """
        validate_kernel_source(
            self.kernel_source,
            spec=spec_by_plan_op(OP),
            backend=database.stack["framework"],
        )
        rows = database.model_rows(self.model_path)
        type(self).load_data(rows)
        by_batch = self._data_cache[self._cache_key(rows)].get(self.kernel_source)
        if not by_batch:
            raise database.perf_data_not_available(
                OP, f"no prompt of {self.model_path} reached it as {self.kernel_source}"
            )
        at_length = {
            batch: interp_1d_linear(sorted(lengths), lengths, self.seq_len)
            for batch, lengths in by_batch.items()
        }
        batch_axis = linear_axis(
            "batch_size",
            self.batch_size,
            *bracket_1d_linear(sorted(at_length), self.batch_size),
        )
        axes = (
            *(
                linear_axis(
                    f"seq_len@batch={batch}",
                    self.seq_len,
                    *bracket_1d_linear(sorted(by_batch[batch]), self.seq_len),
                )
                for batch in dict.fromkeys((batch_axis["lower"], batch_axis["upper"]))
            ),
            batch_axis,
        )
        key = {
            "model_path": self.model_path,
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
        }
        return self._record_query(
            PerformanceResult(
                interp_1d_linear(sorted(at_length), at_length, self.batch_size),
                source="silicon",
            ),
            component=OP,
            requested_key=key,
            resolved_key=key,
            kernel_source=self.kernel_source,
            resolution=linear_resolution(axes),
            axes=axes,
        )
