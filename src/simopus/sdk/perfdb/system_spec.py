"""SystemSpec wrapper for the hardware description of one GPU system."""

from __future__ import annotations

from typing import Any


class SystemSpec:
    """
    Accessor for static GPU/node specification (not silicon perf tables).

    Built from the description the PerfDB stores for the system; an estimate is priced on
    it. The typed accessors refuse a description that does not hold the fact they read.

    Example:
        Input (abbreviated)::

            {"gpu": {"name": "mi300x", "hbm_bandwidth_bytes_per_second": 5300000000000}}

        Usage::

            spec = SystemSpec(description)
            spec.gpu_sku       # "mi300x"
            spec.hbm_bandwidth_bytes_per_second  # 5300000000000
    """

    def __init__(self, raw: dict[str, Any]):
        self._raw = raw

    @property
    def gpu_sku(self) -> str:
        return self._raw.get("gpu", {}).get("name", "")

    def get(self, *keys: str, default=None):
        node = self._raw
        for key in keys:
            if not isinstance(node, dict):
                return default
            node = node.get(key)
        return node if node is not None else default

    def _fact(self, *keys: str) -> Any:
        # Read directly: an estimate reads the rates for every stage it prices.
        value = self._raw
        try:
            for key in keys:
                value = value[key]
        except (KeyError, TypeError):
            value = None
        if value is None:
            raise ValueError(
                f"the hardware description of {self.gpu_sku} holds no {'.'.join(keys)}"
            )
        return value

    def matrix_flops_per_second(self, dtype: str) -> int:
        """Peak dense matrix operations per second at ``dtype``: ``bf16``, ``fp8``, ``fp4`` or ``fp32``.

        Example:
            ``spec.matrix_flops_per_second("fp8")`` -> ``5000000000000000``
        """
        return self._fact("gpu", "matrix_flops_per_second", dtype)

    @property
    def vector_flops_per_second(self) -> int:
        """Peak vector operations per second of one GPU, at FP32 and at FP16.

        Example:
            MI355X: ``spec.vector_flops_per_second`` -> ``157300000000000``
        """
        return self._fact("gpu", "vector_flops_per_second")

    @property
    def hbm_bandwidth_bytes_per_second(self) -> int:
        """Peak HBM bytes per second of one GPU."""
        return self._fact("gpu", "hbm_bandwidth_bytes_per_second")

    @property
    def link_bandwidth_bytes_per_second(self) -> int:
        """Bytes per second all the links of one GPU carry in one direction.

        The link is the one ``intra_node_link`` names. A GPU receives from its peers
        no faster than this, however many they are.

        Example:
            MI355X: ``spec.link_bandwidth_bytes_per_second`` -> ``504000000000``
        """
        link = self._fact("node", "intra_node_link")
        return self._fact("node", f"{link}_gpu_bandwidth_bytes_per_second")

    @property
    def num_gpus_per_node(self) -> int:
        """GPUs the intra-node link connects."""
        return self._fact("node", "num_gpus_per_node")
