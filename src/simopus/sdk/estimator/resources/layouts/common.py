"""Pure structural decoder inventories, independent of performance geometry.

These tensors describe logical loaded storage. Runtime coefficients describe a
single-layer transient peak; backend-specific workspace, repacking, rotary caches,
and optional draft/MTP modules still require separately declared reserve.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from simopus.sdk.estimator.resources.contracts import (
    CacheAllocation,
    ResourceError,
    ResourceTensor,
    ResourceTopology,
    RuntimeAllocation,
    TensorPlacement,
    TensorStorage,
)


def _unsupported(reason: str, **details: Any) -> ResourceError:
    return ResourceError(
        "unsupported_model_resources", reason, reason=reason, **details
    )


def _integer(
    config: Mapping[str, Any], key: str, *, default: Any = None, minimum: int = 1
) -> int:
    value = config.get(key, default)
    if type(value) is not int or value < minimum:
        raise ResourceError(
            "invalid_model_config", f"{key} must be an integer >= {minimum}", field=key
        )
    return value


def _boolean(config: Mapping[str, Any], key: str, default: bool = False) -> bool:
    value = config.get(key, default)
    if type(value) is not bool:
        raise ResourceError("invalid_model_config", f"{key} must be boolean", field=key)
    return value


def _divide(value: int, divisor: int, field: str) -> int:
    if value % divisor:
        raise _unsupported(
            "tensor dimension is not divisible by its placement width",
            field=field,
            dimension=value,
            width=divisor,
        )
    return value // divisor


def canonical_dtype(value: Any, *, cache: bool = False) -> str:
    if not isinstance(value, str):
        raise ResourceError(
            "invalid_model_config", "storage dtype must be explicit", dtype=value
        )
    name = value.removeprefix("torch.").lower()
    name = {
        "bf16": "bfloat16",
        "fp16": "float16",
        "fp32": "float32",
        "fp8": "float8_e4m3fn",
        "fp8_e4m3": "float8_e4m3fn",
        "fp8_e5m2": "float8_e5m2",
    }.get(name, name)
    supported = {"bfloat16", "float16", "float32"}
    if cache:
        supported |= {"float8_e4m3fn", "float8_e5m2"}
    if name not in supported:
        raise _unsupported("unsupported decoder storage dtype", dtype=name)
    return name


def _padded_vocab(rows: int, tp_size: int) -> int:
    """Return the rows of a vocab-parallel table as its ranks store them.

    This matches ordinary vocab-parallel storage padding, not a rounded parameter
    total: padding belongs to local placement, not canonical HF geometry.

    Example: ``_padded_vocab(248320, 8)`` -> ``248320``; ``_padded_vocab(100, 3)``
    -> ``192``
    """
    padding = 64
    padded = (rows + padding - 1) // padding * padding
    if padded % tp_size:
        padding *= tp_size
        padded = (rows + padding - 1) // padding * padding
    return padded


class _Inventory:
    def __init__(
        self,
        config: Mapping[str, Any],
        topology: ResourceTopology,
        *,
        checkpoint_module_prefix: str = "model",
    ):
        self.config = config
        self.topology = topology
        self.layers = _integer(config, "num_hidden_layers")
        self.hidden = _integer(config, "hidden_size")
        self.vocab = _integer(config, "vocab_size")
        self.logits_width = 0
        if topology.pp_size > self.layers:
            raise _unsupported(
                "pipeline stages without decoder layers are not supported"
            )
        dtype_value = config.get("torch_dtype", config.get("dtype"))
        dtype = canonical_dtype(dtype_value)
        from simopus.sdk.estimator.resources.storage import StorageResolver

        self.resolver = StorageResolver(
            config, dtype, checkpoint_module_prefix=checkpoint_module_prefix
        )
        self.plain, self.linear_storage = self.resolver.plain, self.resolver.default
        self.tensors: list[ResourceTensor] = []
        self.layer_counts = [0] * topology.pp_size
        for layer in range(self.layers):
            self.layer_counts[self.stage(layer)] += 1

    def stage(self, layer: int) -> int:
        base, remainder = divmod(self.layers, self.topology.pp_size)
        end = 0
        for stage in range(self.topology.pp_size):
            end += base + (stage >= self.topology.pp_size - remainder)
            if layer < end:
                return stage
        raise AssertionError("unassigned decoder layer")

    def add(
        self,
        name: str,
        role: str,
        shape: tuple[int, ...],
        stage: int,
        *,
        local_shape: tuple[int, ...] | None = None,
        storage: TensorStorage | None = None,
        alias: str | None = None,
    ) -> None:
        local = shape if local_shape is None else local_shape
        placements = tuple(
            TensorPlacement(stage * self.topology.tp_size + rank, rank, stage, local)
            for rank in range(self.topology.tp_size)
        )
        self.tensors.append(
            ResourceTensor(name, role, shape, storage or self.plain, placements, alias)
        )

    def linear(
        self,
        name: str,
        shape: tuple[int, int],
        stage: int,
        *,
        axis: int | None = None,
        width: int | None = None,
        storage: TensorStorage | None = None,
    ) -> None:
        local = list(shape)
        if axis is not None:
            local[axis] = _divide(local[axis], width or self.topology.tp_size, name)
        self.add(
            name + ".weight",
            "linear_weight",
            shape,
            stage,
            local_shape=tuple(local),
            storage=storage or self.storage_for(name),
        )

    def ends(self, *, final_norm: bool = True) -> None:
        """Add the embedding, the output head and, with ``final_norm``, the final norm."""
        padded = _padded_vocab(self.vocab, self.topology.tp_size)
        self.logits_width = padded
        local = (_divide(padded, self.topology.tp_size, "vocab_size"), self.hidden)
        alias = (
            "tied_embedding" if _boolean(self.config, "tie_word_embeddings") else None
        )
        self.add(
            "model.embed_tokens.weight",
            "embedding",
            (self.vocab, self.hidden),
            0,
            local_shape=local,
            alias=alias,
        )
        self.add(
            "lm_head.weight",
            "output_head",
            (self.vocab, self.hidden),
            self.topology.pp_size - 1,
            local_shape=local,
            alias=alias,
        )
        if final_norm:
            self.add(
                "model.norm.weight",
                "normalization",
                (self.hidden,),
                self.topology.pp_size - 1,
            )

    def norms(self, prefix: str, stage: int) -> None:
        for name in ("input_layernorm", "post_attention_layernorm"):
            self.add(f"{prefix}.{name}.weight", "normalization", (self.hidden,), stage)

    def storage_for(self, name: str) -> TensorStorage:
        return self.resolver.for_module(name.removesuffix(".weight"))

    def ffn(
        self,
        prefix: str,
        intermediate: int,
        stage: int,
        *,
        width: int | None = None,
        hidden: int | None = None,
        storage: TensorStorage | None = None,
    ) -> None:
        hidden = self.hidden if hidden is None else hidden
        for name in ("gate_proj", "up_proj"):
            self.linear(
                f"{prefix}.{name}",
                (intermediate, hidden),
                stage,
                axis=0,
                width=width,
                storage=storage,
            )
        self.linear(
            f"{prefix}.down_proj",
            (hidden, intermediate),
            stage,
            axis=1,
            width=width,
            storage=storage,
        )

    def experts(
        self,
        prefix: str,
        hidden: int,
        intermediate: int,
        experts: int,
        stage: int,
        *,
        storage: TensorStorage | None = None,
    ) -> None:
        count = _divide(experts, self.topology.ep_size, "num_experts")
        local_inter = _divide(
            intermediate,
            self.topology.tp_size // self.topology.ep_size,
            "moe_intermediate_size",
        )
        for projection, shape, local in (
            (
                "gate_proj",
                (experts, intermediate, hidden),
                (count, local_inter, hidden),
            ),
            ("up_proj", (experts, intermediate, hidden), (count, local_inter, hidden)),
            (
                "down_proj",
                (experts, hidden, intermediate),
                (count, hidden, local_inter),
            ),
        ):
            self.add(
                f"{prefix}.{projection}.weight",
                "expert_weight",
                shape,
                stage,
                local_shape=local,
                storage=storage
                if storage is not None and not self.resolver.excludes(prefix)
                else self.resolver.for_experts(prefix, projection, experts),
            )


def _hc(inv: _Inventory, prefix: str, stage: int, mult: int) -> None:
    """Add the FP32 hyper-connection (mHC) mixing parameters of one decoder layer."""
    mix = mult * (2 + mult)
    for side in ("attn", "ffn"):
        for suffix, shape in (
            ("fn", (mix, mult * inv.hidden)),
            ("base", (mix,)),
            ("scale", (3,)),
        ):
            inv.add(
                f"{prefix}.hc_{side}_{suffix}",
                "mixing_weight",
                shape,
                stage,
                storage=TensorStorage("plain", "float32"),
            )


def _scale_workspace(storage: TensorStorage, widths: tuple[int, ...]) -> int:
    """FP32 dynamic input scales; kernel-specific scratch is not inferred."""
    if storage.format in {"plain", "mxfp4_group"}:
        return 0
    if storage.format == "fp8_tensor":
        return 4 * len(widths)
    block_columns = storage.block_shape[1]
    return 4 * sum((width + block_columns - 1) // block_columns for width in widths)


def _runtime_allocations(
    inventory: _Inventory, activation: list[int], workspace: list[int]
) -> tuple[RuntimeAllocation, ...]:
    # Stages execute layers sequentially and reuse buffers. Do not charge one
    # activation allocation per resident layer. Logits can be gathered across TP,
    # so the last stage is charged the complete padded vocabulary on every rank.
    return tuple(
        RuntimeAllocation(
            rank_id=stage * inventory.topology.tp_size + rank,
            activation_elements_per_token=activation[stage],
            workspace_bytes_per_token=workspace[stage],
            logits_elements_per_token=inventory.logits_width
            if stage == inventory.topology.pp_size - 1
            else 0,
        )
        for stage in range(inventory.topology.pp_size)
        for rank in range(inventory.topology.tp_size)
    )


def _cache_allocations(
    inventory: _Inventory,
    *,
    layout: str,
    cells_per_layer: int,
    dtype: str,
    page_size: int,
) -> tuple[CacheAllocation, ...]:
    element_bytes = {
        "float8_e4m3fn": 1,
        "float8_e5m2": 1,
        "bfloat16": 2,
        "float16": 2,
        "float32": 4,
    }[dtype]
    return tuple(
        CacheAllocation(
            "decoder_kv",
            layout,
            stage * inventory.topology.tp_size + rank,
            count * cells_per_layer * element_bytes * page_size,
            page_size,
            # Native paged pools allocate one additional dummy page; it is
            # resident cache storage even when logical token capacity is zero.
            fixed_bytes=count * cells_per_layer * element_bytes * page_size,
        )
        for stage, count in enumerate(inventory.layer_counts)
        for rank in range(inventory.topology.tp_size)
    )
